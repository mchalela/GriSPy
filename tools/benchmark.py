#!/usr/bin/env python
# -*- coding: utf-8 -*-

# This file is part of the
#   GriSPy Project (https://github.com/mchalela/GriSPy).
# Copyright (c) 2019, Martin Chalela
# License: MIT
#   Full Text: https://github.com/mchalela/GriSPy/blob/master/LICENSE


"""Functions to benchmark GriSPy methods.

Time vs. number of cells, the default::

    report = time_benchmark()
    report.plot()

Comparison with cKDTree and BallTree in clustered data, as in Figure 6 of
the GriSPy paper (Chalela et al. 2021)::

    report = time_benchmark(
        n_data=[10**4, 10**5, 10**6, 10**7],
        n_centres=[10**3, 10**4, 10**5],
        n_cells=[64],
        methods=["grispy", "ckdtree", "balltree"],
        clustered=True,
    )
    report.plot_scaling()
    report.save_report()
"""

import itertools
import json
import os
import platform
import time

import attr
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.spatial import cKDTree

from grispy import GriSPy
from grispy import __version__ as grispy_version

try:
    import sklearn
    from sklearn.neighbors import BallTree
except ImportError:  # only needed for the "balltree" method
    sklearn = None

# =============================================================================
# GRISPY PARAMS
# =============================================================================

# Default parameter space
NDATA = [10_000, 100_000, 1_000_000, 10_000_000]
NCENTRES = [10, 100, 1_000]
NCELLS = [4, 8, 16, 32, 64]
METHODS = ["grispy"]

# Constant params: unit box and a search radius of 1% of the box size.
DOMAIN = (0, 1)
RADIUS = 0.01

# Clustered data is a Rayleigh-Levy flight: a random walk with power-law
# step lengths, P(> l) = (LEVY_STEP / l)**LEVY_ALPHA. Its correlation function
# is a power law of slope LEVY_ALPHA - 3. The values approximate the N-body
# simulation of the GriSPy paper, xi(r) = (r / r0)**-1.8 with r0 ~ RADIUS.
# The amplitude depends on the length of the flight, so it is kept fixed.
LEVY_ALPHA = 1.2
LEVY_STEP = 2.5e-4
LEVY_NPOINTS = 10_000_000

# Others
NS2S = 1e-9  # Nanoseconds to seconds factor

# Columns of the timing report DataFrame.
REPORT_COLUMNS = [
    "method",
    "n_data",
    "n_centres",
    "n_cells",
    "BT_mean",
    "QT_mean",
    "BT_std",
    "QT_std",
    "n_neighbors",
]

# Scaling plot design, same as Figure 6 of the GriSPy paper: one color per
# n_centres, and one name and line style per method. Each method has its
# legend in a different panel, in this order.
COLORS = ["g", "r", "b", "c", "m", "k"]
METHOD_STYLES = {
    "balltree": ("BallTree", "--"),
    "grispy": ("GriSPy", "-"),
    "ckdtree": ("cKDTree", (0, (3, 1, 1, 1, 1, 1))),
}


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================


def stats(values):
    """Return basic stats for list of values."""
    mean, std = np.mean(values), np.std(values)
    return np.array([mean, std])


def parameter_grid(parameters):
    """Full parameter space combinations from a dict with iterables.

    parameters = {'A': [34, 56, 567], 'C': [12, 0], 'G': [1245]}
    This format is similar to sklearn ParameterGrid.

    Uses itertools.product so each value keeps its native Python type
    (no implicit int->float promotion as with np.meshgrid).
    """
    keys = list(parameters)
    grid = []
    for combo in itertools.product(*parameters.values()):
        grid.append(dict(zip(keys, combo)))
    return grid


def generate_points(n_points, dim, clustered=False, seed=None):
    """Generate a uniform or clustered random distribution."""
    low, high = DOMAIN
    # random generator
    rng = np.random.default_rng(seed=seed)
    if not clustered:
        return rng.uniform(low, high, size=(n_points, dim))

    # Rayleigh-Levy flight: isotropic steps with power-law lengths, wrapped
    # into the box. The points are a random subsample of the flight.
    n_flight = max(n_points, LEVY_NPOINTS)
    steps = rng.standard_normal((n_flight, dim))
    steps /= np.linalg.norm(steps, axis=1, keepdims=True)
    steps *= LEVY_STEP * (1 - rng.random((n_flight, 1))) ** (-1 / LEVY_ALPHA)
    flight = low + np.cumsum(steps, axis=0) % (high - low)
    return flight[rng.choice(n_flight, n_points, replace=False)]


def build_index(method, data, n_cells):
    """Build the search structure of the given method."""
    if method == "grispy":
        return GriSPy(data, N_cells=n_cells)
    if method == "ckdtree":
        return cKDTree(data)
    if method == "balltree":
        return BallTree(data)
    raise ValueError(f"Unknown method `{method}`.")


def query_index(method, index, centres):
    """Indices of the neighbors within RADIUS of each centre."""
    if method == "grispy":
        return index.bubble_neighbors(centres, distance_upper_bound=RADIUS)[1]
    if method == "ckdtree":
        return index.query_ball_point(centres, RADIUS)
    return index.query_radius(centres, RADIUS)


# =============================================================================
# TIME BENCHMARK
# =============================================================================


@attr.s(frozen=True)
class TimeReport:
    """Construct a time report for the time benchmark."""

    report = attr.ib(validator=attr.validators.instance_of(pd.DataFrame))
    axes = attr.ib(factory=dict)
    metadata = attr.ib(factory=dict)

    def fix_and_group(self, fixed_col):
        varied_col = "n_centres" if fixed_col == "n_data" else "n_data"

        # The n_cells plot is for a single method: the first one.
        report = self.report[self.report["method"] == self.axes["method"][0]]

        fixed_value = report[fixed_col].max()
        gby = (
            report.groupby(fixed_col)
            .get_group(fixed_value)
            .groupby(varied_col)
        )
        return gby, fixed_value

    # =====================================================
    # PLOTTING METHODS
    # =====================================================

    def _plot_row(self, gby, axes, label, legend_title, logy):
        """Single row plot for BT, QT, TT."""
        ax_bt, ax_qt, ax_tt = axes
        for name, gr in gby:
            ncells, bt, qt = gr["n_cells"], gr["BT_mean"], gr["QT_mean"]
            bt_std, qt_std = gr["BT_std"], gr["QT_std"]

            tt = bt + qt
            tt_std = (bt_std**2 + qt_std**2) ** 0.5

            label_name = f"{label} = {name}"
            line = ax_bt.plot(ncells, bt, "-", label=label_name)
            color = line[0].get_color()
            ax_bt.errorbar(ncells, bt, yerr=bt_std, fmt="None", ecolor=color)

            line = ax_qt.plot(ncells, qt, "-", label=label_name)
            color = line[0].get_color()
            ax_qt.errorbar(ncells, qt, yerr=qt_std, fmt="None", ecolor=color)

            line = ax_tt.plot(ncells, tt, "-", label=label_name)
            color = line[0].get_color()
            ax_tt.errorbar(ncells, tt, yerr=tt_std, fmt="None", ecolor=color)

        titles = ["BT", "QT", "TT"]
        for i, ax in enumerate(axes):
            ax.set_title(titles[i])
            ax.legend(title=legend_title)
            ax.set_xlabel("n_cells")
            if logy:
                ax.semilogy()
            else:
                ax.axhline(0, c="gray", linestyle="--", zorder=0)
        axes[0].set_ylabel("Time [sec]")
        return

    def plot(self, ax=None, logy=None):
        """Time benchmark plot.

        By default the y-scale is chosen automatically: logarithmic for an
        absolute time report (all positive, spanning several orders of
        magnitude) and linear for a difference report from `diff_report`
        (signed values that cannot be log-scaled). Pass `logy=True/False`
        to force a scale.
        """
        # A difference report has no plain `version` in its metadata
        # (diff_report stores version_a/version_b instead).
        is_diff = "version" not in self.metadata
        if logy is None:
            logy = not is_diff

        if ax is None:
            _, ax = plt.subplots(2, 3, figsize=(10, 14))

        # First row: fixed n_centres at higher value.
        gby, fixed_value = self.fix_and_group(fixed_col="n_centres")
        legend_title = f"Fixed: n_centres={fixed_value}"
        self._plot_row(
            gby,
            axes=ax[0],
            label="n_data",
            legend_title=legend_title,
            logy=logy,
        )

        # Second row: fixed n_data at higher value.
        gby, fixed_value = self.fix_and_group(fixed_col="n_data")
        legend_title = f"Fixed: n_data={fixed_value}"
        self._plot_row(
            gby,
            axes=ax[1],
            label="n_centres",
            legend_title=legend_title,
            logy=logy,
        )
        version = "diff" if is_diff else self.metadata["version"]
        fig = ax[0, 0].figure
        fig.suptitle(f"GriSPy {version} time report")
        return ax

    def plot_scaling(self, ax=None):
        """Time vs. n_data plot to compare methods.

        One line per method (line style) and n_centres (color), for the
        higher n_cells value. Same design as Figure 6 of the GriSPy paper.
        """
        if ax is None:
            _, ax = plt.subplots(1, 3, figsize=(15, 4.5))

        report = self.report
        report = report[report["n_cells"] == report["n_cells"].max()]
        colors = dict(zip(self.axes["n_centres"], COLORS))

        for (method, nct), gr in report.groupby(["method", "n_centres"]):
            bt, qt = gr["BT_mean"], gr["QT_mean"]
            bt_std, qt_std = gr["BT_std"], gr["QT_std"]

            tt = bt + qt
            tt_std = (bt_std**2 + qt_std**2) ** 0.5

            name, linestyle = METHOD_STYLES[method]
            label = f"{name} Ncent $10^{{{np.log10(nct):g}}}$"
            legend_ax = ax[list(METHOD_STYLES).index(method)]

            times = [(bt, bt_std), (qt, qt_std), (tt, tt_std)]
            for axi, (t, t_std) in zip(ax, times):
                axi.errorbar(
                    gr["n_data"],
                    t,
                    yerr=t_std,
                    color=colors[nct],
                    linestyle=linestyle,
                    label=label if axi is legend_ax else None,
                )

        dim = self.metadata["dim"]
        titles = ["Build Time", f"Query Time (dim {dim})", "Total Time"]
        for axi, title in zip(ax, titles):
            axi.set_title(title)
            axi.set_xlabel("N")
            axi.set_ylabel("time (s)")
            axi.loglog()
            axi.grid()
            if axi.get_legend_handles_labels()[0]:
                axi.legend(loc="lower right")
        return ax

    # =====================================================
    # JSON REPORT
    # =====================================================

    def save_report(self, filename=None, overwrite=False):
        """Write this report to a JSON file.

        The file stores the metadata, axes and the timing table as separate
        keys, so it is self-describing and version-independent: it can be
        loaded and compared with `load_report`/`diff_report` from any
        environment with pandas, without importing grispy or unpickling a
        version-specific class.
        """
        if filename is None:
            filename = f"benchmark_v{grispy_version}.json"

        if os.path.isfile(filename) and not overwrite:
            raise FileExistsError(
                f"File `{filename}` already exist. "
                "You may want to use `overwrite=True`."
            )

        payload = {
            "metadata": self.metadata,
            "axes": self.axes,
            "report": self.report.to_dict(orient="records"),
        }
        with open(filename, mode="w") as fp:
            json.dump(payload, fp, indent=2)


def load_report(filename):
    """Load a TimeReport from a JSON file written by `save_report`.

    No pickle, no grispy import required.
    """
    if not os.path.isfile(filename):
        raise FileNotFoundError(f"File `{filename}` not found.")

    with open(filename, mode="r") as fp:
        payload = json.load(fp)

    report = pd.DataFrame(payload["report"], columns=REPORT_COLUMNS)
    return TimeReport(
        report=report,
        axes=payload.get("axes", {}),
        metadata=payload.get("metadata", {}),
    )


def diff_report(a, b):
    """Difference of times between two TimeReport instances, diff = a - b.

    Note: Both reports must have the same axes atribute.
    """
    if a.axes != b.axes:
        raise ValueError("Reports axes must be equal for a time comparison.")

    # Time difference = a - b
    new_report = a.report.copy()
    for col in ["BT_mean", "QT_mean"]:
        new_report[col] = a.report[col] - b.report[col]

    # Standard error propagation
    for col in ["BT_std", "QT_std"]:
        new_report[col] = (a.report[col] ** 2 + b.report[col] ** 2) ** 0.5

    # Combine both metadata dicts
    new_metadata = {f"{k}_a": v for k, v in a.metadata.items()}
    new_metadata.update({f"{k}_b": v for k, v in b.metadata.items()})

    return TimeReport(report=new_report, axes=a.axes, metadata=new_metadata)


def time_benchmark(
    n_data=NDATA,
    n_centres=NCENTRES,
    n_cells=NCELLS,
    methods=METHODS,
    clustered=False,
    dim=3,
    repeats=10,
    seed=42,
):
    """Create time benchmark statistics.

    The points are generated once: the data of each ``n_data`` are the first
    points and the centres are a random selection of all of them. For every
    point in the parameter grid the build and query times are measured over
    ``repeats`` realizations: each one builds the index again and queries a
    new selection of centres. The whole run is reproducible from the single
    master ``seed``.

    Methods are "grispy", "ckdtree" and "balltree". Only the first one uses
    ``n_cells``.
    """
    # Report which version is being measured (useful when running this tool
    # standalone against an older installed GriSPy to compare versions).
    print(
        f"\033[95m\033[1m"
        f"Benchmarking GriSPy version = {grispy_version}"
        f"\033[0m"
    )

    # Set timer in units of nanoseconds
    timer_ns = time.perf_counter_ns

    # Report axes and self-describing metadata.
    axes = {
        "method": methods,
        "n_data": n_data,
        "n_centres": n_centres,
        "n_cells": n_cells,
    }
    metadata = {
        "version": grispy_version,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sklearn": getattr(sklearn, "__version__", None),
        "dim": dim,
        "repeats": repeats,
        "seed": seed,
        "query": "bubble_neighbors",
        "metric": "euclid",
        "radius": RADIUS,
        "domain": list(DOMAIN),
        "clustered": clustered,
    }
    report = []

    # Derive independent, reproducible seeds from the master seed: one for
    # the points and one for each realization.
    points_seed, *realization_seeds = np.random.SeedSequence(seed).spawn(
        repeats + 1
    )
    points = generate_points(max(n_data), dim, clustered, points_seed)

    # Compute the parameter space
    pdict = {"method": methods, "n_data": n_data, "n_cells": n_cells}
    grid = parameter_grid(pdict)

    for p in grid:
        method, ndt, ncl = p["method"], p["n_data"], p["n_cells"]
        data = points[:ndt]
        print(f"{method} n_data={ndt} n_cells={ncl} ", end="", flush=True)

        build_time = []
        query_time = {nct: [] for nct in n_centres}
        n_neighbors = {nct: [] for nct in n_centres}
        for rseed in realization_seeds:
            rng = np.random.default_rng(rseed)

            # Time a single build on this realization.
            t0 = timer_ns()
            index = build_index(method, data, ncl)
            build_time.append(timer_ns() - t0)

            # Time a single query for each new selection of centres.
            for nct in n_centres:
                centres = points[rng.choice(len(points), nct, replace=False)]

                t0 = timer_ns()
                neighbors = query_index(method, index, centres)
                query_time[nct].append(timer_ns() - t0)
                n_neighbors[nct].append(sum(map(len, neighbors)))

            # Free the index now, not during the next timed build.
            del index, neighbors
            print(".", end="", flush=True)

        # Save time values. Convert nanoseconds to seconds.
        bt_mean, bt_std = stats(build_time) * NS2S
        print(f" BT = {bt_mean:.3g} s")
        for nct in n_centres:
            qt_mean, qt_std = stats(query_time[nct]) * NS2S
            ngb = np.mean(n_neighbors[nct])
            report.append(
                [method, ndt, nct, ncl, bt_mean, qt_mean, bt_std, qt_std, ngb]
            )

    # Prepare report data frame
    df = pd.DataFrame(report, columns=REPORT_COLUMNS)

    return TimeReport(report=df, axes=axes, metadata=metadata)
