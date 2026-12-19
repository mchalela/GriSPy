# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import os
import sys
import pathlib


# this path is pointing to project/docs/source
CURRENT_PATH = pathlib.Path(os.path.abspath(os.path.dirname(__file__)))
GRISPY_PATH = CURRENT_PATH.parent.parent

sys.path.insert(0, str(GRISPY_PATH))

import grispy


# -- Project information -----------------------------------------------------

project = 'GriSPy'
copyright = '2019, Martin Chalela, Emanuel Sillero, Luis Pereyra and Alejandro Garcia'
author = 'Martin Chalela, Emanuel Sillero, Luis Pereyra and Alejandro Garcia'

# The short X.Y version.
version = grispy.__version__
# The full version, including alpha/beta/rc tags
release = grispy.__version__


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.coverage',
    'sphinx.ext.mathjax',
    'sphinx.ext.napoleon',

    'sphinx.ext.intersphinx',
    'sphinx.ext.viewcode',
    'sphinx.ext.autosummary',

    'nbsphinx'
]

# Render the numpy-style "Attributes" section as :ivar: fields inside the
# class description instead of as standalone, cross-referenceable objects.
# The Grid/GriSPy attributes are also exposed as @property methods, so without
# this napoleon and autodoc would document each one twice, producing
# "duplicate object description" warnings (fatal under sphinx-build -W).
napoleon_use_ivar = True

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# The suffix(es) of source filenames.
# You can specify multiple suffix as a list of string:
source_suffix = ['.rst', '.md']

# The master toctree document.
master_doc = 'index'

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ['**.ipynb_checkpoints']

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = 'sphinx_rtd_theme'

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ['_static']
html_css_files = ['gallery.css']

# -- Options for nbsphinx output -------------------------------------------------
#nbsphinx_prompt_width = "0pt"

# Notebooks without stored outputs are executed at build time. Plotly figures
# must be written as HTML to be shown, with plotly.js loaded from a CDN.
os.environ["PLOTLY_RENDERER"] = "notebook_connected"

# Thumbnails of the gallery for the notebooks without an image output.
nbsphinx_thumbnails = {
    "gallery/euclid_3d": "_static/gallery_euclid_3d.png",
    "gallery/sphere": "_static/gallery_sphere.png",
    "gallery/density": "_static/gallery_density.png",
}
