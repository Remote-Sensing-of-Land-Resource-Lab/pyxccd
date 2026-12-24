Lesson 0: getting started with pyxccd
=====================================

`Open the source notebook <https://github.com/Remote-Sensing-of-Land-Resource-Lab/pyxccd/blob/devel/tutorials/notebooks/0_intro.ipynb>`__  ·  :doc:`中文 <ch0_intro>`

**Author** Su Ye (remotesensingsuy@gmail.com)

These notebooks use satellite time series to detect disturbances, follow
seasonal change and evaluate the results. Thanks to Tianjia Chu, Ronghua
Liao, Yingchu Hu and Yulin Jiang for preparing the tutorial data.

Prepare the environment
-----------------------

Start with :doc:`installation`. In the Python environment used by Jupyter,
install the plotting and data analysis packages:

.. code:: console

   python -m pip install numpy pandas matplotlib seaborn

Use a build of pyxccd that matches the
`devel notebooks <https://github.com/Remote-Sensing-of-Land-Resource-Lab/pyxccd/tree/devel/tutorials/notebooks>`__.
A release that predates a function in the examples may fail at import time.
Check the version and the location of the package in your notebook kernel:

.. code:: python

   import pyxccd
   print(pyxccd.__version__, pyxccd.__file__)

Download the `devel branch <https://github.com/Remote-Sensing-of-Land-Resource-Lab/pyxccd/archive/refs/heads/devel.zip>`__
and keep this directory structure:

.. code:: text

   pyxccd-devel/
   └── tutorials/
       ├── datasets/
       └── notebooks/
           └── picture/

Run the examples from ``tutorials/``. If the kernel starts in
``tutorials/notebooks/``, use ``%cd ..`` once before the first cell.
Most examples look for ``datasets/`` under the current working directory.
Lessons 4 and 10 link to separate downloads. Lesson 12 provides all inputs
in the notebook itself.

Choose a lesson
---------------

.. list-table::
   :header-rows: 1
   :widths: 8 38 29 25

   * - Lesson
     - Task
     - Example
     - Data
   * - 1
     - Detect a break
     - Forest fire, Sichuan
     - HLS, 30 m, 2–3 days
   * - 2
     - Tune detection parameters
     - Insect damage, Colorado and Massachusetts
     - Landsat, 30 m, 8–16 days
   * - 3
     - Select bands and indices
     - Crop dynamics, Henan
     - Sentinel-2, 10 m, 5 days
   * - 4
     - Process an image tile
     - Disturbance maps, Zhejiang
     - HLS, 30 m, 2–3 days
   * - 5
     - Interpret fitted states
     - Greening in Tibet and Arctic precipitation
     - MODIS (500 m, 16 days) and GPCP (2.5°, monthly)
   * - 6
     - Distinguish anomalies from breaks
     - Agricultural drought, Rajasthan
     - GOSIF, 0.05°, 8 days
   * - 7
     - Update a model as observations arrive
     - Logging, Sichuan
     - HLS, 30 m, 2–3 days
   * - 8
     - Fill gaps across breaks
     - Soil moisture, Henan
     - FY3B, 25 km, daily
   * - 9
     - Extract seasonal transitions
     - Vegetation phenology
     - HLS EVI
   * - 10
     - Evaluate events and runtime
     - Reference disturbances
     - Landsat validation plots
   * - 11
     - Filter candidate breaks with PCBF
     - Spectral recovery
     - Landsat reflectance
   * - 12
     - Estimate map accuracy and class areas
     - Fire and logging
     - Synthetic stratified sample

For examples of single-pixel analysis, start with Lesson 1. For image
processing, go to Lesson 4. To score detected events against reference
intervals, use Lesson 10. To estimate how much area each mapped class
represents after accounting for classification errors, use Lesson 12.

Many pyxccd dates are Python ordinals, where 1 is 1 January of year 1.
Convert positive values with ``datetime.date.fromordinal(int(value))``.
Check for a zero sentinel before converting missing dates.
