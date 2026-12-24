Lesson 4: tile-based processing
===============================

`Open the source notebook <https://github.com/Remote-Sensing-of-Land-Resource-Lab/pyxccd/blob/devel/tutorials/notebooks/4_tile_processing_general_hls.ipynb>`__  ·  :doc:`中文 <ch4_tile_processing_general_hls>`

**Authors: Yingchu Hu, Su Ye**

**Time series datasets: Harmonized Landsat-Sentinel (HLS) datasets**

**Application: General disturbance mapping, Hangzhou, China**

This tutorial will guide you through processing HLS imagery data using
pyxccd to generate annual disturbance maps, recent disturbance maps, and
first disturbance maps. The workflow consists of three main steps.

Step 0: preparation
-------------------

1. Install Pyxccd
~~~~~~~~~~~~~~~~~

::

   pip install pyxccd

2. Prepare HLS images
~~~~~~~~~~~~~~~~~~~~~

| Prepare downloaded HLS files with the following structure (example
  contains 6 years of HLS data from 2019-2024):
| Quark Drive download link:
  https://pan.quark.cn/s/f6456bf1ad27?pwd=FxtU
| Extraction code: FxtU

::

   HLS_root_directory/
   └── Tile_ID (e.g., 51RTP)/
       └── HLS_daily_folder (e.g., HLS.S30.T51RTP.2021238T023551.v2.0)
           └── HLS_image_files (e.g., HLS.L30.T51RTP.2021238T023146.v2.0.B02.tif)

3. Configuration File
~~~~~~~~~~~~~~~~~~~~~

Save the following settings as ``config_hls.yaml``. The example divides
the tile into 30 × 30 blocks and specifies the detection thresholds.

.. code:: yaml

   DATASETINFO:
     n_rows: 3660
     n_cols: 3660
     n_block_x: 30
     n_block_y: 30

   ALGORITHMINFO:
     probability_threshold: 0.99
     conse: 6
     CM_OUTPUT_INTERVAL: 60

Step 1: image preprocessing
---------------------------

**Purpose**

Stack HLS images in time series for subsequent change detection.

**Procedure**

1. Adjust the configuration in config_hls.yaml as needed

2. Run the stacking module in the Python environment where you installed ``pyxccd``.

.. code:: bash

   python -m pyxccd.imagetool.prepare_ard --source_path /path/to/HLS_root_directory/Tile_ID \
                        --yaml_path /path/to/config_hls.yaml \
                        --out_path /path/to/stack/data \
                        --low_date_bound 2019-01-01 \
                        --upp_date_bound 2024-12-31 \
                        --n_cores 16

**Parameters**

::

   --source_path: HLS data directory (HLS/51RTP)
   --yaml_path: Configuration file path
   --out_path: Output directory for stacked data
   --low_date_bound: Start date (YYYY-MM-DD)
   --upp_date_bound: End date (YYYY-MM-DD)
   --n_cores: The total cores assigned

**Output**

The example writes the blocks under ``/path/to/stack/data/Tile_ID_stack``.
Replace ``Tile_ID`` with the input directory name, for example
``51RTP``. Pass this tile directory to the detector in Step 2.

Step 2: break detection
-----------------------

SCCD Algorithm:
~~~~~~~~~~~~~~~

**Purpose**

Detect breaks at a per-pixel level using pyxccd’s SCCD algorithm.

**Procedure**

1. Complete the stacking process (Step 1)
2. Run SCCD detection script:

.. code:: bash

   python -m pyxccd.imagetool.tile_processing --method SCCDOFFLINE \
                        --stack_path /path/to/stack/data/Tile_ID_stack \
                        --yaml_path /path/to/config_hls.yaml \
                        --result_path /path/to/sccd_results \
                        --low_datebound 2019-01-01 \
                        --upper_datebound 2024-12-31 \
                        --n_cores 16

**Parameters**

::

   --stack_path: Stacked data directory from Step 1
   --result_path: Output directory for SCCD results
   --low_datebound, --upper_datebound: Processing period (YYYY-MM-DD)

**Output**

Files in the example ``sccd_results`` directory

::

   record_change_x{blockX}_y{blockY}_sccd.npy: Change detection results per block
   SCCD_block{blockID}_finished.txt: Completion marker files

COLD Algorithm:
~~~~~~~~~~~~~~~

**Purpose**

Detect pixel-level changes using pyxccd’s COLD algorithm.

**Procedure**

1. Complete the stacking process (Step 1)
2. Run COLD detection script:

.. code:: bash

   python -m pyxccd.imagetool.tile_processing --method COLD \
                        --stack_path /path/to/stack/data/Tile_ID_stack \
                        --yaml_path /path/to/config_hls.yaml \
                        --result_path /path/to/cold_results \
                        --low_datebound 2019-01-01 \
                        --upper_datebound 2024-12-31 \
                        --n_cores 16

**Parameters**

::

   --stack_path: Stacked data directory from Step 1
   --result_path: Output directory for COLD results
   --low_datebound, --upper_datebound: Processing period (YYYY-MM-DD)

**Output**

Files in the example ``cold_results`` directory

::

   record_change_x{blockX}_y{blockY}_cold.npy: Change detection results per block
   COLD_block{blockID}_finished.txt: Completion marker files

Step 3: disturbance map generation
----------------------------------

**Purpose**

Convert change detection results into annual/recent/first disturbance
maps.

**Procedure**

1. Complete Steps 1-2
2. Run disturbance mapping script:

.. code:: bash


   python -m pyxccd.imagetool.export_change_map --source_dir /path/to/HLS_root_directory/Tile_ID \
                                  --result_path /path/to/cold_results \
                                  --out_path /path/to/disturbance_maps \
                                  --method COLD \
                                  --yaml_path /path/to/config_hls.yaml \
                                  --year_lowbound 2019 \
                                  --year_uppbound 2024 \
                                  --n_cores 16

S-CCD:

.. code:: bash

   python -m pyxccd.imagetool.export_change_map --source_dir /path/to/HLS_root_directory/Tile_ID \
                                  --result_path /path/to/sccd_results \
                                  --out_path /path/to/disturbance_maps \
                                  --method SCCDOFFLINE \
                                  --yaml_path /path/to/config_hls.yaml \
                                  --year_lowbound 2019 \
                                  --year_uppbound 2024 \
                                  --n_cores 16

**Parameters**

::

   --source_dir: HLS directory (for spatial reference)
   --result_path: SCCD or COLD results directory
   --out_path: Output directory for disturbance maps
   --method: SCCDOFFLINE or COLD
   --year_lowbound: Start year
   --year_uppbound: End year
   --n_cores: The total cores assigned

**Output**

In the ``disturbance_maps`` directory, each annual file is named
``{year}_break_map_{method}.tif``. Each event is encoded as
``type * 1000 + day_of_year``. Substitute ``SCCDOFFLINE`` or ``COLD``
for ``{method}``.

* S-CCD uses 1 for disturbance and 2 for recovery.
* COLD uses 1 for disturbance, 2 for regrowth and 3 for restoration.

``first_disturbance_map_{method}.tif`` and
``recent_disturbance_map_{method}.tif`` give the years of the first
and most recent disturbances, respectively.

Notes
-----

1. For large areas, process tiles in batches to avoid memory overload
2. Adjust block size parameters in config_hls.yaml to balance speed and
   memory usage
3. Interrupted processing can be resumed - the script will skip
   completed blocks

Result examples
---------------

First disturbance map (COLD)

|image1|

First disturbance map (S-CCD)

|image2|

.. |image1| image:: cold.png
.. |image2| image:: sccd.png
