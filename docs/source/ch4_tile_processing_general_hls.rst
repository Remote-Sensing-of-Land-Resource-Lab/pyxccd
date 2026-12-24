第4课：基于瓦片的处理
===============================

`查看原始 Notebook <https://github.com/Remote-Sensing-of-Land-Resource-Lab/pyxccd/blob/devel/tutorials/notebooks/4_tile_processing_general_hls.ipynb>`__  ·  :doc:`English <4_tile_processing_general_hls>`

**作者: Yingchu Hu, 叶粟**

**时间序列数据集: Harmonized Landsat-Sentinel (HLS) 数据集**

**应用: 通用干扰制图，中国杭州**

本教程将指导您使用 pyxccd 处理 HLS 影像数据，以生成年度干扰图、近期干扰图和首次干扰图。工作流程包含三个主要步骤。

步骤 0：准备工作
-------------------

1. 安装 Pyxccd
~~~~~~~~~~~~~~~~~

::

   pip install pyxccd

2. 准备 HLS 影像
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

3. 配置文件
~~~~~~~~~~~~~~~~~~~~~

将以下配置保存为 ``config_hls.yaml``。本例将瓦片划分为 30 行、30 列共 900 个分块，并指定变化检测阈值。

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

步骤 1：影像预处理
---------------------------

**目的**

按时间序列堆叠 HLS 影像，以便后续进行变化检测。

**流程**

1. 根据需要调整 config_hls.yaml 中的配置
2. 用安装了 ``pyxccd`` 的 Python 环境运行影像堆叠模块。

.. code:: bash

   python -m pyxccd.imagetool.prepare_ard --source_path /path/to/HLS_root_directory/Tile_ID \
                        --yaml_path /path/to/config_hls.yaml \
                        --out_path /path/to/stack/data \
                        --low_date_bound 2019-01-01 \
                        --upp_date_bound 2024-12-31 \
                        --n_cores 16

**参数**

::

   --source_path: HLS 数据目录 (HLS/51RTP)
   --yaml_path: 配置文件路径
   --out_path: 堆叠数据的输出目录
   --low_date_bound: 起始日期 (YYYY-MM-DD)
   --upp_date_bound: 结束日期 (YYYY-MM-DD)
   --n_cores: 使用的 CPU 核数

**输出**

本例将分块数据写入 ``/path/to/stack/data/Tile_ID_stack``。请将 ``Tile_ID`` 替换为实际的输入目录名，例如 ``51RTP``，并在步骤 2 中把这个瓦片子目录传给检测模块。

步骤 2：断点检测
-----------------------

SCCD 算法：
~~~~~~~~~~~~~~~

**目的**

使用 pyxccd 的 SCCD 算法在像元级别检测断点。

**流程**

1. 完成堆叠过程（步骤 1）
2. 运行 SCCD 检测脚本：

.. code:: bash

   python -m pyxccd.imagetool.tile_processing --method SCCDOFFLINE \
                        --stack_path /path/to/stack/data/Tile_ID_stack \
                        --yaml_path /path/to/config_hls.yaml \
                        --result_path /path/to/sccd_results \
                        --low_datebound 2019-01-01 \
                        --upper_datebound 2024-12-31 \
                        --n_cores 16

**参数**

::

   --stack_path: 步骤 1 生成的瓦片子目录
   --result_path: S-CCD 结果目录
   --low_datebound, --upper_datebound: 处理时间范围 (YYYY-MM-DD)

**输出**

本例的 ``sccd_results`` 目录包含以下文件。

::

   record_change_x{blockX}_y{blockY}_sccd.npy: 每个分块的变化检测结果
   SCCD_block{blockID}_finished.txt: 分块处理完成标记

COLD 算法：
~~~~~~~~~~~~~~~

**目的**

使用 pyxccd 的 COLD 算法检测像元级别的变化。

**流程**

1. 完成堆叠过程（步骤 1）
2. 运行 COLD 检测脚本：

.. code:: bash

   python -m pyxccd.imagetool.tile_processing --method COLD \
                        --stack_path /path/to/stack/data/Tile_ID_stack \
                        --yaml_path /path/to/config_hls.yaml \
                        --result_path /path/to/cold_results \
                        --low_datebound 2019-01-01 \
                        --upper_datebound 2024-12-31 \
                        --n_cores 16

**参数**

::

   --stack_path: 步骤 1 生成的瓦片子目录
   --result_path: COLD 结果目录
   --low_datebound, --upper_datebound: 处理时间范围 (YYYY-MM-DD)

**输出**

本例的 ``cold_results`` 目录包含以下文件。

::

   record_change_x{blockX}_y{blockY}_cold.npy: 每个分块的变化检测结果
   COLD_block{blockID}_finished.txt: 分块处理完成标记

步骤 3：干扰图生成
----------------------------------

**目的**

将断点检测结果转换为年度/近期/首次干扰图。

**流程**

1. 完成步骤 1-2
2. 运行干扰制图脚本：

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

**参数**

::

   --source_dir: 用作空间参考的 HLS 数据目录
   --result_path: S-CCD 或 COLD 结果目录
   --out_path: 干扰地图输出目录
   --method: SCCDOFFLINE 或 COLD
   --year_lowbound: 起始年份
   --year_uppbound: 结束年份
   --n_cores: 使用的 CPU 核数

**输出**

在 ``disturbance_maps`` 目录中，年度地图 ``{year}_break_map_{method}.tif`` 的像元值为干扰类型编码乘以 1000 再加年积日。
将 ``{method}`` 替换为 ``SCCDOFFLINE`` 或 ``COLD``。

* S-CCD 的类型编码为 1（干扰）和 2（恢复）。
* COLD 的类型编码为 1（干扰）、2（再生）和 3（恢复）。

``first_disturbance_map_{method}.tif`` 和 ``recent_disturbance_map_{method}.tif``
分别记录首次和最近一次干扰发生的年份。

注意事项
---------

1. 对于大面积区域，请分批处理瓦片以避免内存过载。
2. 调整 config_hls.yaml 中的块大小参数以平衡处理速度和内存使用。
3. 中断的处理可以恢复——脚本将跳过已完成的块。

结果示例
---------------

首次干扰分布图（COLD）

|image1|

首次干扰分布图（S-CCD）

|image2|

.. |image1| image:: cold.png
.. |image2| image:: sccd.png
