第0课：开始使用 pyxccd
======================

`查看原始 Notebook <https://github.com/Remote-Sensing-of-Land-Resource-Lab/pyxccd/blob/devel/tutorials/notebooks/0_intro.ipynb>`__  ·  :doc:`English <0_intro>`

**作者** 叶粟 (remotesensingsuy@gmail.com)

本教程使用多源卫星时间序列，介绍如何检测地表干扰、跟踪季节变化并评估结果。
感谢褚天嘉、廖荣华、胡影初和蒋玉琳准备示例数据。

准备运行环境
------------

请先阅读 :doc:`安装说明 <installation>`，然后在 Jupyter 内核使用的
Python 环境中安装数据分析与绘图依赖。

.. code:: console

   python -m pip install numpy pandas matplotlib seaborn

建议使用与 `devel 分支的 Notebook <https://github.com/Remote-Sensing-of-Land-Resource-Lab/pyxccd/tree/devel/tutorials/notebooks>`__
相匹配的 pyxccd 版本。若导入新函数时报错，可先在 Notebook 中检查当前内核实际加载的版本和路径。

.. code:: python

   import pyxccd
   print(pyxccd.__version__, pyxccd.__file__)

下载并解压 `devel 分支源码 <https://github.com/Remote-Sensing-of-Land-Resource-Lab/pyxccd/archive/refs/heads/devel.zip>`__，保留以下目录结构。

.. code:: text

   pyxccd-devel/
   └── tutorials/
       ├── datasets/
       └── notebooks/
           └── picture/

以 ``tutorials/`` 为工作目录。如果内核启动时位于 ``tutorials/notebooks/``，可在运行第一个单元前执行一次 ``%cd ..``。
多数示例会从当前工作目录下的 ``datasets/`` 读取数据。第 4、10 课需要另行下载数据，第 12 课的全部输入都在 Notebook 中。

选择课程
--------

.. list-table::
   :header-rows: 1
   :widths: 8 38 29 25

   * - 课次
     - 任务
     - 应用示例
     - 数据
   * - 1
     - 检测断点
     - 四川森林火灾
     - HLS，30 米，2–3 天
   * - 2
     - 调整检测参数
     - 美国科罗拉多州和马萨诸塞州的森林虫害
     - Landsat，30 米，8–16 天
   * - 3
     - 选择波段和指数
     - 河南农作物动态
     - Sentinel-2，10 米，5 天
   * - 4
     - 处理整幅影像瓦片
     - 浙江干扰制图
     - HLS，30 米，2–3 天
   * - 5
     - 解读拟合状态
     - 西藏植被变绿和北极降水
     - MODIS（500 米，16 天）与 GPCP（2.5°，逐月）
   * - 6
     - 区分异常与断点
     - 印度拉贾斯坦邦农业干旱
     - GOSIF，0.05°，8 天
   * - 7
     - 随新观测更新模型
     - 四川森林采伐
     - HLS，30 米，2–3 天
   * - 8
     - 考虑断点的缺失值插补
     - 河南土壤湿度
     - FY3B，25 千米，逐日
   * - 9
     - 提取季节转换日期
     - 植被物候
     - HLS EVI
   * - 10
     - 评估扰动事件检出精度和运行时间
     - 参考扰动事件
     - Landsat 验证样地
   * - 11
     - 使用 PCBF 筛选候选断点
     - 光谱恢复
     - Landsat 反射率
   * - 12
     - 评估地图精度并估计类别面积
     - 火灾与采伐
     - 模拟分层抽样数据

单像元分析可从第 1 课开始，整幅影像处理见第 4 课。若要用参考事件的起止年份评价断点检测结果，请看第 10 课。
若要考虑分类误差，估计各类别在研究区内的实际面积，请看第 12 课。

pyxccd 中许多日期采用 Python 日期序数，公元 1 年 1 月 1 日的序数为 1。
可用 ``datetime.date.fromordinal(int(value))`` 转换正的日期序数。请先排除用 0 标记的缺失日期。
