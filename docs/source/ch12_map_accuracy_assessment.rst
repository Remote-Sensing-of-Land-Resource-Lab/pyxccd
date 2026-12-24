第12课：评估森林扰动地图精度并估计各类面积
==========================================

`查看原始 Notebook <https://github.com/Remote-Sensing-of-Land-Resource-Lab/pyxccd/blob/devel/tutorials/notebooks/12_map_accuracy_assessment.ipynb>`__  ·  :doc:`English <12_map_accuracy_assessment>`

**作者** Minghui Ma (12614110@zju.edu.cn)、Su Ye (remotesensingsuy@gmail.com)

一幅森林地图的总体精度可能很高，却漏掉许多采伐事件。本例中，地图将 90% 的森林标为未受扰动。
那么，地图识别火灾和采伐的能力分别如何？这两类扰动各影响了多少公顷森林？

本课使用 :func:`~pyxccd.accuracy.assess_accuracy` 分析模拟地图和 300 个验证样本，所有输入都在下文给出。
运行时需要 NumPy、pandas、Matplotlib 和支持 ``confidence_level`` 参数的 pyxccd 版本。
原始 Notebook 使用 ``1.1.2.dev9`` 中提供的接口。

准备验证样本
------------

研究区包含 100,000 公顷森林。每个像元在监测年度内只分配一个类别。
过火像元归入火灾类，即使同年还发生了采伐。只发生采伐、没有过火的像元归入采伐类，其余归入未扰动类。
地图分类和参考判读均使用这套规则。

.. code:: ipython3

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from pyxccd import assess_accuracy

在地图的每个类别内独立进行简单随机不放回抽样，各抽取 100 个像元。
判读参考类别时不依赖地图标签，并假设各层的抽样比例都很小。

混淆矩阵的行表示地图类别，列表示参考类别。地图标为火灾的 100 个样本中，
参考判读确认 85 个为火灾、5 个为采伐、10 个为未扰动。抽样设计只固定了行合计。

.. code:: ipython3

    # Keep the same order for mapped rows, reference columns and mapped areas.
    classes = ["Fire", "Logging", "Non-disturbances"]
    confusion_matrix = np.array([
        [85,  5, 10],  # Mapped as fire
        [ 5, 75, 20],  # Mapped as logging
        [ 1,  3, 96],  # Mapped as non-disturbances
    ], dtype=np.int64)
    mapped_ha = np.array([4_000, 6_000, 90_000], dtype=float)
    total_area = mapped_ha.sum()
    weights = mapped_ha / total_area

    mapped = pd.Index(classes, name="Mapped")
    reference = pd.Index(classes, name="Reference")
    sample_sizes = confusion_matrix.sum(axis=1)
    np.testing.assert_array_equal(sample_sizes, [100, 100, 100])

    counts = pd.DataFrame(confusion_matrix, index=mapped, columns=reference)
    counts["Samples"] = sample_sizes
    counts["Sample (%)"] = 100 * sample_sizes / sample_sizes.sum()
    counts["Map (%)"] = 100 * weights
    counts.round(1)

.. list-table::
   :header-rows: 1
   :widths: auto

   * - Mapped
     - Fire
     - Logging
     - Non-disturbances
     - Samples
     - Sample (%)
     - Map (%)
   * - Fire
     - 85
     - 5
     - 10
     - 100
     - 33.3
     - 4.0
   * - Logging
     - 5
     - 75
     - 20
     - 100
     - 33.3
     - 6.0
   * - Non-disturbances
     - 1
     - 3
     - 96
     - 100
     - 33.3
     - 90.0

每类样本都占三分之一，但地图中三个类别的面积占比分别为 4%、6% 和 90%。
将各类别的地图面积除以相应样本量，火灾、采伐、未扰动三行中每个样本分别代表 40、60 和 900 公顷。
这些数值是估计面积时的权重，单个像元的实际面积与此不同。

计算面积校正后的概率
--------------------

对于地图类别 :math:`i` 和参考类别 :math:`j`，把地图面积占比 :math:`W_i`
乘以该行中参考类别为 :math:`j` 的样本比例，得到该单元格代表的研究区面积占比。

.. math::

   \hat p_{ij} = W_i \frac{n_{ij}}{n_i}.

其中 :math:`n_{ij}` 为单元格内的样本数，:math:`n_i` 为该行样本数。
行合计等于各类地图面积占比，列合计给出校正后的面积占比。

.. code:: ipython3

    result = assess_accuracy(
        confusion_matrix=confusion_matrix,
        mapped_area_proportions=weights,
        total_area=total_area,  # hectares
    )

    p = result["probability_matrix"]
    probability = pd.DataFrame(p, index=mapped, columns=reference)
    probability["Mapped share"] = p.sum(axis=1)
    probability.loc["Adjusted share"] = probability.sum(axis=0)
    np.testing.assert_allclose(p.sum(axis=1), weights)
    np.testing.assert_allclose(p.sum(axis=0), result["area_proportions"])
    probability.round(4)

.. list-table::
   :header-rows: 1
   :widths: auto

   * - Mapped
     - Fire
     - Logging
     - Non-disturbances
     - Mapped share
   * - Fire
     - 0.034
     - 0.002
     - 0.004
     - 0.04
   * - Logging
     - 0.003
     - 0.045
     - 0.012
     - 0.06
   * - Non-disturbances
     - 0.009
     - 0.027
     - 0.864
     - 0.90
   * - Adjusted share
     - 0.046
     - 0.074
     - 0.880
     - 1.00

看采伐列。火灾行的 5 个样本代表 5 × 40 = 200 公顷。
未扰动行只有 3 个样本，却代表 3 × 900 = 2,700 公顷。
未扰动类在地图上占地广，因此较少的样本也可能代表更大的面积。

.. code:: ipython3

    logging_col = classes.index("Logging")
    logging_ha = p[:, logging_col] * total_area
    for name, ha in zip(classes, logging_ha):
        print(f"Mapped as {name}: {ha:,.0f} ha")
    print(f"Estimated logging area: {logging_ha.sum():,.0f} ha")

.. code:: text
    :class: output-block

    Mapped as Fire: 200 ha
    Mapped as Logging: 4,500 ha
    Mapped as Non-disturbances: 2,700 ha
    Estimated logging area: 7,400 ha

估计类别面积
------------

若 ``total_area`` 以公顷为单位，返回的 ``area`` 和 ``area_ci`` 也以公顷为单位。
省略 ``total_area`` 时，两者均以比例表示。``area_ci`` 的两列分别给出近似置信区间的下限和上限，默认置信水平为 95%。

.. code:: ipython3

    areas = pd.DataFrame({
        "Mapped (ha)": mapped_ha,
        "Adjusted (ha)": result["area"],
        "Difference (ha)": result["area"] - mapped_ha,
        "Lower 95% (ha)": result["area_ci"][:, 0],
        "Upper 95% (ha)": result["area_ci"][:, 1],
    }, index=classes)
    np.testing.assert_allclose(result["area"].sum(), total_area)
    areas.round(0).astype(int)

.. list-table::
   :header-rows: 1
   :widths: auto

   * - Class
     - Mapped (ha)
     - Adjusted (ha)
     - Difference (ha)
     - Lower 95% (ha)
     - Upper 95% (ha)
   * - Fire
     - 4000
     - 4600
     - 600
     - 2795
     - 6405
   * - Logging
     - 6000
     - 7400
     - 1400
     - 4328
     - 10472
   * - Non-disturbances
     - 90000
     - 88000
     - -2000
     - 84486
     - 91514

地图估计漏掉了 2,900 公顷采伐地，同时又把 1,500 公顷其他地类误标为采伐。
两者相抵后，原来图上的 6,000 公顷应上调 1,400 公顷，得到 **7,400 公顷**。
下图用相同的尺度对比两类扰动，面积较大的未扰动类可查阅上表。

.. code:: ipython3

    disturbances = [classes.index("Fire"), classes.index("Logging")]
    y = np.arange(len(disturbances))
    estimate = result["area"][disturbances]
    lower, upper = result["area_ci"][disturbances].T

    fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
    ax.scatter(mapped_ha[disturbances], y - 0.11, marker="s", s=54,
               color="#B65029", label="Mapped")
    ax.errorbar(estimate, y + 0.11, xerr=[estimate - lower, upper - estimate],
                fmt="o", color="#096B69", capsize=4, lw=2, label="Adjusted (95% CI)")
    ax.set_yticks(y, [classes[i] for i in disturbances])
    ax.set_ylim(1.45, -0.55)
    ax.set_xlim(0, max(upper.max(), mapped_ha[disturbances].max()) * 1.10)
    ax.xaxis.set_major_formatter("{x:,.0f}")
    ax.set_xlabel("Area (ha)")
    ax.set_title("Fire and logging area", loc="left", fontweight="bold", pad=12)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False, ncol=2, fontsize=9)
    plt.show()

.. image:: 12_map_accuracy_assessment_files/12_map_accuracy_assessment_14_0.png
   :alt: 火灾与采伐的地图面积、校正面积和 95% 置信区间

解读精度指标
------------

**用户精度（UA）** 回答地图上标为采伐的面积中有多少得到参考数据的确认。
在标为采伐的 6,000 公顷中，有 4,500 公顷判读一致，因此 UA 为 **75.0%**。

**生产者精度（PA）** 回答估计的全部采伐面积中有多少被地图识别出来。
将同样的 4,500 公顷除以 7,400 公顷，得到 PA 为 **60.8%**。
直接使用采伐列的原始计数会忽略不同类别的抽样比例差异。

.. code:: ipython3

    def percent_ci(estimate, bounds):
        """Format a fraction and its confidence limits as percentages."""
        return f"{estimate:.1%} ({bounds[0]:.1%}–{bounds[1]:.1%})"

    accuracy = pd.DataFrame(index=classes)
    for key, name in [("ua", "User’s accuracy"), ("pa", "Producer’s accuracy")]:
        accuracy[f"{name} (95% CI)"] = [
            percent_ci(value, bounds)
            for value, bounds in zip(result[key], result[key + "_ci"])
        ]
    accuracy

.. list-table::
   :header-rows: 1
   :widths: auto

   * - Class
     - User’s accuracy (95% CI)
     - Producer’s accuracy (95% CI)
   * - Fire
     - 85.0% (78.0%–92.0%)
     - 73.9% (45.2%–100.0%)
   * - Logging
     - 75.0% (66.5%–83.5%)
     - 60.8% (35.8%–85.9%)
   * - Non-disturbances
     - 96.0% (92.1%–99.9%)
     - 98.2% (97.6%–98.8%)

**总体精度（OA）** 等于面积校正后概率矩阵的对角线之和。下面将它与直接按样本数计算的一致率比较。

.. code:: ipython3

    sample_agreement = confusion_matrix.trace() / confusion_matrix.sum()
    print(f"Correct samples: {confusion_matrix.trace()} of {confusion_matrix.sum()}")
    print(f"Unweighted sample agreement: {sample_agreement:.1%}")
    print("Area-adjusted OA (95% CI):", percent_ci(result["oa"], result["oa_ci"]))
    print(f"Contribution from correctly mapped non-disturbances: {100 * p[2, 2]:.1f} percentage points")

.. code:: text
    :class: output-block

    Correct samples: 256 of 300
    Unweighted sample agreement: 85.3%
    Area-adjusted OA (95% CI): 94.3% (90.8%–97.8%)
    Contribution from correctly mapped non-disturbances: 86.4 percentage points

300 个样本中有 256 个判读一致，未加权一致率为 **85.3%**。
根据各地图类别在研究区中的实际面积占比加权，可得

.. math::

   0.04(0.85) + 0.06(0.75) + 0.90(0.96) = 0.943.

在 **94.3% 的总体精度** 中，正确识别的未扰动森林贡献了 86.4 个百分点。
与此同时，采伐漏检率仍达 **39.2%**，即 1 减去采伐类的 PA。若研究目标是识别扰动，应同时报告各类别精度和总体精度。

更改置信水平
------------

计算 90% 置信区间时设置 ``confidence_level=0.90``。这个参数同时控制各类面积、面积占比、PA、UA 和 OA 的置信区间。

.. code:: ipython3

    rows = []
    for level in (0.90, 0.95, 0.99):
        comparison = assess_accuracy(
            confusion_matrix, weights, total_area=total_area, confidence_level=level
        )
        low, high = comparison["area_ci"][logging_col]
        rows.append({
            "Confidence": f"{level:.0%}",
            "Logging (ha)": comparison["area"][logging_col],
            "Lower (ha)": low,
            "Upper (ha)": high,
            "Width (ha)": high - low,
        })
        np.testing.assert_allclose(comparison["area"], result["area"])

    pd.DataFrame(rows).set_index("Confidence").round(0).astype(int)

.. list-table::
   :header-rows: 1
   :widths: auto

   * - Confidence
     - Logging (ha)
     - Lower (ha)
     - Upper (ha)
     - Width (ha)
   * - 90%
     - 7400
     - 4822
     - 9978
     - 5156
   * - 95%
     - 7400
     - 4328
     - 10472
     - 6144
   * - 99%
     - 7400
     - 3363
     - 11437
     - 8075

调整置信水平后，采伐面积的点估计仍为 7,400 公顷。近似 95% 置信区间为 **4,328 至 10,472 公顷**，包含地图值 6,000 公顷。
在未扰动行中，只有 3 个样本被判读为采伐，每个样本代表 900 公顷。因此，即使只改变一个参考标签，估计面积也可能明显变化。
正态近似区间描述抽样不确定性，未计入参考判读错误。当分类错误很少时，正态近似可能不可靠。

练习
~~~~

将最后一行 ``[1, 3, 96]`` 改为 ``[1, 4, 95]``。重新运行前，先预测采伐面积、UA 和 PA 将怎样变化。

采伐面积估计增加 900 公顷，达到 **8,300 公顷**。地图中的采伐行保持不变，因此 UA 仍为 75.0%。
PA 降为 4,500 / 8,300 = **54.2%**。

使用自己的地图
--------------

* 替换 ``classes``、``confusion_matrix`` 和 ``mapped_ha``，保持类别顺序一致，并同步更新绘图标签和列选择。
  如果各行样本量与示例不同，请修改检查每行 100 个样本的断言。
* 确保地图和参考数据使用相同的研究区边界、监测年份和类别定义。若各像元面积不同，计算地图权重时应计入面积差异。
* 提供由非负整数组成的方阵，每行至少有两个样本，各行样本量可以不同。地图面积占比均需为正且总和为 1。
  若某一参考类别没有样本，其 PA 及置信区间均为未定义值（``NaN``）。
* 使用区间估计前请检查抽样设计。整群抽样或便利抽样需要采用相应的不确定性分析方法。

参考文献
--------

Olofsson, P., Foody, G. M., Herold, M., Stehman, S. V., Woodcock, C. E.
and Wulder, M. A. (2014). `Good practices for estimating area and
assessing accuracy of land change <https://doi.org/10.1016/j.rse.2014.02.015>`__.
*Remote Sensing of Environment*, 148, 42–57.
