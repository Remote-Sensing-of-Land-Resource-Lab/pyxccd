第9课：用 COLD 和 S-CCD 提取植被物候
====================================

`查看原始 Notebook <https://github.com/Remote-Sensing-of-Land-Resource-Lab/pyxccd/blob/devel/tutorials/notebooks/9_phenology_extraction_hls.ipynb>`__  ·  :doc:`English <9_phenology_extraction_hls>`

**作者** Yingfan Zhang (zhangyingfanuk@163.com)、Su Ye (remotesensingsuy@gmail.com)

同一块农田的返青期可能逐年提前，土地利用转换也可能使生长季突然改变。
若用一条重复的季节曲线拟合变化前后的观测，就可能混合两种不同的生长模式。
本课先用 COLD 或 S-CCD 检测断点，再在各个拟合分段内寻找季节峰值。

示例使用一个 HLS 像元的增强植被指数（EVI）时间序列。每个保留的峰值最多对应四个物候日期。
在曲线上升阶段，**返青期** 标志着生长开始，**成熟期** 对应接近峰值的时间。
在下降阶段，**衰老期** 标志着植被开始衰退，**休眠期** 对应接近季节最低值的时间。
即使相邻晴空观测相隔多日，也可以在拟合曲线上估计这些日期。

准备 HLS 时间序列
-----------------

按日期对 ``9_phenology_hls.csv`` 排序，确保质量标记与各波段一一对应。
文件中的 EVI 已放大 10,000 倍。输入数组依次为绿光、红光、近红外、短波红外 1、短波红外 2 和 EVI。
物候函数的波段编号从 1 开始，因此 EVI 的编号为 6。

.. code:: ipython3

    import pathlib

    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from matplotlib.lines import Line2D

    from pyxccd import (
        cold_detect_flex,
        cold_extract_phenology,
        sccd_detect_flex,
        sccd_extract_phenology,
    )
    from pyxccd.utils import coefficient_matrix


    TUTORIAL_DATASET = (pathlib.Path.cwd() / "datasets").resolve()

    if not TUTORIAL_DATASET.exists():
        TUTORIAL_DATASET = (pathlib.Path.cwd().parent / "datasets").resolve()

    data = pd.read_csv(
        TUTORIAL_DATASET / "9_phenology_hls.csv"
    ).sort_values(
        "dates",
        kind="mergesort",
    ).reset_index(drop=True)

    dates = data["dates"].to_numpy(dtype=np.int64)
    qas = data["qa"].to_numpy(dtype=np.int64)
    evi = data["evi"].to_numpy(dtype=np.float64)

    stack = data[
        ["green", "red", "nir", "swir1", "swir2", "evi"]
    ].to_numpy(dtype=np.float64)

    PHENOLOGY_BAND = 6

从 COLD 分段提取物候
--------------------

:func:`~pyxccd.phenology.cold_extract_phenology` 在每个拟合分段内重建 EVI 曲线。
本例以放大后的 EVI 为单位，设置 ``peak_threshold=400``，保留默认的相对峰值比例 0.35，
以季节振幅的 15% 和 90% 作为物候转换阈值。

.. code:: ipython3

    cold_result = cold_detect_flex(
        dates,
        stack,
        qas,
        lam=20,
        p_cg=0.99,
        conse=6,
        tmask_b1_index=1,
        tmask_b2_index=4,
    )

    cold_phenology = cold_extract_phenology(
        cold_result,
        PHENOLOGY_BAND,
        peak_threshold=400
    )

    cold_phenology

.. list-table::
   :header-rows: 1
   :widths: auto

   * - position
     - t_start
     - t_end
     - break_date
     - fitted_peak_date
     - fitted_peak
     - greenup
     - maturity
     - senescence
     - dormancy
   * - 1
     - 735915
     - 738643
     - 738660
     - 736192
     - 7271.669922
     - 736131
     - 736176
     - 736209
     - 736256
   * - 1
     - 735915
     - 738643
     - 738660
     - 736557
     - 7317.693359
     - 736496
     - 736541
     - 736574
     - 736622
   * - 1
     - 735915
     - 738643
     - 738660
     - 736922
     - 7363.424316
     - 736861
     - 736906
     - 736939
     - 736987
   * - 1
     - 735915
     - 738643
     - 738660
     - 737287
     - 7408.855469
     - 737227
     - 737272
     - 737304
     - 737352
   * - 1
     - 735915
     - 738643
     - 738660
     - 737653
     - 7454.193359
     - 737592
     - 737637
     - 737670
     - 737717
   * - 1
     - 735915
     - 738643
     - 738660
     - 738018
     - 7500.232422
     - 737957
     - 738002
     - 738035
     - 738083
   * - 1
     - 735915
     - 738643
     - 738660
     - 738383
     - 7545.963379
     - 738322
     - 738367
     - 738400
     - 738448
   * - 1
     - 738755
     - 739615
     - 0
     - 739073
     - 5631.390137
     - 739005
     - 739057
     - 739091
     - 739146
   * - 1
     - 738755
     - 739615
     - 0
     - 739439
     - 5888.206543
     - 739371
     - 739422
     - 0
     - 0

解读物候表
~~~~~~~~~~

每行对应一个保留的峰值。同一分段内可能有多个峰值。

.. list-table::
   :header-rows: 1

   * - 字段
     - 含义
   * - ``position``
     - 像元或时间序列标识
   * - ``t_start``、``t_end``
     - 拟合分段的起止日期
   * - ``break_date``
     - 该分段对应的断点日期
   * - ``fitted_peak_date``、``fitted_peak``
     - 拟合 EVI 峰值的日期和数值
   * - ``greenup``、``maturity``
     - 峰值前依次越过低阈值和高阈值的日期
   * - ``senescence``、``dormancy``
     - 峰值后依次降至高阈值和低阈值的日期

日期采用 Python 日期序数。若物候日期为 ``0``，表示无法可靠确定该次转换。
例如，断点或分段边界可能截断季节曲线的一侧。使用 ``datetime.date.fromordinal`` 转换前应排除这些零值。

绘制 COLD 拟合曲线
~~~~~~~~~~~~~~~~~~

对比绿色的晴空 EVI 观测点和橙色拟合曲线。红色竖线表示断点，黑点表示分段内能估计出的物候日期。

.. code:: ipython3

    import matplotlib as mpl

    mpl.rcParams["font.family"] = "Arial"
    mpl.rcParams["font.sans-serif"] = ["Arial"]
    mpl.rcParams["axes.unicode_minus"] = False

    def _to_date(value):
        return pd.Timestamp.fromordinal(int(value))


    def _format_evi_axis(ax, start_date, end_date, upper):
        ax.set_facecolor("white")
        ax.figure.set_facecolor("white")
        ax.grid(False)

        for side in ["left", "right", "top", "bottom"]:
            ax.spines[side].set_visible(True)
            ax.spines[side].set_color("black")
            ax.spines[side].set_linewidth(1.0)

        ax.set_xlim(pd.Timestamp(start_date), pd.Timestamp(end_date))
        ax.set_ylim(0, upper)
        ax.set_ylabel("EVI * 10000", fontsize=16)
        ax.set_xlabel("Dates", fontsize=14)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.tick_params(axis="both", labelsize=11, direction="out")


    def _cold_fitted_curve(cold_result, band):
        curves = []

        for segment_id, segment in enumerate(cold_result):
            t_start = int(segment["t_start"])
            t_end = int(segment["t_end"])

            if t_start <= 0 or t_end < t_start:
                continue

            ordinal = np.arange(t_start, t_end + 1, dtype=np.int64)
            coefs = np.asarray(
                segment["coefs"][band - 1],
                dtype=np.float64,
            ).ravel()

            ncoef = min(len(coefs), 8)

            design = np.vstack(
                [
                    np.asarray(
                        coefficient_matrix(int(day), ncoef),
                        dtype=np.float64,
                    )[:ncoef]
                    for day in ordinal
                ]
            )

            curves.append(
                pd.DataFrame(
                    {
                        "ordinal": ordinal,
                        "date": [_to_date(day) for day in ordinal],
                        "value": design @ coefs[:ncoef],
                        "segment_id": segment_id,
                        "t_start": t_start,
                        "t_end": t_end,
                    }
                )
            )

        return pd.concat(curves, ignore_index=True)


    def display_cold_evi(
        data,
        cold_result,
        phenology_result,
        band=6,
        start_date="2016-01-01",
        end_date="2026-01-01",
    ):
        clear = data[
            (data["qa"] == 0) | (data["qa"] == 1)
        ].copy()

        clear["date"] = clear["dates"].map(_to_date)
        fitted = _cold_fitted_curve(cold_result, band)

        fig, ax = plt.subplots(figsize=(10, 4))

        obs = ax.scatter(
            clear["date"],
            clear["evi"],
            color="green",
            s=9,
            alpha=0.7,
            label="Observations",
            zorder=2,
        )

        fit = None

        for _, curve in fitted.groupby("segment_id", sort=False):
            line, = ax.plot(
                curve["date"],
                curve["value"],
                color="orange",
                linewidth=2.6,
                alpha=0.9,
                label="Fitting curve" if fit is None else "_nolegend_",
                zorder=3,
            )

            if fit is None:
                fit = line

        event_x = []
        event_y = []

        for _, row in phenology_result.iterrows():
            segment_curve = fitted[
                (fitted["t_start"] == int(row["t_start"]))
                & (fitted["t_end"] == int(row["t_end"]))
            ]

            for column in [
                "greenup",
                "maturity",
                "senescence",
                "dormancy",
            ]:
                event_date = int(row[column])

                if event_date <= 0:
                    continue

                point = segment_curve[
                    segment_curve["ordinal"] == event_date
                ]

                if not point.empty:
                    event_x.append(_to_date(event_date))
                    event_y.append(float(point.iloc[-1]["value"]))

        events = ax.scatter(
            event_x,
            event_y,
            color="black",
            s=28,
            label="Phenology dates",
            zorder=5,
        )

        for break_date in sorted(
            {
                int(segment["t_break"])
                for segment in cold_result
                if int(segment["t_break"]) > 0
            }
        ):
            break_timestamp = _to_date(break_date)

            if pd.Timestamp(start_date) <= break_timestamp <= pd.Timestamp(end_date):
                ax.axvline(
                    break_timestamp,
                    color="red",
                    linewidth=2.0,
                    zorder=4,
                )

        breaks = Line2D(
            [0],
            [0],
            color="red",
            linewidth=2.0,
            label="Breaks",
        )

        data_upper = max(
            np.nanquantile(clear["evi"], 0.98),
            np.nanmax(fitted["value"]),
            1000,
        )

        upper = data_upper * 1.2

        _format_evi_axis(
            ax,
            start_date,
            end_date,
            upper,
        )

        ax.legend(
            handles=[obs, fit, events, breaks],
            loc="upper right",
            fontsize=10,
            markerscale=1.8,
            frameon=True,
            facecolor="white",
            edgecolor="0.8",
        )

        fig.tight_layout()

        return fig, ax


    display_cold_evi(
        data,
        cold_result,
        cold_phenology,
    );

.. image:: 9_phenology_extraction_hls_files/9_phenology_extraction_hls_7_0.png
   :alt: HLS 的 EVI 观测值、COLD 拟合曲线、断点和物候转换日期

从 S-CCD 状态提取物候
---------------------

设置 ``state_intervaldays=1`` 后，模型逐日输出拟合状态。将 EVI 的趋势项、年周期项、半年周期项及第三谐波项相加，
可重建逐日曲线。这里的逐日间隔指模型输出的时间步长，实际的晴空观测仍可能相隔多日。

``lam`` 的六个值与输入波段顺序对应。考虑到 EVI 和反射率的量纲及噪声特征不同，
本例为前五个反射率波段各设置 20，为 EVI 设置 0.1。
调用 :func:`~pyxccd.phenology.sccd_extract_phenology` 时，先传入状态表，再传入 S-CCD 检测结果。

.. code:: ipython3

    sccd_result, state_result = sccd_detect_flex(
        dates,
        stack,
        qas,
        lam=[20, 20, 20, 20, 20, 0.1],
        p_cg=0.99,
        conse=6,
        state_intervaldays=1,
        b_c2=True,
        fitting_coefs=True,
        trimodal=True,
        tmask_b1_index=1,
        tmask_b2_index=4,
    )

    sccd_phenology = sccd_extract_phenology(
        state_result,
        sccd_result,
        PHENOLOGY_BAND,
        peak_threshold=400
    )

    sccd_phenology

.. list-table::
   :header-rows: 1
   :widths: auto

   * - position
     - t_start
     - t_end
     - break_date
     - fitted_peak_date
     - fitted_peak
     - greenup
     - maturity
     - senescence
     - dormancy
   * - 1
     - 735755
     - 738660
     - 738660
     - 735819
     - 8618.175781
     - 0
     - 0
     - 735837
     - 735880
   * - 1
     - 735755
     - 738660
     - 738660
     - 736187
     - 8648.674805
     - 736126
     - 736172
     - 736204
     - 736245
   * - 1
     - 735755
     - 738660
     - 738660
     - 736552
     - 7840.273438
     - 736487
     - 736528
     - 736568
     - 736614
   * - 1
     - 735755
     - 738660
     - 738660
     - 736918
     - 7963.008789
     - 736856
     - 736903
     - 736932
     - 736973
   * - 1
     - 735755
     - 738660
     - 738660
     - 737274
     - 7227.896973
     - 737217
     - 737263
     - 737294
     - 737339
   * - 1
     - 735755
     - 738660
     - 738660
     - 737644
     - 6390.081055
     - 737579
     - 737629
     - 737665
     - 737711
   * - 1
     - 735755
     - 738660
     - 738660
     - 738030
     - 6834.507812
     - 737952
     - 738010
     - 738040
     - 738083
   * - 1
     - 735755
     - 738660
     - 738660
     - 738390
     - 8305.323242
     - 738326
     - 738380
     - 738404
     - 738449
   * - 1
     - 738755
     - 739560
     - 0
     - 739072
     - 5430.487305
     - 738999
     - 739059
     - 739089
     - 739145
   * - 1
     - 738755
     - 739560
     - 0
     - 739450
     - 6494.134766
     - 739366
     - 739435
     - 739460
     - 739496

绘制 S-CCD 拟合曲线
~~~~~~~~~~~~~~~~~~~

输出字段和日期零值的含义与 COLD 相同。图中橙线表示重建的 S-CCD 轨迹。
可在同一分段中对比不同年份的黑点，观察物候日期是否发生变化。

.. code:: ipython3

    import matplotlib as mpl

    mpl.rcParams["font.family"] = "Arial"
    mpl.rcParams["font.sans-serif"] = ["Arial"]
    mpl.rcParams["axes.unicode_minus"] = False

    def _iter_sccd_segments(rec_cg):
        if rec_cg is None:
            return

        if hasattr(rec_cg, "t_start") and hasattr(rec_cg, "t_break"):
            for t_start, t_break in zip(
                np.atleast_1d(rec_cg.t_start),
                np.atleast_1d(rec_cg.t_break),
            ):
                yield int(t_start), int(t_break)
            return

        for segment in rec_cg:
            if isinstance(segment, dict):
                yield int(segment["t_start"]), int(segment["t_break"])
            else:
                yield int(segment["t_start"]), int(segment["t_break"])


    def _sccd_fitted_curve(state_result, band):
        fitted = state_result.copy().sort_values(
            "dates",
            kind="mergesort",
        ).reset_index(drop=True)

        fitted["ordinal"] = fitted["dates"].to_numpy(dtype=np.int64)
        fitted["date"] = fitted["ordinal"].map(_to_date)

        band0 = band - 1
        fitted["value"] = 0.0

        for column in [
            f"b{band0}_trend",
            f"b{band0}_annual",
            f"b{band0}_semiannual",
            f"b{band0}_trimodal",
        ]:
            if column in fitted.columns:
                fitted["value"] += fitted[column].to_numpy(dtype=np.float64)

        return fitted


    def display_sccd_evi(
        data,
        sccd_result,
        state_result,
        phenology_result,
        band=6,
        start_date="2016-01-01",
        end_date="2026-01-01",
    ):
        clear = data[
            (data["qa"] == 0) | (data["qa"] == 1)
        ].copy()

        clear["date"] = clear["dates"].map(_to_date)
        fitted = _sccd_fitted_curve(state_result, band)


        # ============================================================
        # Only retain state values covered by SCCD models
        # ============================================================
        state_ord = fitted["ordinal"].to_numpy(dtype=np.int64)
        covered = np.zeros(len(fitted), dtype=bool)

        # 1. Confirmed SCCD segments: t_start ~ t_break
        rec_cg = getattr(sccd_result, "rec_cg", None)

        for t_start, t_break in _iter_sccd_segments(rec_cg):
            if t_start <= 0 or t_break <= 0:
                continue

            covered |= (
                (state_ord >= t_start)
                & (state_ord <= t_break)
            )


        # 2. Current NRT model: nrt_start ~ end_date
        nrt_model = getattr(sccd_result, "nrt_model", None)

        if nrt_model is not None:

            if isinstance(nrt_model, dict):
                t0 = nrt_model.get("t_start_since1982")

            elif (
                hasattr(nrt_model, "dtype")
                and nrt_model.dtype.names
                and "t_start_since1982" in nrt_model.dtype.names
            ):
                t0 = nrt_model["t_start_since1982"]

            else:
                t0 = getattr(
                    nrt_model,
                    "t_start_since1982",
                    None,
                )

            if t0 is not None:
                t0 = int(np.atleast_1d(t0).flat[0])

                # SCCD date relative to 1982-01-01
                nrt_start_ord = t0 + 723742
                end_ord = pd.Timestamp(end_date).toordinal()

                covered |= (
                    (state_ord >= nrt_start_ord)
                    & (state_ord <= end_ord)
                )


        # Remove unstable/uncovered state values
        fitted = (
            fitted.loc[covered]
            .copy()
            .reset_index(drop=True)
        )


        fig, ax = plt.subplots(figsize=(10, 4))


        obs = ax.scatter(
            clear["date"],
            clear["evi"],
            color="green",
            s=9,
            alpha=0.7,
            label="Observations",
            zorder=2,
        )

        gap_group = (
            fitted["date"].diff().dt.days.fillna(0) > 40
        ).cumsum()

        fit = None

        for _, curve in fitted.groupby(gap_group, sort=False):
            if len(curve) < 2:
                continue

            line, = ax.plot(
                curve["date"],
                curve["value"],
                color="orange",
                linewidth=2.6,
                alpha=0.9,
                label="Fitting curve" if fit is None else "_nolegend_",
                zorder=3,
            )

            if fit is None:
                fit = line

        fitted_dates = fitted["ordinal"].to_numpy(dtype=np.int64)
        fitted_values = fitted["value"].to_numpy(dtype=np.float64)

        event_x = []
        event_y = []

        for _, row in phenology_result.iterrows():
            for column in [
                "greenup",
                "maturity",
                "senescence",
                "dormancy",
            ]:
                event_date = int(row[column])

                if event_date <= 0:
                    continue

                nearest = int(
                    np.abs(fitted_dates - event_date).argmin()
                )

                event_x.append(_to_date(event_date))
                event_y.append(fitted_values[nearest])

        events = ax.scatter(
            event_x,
            event_y,
            color="black",
            s=28,
            label="Phenology dates",
            zorder=5,
        )

        for _, break_date in _iter_sccd_segments(
            getattr(sccd_result, "rec_cg", None)
        ):
            if break_date <= 0:
                continue

            break_timestamp = _to_date(break_date)

            if pd.Timestamp(start_date) <= break_timestamp <= pd.Timestamp(end_date):
                ax.axvline(
                    break_timestamp,
                    color="red",
                    linewidth=2.0,
                    zorder=4,
                )

        breaks = Line2D(
            [0],
            [0],
            color="red",
            linewidth=2.0,
            label="Breaks",
        )

        data_upper = max(
            np.nanquantile(clear["evi"], 0.98),
            np.nanmax(fitted["value"]),
            1000,
        )

        upper = data_upper * 1.2

        _format_evi_axis(
            ax,
            start_date,
            end_date,
            upper,
        )

        ax.legend(
            handles=[obs, fit, events, breaks],
            loc="upper right",
            fontsize=10,
            markerscale=1.8,
            frameon=True,
            facecolor="white",
            edgecolor="0.8",
        )

        fig.tight_layout()

        return fig, ax


    display_sccd_evi(
        data,
        sccd_result,
        state_result,
        sccd_phenology,
    );

.. image:: 9_phenology_extraction_hls_files/9_phenology_extraction_hls_12_0.png
   :alt: HLS 的 EVI 观测值、重建的 S-CCD 状态、确认的断点和物候转换日期

比较两种方法
------------

COLD 在每个分段内使用固定的谐波系数，季节曲线的形状和相位通常会逐年重复，直到新断点开启下一个分段。
S-CCD 随着新观测到来更新趋势和季节状态，即使没有检测到新断点，同一分段内的返青期或衰老期也能逐年变化。

比较具体生长季时，先按日期和分段匹配峰值，再比较相应的物候日期。
如果某种方法多检出或少检出一个峰值，后续的行号就不再一一对应。

参考文献
--------

* Zhu, Z. et al. (2020). Continuous monitoring of land disturbance based on
  Landsat time series. *Remote Sensing of Environment*, 238, 111116.
* Ye, S., Rogan, J., Zhu, Z. and Eastman, J. R. (2021). A near-real-time
  approach for monitoring forest disturbance using Landsat time series:
  Stochastic continuous change detection. *Remote Sensing of Environment*,
  252, 112167.
* Zhang, Y. et al. (2026). Moderate-resolution satellite time series reveal
  coupled management–climate controls on global cropland phenological shifts.
  原始 Notebook 标注为审稿中。
