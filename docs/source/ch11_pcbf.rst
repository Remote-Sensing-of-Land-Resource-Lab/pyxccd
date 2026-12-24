第11课：用 PCBF 筛选 CCDC 候选断点
==================================

`查看原始 Notebook <https://github.com/Remote-Sensing-of-Land-Resource-Lab/pyxccd/blob/devel/tutorials/notebooks/11_pcbf.ipynb>`__  ·  :doc:`English <11_pcbf>`

**作者** Ronghua Liao、Su Ye (remotesensingsuy@gmail.com)

一个候选断点对应的光谱变化能持续多久？持续性约束断点过滤器（PCBF）检查断点后的拟合轨迹，
可以排除持续时间较短的变化，同时保留拟合模型和原始候选日期。

本课使用一个 Landsat 像元。先对全部观测运行 CCDC，再用 PCBF 筛选结果。
作为独立对照，将观测按 32 天合成后重新运行 CCDC。这个像元用于演示接口，
仅凭这一条时间序列无法评价整个区域的精度或确定最优参数。

准备 Landsat 时间序列
---------------------

``tutorials/datasets/11_pcbf.csv`` 包含像元坐标、观测日期和六个放大 10,000 倍的地表反射率波段。
代码优先读取本地 CSV，找不到时尝试从 GitHub 获取示例文件。也可以设置 ``USER_DATA_PATH`` 读取列结构相同的文件。

.. code:: ipython3

    from pathlib import Path

    import matplotlib.dates as mdates
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np
    import pandas as pd

    from pyxccd import cold_detect, cold_pcbf


    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "legend.frameon": False,
        }
    )


    USER_DATA_PATH = None
    EXAMPLE_DATA_FILENAME = "11_pcbf.csv"
    EXAMPLE_DATA_URL = (
        "https://raw.githubusercontent.com/"
        "Remote-Sensing-of-Land-Resource-Lab/pyxccd/"
        "devel/tutorials/datasets/11_pcbf.csv"
    )


    def locate_example_data():
        if USER_DATA_PATH is not None:
            user_path = Path(USER_DATA_PATH).expanduser().resolve()

            if not user_path.exists():
                raise FileNotFoundError(f"User data file not found: {user_path}")

            return user_path

        search_roots = [Path.cwd(), *Path.cwd().parents]

        for root in search_roots:
            candidates = [
                root / "datasets" / EXAMPLE_DATA_FILENAME,
                root / "tutorials" / "datasets" / EXAMPLE_DATA_FILENAME,
            ]

            for candidate in candidates:
                if candidate.exists():
                    return candidate.resolve()

        return EXAMPLE_DATA_URL


    data_source = locate_example_data()
    data = pd.read_csv(data_source)
    data["date"] = pd.to_datetime(data["date"], errors="raise")
    data["dates"] = data["date"].map(
        lambda value: value.to_pydatetime().date().toordinal()
    )
    data = data.sort_values("dates", kind="mergesort").reset_index(drop=True)

    BANDS = ["blue", "green", "red", "nir", "swir1", "swir2"]

    if data.empty or not data["dates"].is_monotonic_increasing:
        raise ValueError("The tutorial observations must be nonempty and date ordered.")

    numeric_columns = ["longitude", "latitude", "dates", *BANDS]

    if not np.isfinite(data[numeric_columns].to_numpy(dtype=float)).all():
        raise ValueError("The tutorial observations contain non-finite values.")

    dates = data["dates"].to_numpy(dtype=np.int64)
    blue, green, red, nir, swir1, swir2 = [
        np.rint(data[column].to_numpy(dtype=float)).astype(np.int64)
        for column in BANDS
    ]
    thermal = np.zeros(len(data), dtype=np.int64)
    qa = np.zeros(len(data), dtype=np.int64)

    data[["longitude", "latitude", "date", *BANDS]].head()

.. list-table::
   :header-rows: 1
   :widths: auto

   * - longitude
     - latitude
     - date
     - blue
     - green
     - red
     - nir
     - swir1
     - swir2
   * - 109.00679
     - 37.25127
     - 1995-01-06
     - 931
     - 1574
     - 1944
     - 2310
     - 3228
     - 3015
   * - 109.00679
     - 37.25127
     - 1995-01-31
     - 983
     - 1462
     - 1837
     - 2190
     - 3029
     - 2897
   * - 109.00679
     - 37.25127
     - 1995-02-16
     - 1018
     - 1524
     - 1910
     - 2208
     - 3074
     - 2941
   * - 109.00679
     - 37.25127
     - 1995-03-04
     - 1062
     - 1691
     - 2149
     - 2447
     - 3251
     - 3135
   * - 109.00679
     - 37.25127
     - 1995-03-11
     - 1482
     - 2099
     - 2509
     - 2711
     - 3382
     - 3189

运行 CCDC 并检查候选断点
------------------------

对原始观测调用 :func:`~pyxccd.ccd.cold_detect`，保留返回的一维结构化数组，供下一步筛选。

.. code:: ipython3

    ccdc_result = cold_detect(
        dates,
        blue,
        green,
        red,
        nir,
        swir1,
        swir2,
        thermal,
        qa,
        p_cg=0.99,
        conse=6,
        pos=1,
        gap_days=365.25,
        lam=20,
    )

    ccdc_result.dtype.names

.. code:: text
    :class: output-block

    ('t_start',
     't_end',
     't_break',
     'pos',
     'num_obs',
     'category',
     'change_prob',
     'coefs',
     'rmse',
     'magnitude')

一个确认的候选断点应同时满足 ``t_break > 0`` 和 ``change_prob == 100``。
下面的辅助函数将日期序数转换成日历日期，便于查看，同时保留原始记录。

.. code:: ipython3

    def ordinal_to_date(value):
        return pd.Timestamp.fromordinal(int(value))


    def summarize_candidates(records, method):
        rows = []

        for index, record in enumerate(records):
            break_date = int(record["t_break"])

            if break_date <= 0:
                continue

            change_probability = int(record["change_prob"])
            rows.append(
                {
                    "method": method,
                    "record": index,
                    "break_date": ordinal_to_date(break_date),
                    "change_probability": change_probability,
                    "status": (
                        "Retained"
                        if change_probability == 100
                        else "Not retained"
                    ),
                }
            )

        return pd.DataFrame(rows)


    ccdc_candidates = summarize_candidates(ccdc_result, "CCDC")
    ccdc_candidates

.. list-table::
   :header-rows: 1
   :widths: auto

   * - method
     - record
     - break_date
     - change_probability
     - status
   * - CCDC
     - 0
     - 2001-08-19
     - 100
     - Retained

应用 PCBF
---------

将记录传给 :func:`~pyxccd.pcbf.cold_pcbf`。以下三个参数控制光谱恢复判定。

* ``duration_threshold_days`` 指定断点后检查光谱恢复的最长天数。
* ``z_value`` 乘以断点前各波段模型的 RMSE，用于确定预测区间。
* ``required_bands`` 指定在绿光、红光、近红外、短波红外 1 和短波红外 2 中，至少有几个波段需要在同一天满足恢复条件。

PCBF 内部的类别判定规则使用固定阈值 −200。

.. code:: ipython3

    pcbf_result = cold_pcbf(
        ccdc_result,
        duration_threshold_days=192,
        z_value=2.326,
        required_bands=4,
    )

    pcbf_candidates = summarize_candidates(pcbf_result, "CCDC+PCBF")
    pd.concat(
        [ccdc_candidates, pcbf_candidates],
        ignore_index=True,
    )

.. list-table::
   :header-rows: 1
   :widths: auto

   * - method
     - record
     - break_date
     - change_probability
     - status
   * - CCDC
     - 0
     - 2001-08-19
     - 100
     - Retained
   * - CCDC+PCBF
     - 0
     - 2001-08-19
     - 0
     - Not retained

核对哪些字段发生了变化
~~~~~~~~~~~~~~~~~~~~~~

PCBF 返回输入数组的副本。对于被排除的候选断点，``change_prob`` 变为 0。
仍可查看原始候选日期、系数、RMSE、变化幅度和分段起止日期。统计保留的断点前，先核对记录顺序、数组形状和各字段。

.. code:: ipython3

    unchanged_fields = [
        field
        for field in ccdc_result.dtype.names
        if field != "change_prob"
        and np.array_equal(ccdc_result[field], pcbf_result[field])
    ]

    comparison = pd.DataFrame(
        {
            "check": [
                "Input object is unchanged",
                "Returned dtype is unchanged",
                "Returned shape is unchanged",
                "Fields unchanged except change_prob",
                "Original confirmed breaks",
                "PCBF retained breaks",
            ],
            "value": [
                not np.shares_memory(ccdc_result, pcbf_result),
                ccdc_result.dtype == pcbf_result.dtype,
                ccdc_result.shape == pcbf_result.shape,
                len(unchanged_fields) == len(ccdc_result.dtype.names) - 1,
                int(np.count_nonzero(
                    (ccdc_result["t_break"] > 0)
                    & (ccdc_result["change_prob"] == 100)
                )),
                int(np.count_nonzero(
                    (pcbf_result["t_break"] > 0)
                    & (pcbf_result["change_prob"] == 100)
                )),
            ],
        }
    )

    comparison

.. list-table::
   :header-rows: 1
   :widths: auto

   * - check
     - value
   * - Input object is unchanged
     - True
   * - Returned dtype is unchanged
     - True
   * - Returned shape is unchanged
     - True
   * - Fields unchanged except change_prob
     - True
   * - Original confirmed breaks
     - 1
   * - PCBF retained breaks
     - 0

与 32 天合成结果比较
--------------------

时间合成在检测前改变输入观测。对每个完整的 32 天窗口，选择近红外与蓝光反射率比值最大的观测，再由 CCDC 重新拟合。
PCBF 的输入则是原始观测经过 CCDC 拟合后得到的记录。

.. code:: ipython3

    WINDOW_DAYS = 32
    SUPPORT_START = pd.Timestamp("1982-01-01").toordinal()
    ANALYSIS_START = pd.Timestamp("1995-01-01").toordinal()
    ANALYSIS_END = pd.Timestamp("2006-12-31").toordinal()

    composite_candidates = data.copy()
    composite_candidates["window_index"] = (
        (composite_candidates["dates"] - SUPPORT_START) // WINDOW_DAYS
    ).astype(int)
    composite_candidates["selection_ratio"] = (
        composite_candidates["nir"] / composite_candidates["blue"]
    )

    selected_indices = []

    for window_index, group in composite_candidates.groupby(
        "window_index",
        sort=True,
    ):
        window_start = SUPPORT_START + int(window_index) * WINDOW_DAYS
        window_end = window_start + WINDOW_DAYS - 1

        if window_start < ANALYSIS_START or window_end > ANALYSIS_END:
            continue

        eligible = group.loc[group["blue"] > 0].copy()

        if eligible.empty:
            continue

        selected_indices.append(
            int(
                eligible.sort_values(
                    ["selection_ratio", "dates"],
                    ascending=[False, True],
                    kind="mergesort",
                ).index[0]
            )
        )

    composited_data = composite_candidates.loc[selected_indices].sort_values(
        "dates",
        kind="mergesort",
    ).reset_index(drop=True)

    composite_arrays = [
        np.rint(composited_data[column].to_numpy(dtype=float)).astype(np.int64)
        for column in BANDS
    ]
    composite_thermal = np.zeros(len(composited_data), dtype=np.int64)
    composite_qa = np.zeros(len(composited_data), dtype=np.int64)

    composite_result = cold_detect(
        composited_data["dates"].to_numpy(dtype=np.int64),
        *composite_arrays,
        composite_thermal,
        composite_qa,
        p_cg=0.99,
        conse=6,
        pos=1,
        gap_days=365.25,
        lam=20,
    )

    method_comparison = pd.concat(
        [
            summarize_candidates(ccdc_result, "CCDC"),
            summarize_candidates(pcbf_result, "CCDC+PCBF"),
            summarize_candidates(composite_result, "Compositing+CCDC"),
        ],
        ignore_index=True,
    )

    pd.DataFrame(
        {
            "method": ["CCDC", "CCDC+PCBF", "Compositing+CCDC"],
            "input_observations": [len(data), len(data), len(composited_data)],
            "retained_breaks": [
                int(np.count_nonzero(
                    (ccdc_result["t_break"] > 0)
                    & (ccdc_result["change_prob"] == 100)
                )),
                int(np.count_nonzero(
                    (pcbf_result["t_break"] > 0)
                    & (pcbf_result["change_prob"] == 100)
                )),
                int(np.count_nonzero(
                    (composite_result["t_break"] > 0)
                    & (composite_result["change_prob"] == 100)
                )),
            ],
        }
    ).merge(
        method_comparison[["method", "break_date"]],
        on="method",
        how="left",
    )

.. list-table::
   :header-rows: 1
   :widths: auto

   * - method
     - input_observations
     - retained_breaks
     - break_date
   * - CCDC
     - 388
     - 1
     - 2001-08-19
   * - CCDC+PCBF
     - 388
     - 0
     - 2001-08-19
   * - Compositing+CCDC
     - 128
     - 1
     - 2003-03-01

解读短波红外 2 波段图
~~~~~~~~~~~~~~~~~~~~~

前两幅图使用相同的原始观测和拟合分段。第一幅图以红色实线标出确认的断点。
第二幅图以灰色虚线标出 PCBF 排除的候选断点。第三幅图展示合成后的观测和重新拟合的曲线。

.. code:: ipython3

    def fitted_values(record, ordinal, band_index=5):
        ordinal = np.asarray(ordinal, dtype=np.float64)
        phase = 2.0 * np.pi * ordinal / 365.25
        basis = np.vstack(
            [
                np.ones(ordinal.size),
                ordinal / 10000.0,
                np.cos(phase),
                np.sin(phase),
                np.cos(2.0 * phase),
                np.sin(2.0 * phase),
                np.cos(3.0 * phase),
                np.sin(3.0 * phase),
            ]
        )
        coefficients = np.asarray(record["coefs"][band_index], dtype=float)
        return coefficients @ basis


    def plot_segments(ax, records, color="#555555"):
        for record in records:
            start = int(record["t_start"])
            end = int(record["t_end"])

            if start <= 0 or end < start:
                continue

            ordinal = np.arange(start, end + 1, 4, dtype=np.int64)

            if ordinal.size == 0 or ordinal[-1] != end:
                ordinal = np.append(ordinal, end)

            ax.plot(
                [ordinal_to_date(value) for value in ordinal],
                fitted_values(record, ordinal),
                color=color,
                linewidth=1.7,
                zorder=3,
            )


    def plot_candidate_panel(
        ax,
        records,
        observations,
        title,
        point_color="#2B95C8",
        marker="o",
        point_size=19,
    ):
        observation_dates = [
            ordinal_to_date(value) for value in observations["dates"]
        ]
        ax.scatter(
            observation_dates,
            observations["swir2"],
            s=point_size,
            marker=marker,
            color=point_color,
            alpha=0.84,
            edgecolors="white",
            linewidths=0.25,
            zorder=2,
        )
        plot_segments(ax, records)

        for record in records:
            break_date = int(record["t_break"])

            if break_date <= 0:
                continue

            retained = int(record["change_prob"]) == 100
            color = "#D62728" if retained else "#666666"
            linestyle = "-" if retained else "--"
            label = "Retained break" if retained else "PCBF-removed candidate"
            break_timestamp = ordinal_to_date(break_date)
            break_value = float(
                fitted_values(record, np.array([break_date], dtype=np.int64))[0]
            )
            ax.axvline(
                break_timestamp,
                color=color,
                linestyle=linestyle,
                linewidth=1.35,
                zorder=4,
            )
            ax.scatter(
                [break_timestamp],
                [break_value],
                s=70,
                facecolors="white",
                edgecolors=color,
                linewidths=1.5,
                zorder=5,
            )
            ax.text(
                break_timestamp,
                0.96,
                f"{label}\n{break_timestamp:%Y-%m-%d}",
                transform=ax.get_xaxis_transform(),
                ha="left",
                va="top",
                fontsize=9.5,
                color=color,
            )

        ax.set_title(title, loc="left", fontsize=12.5, fontweight="bold")
        ax.set_ylabel("SWIR2 × 10,000")
        ax.grid(color="#D9DEE3", linewidth=0.65, alpha=0.72)
        ax.spines[["top", "right"]].set_visible(False)


    fig, axes = plt.subplots(
        3,
        1,
        figsize=(10, 9.2),
        dpi=120,
        sharex=True,
        sharey=True,
    )

    plot_candidate_panel(axes[0], ccdc_result, data, "(a) CCDC")
    plot_candidate_panel(axes[1], pcbf_result, data, "(b) CCDC+PCBF")
    plot_candidate_panel(
        axes[2],
        composite_result,
        composited_data,
        "(c) Compositing+CCDC",
        point_color="#E8A020",
        marker="s",
        point_size=27,
    )

    axes[2].set_xlabel("Observation date")
    axes[2].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[0].set_ylim(500, 4500)
    axes[2].set_xlim(
        ordinal_to_date(int(dates.min()) - 60),
        ordinal_to_date(int(dates.max()) + 60),
    )

    legend = [
        Line2D([], [], marker="o", linestyle="none", color="#2B95C8", label="All valid observations"),
        Line2D([], [], marker="s", linestyle="none", color="#E8A020", label="32-day selected observations"),
        Line2D([], [], color="#555555", linewidth=1.7, label="Harmonic model"),
        Line2D([], [], color="#D62728", linewidth=1.35, label="Retained break"),
        Line2D([], [], color="#666666", linewidth=1.35, linestyle="--", label="PCBF-removed candidate"),
    ]

    fig.legend(
        handles=legend,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=3,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91), h_pad=1.15)
    plt.show()

.. image:: 11_pcbf_files/11_pcbf_15_0.png
   :alt: 短波红外 2 波段上的原始 CCDC、PCBF 筛选和 32 天合成后运行 CCDC 的结果

比较 NDVI 轨迹
~~~~~~~~~~~~~~

用 ``(NIR - Red) / (NIR + Red)`` 计算 NDVI，绘图时去除负值，并按日期连接其余观测。
竖线标记来自多光谱 CCDC 分析的断点日期。上图显示被 PCBF 排除的候选断点，下图显示合成后检测到的断点。

.. code:: ipython3

    def calculate_observed_ndvi(observations):
        red_reflectance = observations["red"].to_numpy(dtype=float)
        nir_reflectance = observations["nir"].to_numpy(dtype=float)
        denominator = nir_reflectance + red_reflectance
        ndvi = np.divide(
            nir_reflectance - red_reflectance,
            denominator,
            out=np.full(denominator.shape, np.nan, dtype=float),
            where=denominator != 0,
        )
        valid_ndvi = np.isfinite(ndvi) & (ndvi >= 0)

        return pd.DataFrame(
            {
                "date": [
                    ordinal_to_date(value)
                    for value in observations.loc[valid_ndvi, "dates"]
                ],
                "ndvi": ndvi[valid_ndvi],
            }
        ).sort_values("date", kind="mergesort")


    def add_ndvi_breaks(ax, records):
        label_row = 0

        for record in records:
            break_date = int(record["t_break"])

            if break_date <= 0:
                continue

            retained = int(record["change_prob"]) == 100
            color = "#D62728" if retained else "#666666"
            linestyle = "-" if retained else "--"
            label = "Retained break" if retained else "PCBF-removed candidate"
            break_timestamp = ordinal_to_date(break_date)

            ax.axvline(
                break_timestamp,
                color=color,
                linestyle=linestyle,
                linewidth=1.35,
                zorder=4,
            )
            ax.text(
                break_timestamp,
                0.97 - 0.13 * label_row,
                f"{label}\n{break_timestamp:%Y-%m-%d}",
                transform=ax.get_xaxis_transform(),
                ha="left",
                va="top",
                fontsize=9.5,
                color=color,
            )
            label_row += 1


    full_ndvi = calculate_observed_ndvi(data)
    composited_ndvi = calculate_observed_ndvi(composited_data)

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(10, 5.8),
        dpi=120,
        sharex=True,
        sharey=True,
    )

    axes[0].plot(
        full_ndvi["date"],
        full_ndvi["ndvi"],
        color="#2B95C8",
        marker="o",
        markersize=3.6,
        linewidth=1.0,
        alpha=0.86,
    )
    add_ndvi_breaks(axes[0], pcbf_result)
    axes[0].set_title("(a) CCDC+PCBF", loc="left", fontsize=12.5, fontweight="bold")

    axes[1].plot(
        composited_ndvi["date"],
        composited_ndvi["ndvi"],
        color="#E8A020",
        marker="s",
        markersize=4.0,
        linewidth=1.15,
        alpha=0.9,
    )
    add_ndvi_breaks(axes[1], composite_result)
    axes[1].set_title(
        "(b) Compositing+CCDC",
        loc="left",
        fontsize=12.5,
        fontweight="bold",
    )

    for ax in axes:
        ax.set_ylabel("NDVI")
        ax.set_ylim(bottom=0)
        ax.grid(color="#D9DEE3", linewidth=0.65, alpha=0.72)

    axes[1].set_xlabel("Observation date")
    axes[1].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[1].set_xlim(
        ordinal_to_date(int(dates.min()) - 60),
        ordinal_to_date(int(dates.max()) + 60),
    )

    fig.suptitle(
        "NDVI from observed Red and NIR reflectance",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout(h_pad=1.05)
    plt.show()

.. image:: 11_pcbf_files/11_pcbf_17_0.png
   :alt: NDVI 观测轨迹以及两次多光谱 CCDC 检测得到的断点日期

检查持续时间参数的影响
----------------------

固定 ``z_value`` 和 ``required_bands``，逐步改变恢复窗口长度。
在本例中，64 天窗口保留该候选断点，96、128 和 192 天窗口均将其排除。

.. code:: ipython3

    duration_threshold_days = 128
    z_value = 2.326
    required_bands = 4

    custom_result = cold_pcbf(
        ccdc_result,
        duration_threshold_days=duration_threshold_days,
        z_value=z_value,
        required_bands=required_bands,
    )

    sensitivity_rows = []

    for duration in [64, 96, 128, 192]:
        result = cold_pcbf(
            ccdc_result,
            duration_threshold_days=duration,
            z_value=2.326,
            required_bands=4,
        )
        retained_breaks = int(np.count_nonzero(
            (result["t_break"] > 0)
            & (result["change_prob"] == 100)
        ))
        sensitivity_rows.append(
            {
                "duration_threshold_days": duration,
                "z_value": 2.326,
                "required_bands": 4,
                "retained_breaks": retained_breaks,
                "candidate_status": (
                    "Retained" if retained_breaks else "Removed by PCBF"
                ),
            }
        )

    pd.DataFrame(sensitivity_rows)

.. list-table::
   :header-rows: 1
   :widths: auto

   * - duration_threshold_days
     - z_value
     - required_bands
     - retained_breaks
     - candidate_status
   * - 64
     - 2.326
     - 4
     - 1
     - Retained
   * - 96
     - 2.326
     - 4
     - 0
     - Removed by PCBF
   * - 128
     - 2.326
     - 4
     - 0
     - Removed by PCBF
   * - 192
     - 2.326
     - 4
     - 0
     - Removed by PCBF

练习
~~~~

只改变一个参数，将候选断点状态与默认结果对比。持续时间和倍数需为正值，``required_bands`` 取 1 至 5 之间的整数。

.. code:: ipython3

    exercise_duration_threshold_days = 96
    exercise_z_value = 2.326
    exercise_required_bands = 5

    exercise_result = cold_pcbf(
        ccdc_result,
        duration_threshold_days=exercise_duration_threshold_days,
        z_value=exercise_z_value,
        required_bands=exercise_required_bands,
    )

    summarize_candidates(exercise_result, "Exercise result")

.. list-table::
   :header-rows: 1
   :widths: auto

   * - method
     - record
     - break_date
     - change_probability
     - status
   * - Exercise result
     - 0
     - 2001-08-19
     - 100
     - Retained

应用于其他数据
--------------

* 单独调用 ``cold_pcbf``。``cold_detect`` 没有 ``pcbf=True`` 选项。
* 如果设置了 ``output_cm=True``，仅将第一个返回值，即 CCDC 记录数组，传入 PCBF。
* 制作保留断点的分布图时，同时检查 ``t_break > 0`` 和 ``change_prob == 100``。保留未筛选的数组，以便复查被排除的断点。
* 结合 Earth Engine 批量处理时，请参阅 `GeoTIFF 示例 <https://github.com/Remote-Sensing-of-Land-Resource-Lab/pyxccd/tree/devel/tutorials/notebooks/11_pcbf_gee_geotiff>`__。
