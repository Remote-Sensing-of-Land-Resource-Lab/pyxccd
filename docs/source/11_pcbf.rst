Lesson 11: filtering CCDC breaks with PCBF
==========================================

`Open the source notebook <https://github.com/Remote-Sensing-of-Land-Resource-Lab/pyxccd/blob/devel/tutorials/notebooks/11_pcbf.ipynb>`__  ·  :doc:`中文 <ch11_pcbf>`

**Authors** Ronghua Liao and Su Ye (remotesensingsuy@gmail.com)

Does a candidate break mark a persistent spectral change? The
Persistence-Constrained Break Filter (PCBF) examines the fitted trajectory
after a break. It can reject a short-lived change while preserving the
fitted models and the original candidate date.

This lesson follows one Landsat pixel. First detect breaks on all
observations, then apply PCBF to the records. As a separate comparison,
reduce the observations to 32-day composites and run detection again.
The example illustrates how the API works. A single pixel cannot establish
accuracy or the best parameters for an entire region.

Prepare the Landsat series
--------------------------

The file ``tutorials/datasets/11_pcbf.csv`` contains coordinates,
acquisition dates and six surface reflectance bands scaled by 10,000.
The code reads the local CSV or falls back to the example file on GitHub.
Set ``USER_DATA_PATH`` to use another file with the same columns.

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

Run CCDC and inspect the candidates
-----------------------------------

Call :func:`~pyxccd.ccd.cold_detect` with the original observations.
Keep the one-dimensional structured array for the next step.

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

A confirmed candidate has a positive ``t_break`` and
``change_prob == 100``. The helper converts ordinal dates for display
without modifying the records.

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

Apply PCBF
----------

Pass the records to :func:`~pyxccd.pcbf.cold_pcbf`. Three parameters
control the recovery test.

* ``duration_threshold_days`` sets the maximum time to check for
  spectral recovery after the break.
* ``z_value`` multiplies the pre-break RMSE for each band to define the
  prediction band.
* ``required_bands`` counts how many of green, red, NIR, SWIR1 and SWIR2
  must meet the recovery criterion on the same date.

The category rule uses a fixed threshold of −200 inside PCBF.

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

Verify what changed
~~~~~~~~~~~~~~~~~~~

PCBF returns a copy. For a rejected candidate, ``change_prob`` becomes
zero. The candidate date, coefficients, RMSE, magnitude and segment
dates remain available. Check the record order, shape and fields before
counting the retained breaks.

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

Compare with 32-day composites
------------------------------

Compositing changes the observations supplied to the detector. For each
complete 32-day window, the code selects the observation with the largest
NIR-to-blue ratio. CCDC then fits a new series to those observations.
PCBF operates on the original fitted records.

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

Read the SWIR2 plots
~~~~~~~~~~~~~~~~~~~~

The first two panels share the original observations and fitted segments.
A red line marks the confirmed break. The dashed gray line in the second
panel marks the candidate that PCBF rejected. The third panel shows the
fit to the composited series.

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
   :alt: SWIR2 observations with CCDC, PCBF and 32-day compositing followed by CCDC

Compare NDVI trajectories
~~~~~~~~~~~~~~~~~~~~~~~~~

Calculate NDVI as ``(NIR - Red) / (NIR + Red)``, omit negative values
from the display and connect the remaining observations in date order.
The vertical lines use break dates from the multispectral analysis.
The upper panel shows the rejected candidate and the lower panel shows
the break detected after compositing.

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
   :alt: Observed NDVI with break dates from the two multispectral CCDC runs

Test the sensitivity to duration
--------------------------------

Hold ``z_value`` and ``required_bands`` fixed and vary the recovery
window. In this example a 64-day window retains the candidate. The
96-, 128- and 192-day windows reject it.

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

Exercise
~~~~~~~~

Change one of the three parameters and compare the candidate status
with the default result. Use a positive duration and multiplier.
Choose an integer from 1 to 5 for ``required_bands``.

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

Reuse the workflow
------------------

* Run ``cold_pcbf`` separately. ``cold_detect`` has no ``pcbf=True`` option.
* If you requested ``output_cm=True``, use only the first return value,
  the CCDC record array.
* For a map of retained breaks, test both ``t_break > 0`` and
  ``change_prob == 100``. Keep the unfiltered array to audit rejections.
* For the Earth Engine workflow, see the
  `GeoTIFF example <https://github.com/Remote-Sensing-of-Land-Resource-Lab/pyxccd/tree/devel/tutorials/notebooks/11_pcbf_gee_geotiff>`__.
