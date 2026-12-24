Lesson 12: forest disturbance map accuracy and class areas
==========================================================

`Open the source notebook <https://github.com/Remote-Sensing-of-Land-Resource-Lab/pyxccd/blob/devel/tutorials/notebooks/12_map_accuracy_assessment.ipynb>`__  ·  :doc:`中文 <ch12_map_accuracy_assessment>`

**Authors** Minghui Ma (12614110@zju.edu.cn) and Su Ye (remotesensingsuy@gmail.com)

A forest map can achieve high overall accuracy while missing many
logging events. In this example, the map assigns 90% of the forest to
the undisturbed class. How reliably does it identify fire and logging?
How many hectares did each disturbance affect?

We use :func:`~pyxccd.accuracy.assess_accuracy` with synthetic map areas
and 300 validation samples. All inputs are below. Use NumPy, pandas,
Matplotlib and a pyxccd build that supports ``confidence_level``. The
notebook uses the API available in ``1.1.2.dev9``.

Prepare the validation sample
-----------------------------

The forest covers 100,000 ha. Assign each pixel one label for the
monitoring year. A burned pixel counts as fire even if it was also
logged. Logging covers harvest without fire. The remaining pixels
belong to the undisturbed class. Apply the same rules to the map
and the reference interpretation.

.. code:: ipython3

    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from pyxccd import assess_accuracy

Within each mapped class, draw 100 random pixels without replacement.
Sample the classes independently and interpret the reference labels
independently of the map. We assume small sampling fractions.

Rows represent mapped classes and columns represent reference classes.
Of 100 pixels mapped as fire, the reference labels identify 85 as fire,
5 as logging and 10 as undisturbed. Only the row totals are fixed.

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

Each class contributes a third of the samples, yet the mapped shares
are 4%, 6% and 90%. Divide each mapped area by its sample count. A
sample represents 40 ha in the fire row, 60 ha in the logging row and
900 ha in the undisturbed row. These values are sampling weights. They
do not describe the physical size of a pixel.

Calculate area-adjusted probabilities
-------------------------------------

For mapped class :math:`i` and reference class :math:`j`, multiply the
mapped share :math:`W_i` by the fraction of samples in that row that
received reference label :math:`j`:

.. math::

   \hat p_{ij} = W_i \frac{n_{ij}}{n_i}.

Here :math:`n_{ij}` is the cell count and :math:`n_i` is the row total.
Row sums recover the mapped shares. Column sums estimate the adjusted
area shares.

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

Look down the logging column. Five samples in the fire row represent
5 × 40 = 200 ha. Just three in the undisturbed row represent
3 × 900 = 2,700 ha. The smaller count contributes more area because
it comes from a much larger mapped class.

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

Estimate class areas
--------------------

Supplying ``total_area`` in hectares gives ``area`` and ``area_ci``
in hectares. Omit ``total_area`` to obtain fractions. The columns of
``area_ci`` give approximate lower and upper bounds at the requested
confidence level, which defaults to 95%.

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

The map missed an estimated 2,900 ha of logging and incorrectly labeled
1,500 ha as logging. Adding the difference to the mapped 6,000 ha gives
**7,400 ha**. The plot shows the two disturbance classes on the same
scale. The table includes all three classes.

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
   :alt: Mapped and adjusted fire and logging areas with 95% confidence intervals

Interpret the accuracy estimates
--------------------------------

**User’s accuracy (UA)** asks how often a label on the map agrees with
the reference. Of the 6,000 ha mapped as logging, 4,500 ha agree with
the reference, giving a UA of **75.0%**.

**Producer’s accuracy (PA)** asks what fraction of the estimated
logging area the map captured. Dividing the same 4,500 ha by 7,400 ha
gives a PA of **60.8%**. Using raw column counts would ignore unequal
sampling rates.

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

**Overall accuracy (OA)** is the sum of the diagonal entries of the
area-adjusted probability matrix. Compare it with the fraction of
correctly labeled samples.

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

The unweighted agreement is **85.3%** (256 out of 300). Giving each
mapped class its actual share of the study area yields

.. math::

   0.04(0.85) + 0.06(0.75) + 0.90(0.96) = 0.943.

Correctly mapped undisturbed forest contributes 86.4 percentage points
to the **94.3% overall accuracy**. The map still misses an estimated
**39.2% of logging** (one minus logging PA). Report class accuracies
alongside OA when identifying disturbances is the goal.

Change the confidence level
---------------------------

Use ``confidence_level=0.90`` for a 90% interval. This parameter
controls intervals for class areas, area proportions, PA, UA and OA.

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

The estimated logging area stays at 7,400 ha. The approximate 95%
interval of **4,328–10,472 ha** includes the mapped value of 6,000 ha.
Only three samples in the undisturbed row have a logging reference
label. Since each represents 900 ha, a single label can shift the
estimate substantially. The normal intervals measure sampling
uncertainty and can be unreliable for rare errors. They do not
account for mistakes in the reference labels.

Exercise
~~~~~~~~

Replace the last row ``[1, 3, 96]`` with ``[1, 4, 95]``. Predict the
change in logging area, UA and PA before running the cells again.

The estimate increases by 900 ha to **8,300 ha**. The mapped logging
row stays the same, so UA remains 75.0%. PA falls to
4,500 / 8,300 = **54.2%**.

Use your own map
----------------

* Replace ``classes``, ``confusion_matrix`` and ``mapped_ha``. Keep their
  class order consistent and update the plotting labels and column
  selection. Change the assertion about 100 samples per row if needed.
* Match the study boundary, year and class definitions. Allow for
  variation in pixel area when calculating the mapped weights.
* Supply square counts with nonnegative integers and at least two
  samples per row. Unequal sample sizes are allowed. The mapped shares
  must be positive and sum to one. A reference class with no samples
  has undefined PA and PA bounds (``NaN``).
* Check the design assumptions before using these intervals. Clustered
  plots or convenience samples require a different uncertainty analysis.

Reference
---------

Olofsson, P., Foody, G. M., Herold, M., Stehman, S. V., Woodcock, C. E.
and Wulder, M. A. (2014). `Good practices for estimating area and
assessing accuracy of land change <https://doi.org/10.1016/j.rse.2014.02.015>`__.
*Remote Sensing of Environment*, 148, 42–57.
