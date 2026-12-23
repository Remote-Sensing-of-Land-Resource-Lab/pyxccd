"""Area-adjusted accuracy for a map-stratified random validation sample."""

from statistics import NormalDist

import numpy as np

__all__ = ["assess_accuracy"]


def _interval(estimate, variance, z):
    """Return bounded confidence intervals."""
    margin = z * np.sqrt(variance)
    return np.clip(np.stack((estimate - margin, estimate + margin), axis=-1), 0, 1)


def assess_accuracy(
    confusion_matrix,
    mapped_area_proportions,
    total_area=None,
    confidence_level=0.95,
):
    """Estimate map accuracy and class areas under stratified random sampling.

    Parameters
    ----------
    confusion_matrix : array_like of shape (n, n)
        Sample counts. Rows are mapped classes, columns are reference classes.
        Each row must contain at least two samples.
    mapped_area_proportions : array_like of shape (n,)
        Positive map area shares in row order. They must sum to one within 1e-6.
    total_area : float, optional
        Total mapped area. Absolute estimates use the same area unit.
    confidence_level : float, optional
        Confidence level for two-sided normal confidence intervals.
        Must be strictly between 0 and 1. Default is 0.95.

    Returns
    -------
    dict
        Counts, row sample sizes, mapped area proportions, confidence level,
        joint probability matrix, adjusted area proportions, PA, UA, OA
        and confidence intervals.

        Rates are fractions. Each interval ends in a (lower, upper) axis.
        area and area_ci are scaled by total_area when given, otherwise
        they are fractions. An unobserved reference class has NaN PA
        and PA bounds.

    Notes
    -----
    Olofsson et al. (2014), equations 4-11.
    doi:10.1016/j.rse.2014.02.015.

    Assumes independent simple random sampling within mapped classes
    and negligible sampling fractions. Intervals are approximate
    normal confidence intervals.
    """
    counts = np.asarray(confusion_matrix)

    if counts.ndim != 2 or counts.shape[0] != counts.shape[1] or not counts.size:
        raise ValueError("confusion_matrix must be a nonempty square matrix.")

    if counts.dtype.kind not in "iuf" or not np.all(np.isfinite(counts)):
        raise ValueError("Sample counts must be finite numbers.")

    if np.any(counts < 0) or np.any(counts != np.floor(counts)):
        raise ValueError("Sample counts must be nonnegative integers.")

    if counts.sum(dtype=np.float64) >= 2**53:
        raise ValueError("The sample total must be smaller than 2**53.")

    counts = counts.astype(np.int64)
    sizes = counts.sum(axis=1)

    if np.any(sizes < 2):
        raise ValueError("Each mapped class needs at least two validation samples.")

    weights = np.asarray(mapped_area_proportions)

    if weights.shape != sizes.shape or weights.dtype.kind not in "iuf":
        raise ValueError("Supply one numeric area proportion per mapped class.")

    weights = weights.astype(float)

    if np.any(weights <= 0) or not np.isclose(weights.sum(), 1, atol=1e-6, rtol=0):
        raise ValueError("Mapped area proportions must be positive and sum to one.")

    weights = weights / weights.sum()

    scale = np.asarray(1.0 if total_area is None else total_area)

    if (
        scale.ndim
        or scale.dtype.kind not in "iuf"
        or not np.isfinite(scale)
        or scale <= 0
    ):
        raise ValueError("total_area must be a finite positive number.")

    # Validate the confidence level.
    level = np.asarray(confidence_level)

    if level.ndim or level.dtype.kind not in "iuf":
        raise ValueError("confidence_level must be a number strictly between 0 and 1.")

    confidence_level = float(level)

    if not np.isfinite(confidence_level) or not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be a number strictly between 0 and 1.")

    # Calculate the critical Z-value for the requested confidence level.
    z = -NormalDist().inv_cdf((1 - confidence_level) / 2)

    # Estimate joint probabilities and adjusted area proportions.
    within_class = counts / sizes[:, None]
    probability = weights[:, None] * within_class
    share = probability.sum(axis=0)

    # User's accuracy and overall accuracy.
    ua = within_class.diagonal()
    oa = probability.trace()

    # Producer's accuracy.
    pa = np.divide(
        probability.diagonal(),
        share,
        out=np.full_like(share, np.nan),
        where=share > 0,
    )

    # Variance estimates.
    cell_var = (weights**2 / (sizes - 1))[:, None] * within_class * (1 - within_class)

    ua_var = ua * (1 - ua) / (sizes - 1)

    # The PA numerator and denominator share the diagonal cell.
    gradient = np.eye(sizes.size) - pa

    with np.errstate(invalid="ignore", divide="ignore"):
        pa_var = (gradient**2 * cell_var).sum(axis=0) / share**2

    # Confidence intervals.
    share_ci = _interval(share, cell_var.sum(axis=0), z)

    return dict(
        confusion_matrix=counts,
        row_sample_sizes=sizes,
        mapped_area_proportions=weights,
        confidence_level=confidence_level,
        probability_matrix=probability,
        area_proportions=share,
        area_proportions_ci=share_ci,
        area=share * scale,
        area_ci=share_ci * scale,
        pa=pa,
        pa_ci=_interval(pa, pa_var, z),
        ua=ua,
        ua_ci=_interval(ua, ua_var, z),
        oa=float(oa),
        oa_ci=_interval(oa, np.dot(weights**2, ua_var), z),
    )
