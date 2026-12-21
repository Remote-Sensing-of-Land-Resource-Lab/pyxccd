"""Area-adjusted accuracy for a map-stratified random validation sample."""

import numpy as np

__all__ = ["assess_accuracy"]


def _interval(estimate, variance):
    """Return bounded 95% normal intervals, with endpoints on the last axis."""
    margin = 1.96 * np.sqrt(variance)
    return np.clip(np.stack((estimate - margin, estimate + margin), axis=-1), 0, 1)


def assess_accuracy(confusion_matrix, mapped_area_proportions, total_area=None):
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

    Returns
    -------
    dict
        Counts, row sample sizes, mapped area proportions, joint probability
        matrix, adjusted area proportions, PA, UA, OA and 95% intervals.
        Rates are fractions. Each interval ends in a (lower, upper) axis.
        area and area_ci are scaled by total_area when given, otherwise they
        are fractions. An unobserved reference class has NaN PA and PA bounds.

    Notes
    -----
    Olofsson et al. (2014), equations 4-11, doi:10.1016/j.rse.2014.02.015.
    Assumes independent simple random sampling within mapped classes and
    negligible sampling fractions. Intervals are approximate normal intervals.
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
    if scale.ndim or scale.dtype.kind not in "iuf" or not np.isfinite(scale) or scale <= 0:
        raise ValueError("total_area must be a finite positive number.")

    within_class = counts / sizes[:, None]
    probability = weights[:, None] * within_class
    share = probability.sum(axis=0)
    ua = within_class.diagonal()
    oa = probability.trace()
    pa = np.divide(probability.diagonal(), share, out=np.full_like(share, np.nan),
                   where=share > 0)

    cell_var = (weights**2 / (sizes - 1))[:, None] * within_class * (1 - within_class)
    ua_var = ua * (1 - ua) / (sizes - 1)
    # The PA numerator and denominator share the diagonal cell.
    gradient = np.eye(sizes.size) - pa
    with np.errstate(invalid="ignore", divide="ignore"):
        pa_var = (gradient**2 * cell_var).sum(axis=0) / share**2
    share_ci = _interval(share, cell_var.sum(axis=0))
    return dict(
        confusion_matrix=counts, row_sample_sizes=sizes, mapped_area_proportions=weights,
        probability_matrix=probability, area_proportions=share, area_proportions_ci=share_ci,
        area=share * scale, area_ci=share_ci * scale,
        pa=pa, pa_ci=_interval(pa, pa_var), ua=ua, ua_ci=_interval(ua, ua_var),
        oa=float(oa), oa_ci=_interval(oa, np.dot(weights**2, ua_var)),
    )
