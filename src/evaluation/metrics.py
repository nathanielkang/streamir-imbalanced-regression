"""
Evaluation metrics for imbalanced regression under concept drift.

Includes relevance-weighted error measures, standard regression metrics,
drift detection delay, and prequential error tracking.
"""

import logging
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)


def sera(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    relevance_fn,
    n_bins: int = 50,
) -> float:
    """Squared Error-Relevance Area (SERA).

    Integrates the squared error weighted by relevance across the target
    domain. Approximated by binning the relevance range [0, 1].

    Parameters
    ----------
    y_true : np.ndarray
    y_pred : np.ndarray
    relevance_fn : RelevanceFunction
        Fitted relevance function.
    n_bins : int
        Number of relevance threshold bins for numerical integration.

    Returns
    -------
    float
        SERA value (lower is better).
    """
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()

    se = (y_true - y_pred) ** 2
    phi = relevance_fn.transform(y_true)

    thresholds = np.linspace(0.0, 1.0, n_bins + 1)
    area = 0.0

    for i in range(n_bins):
        t_lo = thresholds[i]
        t_hi = thresholds[i + 1]
        mask = phi >= t_lo
        if mask.any():
            area += float(np.mean(se[mask])) * (t_hi - t_lo)

    return float(area)


def mse_rare(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    relevance_fn,
    threshold: float = 0.5,
) -> float:
    """Mean Squared Error computed only on rare samples.

    Parameters
    ----------
    y_true, y_pred : np.ndarray
    relevance_fn : RelevanceFunction
    threshold : float
        Relevance threshold defining rare samples.

    Returns
    -------
    float
        MSE on rare subset; NaN if no rare samples exist.
    """
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()

    mask = relevance_fn.get_rare_mask(y_true)
    if not mask.any():
        logger.warning("No rare samples found for mse_rare.")
        return float("nan")

    return float(np.mean((y_true[mask] - y_pred[mask]) ** 2))


def mae_rare(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    relevance_fn,
    threshold: float = 0.5,
) -> float:
    """Mean Absolute Error computed only on rare samples.

    Parameters
    ----------
    y_true, y_pred : np.ndarray
    relevance_fn : RelevanceFunction
    threshold : float
        Relevance threshold defining rare samples.

    Returns
    -------
    float
        MAE on rare subset; NaN if no rare samples exist.
    """
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()

    mask = relevance_fn.get_rare_mask(y_true)
    if not mask.any():
        logger.warning("No rare samples found for mae_rare.")
        return float("nan")

    return float(np.mean(np.abs(y_true[mask] - y_pred[mask])))


def mse_overall(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Standard Mean Squared Error."""
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    return float(np.mean((y_true - y_pred) ** 2))


def mae_overall(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Standard Mean Absolute Error."""
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    return float(np.mean(np.abs(y_true - y_pred)))


def adaptation_delay(
    drift_points: List[int],
    detection_points: List[int],
    max_delay: int = 10000,
) -> float:
    """Average delay between true drift time and detection time.

    For each true drift point, the delay is the number of samples until
    the next detection. Undetected drifts are penalised with ``max_delay``.

    Parameters
    ----------
    drift_points : list of int
        True drift timestamps (sample indices).
    detection_points : list of int
        Detected drift timestamps.
    max_delay : int
        Penalty for missed drifts.

    Returns
    -------
    float
        Mean detection delay.
    """
    if not drift_points:
        return 0.0

    detection_arr = np.array(sorted(detection_points), dtype=np.int64)
    delays = []

    for dp in drift_points:
        later = detection_arr[detection_arr >= dp]
        if len(later) > 0:
            delays.append(int(later[0]) - dp)
        else:
            delays.append(max_delay)

    return float(np.mean(delays))


def prequential_error(
    errors: np.ndarray,
    fading_factor: float = 0.99,
) -> np.ndarray:
    """Compute the prequential (interleaved test-then-train) error curve.

    Uses an exponentially weighted running average of per-sample errors.

    Parameters
    ----------
    errors : np.ndarray, shape (n_samples,)
        Per-sample absolute errors in temporal order.
    fading_factor : float
        Fading factor in (0, 1]. Values close to 1 give longer memory.

    Returns
    -------
    np.ndarray, shape (n_samples,)
        Running prequential error at each time step.
    """
    errors = np.asarray(errors, dtype=np.float64).ravel()
    n = errors.shape[0]
    if n == 0:
        return np.empty(0)

    preq = np.empty(n, dtype=np.float64)
    numerator = 0.0
    denominator = 0.0

    for i in range(n):
        numerator = fading_factor * numerator + errors[i]
        denominator = fading_factor * denominator + 1.0
        preq[i] = numerator / denominator

    return preq
