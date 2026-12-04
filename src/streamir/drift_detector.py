"""
Concept drift and imbalance drift detection for streaming regression.

Implements:
- ConceptDriftDetector: ADWIN-based detector monitoring prediction errors.
- ImbalanceDriftDetector: Monitors target distribution shifts via KS test / PSI.
- DriftManager: Orchestrates both detectors and maintains drift history.
"""

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


def map_adwin_residual(errors: np.ndarray) -> np.ndarray:
    """Map a residual ``e = y - yhat`` onto ``(0, 1)`` for ADWIN.

    The detector input is ``|e| / (1 + |e|)``. Signed or already-absolute
    residuals are both accepted: the absolute value is taken first. The
    raw magnitude is *not* returned; callers that want ``|e|`` for logs
    should keep a separate copy.
    """
    ae = np.abs(np.asarray(errors, dtype=np.float64).ravel())
    return ae / (1.0 + ae)


# ---------------------------------------------------------------------------
# ADWIN-based concept drift detector
# ---------------------------------------------------------------------------

class ConceptDriftDetector:
    """Adaptive Windowing (ADWIN) detector for concept drift.

    Monitors a stream of *bounded* scalar observations in ``(0, 1)`` and
    signals drift when the sub-window means differ by more than the
    Hoeffding cut. Callers must feed ``map_adwin_residual`` values, not
    raw ``|y - yhat|``.

    Parameters
    ----------
    delta : float
        Confidence parameter. Smaller values make detection more conservative.
    min_window : int
        Minimum number of observations before detection is active.
    max_window_size : int
        Hard cap on the ADWIN window to prevent O(n^2) growth on long streams.
    """

    def __init__(
        self,
        delta: float = 0.002,
        min_window: int = 30,
        max_window_size: int = 5000,
    ):
        self.delta = delta
        self.min_window = min_window
        self.max_window_size = max_window_size

        self._window: List[float] = []
        self._total: float = 0.0
        self._variance: float = 0.0
        self._n: int = 0
        self._drift_detected: bool = False
        self._log_threshold = float(np.log(4.0 / self.delta))

    def update(self, error: float) -> None:
        """Add a single error observation (delegates to update_batch)."""
        self.update_batch(np.array([error], dtype=np.float64))

    def update_batch(self, errors: np.ndarray) -> None:
        """Add a batch of error observations and run the ADWIN test once."""
        errors = np.asarray(errors, dtype=np.float64).ravel()
        self._window.extend(errors.tolist())
        self._n = len(self._window)
        self._drift_detected = False

        if self._n > self.max_window_size:
            self._window = self._window[-self.max_window_size:]
            self._n = len(self._window)

        if self._n < self.min_window:
            return

        self._drift_detected = self._check_drift()

        if self._drift_detected:
            cut = self._find_cut_point()
            if cut is not None and cut > 0:
                self._window = self._window[cut:]
                self._n = len(self._window)
                logger.debug("ADWIN drift: window trimmed to %d", self._n)

    def detected(self) -> bool:
        """Return True if concept drift was detected on the last update."""
        return self._drift_detected

    def reset(self) -> None:
        self._window.clear()
        self._total = 0.0
        self._variance = 0.0
        self._n = 0
        self._drift_detected = False

    def _check_drift(self) -> bool:
        """Vectorized scan of all split points for significant change."""
        n = self._n
        if n < 2 * self.min_window:
            return False

        arr = np.array(self._window, dtype=np.float64)
        cumsum = np.cumsum(arr)

        indices = np.arange(self.min_window, n - self.min_window)
        if len(indices) == 0:
            return False

        n0 = indices.astype(np.float64)
        n1 = (n - indices).astype(np.float64)
        mean0 = cumsum[indices - 1] / n0
        mean1 = (cumsum[-1] - cumsum[indices - 1]) / n1
        m = 1.0 / n0 + 1.0 / n1
        delta_mean = np.abs(mean0 - mean1)
        eps_cut = np.sqrt(0.5 * m * self._log_threshold)

        return bool(np.any(delta_mean >= eps_cut))

    def _find_cut_point(self) -> Optional[int]:
        """Vectorized search for the split index with maximum divergence."""
        n = self._n
        if n < 2 * self.min_window:
            return None

        arr = np.array(self._window, dtype=np.float64)
        cumsum = np.cumsum(arr)

        indices = np.arange(self.min_window, n - self.min_window)
        if len(indices) == 0:
            return None

        n0 = indices.astype(np.float64)
        n1 = (n - indices).astype(np.float64)
        mean0 = cumsum[indices - 1] / n0
        mean1 = (cumsum[-1] - cumsum[indices - 1]) / n1
        div = np.abs(mean0 - mean1)

        return int(indices[np.argmax(div)])


# ---------------------------------------------------------------------------
# Imbalance drift detector (novel contribution)
# ---------------------------------------------------------------------------

class ImbalanceDriftDetector:
    """Detects shifts in the target distribution that alter imbalance patterns.

    Maintains a reference histogram and compares incoming data against it
    using a two-sample Kolmogorov-Smirnov test *and* the Population Stability
    Index (PSI). Drift is signalled when either statistic exceeds its threshold.

    Parameters
    ----------
    n_bins : int
        Number of histogram bins for PSI computation.
    significance : float
        p-value threshold for the KS test.
    psi_threshold : float
        PSI value above which imbalance drift is declared.
    reference_size : int
        Number of recent observations kept as the reference window.
    current_size : int
        Number of the most recent observations forming the current window.
    """

    def __init__(
        self,
        n_bins: int = 20,
        significance: float = 0.05,
        psi_threshold: float = 0.15,
        reference_size: int = 500,
        current_size: int = 200,
    ):
        self.n_bins = n_bins
        self.significance = significance
        self.psi_threshold = psi_threshold
        self.reference_size = reference_size
        self.current_size = current_size

        self._reference: deque = deque(maxlen=reference_size)
        self._current: deque = deque(maxlen=current_size)
        self._drift_detected: bool = False
        self._drift_magnitude: float = 0.0
        self._ks_pvalue: float = 1.0
        self._psi_value: float = 0.0

    def update(self, y_new: np.ndarray) -> None:
        """Ingest new target values and test for imbalance drift (batch)."""
        y_new = np.asarray(y_new, dtype=np.float64).ravel()
        self._drift_detected = False
        self._drift_magnitude = 0.0

        if len(y_new) == 0:
            return

        n_cur = len(self._current)
        if n_cur > 0 and n_cur + len(y_new) > self.current_size:
            n_move = min(len(y_new), n_cur)
            cur_list = list(self._current)
            self._reference.extend(cur_list[:n_move])

        self._current.extend(y_new.tolist())

        if (len(self._reference) < self.current_size
                or len(self._current) < self.current_size // 2):
            return

        ref_arr = np.array(self._reference, dtype=np.float64)
        cur_arr = np.array(self._current, dtype=np.float64)

        ks_stat, ks_p = stats.ks_2samp(ref_arr, cur_arr)
        self._ks_pvalue = float(ks_p)

        self._psi_value = self._compute_psi(ref_arr, cur_arr)

        if ks_p < self.significance or self._psi_value > self.psi_threshold:
            self._drift_detected = True
            self._drift_magnitude = max(ks_stat, self._psi_value)
            logger.debug("Imbalance drift detected: KS p=%.4f, PSI=%.4f",
                         ks_p, self._psi_value)

    def detected(self) -> bool:
        """Return True if imbalance drift was detected on the last update."""
        return self._drift_detected

    def get_drift_magnitude(self) -> float:
        """Quantify the magnitude of the most recently detected drift."""
        return self._drift_magnitude

    def reset(self) -> None:
        self._reference.clear()
        self._current.clear()
        self._drift_detected = False
        self._drift_magnitude = 0.0

    def _compute_psi(self, reference: np.ndarray, current: np.ndarray) -> float:
        """Compute Population Stability Index between two distributions."""
        all_vals = np.concatenate([reference, current])
        lo, hi = float(np.min(all_vals)), float(np.max(all_vals))
        if hi - lo < 1e-12:
            return 0.0

        edges = np.linspace(lo, hi, self.n_bins + 1)
        ref_counts, _ = np.histogram(reference, bins=edges)
        cur_counts, _ = np.histogram(current, bins=edges)

        eps = 1e-6
        ref_pct = ref_counts / max(reference.shape[0], 1) + eps
        cur_pct = cur_counts / max(current.shape[0], 1) + eps

        psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
        return max(psi, 0.0)


# ---------------------------------------------------------------------------
# Drift manager (orchestrator)
# ---------------------------------------------------------------------------

@dataclass
class DriftEvent:
    """Record of a single drift detection event."""
    timestamp: int
    drift_type: str  # 'concept', 'imbalance', 'both'
    magnitude: float = 0.0


class DriftManager:
    """Orchestrates concept and imbalance drift detection.

    Parameters
    ----------
    adwin_delta : float
        ADWIN confidence parameter.
    ks_significance : float
        KS-test significance level for imbalance drift.
    psi_threshold : float
        PSI threshold for imbalance drift.
    n_bins : int
        Number of bins for PSI histogram.
    """

    def __init__(
        self,
        adwin_delta: float = 0.002,
        ks_significance: float = 0.05,
        psi_threshold: float = 0.15,
        n_bins: int = 20,
    ):
        self.concept_detector = ConceptDriftDetector(delta=adwin_delta)
        self.imbalance_detector = ImbalanceDriftDetector(
            n_bins=n_bins,
            significance=ks_significance,
            psi_threshold=psi_threshold,
        )
        self.history: List[DriftEvent] = []
        self._step: int = 0
        self.last_raw_abs_error: Optional[np.ndarray] = None
        self.last_adwin_input: Optional[np.ndarray] = None

    def update(
        self, errors: np.ndarray, y_new: np.ndarray
    ) -> Tuple[bool, bool]:
        """Feed new observations into both detectors.

        Parameters
        ----------
        errors : np.ndarray
            Residuals ``e = y - yhat`` or already-absolute ``|e|``. ADWIN
            receives only the bounded map ``|e| / (1 + |e|)``.
        y_new : np.ndarray
            True target values for the current batch.

        Returns
        -------
        concept_drift : bool
        imbalance_drift : bool
        """
        errors = np.asarray(errors, dtype=np.float64).ravel()
        y_new = np.asarray(y_new, dtype=np.float64).ravel()

        raw_abs = np.abs(errors)
        mapped = map_adwin_residual(errors)
        self.last_raw_abs_error = raw_abs
        self.last_adwin_input = mapped
        if mapped.size and (np.any(mapped <= 0.0) or np.any(mapped >= 1.0)):
            # 0 only if e==0; ADWIN still accepts {0}∪(0,1). Clip numerical 1.
            mapped = np.clip(mapped, 0.0, np.nextafter(1.0, 0.0))

        self.concept_detector.update_batch(mapped)
        self.imbalance_detector.update(y_new)

        concept_drift = self.concept_detector.detected()
        imbalance_drift = self.imbalance_detector.detected()

        self._step += len(errors)

        if concept_drift or imbalance_drift:
            if concept_drift and imbalance_drift:
                dtype = "both"
            elif concept_drift:
                dtype = "concept"
            else:
                dtype = "imbalance"
            mag = self.imbalance_detector.get_drift_magnitude()
            event = DriftEvent(
                timestamp=self._step, drift_type=dtype, magnitude=mag
            )
            self.history.append(event)
            logger.info("Drift event at step %d: type=%s, magnitude=%.4f",
                        self._step, dtype, mag)

        return concept_drift, imbalance_drift

    def get_history(self) -> List[DriftEvent]:
        return list(self.history)

    def reset(self) -> None:
        self.concept_detector.reset()
        self.imbalance_detector.reset()
        self.history.clear()
        self._step = 0
