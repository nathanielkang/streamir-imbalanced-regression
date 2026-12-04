"""
Relevance function and online KDE for imbalanced regression.

The relevance function φ(y) assigns higher importance to rare target values
by computing φ(y) = 1 - normalized_density(y), where density is estimated
via kernel density estimation (KDE).
"""

import logging
from typing import Optional

import numpy as np
from scipy.stats import gaussian_kde

logger = logging.getLogger(__name__)


class RelevanceFunction:
    """Online relevance function based on kernel density estimation.

    Rare target values (those in low-density regions) receive high relevance
    scores, while common values receive low scores. Supports incremental
    updates for streaming settings.

    Parameters
    ----------
    method : str
        Density estimation method. Currently only 'kde' is supported.
    bandwidth : str or float
        Bandwidth selection method for KDE ('scott', 'silverman') or a
        fixed float value.
    threshold : float
        Relevance threshold above which a sample is considered rare.
    buffer_size : int
        Maximum number of observations retained for KDE re-estimation
        during online updates.
    update_interval : int
        Only refit the KDE every this many calls to update(). Intermediate
        calls still append to the buffer but skip the expensive refit.
    """

    def __init__(
        self,
        method: str = "kde",
        bandwidth: str = "scott",
        threshold: float = 0.5,
        buffer_size: int = 2000,
        update_interval: int = 10,
    ):
        self.method = method
        self.bandwidth = bandwidth
        self.threshold = threshold
        self.buffer_size = buffer_size
        self.update_interval = update_interval

        self._kde: Optional[gaussian_kde] = None
        self._buffer: Optional[np.ndarray] = None
        self._density_min: float = 0.0
        self._density_max: float = 1.0
        self._is_fitted: bool = False
        self._updates_since_refit: int = 0
        self.n_fits: int = 0

    def fit(self, y: np.ndarray) -> "RelevanceFunction":
        """Fit the KDE on target values and calibrate the relevance mapping.

        Parameters
        ----------
        y : np.ndarray, shape (n_samples,)
            Target values to estimate the density from.

        Returns
        -------
        self
        """
        y = np.asarray(y, dtype=np.float64).ravel()
        if y.shape[0] < 2:
            logger.warning("Cannot fit KDE with fewer than 2 samples; "
                           "using uniform relevance.")
            self._is_fitted = False
            return self

        if np.std(y) < 1e-12:
            logger.warning("Target has near-zero variance; "
                           "using uniform relevance.")
            self._is_fitted = False
            return self

        self._buffer = y[-self.buffer_size:].copy()
        self._kde = gaussian_kde(self._buffer, bw_method=self.bandwidth)

        densities = self._kde(self._buffer)
        self._density_min = float(np.min(densities))
        self._density_max = float(np.max(densities))
        self._is_fitted = True
        self.n_fits += 1

        logger.debug("RelevanceFunction fitted on %d samples, "
                      "density range [%.4f, %.4f]",
                      len(self._buffer), self._density_min, self._density_max)
        return self

    def transform(self, y: np.ndarray) -> np.ndarray:
        """Compute relevance scores for target values.

        Relevance is defined as φ(y) = 1 - normalized_density(y), so
        low-density (rare) values get high relevance.

        Parameters
        ----------
        y : np.ndarray, shape (n_samples,)
            Target values.

        Returns
        -------
        np.ndarray, shape (n_samples,)
            Relevance scores in [0, 1].
        """
        y = np.asarray(y, dtype=np.float64).ravel()

        if not self._is_fitted or self._kde is None:
            return np.full(y.shape, 0.5)

        densities = self._kde(y)
        denom = self._density_max - self._density_min
        if denom < 1e-12:
            return np.full(y.shape, 0.5)

        normalized = (densities - self._density_min) / denom
        normalized = np.clip(normalized, 0.0, 1.0)
        relevance = 1.0 - normalized
        return relevance

    def update(self, y_new: np.ndarray) -> "RelevanceFunction":
        """Incrementally update the KDE with new observations.

        Appends new values to the internal buffer (evicting oldest if full).
        Only refits the KDE every ``update_interval`` calls to amortise the
        O(buffer_size^2) evaluation cost.

        Parameters
        ----------
        y_new : np.ndarray
            New target observations.

        Returns
        -------
        self
        """
        y_new = np.asarray(y_new, dtype=np.float64).ravel()
        if y_new.shape[0] == 0:
            return self

        if self._buffer is None:
            return self.fit(y_new)

        combined = np.concatenate([self._buffer, y_new])
        if combined.shape[0] > self.buffer_size:
            combined = combined[-self.buffer_size:]

        self._buffer = combined

        self._updates_since_refit += 1
        if self._updates_since_refit < self.update_interval:
            return self
        self._updates_since_refit = 0

        if np.std(self._buffer) < 1e-12 or self._buffer.shape[0] < 2:
            self._is_fitted = False
            return self

        self._kde = gaussian_kde(self._buffer, bw_method=self.bandwidth)
        densities = self._kde(self._buffer)
        self._density_min = float(np.min(densities))
        self._density_max = float(np.max(densities))
        self._is_fitted = True
        self.n_fits += 1
        return self

    def get_rare_mask(self, y: np.ndarray) -> np.ndarray:
        """Return boolean mask indicating rare samples (φ(y) > threshold).

        Parameters
        ----------
        y : np.ndarray, shape (n_samples,)
            Target values.

        Returns
        -------
        np.ndarray of bool, shape (n_samples,)
        """
        relevance = self.transform(y)
        return relevance > self.threshold

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    def __repr__(self) -> str:
        return (f"RelevanceFunction(method={self.method!r}, "
                f"bandwidth={self.bandwidth!r}, "
                f"threshold={self.threshold}, "
                f"fitted={self._is_fitted})")
