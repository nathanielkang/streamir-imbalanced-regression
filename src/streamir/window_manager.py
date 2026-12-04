"""
Sliding window management for streaming data.

Provides a fixed-capacity circular buffer that stores feature-target pairs
and supports optional relevance-based weighting and exponential recency decay.
"""

import logging
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class SlidingWindowManager:
    """Fixed-size sliding window backed by a NumPy circular buffer.

    Parameters
    ----------
    max_size : int
        Maximum number of observations the window can hold.
    decay : float or None
        Exponential decay factor for recency weighting. If None, all
        observations in the window are equally weighted.
    """

    def __init__(self, max_size: int = 1000, decay: Optional[float] = None):
        self.max_size = max_size
        self.decay = decay

        self._X: Optional[np.ndarray] = None
        self._y: Optional[np.ndarray] = None
        self._write_idx: int = 0
        self._count: int = 0
        self._total_added: int = 0

    def add(self, X: np.ndarray, y: np.ndarray) -> None:
        """Append observations to the window, evicting oldest when full.

        Vectorised — handles the entire batch without a Python per-sample loop.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
        y : np.ndarray, shape (n_samples,)
        """
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        y = np.asarray(y, dtype=np.float64).ravel()

        if X.shape[0] != y.shape[0]:
            raise ValueError(
                f"X has {X.shape[0]} rows but y has {y.shape[0]} elements"
            )

        n_new = X.shape[0]
        n_features = X.shape[1]

        if self._X is None:
            self._X = np.empty((self.max_size, n_features), dtype=np.float64)
            self._y = np.empty(self.max_size, dtype=np.float64)

        if n_new >= self.max_size:
            self._X[:] = X[-self.max_size:]
            self._y[:] = y[-self.max_size:]
            self._write_idx += n_new
            self._count = self.max_size
        else:
            start = self._write_idx % self.max_size
            end = start + n_new
            if end <= self.max_size:
                self._X[start:end] = X
                self._y[start:end] = y
            else:
                first = self.max_size - start
                self._X[start:] = X[:first]
                self._y[start:] = y[:first]
                rest = n_new - first
                self._X[:rest] = X[first:]
                self._y[:rest] = y[first:]
            self._write_idx += n_new
            self._count = min(self._count + n_new, self.max_size)

        self._total_added += n_new

    def get_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return current window contents in insertion order.

        Returns
        -------
        X : np.ndarray, shape (n, n_features)
        y : np.ndarray, shape (n,)
        """
        if self._X is None or self._count == 0:
            return np.empty((0, 0)), np.empty(0)

        if self._count < self.max_size:
            return self._X[:self._count].copy(), self._y[:self._count].copy()

        start = self._write_idx % self.max_size
        indices = np.arange(start, start + self.max_size) % self.max_size
        return self._X[indices].copy(), self._y[indices].copy()

    def get_weighted_data(
        self,
        relevance_fn=None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return window data with per-sample weights.

        Weights combine optional relevance scores and optional recency decay.

        Parameters
        ----------
        relevance_fn : RelevanceFunction or None
            If provided, rare-region samples receive higher weight.

        Returns
        -------
        X : np.ndarray, shape (n, n_features)
        y : np.ndarray, shape (n,)
        weights : np.ndarray, shape (n,)
        """
        X, y = self.get_data()
        n = X.shape[0]
        if n == 0:
            return X, y, np.empty(0)

        weights = np.ones(n, dtype=np.float64)

        if self.decay is not None:
            recency = np.arange(n, dtype=np.float64)
            weights *= np.power(self.decay, (n - 1) - recency)

        if relevance_fn is not None:
            rel_scores = relevance_fn.transform(y)
            weights *= (0.5 + rel_scores)

        weight_sum = weights.sum()
        if weight_sum > 1e-12:
            weights /= weight_sum
        else:
            weights = np.full(n, 1.0 / n)

        return X, y, weights

    def clear(self) -> None:
        """Remove all observations from the window."""
        self._X = None
        self._y = None
        self._write_idx = 0
        self._count = 0

    @property
    def size(self) -> int:
        """Current number of observations in the window."""
        return self._count

    @property
    def total_added(self) -> int:
        """Total number of observations ever added."""
        return self._total_added

    @property
    def is_full(self) -> bool:
        return self._count >= self.max_size

    def __len__(self) -> int:
        return self._count

    def __repr__(self) -> str:
        return (f"SlidingWindowManager(size={self._count}/{self.max_size}, "
                f"decay={self.decay})")
