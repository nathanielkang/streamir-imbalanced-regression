"""Fair-protocol ports of Aminian et al. ChebyOS and HistOS.

Original papers train *incremental* learners with a per-instance sample
probability (HistOS / HistUS) or a repeated ``learn_one`` factor
(ChebyOS):

- ChebyOS: Aminian, Ribeiro, Gama, *Data Mining and Knowledge Discovery*
  35:2389--2466, 2021, DOI 10.1007/s10618-021-00793-1.
- HistOS: Aminian, Ribeiro, Gama, *Machine Learning* 114:274, 2025,
  arXiv 2501.17568 / DOI 10.1007/s10994-025-06892-0 (Algorithms 1--2).

This module **replays that sampling rule inside the same windowed XGB
schedule** used by SMOTER-SW / SMOGN-SW (window=500, retrain every 50,
``XGBRegressor(n_estimators=100, max_depth=6)``) so the backbone matches
the fair StreamIR table. It is not a bit-for-bit River incremental fit.

HistOS oversampling mode is **repeat** (Algorithm 2 extra
``TrainModel`` loops), not SMOGN-style interpolation. The two are not
mixed. ChebyOS uses ``kappa = ceil(|y-mu|/sigma)`` repeats of extremes
(River ``ChebyshevOverSampler`` / Aminian 2021). Undersampling variants
(ChebyUS, HistUS) are not implemented here.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np
from sklearn.preprocessing import StandardScaler


# Paper defaults (HistOS §4): beta=4, alpha=1.02.
HISTOS_BETA = 4.0
HISTOS_ALPHA = 1.02
# Bound extra copies so a windowed XGB refit stays finite. Documented:
# Algorithm 2 is unbounded; a 500-row window with p~1 and alpha=1.02 can
# request hundreds of repeats per row. Cap extra repeats per instance.
MAX_EXTRA_REPEATS = 20


class IncrementalPiD:
    """PiD-style incremental histogram on a 1-d target stream.

    Layer 1 splits a bin at its midpoint when the bin count exceeds
    ``split_count`` (Gama and Pinto 2006). Layer 2 is a merged view with
    at most ``max_layer2`` bins, rebuilt periodically, and is the layer
    used for rarity. This is a compact port, not the original two-pass
    PiD Java implementation.
    """

    def __init__(
        self,
        split_count: int = 30,
        max_layer1: int = 128,
        max_layer2: int = 20,
        layer2_period: int = 25,
    ):
        self.split_count = int(split_count)
        self.max_layer1 = int(max_layer1)
        self.max_layer2 = int(max_layer2)
        self.layer2_period = int(layer2_period)
        self.edges: Optional[List[float]] = None
        self.counts: Optional[List[int]] = None
        self._n = 0
        self._layer2_edges: Optional[List[float]] = None
        self._layer2_counts: Optional[List[int]] = None

    def update_many(self, ys: np.ndarray) -> None:
        for y in np.asarray(ys, dtype=np.float64).ravel():
            self.update(float(y))

    def update(self, y: float) -> None:
        y = float(y)
        self._n += 1
        if self.edges is None:
            span = max(abs(y) * 1e-6, 1e-8)
            self.edges = [y - span, y + span]
            self.counts = [1]
            self._rebuild_layer2()
            return
        if y < self.edges[0]:
            self.edges.insert(0, y)
            self.counts.insert(0, 1)
        elif y >= self.edges[-1]:
            self.edges.append(y + 1e-12)
            self.counts.append(1)
        else:
            j = int(np.searchsorted(self.edges, y, side="right") - 1)
            j = min(max(j, 0), len(self.counts) - 1)
            self.counts[j] += 1
            if (
                self.counts[j] >= self.split_count
                and len(self.counts) < self.max_layer1
            ):
                self._split(j)
        while len(self.counts) > self.max_layer1:
            self._merge_smallest(self.edges, self.counts)
        if self._n % self.layer2_period == 0:
            self._rebuild_layer2()

    def _split(self, j: int) -> None:
        lo, hi = self.edges[j], self.edges[j + 1]
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            return
        c = self.counts[j]
        c0, c1 = c // 2, c - c // 2
        self.edges.insert(j + 1, mid)
        self.counts[j] = c0
        self.counts.insert(j + 1, c1)

    @staticmethod
    def _merge_smallest(edges: List[float], counts: List[int]) -> None:
        if len(counts) < 2:
            return
        pair_sums = [counts[i] + counts[i + 1] for i in range(len(counts) - 1)]
        i = int(np.argmin(pair_sums))
        counts[i] += counts[i + 1]
        del counts[i + 1]
        del edges[i + 1]

    def _rebuild_layer2(self) -> None:
        if self.counts is None:
            return
        edges = list(self.edges)
        counts = list(self.counts)
        while len(counts) > self.max_layer2:
            self._merge_smallest(edges, counts)
        self._layer2_edges = edges
        self._layer2_counts = counts

    def _active(self) -> Tuple[List[float], List[int]]:
        if self._layer2_counts:
            return self._layer2_edges, self._layer2_counts
        return self.edges or [0.0, 1.0], self.counts or [1]

    def bin_count(self, y: float) -> Tuple[int, int]:
        edges, counts = self._active()
        y = float(y)
        if y < edges[0]:
            j = 0
        elif y >= edges[-1]:
            j = len(counts) - 1
        else:
            j = int(np.searchsorted(edges, y, side="right") - 1)
            j = min(max(j, 0), len(counts) - 1)
        return int(counts[j]), int(max(counts))

    def rarity_prob(self, y: float, beta: float = HISTOS_BETA) -> float:
        """Eq. (1)--(2) of Aminian et al. 2025: P = exp(-beta * rho)."""
        n_j, n_max = self.bin_count(y)
        rho = n_j / max(n_max, 1)
        return float(math.exp(-float(beta) * rho))


class _Welford:
    """Running mean / variance of a 1-d stream (population, ddof=0)."""

    def __init__(self) -> None:
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0

    def update_many(self, ys: np.ndarray) -> None:
        for y in np.asarray(ys, dtype=np.float64).ravel():
            self.update(float(y))

    def update(self, y: float) -> None:
        self.n += 1
        delta = y - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (y - self.mean)

    @property
    def var(self) -> float:
        if self.n < 2:
            return 0.0
        return self.m2 / self.n


def _repeat_rows(
    X: np.ndarray, y: np.ndarray, extras: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    extras = np.asarray(extras, dtype=np.int64).ravel()
    if extras.size != len(y):
        raise ValueError("extras length must match y")
    if int(extras.sum()) == 0:
        return X, y
    idx = np.repeat(np.arange(len(y)), extras)
    return np.vstack([X, X[idx]]), np.concatenate([y, y[idx]])


def chebyos_extra_repeats(y: np.ndarray, mean: float, var: float) -> np.ndarray:
    """Extra copies per row: max(kappa-1, 0) with kappa = ceil(|y-mu|/sd)."""
    y = np.asarray(y, dtype=np.float64).ravel()
    sd = math.sqrt(max(var, 0.0))
    extras = np.zeros(len(y), dtype=np.int64)
    if sd <= 0.0:
        return extras
    t = np.abs(y - mean) / sd
    kappa = np.ceil(t).astype(np.int64)
    kappa = np.clip(kappa, 1, 1 + MAX_EXTRA_REPEATS)
    extras = kappa - 1
    return extras


def histos_extra_repeats(
    y: np.ndarray,
    hist: IncrementalPiD,
    rng: np.random.Generator,
    beta: float = HISTOS_BETA,
    alpha: float = HISTOS_ALPHA,
) -> np.ndarray:
    """Algorithm 2 extras: each row is already present once; then while r<=p."""
    y = np.asarray(y, dtype=np.float64).ravel()
    extras = np.zeros(len(y), dtype=np.int64)
    if alpha <= 1.0:
        raise ValueError("HistOS alpha must be > 1 so p shrinks")
    for i, yi in enumerate(y):
        p = hist.rarity_prob(float(yi), beta=beta)
        extra = 0
        while extra < MAX_EXTRA_REPEATS:
            r = float(rng.random())
            if r > p:
                break
            extra += 1
            p = p / alpha
        extras[i] = extra
    return extras


class _WindowedSamplerBaseline:
    """Shared window / XGB schedule for ChebyOS and HistOS ports."""

    def __init__(
        self,
        model,
        name: str,
        window_size: int = 500,
        retrain_interval: int = 50,
        seed: int = 42,
    ):
        self.model = model
        self.name = name
        self._wsize = int(window_size)
        self._retrain_k = int(retrain_interval)
        self._seed = int(seed)
        self._rng = np.random.default_rng(seed)
        self._scaler = StandardScaler()
        self._fitted = False
        self._window_X: List[np.ndarray] = []
        self._window_y: List[float] = []
        self._sample_count = 0
        self.n_retrains = 0

    def _update_rarity(self, y: np.ndarray) -> None:
        raise NotImplementedError

    def _extras(self, y: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _oversample(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        extras = self._extras(y)
        return _repeat_rows(X, y, extras)

    def _fit_xy(self, X: np.ndarray, y: np.ndarray) -> None:
        X_aug, y_aug = self._oversample(X, y)
        X_scaled = self._scaler.fit_transform(X_aug)
        self.model.fit(X_scaled, y_aug)
        self._fitted = True
        self.n_retrains += 1

    def fit_initial(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        X_train = np.atleast_2d(np.asarray(X_train, dtype=np.float64))
        y_train = np.asarray(y_train, dtype=np.float64).ravel()
        self._update_rarity(y_train)
        self._window_X = list(X_train[-self._wsize:])
        self._window_y = [float(v) for v in y_train[-self._wsize:]]
        self._fit_xy(X_train, y_train)

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        if not self._fitted:
            return np.zeros(X.shape[0])
        return self.model.predict(self._scaler.transform(X)).ravel()

    def stream_update(self, X_batch: np.ndarray, y_batch: np.ndarray) -> None:
        X_batch = np.atleast_2d(np.asarray(X_batch, dtype=np.float64))
        y_batch = np.asarray(y_batch, dtype=np.float64).ravel()
        self._update_rarity(y_batch)
        for i in range(len(y_batch)):
            self._window_X.append(X_batch[i])
            self._window_y.append(float(y_batch[i]))
            if len(self._window_X) > self._wsize:
                self._window_X.pop(0)
                self._window_y.pop(0)
            self._sample_count += 1
        if self._sample_count >= self._retrain_k:
            self._sample_count = 0
            Xw = np.array(self._window_X, dtype=np.float64)
            yw = np.array(self._window_y, dtype=np.float64)
            self._fit_xy(Xw, yw)


class ChebyOSBaseline(_WindowedSamplerBaseline):
    """ChebyOS sampling rule inside the windowed-XGB fair schedule."""

    def __init__(self, model, window_size: int = 500, retrain_interval: int = 50,
                 seed: int = 42):
        super().__init__(
            model, name="chebyos", window_size=window_size,
            retrain_interval=retrain_interval, seed=seed,
        )
        self._stats = _Welford()

    def _update_rarity(self, y: np.ndarray) -> None:
        self._stats.update_many(y)

    def _extras(self, y: np.ndarray) -> np.ndarray:
        return chebyos_extra_repeats(y, self._stats.mean, self._stats.var)


class HistOSBaseline(_WindowedSamplerBaseline):
    """HistOS Algorithm-2 repeats inside the windowed-XGB fair schedule."""

    def __init__(
        self,
        model,
        window_size: int = 500,
        retrain_interval: int = 50,
        seed: int = 42,
        beta: float = HISTOS_BETA,
        alpha: float = HISTOS_ALPHA,
    ):
        super().__init__(
            model, name="histos", window_size=window_size,
            retrain_interval=retrain_interval, seed=seed,
        )
        self.hist = IncrementalPiD()
        self.beta = float(beta)
        self.alpha = float(alpha)

    def _update_rarity(self, y: np.ndarray) -> None:
        self.hist.update_many(y)

    def _extras(self, y: np.ndarray) -> np.ndarray:
        return histos_extra_repeats(
            y, self.hist, self._rng, beta=self.beta, alpha=self.alpha,
        )
