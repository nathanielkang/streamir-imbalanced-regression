"""
StreamIR: Online Imbalanced Regression Under Concept Drift.

The main engine processes data in mini-batches, maintains a sliding window,
detects concept drift (ADWIN) and imbalance drift (KS/PSI), and adaptively
retrains a base regression model with relevance-aware oversampling.
"""

import logging
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler

from .drift_detector import DriftManager
from .relevance import RelevanceFunction
from .window_manager import SlidingWindowManager

logger = logging.getLogger(__name__)

_HAS_XGBOOST = False
_HAS_LIGHTGBM = False

try:
    import xgboost as xgb
    _HAS_XGBOOST = True
except ImportError:
    pass

try:
    import lightgbm as lgb
    _HAS_LIGHTGBM = True
except ImportError:
    pass


def _build_base_model(name: str, seed: int = 42, xgb_simple: bool = False) -> Any:
    """Instantiate a base regression model by name.

    xgb_simple=True matches the sliding-window baseline XGBRegressor
    (n_estimators=100, max_depth=6, library defaults for the rest).
    """
    name = name.lower().strip()
    if name == "xgboost":
        if not _HAS_XGBOOST:
            raise ImportError("xgboost is required for base_model='xgboost'")
        if xgb_simple:
            return xgb.XGBRegressor(
                n_estimators=100,
                max_depth=6,
                random_state=seed,
                verbosity=0,
            )
        return xgb.XGBRegressor(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            random_state=seed,
            verbosity=0,
        )
    elif name == "lightgbm":
        if not _HAS_LIGHTGBM:
            raise ImportError("lightgbm is required for base_model='lightgbm'")
        return lgb.LGBMRegressor(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            random_state=seed,
            verbose=-1,
        )
    elif name == "random_forest":
        return RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=seed,
            n_jobs=-1,
        )
    elif name == "sgd":
        return SGDRegressor(
            loss="squared_error",
            penalty="l2",
            alpha=1e-4,
            random_state=seed,
            max_iter=1000,
            tol=1e-4,
        )
    else:
        raise ValueError(f"Unknown base model: {name!r}")


class StreamIR:
    """Online imbalanced regression engine with drift adaptation.

    Parameters
    ----------
    base_model : str
        Name of the base regression model. One of 'xgboost', 'lightgbm',
        'random_forest', 'sgd'.
    window_size : int
        Sliding window capacity.
    drift_method : str
        Drift detection strategy. 'adwin+ks' uses both ADWIN and KS/PSI.
    relevance_threshold : float
        Relevance value above which a sample is classified as rare.
    resample_strategy : str
        'smogn' for SMOGN oversampling, 'random' for simple random
        duplication of rare samples, 'none' to disable oversampling.
    n_bins : int
        Number of bins for the imbalance drift PSI computation.
    adwin_delta : float
        ADWIN confidence parameter.
    ks_significance : float
        KS-test significance level for imbalance drift.
    bandwidth : str or float
        Bandwidth selection for the relevance KDE.
    seed : int
        Random seed for reproducibility.
    retrain_cooldown : int
        Minimum number of batches between consecutive full retrains.
    retrain_interval : int
        If > 0, also retrain every this many ingested samples (the
        sliding-window baseline schedule). 0 disables scheduled retrains.
    xgb_simple : bool
        If True, instantiate XGBoost with the same knobs as SMOGN-SW.
    recency_decay : float
        If > 0, after the first imbalance-drift event, older window rows
        receive exponential sample weight ``decay**(age)`` at retrain
        (newest = 1). 0 disables recency weighting.
    recency_horizon : int
        Samples after the first imbalance event during which recency
        weights stay on. 0 means they stay on for the rest of the stream.
    target_gate : str
        'ks' (default) refits the relevance function when the KS/PSI target
        monitor fires. 'off' disables the target monitor, so the relevance
        function keeps its warm-up fit. 'clock' disables the target monitor
        and refits the relevance function on the window at every retrain.
        Both controls leave recency unarmed.
    """

    def __init__(
        self,
        base_model: str = "xgboost",
        window_size: int = 1000,
        drift_method: str = "adwin+ks",
        relevance_threshold: float = 0.5,
        resample_strategy: str = "smogn",
        n_bins: int = 20,
        adwin_delta: float = 0.002,
        ks_significance: float = 0.05,
        bandwidth: str = "scott",
        seed: int = 42,
        retrain_cooldown: int = 2,
        retrain_interval: int = 0,
        xgb_simple: bool = False,
        recency_decay: float = 0.0,
        recency_horizon: int = 0,
        target_gate: str = "ks",
    ):
        if target_gate not in ("ks", "off", "clock"):
            raise ValueError(f"Unknown target_gate: {target_gate!r}")
        self.target_gate = target_gate
        self.base_model_name = base_model
        self.window_size = window_size
        self.drift_method = drift_method
        self.relevance_threshold = relevance_threshold
        self.resample_strategy = resample_strategy
        self.n_bins = n_bins
        self.adwin_delta = adwin_delta
        self.ks_significance = ks_significance
        self.bandwidth = bandwidth
        self.seed = seed
        self.retrain_cooldown = retrain_cooldown
        self.retrain_interval = int(retrain_interval)
        self.xgb_simple = xgb_simple
        self.recency_decay = float(recency_decay)
        self.recency_horizon = int(recency_horizon)
        self._recency_active = False
        self._recency_until_sample = 0
        self._recency_armed = False

        self._rng = np.random.default_rng(seed)
        self._model = _build_base_model(base_model, seed, xgb_simple=xgb_simple)
        self._model_fitted = False
        self._scaler = StandardScaler()
        self._scaler_fitted = False

        self.window = SlidingWindowManager(max_size=window_size)
        self.relevance_fn = RelevanceFunction(
            bandwidth=bandwidth,
            threshold=relevance_threshold,
        )
        self.drift_manager = DriftManager(
            adwin_delta=adwin_delta,
            ks_significance=ks_significance,
            n_bins=n_bins,
        )

        self._batch_count: int = 0
        self._last_retrain_batch: int = -999
        self._samples_since_retrain: int = 0
        self._n_retrains: int = 0
        self._concept_drift_count: int = 0
        self._imbalance_drift_count: int = 0
        self._total_samples: int = 0

    def fit_initial(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        """Match SMOGN-SW: train on the full warmup, seed the sliding window.

        The window keeps only the most recent `window_size` rows, but the
        first model is fit on all of `X_train` (the warmup), which is what
        the table-winning baseline does in `fit_initial`.
        """
        X_train = np.atleast_2d(np.asarray(X_train, dtype=np.float64))
        y_train = np.asarray(y_train, dtype=np.float64).ravel()
        self.window.add(X_train, y_train)
        self._total_samples += len(y_train)
        self._batch_count += 1
        self.relevance_fn.fit(y_train)
        X_aug, y_aug = self._apply_oversampling(X_train, y_train)
        self._scaler = StandardScaler()
        X_scaled = self._scaler.fit_transform(X_aug)
        self._scaler_fitted = True
        self._fit_regressor(X_scaled, y_aug)
        self._model_fitted = True
        self._last_retrain_batch = self._batch_count
        self._samples_since_retrain = 0
        self._n_retrains += 1

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def partial_fit(self, X_batch: np.ndarray, y_batch: np.ndarray) -> Dict[str, Any]:
        """Process one mini-batch: update window, detect drift, retrain.

        Parameters
        ----------
        X_batch : np.ndarray, shape (batch_size, n_features)
        y_batch : np.ndarray, shape (batch_size,)

        Returns
        -------
        info : dict
            Keys: 'concept_drift', 'imbalance_drift', 'retrained',
            'batch_idx', 'window_size'.
        """
        X_batch = np.atleast_2d(np.asarray(X_batch, dtype=np.float64))
        y_batch = np.asarray(y_batch, dtype=np.float64).ravel()

        self.window.add(X_batch, y_batch)
        self._batch_count += 1
        self._total_samples += len(y_batch)
        self._samples_since_retrain += len(y_batch)

        errors = self._compute_errors(X_batch, y_batch)
        concept_drift, imbalance_drift = self.drift_manager.update(errors, y_batch)
        if self.target_gate != "ks":
            imbalance_drift = False

        if concept_drift:
            self._concept_drift_count += 1
        if imbalance_drift:
            self._imbalance_drift_count += 1

        retrained = False
        need_retrain = False

        if imbalance_drift:
            X_win, y_win = self.window.get_data()
            if y_win.shape[0] > 0:
                self.relevance_fn.fit(y_win)
            if self.recency_decay > 0 and not self._recency_armed:
                self._recency_armed = True
                self._recency_active = True
                self.window.decay = self.recency_decay
                if self.recency_horizon > 0:
                    self._recency_until_sample = (
                        self._total_samples + self.recency_horizon
                    )
                else:
                    self._recency_until_sample = 10 ** 18

        if concept_drift:
            need_retrain = True
        elif not self._model_fitted:
            need_retrain = True
        elif imbalance_drift:
            need_retrain = True
        elif (
            self.retrain_interval > 0
            and self._samples_since_retrain >= self.retrain_interval
        ):
            need_retrain = True
        else:
            self.relevance_fn.update(y_batch)

        cooldown_ok = (
            self._batch_count - self._last_retrain_batch >= self.retrain_cooldown
        )

        if need_retrain and cooldown_ok:
            self._retrain()
            retrained = True
        elif self._model_fitted and self.base_model_name == "sgd":
            self._incremental_update(X_batch, y_batch)

        info = {
            "concept_drift": concept_drift,
            "imbalance_drift": imbalance_drift,
            "retrained": retrained,
            "batch_idx": self._batch_count,
            "window_size": self.window.size,
        }
        return info

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict target values with the current model.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)

        Returns
        -------
        y_pred : np.ndarray, shape (n_samples,)
        """
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))

        if not self._model_fitted:
            logger.warning("Model not yet fitted; returning zeros.")
            return np.zeros(X.shape[0])

        X_scaled = self._scaler.transform(X)
        return self._model.predict(X_scaled).ravel()

    def get_state(self) -> Dict[str, Any]:
        """Return a snapshot of the engine's internal state."""
        return {
            "batch_count": self._batch_count,
            "total_samples": self._total_samples,
            "window_size": self.window.size,
            "model_fitted": self._model_fitted,
            "concept_drifts": self._concept_drift_count,
            "imbalance_drifts": self._imbalance_drift_count,
            "n_retrains": self._n_retrains,
            "drift_history": [
                {
                    "timestamp": e.timestamp,
                    "type": e.drift_type,
                    "magnitude": e.magnitude,
                }
                for e in self.drift_manager.get_history()
            ],
            "relevance_fitted": self.relevance_fn.is_fitted,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_errors(
        self, X_batch: np.ndarray, y_batch: np.ndarray
    ) -> np.ndarray:
        """Signed residuals ``e = y - yhat``; ADWIN maps them in DriftManager."""
        if not self._model_fitted:
            return y_batch - np.mean(y_batch)
        y_pred = self.predict(X_batch)
        return y_batch - y_pred

    def _retrain(self) -> None:
        """Full retrain from the current window with oversampling."""
        X_win, y_win = self.window.get_data()
        if X_win.shape[0] < 5:
            logger.warning("Window too small for retraining (%d samples).",
                           X_win.shape[0])
            return

        if not self.relevance_fn.is_fitted or self.target_gate == "clock":
            self.relevance_fn.fit(y_win)

        X_aug, y_aug = self._apply_oversampling(X_win, y_win)
        n_orig = y_win.shape[0]
        sample_weight = None
        recency_on = (
            self._recency_active
            and self.recency_decay > 0
            and self._total_samples <= self._recency_until_sample
        )
        if recency_on:
            ages = np.arange(n_orig, dtype=np.float64)[::-1]
            recency = np.power(self.recency_decay, ages)
            n_syn = y_aug.shape[0] - n_orig
            syn_w = np.ones(max(n_syn, 0), dtype=np.float64)
            sample_weight = np.concatenate([recency, syn_w])
        elif self._recency_active and self._total_samples > self._recency_until_sample:
            self._recency_active = False
            self.window.decay = None

        self._scaler = StandardScaler()
        X_scaled = self._scaler.fit_transform(X_aug)
        self._scaler_fitted = True

        self._fit_regressor(X_scaled, y_aug, sample_weight=sample_weight)
        self._model_fitted = True
        self._last_retrain_batch = self._batch_count
        self._samples_since_retrain = 0
        self._n_retrains += 1

        logger.info("Retrained model on %d samples (augmented from %d) "
                     "at batch %d.",
                     X_aug.shape[0], X_win.shape[0], self._batch_count)

    def _fit_regressor(
        self,
        X_scaled: np.ndarray,
        y_aug: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
    ) -> None:
        """Fit the base model on the (possibly oversampled) window."""
        self._model = _build_base_model(
            self.base_model_name, self.seed, xgb_simple=self.xgb_simple
        )
        if sample_weight is None:
            self._model.fit(X_scaled, y_aug)
        else:
            self._model.fit(X_scaled, y_aug, sample_weight=sample_weight)

    def _incremental_update(
        self, X_batch: np.ndarray, y_batch: np.ndarray
    ) -> None:
        """Incremental update for models that support partial_fit (SGD)."""
        if not self._scaler_fitted:
            return

        X_scaled = self._scaler.transform(X_batch)

        weights = None
        if self.relevance_fn.is_fitted:
            rel = self.relevance_fn.transform(y_batch)
            weights = 0.5 + rel

        if hasattr(self._model, "partial_fit"):
            self._model.partial_fit(X_scaled, y_batch, sample_weight=weights)

    def _apply_oversampling(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple:
        """Oversample rare-region instances according to the configured strategy.

        Returns augmented (X, y).
        """
        strategy = self.resample_strategy.lower().strip()

        if strategy == "none":
            return X, y

        if not self.relevance_fn.is_fitted:
            return X, y

        rare_mask = self.relevance_fn.get_rare_mask(y)
        n_rare = int(np.sum(rare_mask))

        if n_rare == 0 or n_rare == len(y):
            return X, y

        if strategy == "smogn":
            return self._smogn_oversample(X, y, rare_mask)
        elif strategy in ("smogn_sw", "smogn_dup"):
            return self._smogn_dup_oversample(X, y, rare_mask)
        elif strategy == "random":
            return self._random_oversample(X, y, rare_mask)
        else:
            logger.warning("Unknown resample strategy %r; skipping.", strategy)
            return X, y

    def _smogn_oversample(
        self, X: np.ndarray, y: np.ndarray, rare_mask: np.ndarray
    ) -> tuple:
        """SMOGN-style oversampling: Gaussian noise on rare-region neighbors.

        Fully vectorised — avoids per-sample Python loops.
        """
        X_rare = X[rare_mask]
        y_rare = y[rare_mask]
        n_rare = X_rare.shape[0]
        n_normal = X.shape[0] - n_rare

        if n_rare < 2:
            return X, y

        target_rare = max(n_normal, n_rare)
        n_synthetic = target_rare - n_rare
        if n_synthetic <= 0:
            return X, y

        idx_a = self._rng.integers(0, n_rare, size=n_synthetic)
        idx_b = self._rng.integers(0, n_rare, size=n_synthetic)
        if n_rare > 1:
            same = idx_a == idx_b
            while np.any(same):
                idx_b[same] = self._rng.integers(0, n_rare, size=int(same.sum()))
                same = idx_a == idx_b

        lam = self._rng.uniform(0.0, 1.0, size=(n_synthetic, 1))
        synthetic_X = X_rare[idx_a] + lam * (X_rare[idx_b] - X_rare[idx_a])
        synthetic_y = y_rare[idx_a] + lam.ravel() * (y_rare[idx_b] - y_rare[idx_a])

        noise_scale = 0.01 * np.std(X_rare, axis=0).clip(min=1e-8)
        synthetic_X += self._rng.normal(0.0, 1.0, size=synthetic_X.shape) * noise_scale

        X_aug = np.vstack([X, synthetic_X])
        y_aug = np.concatenate([y, synthetic_y])
        return X_aug, y_aug

    def _smogn_dup_oversample(
        self, X: np.ndarray, y: np.ndarray, rare_mask: np.ndarray
    ) -> tuple:
        """Match SMOGN-SW: duplicate rare rows and add Gaussian noise 0.05.

        This is the oversampler behind the current table-winning baseline,
        not the interpolation SMOGN in `_smogn_oversample`.
        """
        X_rare = X[rare_mask]
        y_rare = y[rare_mask]
        n_rare = X_rare.shape[0]
        n_normal = X.shape[0] - n_rare
        if n_rare < 2 or n_rare >= len(y):
            return X, y
        n_dup = max(n_normal - n_rare, 0)
        if n_dup == 0:
            return X, y
        dup_idx = self._rng.integers(0, n_rare, size=n_dup)
        dup_X = X_rare[dup_idx].copy()
        dup_y = y_rare[dup_idx].copy()
        noise_scale = 0.05 * np.std(X_rare, axis=0).clip(min=1e-8)
        dup_X += self._rng.normal(0.0, 1.0, size=dup_X.shape) * noise_scale
        return np.vstack([X, dup_X]), np.concatenate([y, dup_y])

    def _random_oversample(
        self, X: np.ndarray, y: np.ndarray, rare_mask: np.ndarray
    ) -> tuple:
        """Simple random duplication of rare-region samples."""
        X_rare = X[rare_mask]
        y_rare = y[rare_mask]
        n_rare = X_rare.shape[0]
        n_normal = X.shape[0] - n_rare

        if n_rare == 0:
            return X, y

        n_dup = max(n_normal - n_rare, 0)
        if n_dup == 0:
            return X, y

        dup_idx = self._rng.integers(0, n_rare, size=n_dup)
        X_aug = np.vstack([X, X_rare[dup_idx]])
        y_aug = np.concatenate([y, y_rare[dup_idx]])
        return X_aug, y_aug
