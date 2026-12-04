#!/usr/bin/env python
"""
Full experiment runner for StreamIR.

For each dataset:
  1. Load data, inject temporal drift, create stream.
  2. Run StreamIR and all baselines using prequential (test-then-train) protocol.
  3. Compute SERA, MSE-rare, MSE-overall, MAE-rare, adaptation delay.
  4. Save per-seed and aggregated results to CSV and JSON.

Usage:
    python scripts/run_experiments.py
    python scripts/run_experiments.py --datasets abalone california_housing --seeds 3
    python scripts/run_experiments.py --config configs/default.yaml
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from src.data.datasets import (
    create_stream,
    get_available_datasets,
    inject_temporal_drift,
    load_dataset,
)
from src.evaluation.metrics import (
    adaptation_delay,
    mae_overall,
    mae_rare,
    mse_overall,
    mse_rare,
    prequential_error,
    sera,
)
from src.streamir.relevance import RelevanceFunction
from src.streamir.stream_engine import StreamIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("experiments")

_HAS_XGBOOST = False
try:
    import xgboost as xgb
    _HAS_XGBOOST = True
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------

class StaticBaseline:
    """Train-once baseline (no streaming adaptation)."""

    def __init__(self, model, name: str):
        self.model = model
        self.name = name
        self._scaler = StandardScaler()
        self._fitted = False

    def fit_initial(self, X_train, y_train):
        X_scaled = self._scaler.fit_transform(X_train)
        self.model.fit(X_scaled, y_train)
        self._fitted = True

    def predict(self, X):
        if not self._fitted:
            return np.zeros(X.shape[0])
        return self.model.predict(self._scaler.transform(X)).ravel()


class OnlineSGDBaseline:
    """Online SGD baseline with partial_fit."""

    def __init__(self, seed: int = 42):
        self.name = "online_sgd"
        self.model = SGDRegressor(random_state=seed, max_iter=1000, tol=1e-4)
        self._scaler = StandardScaler()
        self._scaler_fitted = False

    def partial_fit(self, X_batch, y_batch):
        if not self._scaler_fitted:
            self._scaler.fit(X_batch)
            self._scaler_fitted = True
        X_scaled = self._scaler.transform(X_batch)
        self.model.partial_fit(X_scaled, y_batch)

    def predict(self, X):
        if not self._scaler_fitted:
            return np.zeros(X.shape[0])
        return self.model.predict(self._scaler.transform(X)).ravel()


class SMOGNStaticBaseline:
    """Static model trained on SMOGN-oversampled data (interpolation + noise)."""

    def __init__(self, model, name: str, relevance_threshold: float = 0.3):
        self.model = model
        self.name = name
        self._scaler = StandardScaler()
        self._rel_fn = RelevanceFunction(threshold=relevance_threshold)
        self._fitted = False
        self._rng = np.random.default_rng(42)

    def fit_initial(self, X_train, y_train):
        self._rel_fn.fit(y_train)
        X_aug, y_aug = self._oversample(X_train, y_train)
        X_scaled = self._scaler.fit_transform(X_aug)
        self.model.fit(X_scaled, y_aug)
        self._fitted = True

    def predict(self, X):
        if not self._fitted:
            return np.zeros(X.shape[0])
        return self.model.predict(self._scaler.transform(X)).ravel()

    def _oversample(self, X, y):
        mask = self._rel_fn.get_rare_mask(y)
        n_rare = int(mask.sum())
        n_normal = len(y) - n_rare
        if n_rare < 2 or n_rare >= len(y):
            return X, y

        X_rare, y_rare = X[mask], y[mask]
        n_syn = max(n_normal - n_rare, 0)
        if n_syn == 0:
            return X, y

        idx_a = self._rng.integers(0, n_rare, size=n_syn)
        idx_b = self._rng.integers(0, n_rare, size=n_syn)
        if n_rare > 1:
            same = idx_a == idx_b
            while np.any(same):
                idx_b[same] = self._rng.integers(0, n_rare, size=int(same.sum()))
                same = idx_a == idx_b

        lam = self._rng.uniform(0.0, 1.0, size=(n_syn, 1))
        syn_X = X_rare[idx_a] + lam * (X_rare[idx_b] - X_rare[idx_a])
        syn_y = y_rare[idx_a] + lam.ravel() * (y_rare[idx_b] - y_rare[idx_a])
        noise_scale = 0.01 * np.std(X_rare, axis=0).clip(min=1e-8)
        syn_X += self._rng.normal(0.0, 1.0, size=syn_X.shape) * noise_scale

        return np.vstack([X, syn_X]), np.concatenate([y, syn_y])


class SMOTERStaticBaseline:
    """Static model trained with SMOTER oversampling (random duplication + noise)."""

    def __init__(self, model, name: str, relevance_threshold: float = 0.3):
        self.model = model
        self.name = name
        self._scaler = StandardScaler()
        self._rel_fn = RelevanceFunction(threshold=relevance_threshold)
        self._fitted = False
        self._rng = np.random.default_rng(42)

    def fit_initial(self, X_train, y_train):
        self._rel_fn.fit(y_train)
        X_aug, y_aug = self._oversample(X_train, y_train)
        X_scaled = self._scaler.fit_transform(X_aug)
        self.model.fit(X_scaled, y_aug)
        self._fitted = True

    def predict(self, X):
        if not self._fitted:
            return np.zeros(X.shape[0])
        return self.model.predict(self._scaler.transform(X)).ravel()

    def _oversample(self, X, y):
        mask = self._rel_fn.get_rare_mask(y)
        n_rare = int(mask.sum())
        n_normal = len(y) - n_rare
        if n_rare < 2 or n_rare >= len(y):
            return X, y

        X_rare, y_rare = X[mask], y[mask]
        n_dup = max(n_normal - n_rare, 0)
        if n_dup == 0:
            return X, y

        dup_idx = self._rng.integers(0, n_rare, size=n_dup)
        dup_X = X_rare[dup_idx].copy()
        dup_y = y_rare[dup_idx].copy()
        noise_scale = 0.05 * np.std(X_rare, axis=0).clip(min=1e-8)
        dup_X += self._rng.normal(0.0, 1.0, size=dup_X.shape) * noise_scale

        return np.vstack([X, dup_X]), np.concatenate([y, dup_y])


class SMOGNStreamingBaseline(SMOGNStaticBaseline):
    """SMOGN with relevance recalculated from the current window at every retrain."""

    def __init__(self, model, name: str, relevance_threshold: float = 0.3,
                 window_size: int = 500, retrain_interval: int = 50):
        super().__init__(model, name=name, relevance_threshold=relevance_threshold)
        self._window_X: list = []
        self._window_y: list = []
        self._wsize = window_size
        self._retrain_k = retrain_interval
        self._sample_count = 0
        self.n_retrains = 0

    def fit_initial(self, X_train, y_train):
        self._window_X = list(X_train[-self._wsize:])
        self._window_y = list(y_train[-self._wsize:])
        super().fit_initial(X_train, y_train)
        self.n_retrains += 1

    def stream_update(self, X_batch, y_batch):
        for i in range(len(y_batch)):
            self._window_X.append(X_batch[i])
            self._window_y.append(y_batch[i])
            if len(self._window_X) > self._wsize:
                self._window_X.pop(0)
                self._window_y.pop(0)
            self._sample_count += 1

        if self._sample_count >= self._retrain_k:
            self._sample_count = 0
            Xw = np.array(self._window_X)
            yw = np.array(self._window_y)
            self._rel_fn.fit(yw)
            X_aug, y_aug = self._oversample(Xw, yw)
            X_scaled = self._scaler.fit_transform(X_aug)
            self.model.fit(X_scaled, y_aug)
            self.n_retrains += 1


class SMOTERStreamingBaseline(SMOTERStaticBaseline):
    """SMOTER with relevance recalculated from the current window at every retrain."""

    def __init__(self, model, name: str, relevance_threshold: float = 0.3,
                 window_size: int = 500, retrain_interval: int = 50):
        super().__init__(model, name=name, relevance_threshold=relevance_threshold)
        self._window_X: list = []
        self._window_y: list = []
        self._wsize = window_size
        self._retrain_k = retrain_interval
        self._sample_count = 0
        self.n_retrains = 0

    def fit_initial(self, X_train, y_train):
        self._window_X = list(X_train[-self._wsize:])
        self._window_y = list(y_train[-self._wsize:])
        super().fit_initial(X_train, y_train)
        self.n_retrains += 1

    def stream_update(self, X_batch, y_batch):
        for i in range(len(y_batch)):
            self._window_X.append(X_batch[i])
            self._window_y.append(y_batch[i])
            if len(self._window_X) > self._wsize:
                self._window_X.pop(0)
                self._window_y.pop(0)
            self._sample_count += 1

        if self._sample_count >= self._retrain_k:
            self._sample_count = 0
            Xw = np.array(self._window_X)
            yw = np.array(self._window_y)
            self._rel_fn.fit(yw)
            X_aug, y_aug = self._oversample(Xw, yw)
            X_scaled = self._scaler.fit_transform(X_aug)
            self.model.fit(X_scaled, y_aug)
            self.n_retrains += 1


class HATRBaseline:
    """Hoeffding Adaptive Tree Regressor from the River library."""

    def __init__(self, seed: int = 42):
        self.name = "hatr"
        self._seed = seed
        self._model = None
        self._fitted = False
        try:
            from river import tree as river_tree
            self._model = river_tree.HoeffdingAdaptiveTreeRegressor(
                grace_period=200, max_depth=6, seed=seed,
            )
        except ImportError:
            logger.warning("river not installed; HATR baseline will return zeros")

    def partial_fit(self, X_batch, y_batch):
        if self._model is None:
            return
        for i in range(len(y_batch)):
            x_dict = {f"f{j}": float(X_batch[i, j]) for j in range(X_batch.shape[1])}
            self._model.learn_one(x_dict, float(y_batch[i]))
        self._fitted = True

    def predict(self, X):
        if self._model is None or not self._fitted:
            return np.zeros(X.shape[0])
        preds = []
        for i in range(X.shape[0]):
            x_dict = {f"f{j}": float(X[i, j]) for j in range(X.shape[1])}
            preds.append(self._model.predict_one(x_dict))
        return np.array(preds)


def build_baselines(seed: int):
    """Instantiate the baseline methods tabulated in the main experimental table."""
    baselines = []

    if _HAS_XGBOOST:
        baselines.append(StaticBaseline(
            xgb.XGBRegressor(n_estimators=100, max_depth=6, random_state=seed, verbosity=0),
            name="xgboost_static",
        ))
        baselines.append(SMOGNStaticBaseline(
            xgb.XGBRegressor(n_estimators=100, max_depth=6, random_state=seed, verbosity=0),
            name="smogn_static",
        ))
        baselines.append(SMOTERStaticBaseline(
            xgb.XGBRegressor(n_estimators=100, max_depth=6, random_state=seed, verbosity=0),
            name="smoter_static",
        ))
        baselines.append(SMOGNStreamingBaseline(
            xgb.XGBRegressor(n_estimators=100, max_depth=6, random_state=seed, verbosity=0),
            name="smogn_sw",
        ))
        baselines.append(SMOTERStreamingBaseline(
            xgb.XGBRegressor(n_estimators=100, max_depth=6, random_state=seed, verbosity=0),
            name="smoter_sw",
        ))
    else:
        rf = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=seed)
        baselines.append(StaticBaseline(rf, name="xgboost_static"))
        rf2 = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=seed)
        baselines.append(SMOGNStaticBaseline(rf2, name="smogn_static"))
        rf3 = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=seed)
        baselines.append(SMOTERStaticBaseline(rf3, name="smoter_static"))
        rf4 = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=seed)
        baselines.append(SMOGNStreamingBaseline(rf4, name="smogn_sw"))
        rf5 = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=seed)
        baselines.append(SMOTERStreamingBaseline(rf5, name="smoter_sw"))

    baselines.append(HATRBaseline(seed=seed))
    baselines.append(OnlineSGDBaseline(seed=seed))

    return baselines


# ---------------------------------------------------------------------------
# Single experiment run
# ---------------------------------------------------------------------------

def run_single_experiment(
    dataset_name: str,
    drift_type: str,
    drift_magnitude: float,
    batch_size: int,
    seed: int,
    config: dict,
) -> dict:
    """Run one (dataset, drift_type, seed) experiment.

    Returns a dict with method -> metric values.
    """
    rng = np.random.default_rng(seed)

    X_train, X_test, y_train, y_test = load_dataset(
        dataset_name, seed=seed, test_size=0.2
    )

    X_all = np.vstack([X_train, X_test])
    y_all = np.concatenate([y_train, y_test])

    X_drift, y_drift = inject_temporal_drift(
        X_all, y_all,
        drift_type=drift_type,
        drift_point=0.5,
        drift_magnitude=drift_magnitude,
        seed=seed,
    )

    true_drift_point = int(len(y_drift) * 0.5)

    rel_fn_eval = RelevanceFunction(threshold=config.get("relevance_threshold", 0.3))
    rel_fn_eval.fit(y_all)

    n_warmup = max(len(y_drift) // 5, batch_size * 2)
    X_warmup, y_warmup = X_drift[:n_warmup], y_drift[:n_warmup]
    X_stream, y_stream = X_drift[n_warmup:], y_drift[n_warmup:]

    results = {}

    # --- StreamIR ---
    engine = StreamIR(
        base_model=config.get("base_model", "xgboost") if _HAS_XGBOOST else "random_forest",
        window_size=config.get("window_size", 2000),
        drift_method=config.get("drift_method", "adwin+ks"),
        relevance_threshold=config.get("relevance_threshold", 0.3),
        resample_strategy=config.get("resample_strategy", "smogn"),
        n_bins=config.get("n_bins", 20),
        adwin_delta=config.get("adwin_delta", 0.002),
        ks_significance=config.get("ks_significance", 0.05),
        seed=seed,
    )

    engine.partial_fit(X_warmup, y_warmup)

    y_true_all, y_pred_all, errors_all = [], [], []
    for X_b, y_b in create_stream(X_stream, y_stream, batch_size=batch_size):
        y_pred = engine.predict(X_b)
        y_true_all.append(y_b)
        y_pred_all.append(y_pred)
        errors_all.extend(np.abs(y_b - y_pred).tolist())
        engine.partial_fit(X_b, y_b)

    y_t = np.concatenate(y_true_all)
    y_p = np.concatenate(y_pred_all)

    state = engine.get_state()
    detect_pts = [e["timestamp"] for e in state["drift_history"]]

    results["streamir"] = _compute_metrics(
        y_t, y_p, rel_fn_eval, errors_all, [true_drift_point], detect_pts
    )

    # --- Baselines ---
    baselines = build_baselines(seed)
    for bl in baselines:
        if hasattr(bl, "fit_initial"):
            bl.fit_initial(X_warmup, y_warmup)

        bl_yt, bl_yp, bl_err = [], [], []
        for X_b, y_b in create_stream(X_stream, y_stream, batch_size=batch_size):
            y_pred = bl.predict(X_b)
            bl_yt.append(y_b)
            bl_yp.append(y_pred)
            bl_err.extend(np.abs(y_b - y_pred).tolist())
            if hasattr(bl, "stream_update"):
                bl.stream_update(X_b, y_b)
            elif hasattr(bl, "partial_fit"):
                bl.partial_fit(X_b, y_b)

        y_t_bl = np.concatenate(bl_yt)
        y_p_bl = np.concatenate(bl_yp)
        results[bl.name] = _compute_metrics(
            y_t_bl, y_p_bl, rel_fn_eval, bl_err, [true_drift_point], []
        )

    return results


def _compute_metrics(y_true, y_pred, rel_fn, errors, drift_pts, detect_pts):
    """Compute all evaluation metrics."""
    return {
        "mse_overall": mse_overall(y_true, y_pred),
        "mae_overall": mae_overall(y_true, y_pred),
        "sera": sera(y_true, y_pred, rel_fn),
        "mse_rare": mse_rare(y_true, y_pred, rel_fn),
        "mae_rare": mae_rare(y_true, y_pred, rel_fn),
        "preq_error_final": float(prequential_error(np.array(errors))[-1])
            if len(errors) > 0 else float("nan"),
        "adaptation_delay": adaptation_delay(drift_pts, detect_pts),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="StreamIR Experiment Runner")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to YAML config file")
    parser.add_argument("--datasets", nargs="+", default=None,
                        help="Dataset names to run")
    parser.add_argument("--seeds", type=int, default=None,
                        help="Number of random seeds")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--drift_types", nargs="+", default=None)
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Directory for results output")
    parser.add_argument("--resume", action="store_true", default=False,
                        help="Resume from previous run (skip completed experiments)")
    args = parser.parse_args()

    config = {}
    if args.config and os.path.exists(args.config):
        with open(args.config) as f:
            config = yaml.safe_load(f) or {}

    streamir_cfg = config.get("streamir", {})
    exp_cfg = config.get("experiment", {})

    datasets = args.datasets or exp_cfg.get("datasets", get_available_datasets())
    n_seeds = args.seeds or exp_cfg.get("n_seeds", 5)
    batch_size = args.batch_size or exp_cfg.get("batch_size", 100)
    drift_types = args.drift_types or exp_cfg.get("drift_types", ["sudden", "gradual"])
    drift_magnitude = exp_cfg.get("drift_magnitude", 1.0)

    output_dir = args.output_dir or os.path.join(
        os.path.dirname(__file__), "..", "results"
    )
    os.makedirs(output_dir, exist_ok=True)

    logger.info("=" * 70)
    logger.info("StreamIR Experiment Runner")
    logger.info("  Datasets: %s", datasets)
    logger.info("  Seeds: %d, Batch size: %d", n_seeds, batch_size)
    logger.info("  Drift types: %s, Magnitude: %.2f", drift_types, drift_magnitude)
    logger.info("  Output: %s", output_dir)
    logger.info("=" * 70)

    csv_path = os.path.join(output_dir, "experiment_results.csv")

    all_rows = []
    completed_keys = set()
    if args.resume and os.path.exists(csv_path):
        prev_df = pd.read_csv(csv_path)
        all_rows = prev_df.to_dict("records")
        for _, r in prev_df.iterrows():
            if r.get("method") != "ERROR":
                completed_keys.add((str(r["dataset"]), str(r["drift_type"]),
                                    int(r["seed"])))
        logger.info("Resuming: %d experiment keys already completed.",
                     len(completed_keys))

    total_runs = len(datasets) * len(drift_types) * n_seeds
    run_idx = 0

    for ds_name in datasets:
        for drift_type in drift_types:
            for seed_i in range(n_seeds):
                seed = 42 + seed_i
                run_idx += 1

                if (ds_name, drift_type, seed) in completed_keys:
                    logger.info("[%d/%d] SKIP (done) %s | %s | seed=%d",
                                run_idx, total_runs, ds_name, drift_type, seed)
                    continue

                logger.info("[%d/%d] %s | %s | seed=%d",
                            run_idx, total_runs, ds_name, drift_type, seed)

                t0 = time.time()
                try:
                    results = run_single_experiment(
                        dataset_name=ds_name,
                        drift_type=drift_type,
                        drift_magnitude=drift_magnitude,
                        batch_size=batch_size,
                        seed=seed,
                        config=streamir_cfg,
                    )
                    elapsed = time.time() - t0

                    for method, metrics in results.items():
                        row = {
                            "dataset": ds_name,
                            "drift_type": drift_type,
                            "seed": seed,
                            "method": method,
                            "elapsed_s": round(elapsed, 2),
                            **metrics,
                        }
                        all_rows.append(row)
                        logger.info("  %s: MSE=%.4f, SERA=%.4f, MSE-rare=%s",
                                    method, metrics["mse_overall"],
                                    metrics["sera"],
                                    f"{metrics['mse_rare']:.4f}"
                                    if not np.isnan(metrics["mse_rare"])
                                    else "NaN")
                except Exception as e:
                    logger.error("  FAILED: %s", e)
                    elapsed = time.time() - t0
                    all_rows.append({
                        "dataset": ds_name,
                        "drift_type": drift_type,
                        "seed": seed,
                        "method": "ERROR",
                        "error": str(e),
                    })

                pd.DataFrame(all_rows).to_csv(csv_path, index=False)

    df = pd.DataFrame(all_rows)
    df.to_csv(csv_path, index=False)
    logger.info("Detailed results saved to %s", csv_path)

    summary_rows = []
    metric_cols = ["mse_overall", "mae_overall", "sera", "mse_rare",
                   "mae_rare", "preq_error_final", "adaptation_delay"]
    valid_df = df[df["method"] != "ERROR"].copy()

    if not valid_df.empty:
        for (ds, dt, method), grp in valid_df.groupby(
            ["dataset", "drift_type", "method"]
        ):
            row = {"dataset": ds, "drift_type": dt, "method": method}
            for mc in metric_cols:
                if mc in grp.columns:
                    vals = grp[mc].dropna()
                    row[f"{mc}_mean"] = float(vals.mean()) if len(vals) > 0 else None
                    row[f"{mc}_std"] = float(vals.std()) if len(vals) > 1 else 0.0
            summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = os.path.join(output_dir, "experiment_summary.csv")
    summary_df.to_csv(summary_csv, index=False)
    logger.info("Summary saved to %s", summary_csv)

    json_path = os.path.join(output_dir, "experiment_summary.json")
    summary_df.to_json(json_path, orient="records", indent=2)
    logger.info("JSON summary saved to %s", json_path)

    logger.info("=" * 70)
    logger.info("ALL EXPERIMENTS COMPLETE")
    logger.info("=" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(main())
