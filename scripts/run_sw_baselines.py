#!/usr/bin/env python
"""Run the two streaming-window oversampling baselines that were missing
from results_rerun*/ (smogn_sw, smoter_sw).

Protocol is copied verbatim from scripts/run_experiments.py: same warmup
fraction, batch size, drift injection, and evaluation relevance function, so
the numbers are directly comparable with the existing streamir /
xgboost_static / smogn_static / smoter_static / online_sgd rows.

Datasets are processed smallest-first so a partial run still covers most of
the benchmark. Results are appended to CSV after every configuration.

Usage:
    python scripts/run_sw_baselines.py --output_dir results_sw
"""

import argparse
import logging
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

from scripts.run_experiments import (  # noqa: E402
    SMOGNStreamingBaseline,
    SMOTERStreamingBaseline,
    _compute_metrics,
    _HAS_XGBOOST,
)
from src.data.datasets import (  # noqa: E402
    create_stream,
    inject_temporal_drift,
    load_dataset,
)
from src.streamir.relevance import RelevanceFunction  # noqa: E402

logging.basicConfig(level=logging.WARNING,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("sw_baselines")

# Smallest first. Values are the row counts observed in the verified runs; a
# mismatch means the loader fell back to synthetic data and the row is dropped.
DATASETS = [
    ("energy_efficiency", 768),
    ("concrete", 1030),
    ("abalone", 4177),
    ("wine_quality", 6497),
    ("cpu_activity", 8192),
    ("air_quality", 8991),
    ("bike_sharing", 17379),
    ("california_housing", 20640),
]

WINDOW_SIZE = 500
RETRAIN_INTERVAL = 50
RELEVANCE_THRESHOLD = 0.5
BATCH_SIZE = 100
DRIFT_MAGNITUDE = 1.0


def build_sw_baselines(seed):
    import xgboost as xgb

    def mk():
        return xgb.XGBRegressor(n_estimators=100, max_depth=6,
                                random_state=seed, verbosity=0)

    return [
        SMOGNStreamingBaseline(mk(), name="smogn_sw",
                               relevance_threshold=RELEVANCE_THRESHOLD,
                               window_size=WINDOW_SIZE,
                               retrain_interval=RETRAIN_INTERVAL),
        SMOTERStreamingBaseline(mk(), name="smoter_sw",
                                relevance_threshold=RELEVANCE_THRESHOLD,
                                window_size=WINDOW_SIZE,
                                retrain_interval=RETRAIN_INTERVAL),
    ]


def run_config(dataset_name, expected_n, drift_type, seed):
    X_train, X_test, y_train, y_test = load_dataset(
        dataset_name, seed=seed, test_size=0.2)
    X_all = np.vstack([X_train, X_test])
    y_all = np.concatenate([y_train, y_test])

    if abs(X_all.shape[0] - expected_n) > max(1, expected_n // 20):
        raise RuntimeError(
            "row count %d does not match expected %d for %s; refusing to "
            "record possibly synthetic fallback data"
            % (X_all.shape[0], expected_n, dataset_name))

    X_drift, y_drift = inject_temporal_drift(
        X_all, y_all, drift_type=drift_type, drift_point=0.5,
        drift_magnitude=DRIFT_MAGNITUDE, seed=seed)
    true_drift_point = int(len(y_drift) * 0.5)

    rel_fn_eval = RelevanceFunction(threshold=RELEVANCE_THRESHOLD)
    rel_fn_eval.fit(y_all)

    n_warmup = max(len(y_drift) // 5, BATCH_SIZE * 2)
    X_warmup, y_warmup = X_drift[:n_warmup], y_drift[:n_warmup]
    X_stream, y_stream = X_drift[n_warmup:], y_drift[n_warmup:]

    out = {}
    for bl in build_sw_baselines(seed):
        bl.fit_initial(X_warmup, y_warmup)
        yt, yp, err = [], [], []
        for X_b, y_b in create_stream(X_stream, y_stream,
                                      batch_size=BATCH_SIZE):
            pred = bl.predict(X_b)
            yt.append(y_b)
            yp.append(pred)
            err.extend(np.abs(y_b - pred).tolist())
            bl.stream_update(X_b, y_b)
        out[bl.name] = _compute_metrics(
            np.concatenate(yt), np.concatenate(yp), rel_fn_eval, err,
            [true_drift_point], [])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", default="results_sw")
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()

    if not _HAS_XGBOOST:
        print("ERROR: xgboost is required for these baselines.")
        return 1

    os.makedirs(args.output_dir, exist_ok=True)
    csv_path = os.path.join(args.output_dir, "experiment_results.csv")

    rows = []
    done = set()
    if os.path.exists(csv_path):
        prev = pd.read_csv(csv_path)
        rows = prev.to_dict("records")
        for _, r in prev.iterrows():
            done.add((str(r["dataset"]), str(r["drift_type"]), int(r["seed"])))
        print("RESUME: %d configurations already recorded" % len(done))

    total = len(DATASETS) * 2 * args.seeds
    idx = 0
    for ds, expected_n in DATASETS:
        for drift_type in ("sudden", "gradual"):
            for si in range(args.seeds):
                seed = 42 + si
                idx += 1
                if (ds, drift_type, seed) in done:
                    continue
                print("[%d/%d] %s | %s | seed=%d" % (idx, total, ds,
                                                     drift_type, seed),
                      flush=True)
                t0 = time.time()
                try:
                    res = run_config(ds, expected_n, drift_type, seed)
                except Exception as exc:  # noqa: BLE001
                    print("   FAILED: %s" % exc, flush=True)
                    continue
                elapsed = time.time() - t0
                for method, metrics in res.items():
                    rows.append({"dataset": ds, "drift_type": drift_type,
                                 "seed": seed, "method": method,
                                 "elapsed_s": round(elapsed, 2), **metrics})
                    print("   %-10s SERA=%.4f MSE_rare=%.4f (%.1fs)"
                          % (method, metrics["sera"], metrics["mse_rare"],
                             elapsed), flush=True)
                pd.DataFrame(rows).to_csv(csv_path, index=False)

    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print("DONE: wrote %s (%d rows)" % (csv_path, len(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
