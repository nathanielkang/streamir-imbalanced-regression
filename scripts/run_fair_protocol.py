#!/usr/bin/env python
"""Fair-protocol runner: StreamIR, SW, Aminian ports, recency/window ablations.

Success criterion: StreamIR strictly lowest SERA on every dataset mean
before treating the fair table as locked. ADWIN consumes
``|e|/(1+|e|)`` only.

Matched knobs:
  window_size=500 (StreamIR adaptive 1000 on n>=10k unless streamir_w500),
  retrain_interval=50, relevance_threshold=0.5,
  same XGB as the SW baselines, interpolation SMOGN, initial fit on
  the full warmup. Per-method elapsed_s and n_retrains are logged.

Usage:
    python scripts/run_fair_protocol.py --datasets energy_efficiency --seeds 1 --drift_types sudden --methods streamir
    python scripts/run_fair_protocol.py --seeds 15 --fresh
    python scripts/run_fair_protocol.py --methods streamir_norecency streamir_w500 --output_name ablation_results.csv
    python scripts/run_fair_protocol.py --methods chebyos histos --output_name aminian_results.csv
"""
from __future__ import print_function

import argparse
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd

from scripts.run_experiments import (  # noqa: E402
    HATRBaseline,
    SMOGNStreamingBaseline,
    SMOTERStreamingBaseline,
    _compute_metrics,
    _HAS_XGBOOST,
)
from src.baselines.aminian_stream import (  # noqa: E402
    ChebyOSBaseline,
    HistOSBaseline,
)
from src.data.datasets import (  # noqa: E402
    _canonical_dataset_name,
    create_stream,
    inject_temporal_drift,
    load_dataset,
)
from src.evaluation.metrics import adaptation_delay, sera  # noqa: E402
from src.streamir.relevance import RelevanceFunction  # noqa: E402
from src.streamir.stream_engine import StreamIR  # noqa: E402

CORE_DATASETS = [
    ("energy_efficiency", 768),
    ("concrete", 1030),
    ("abalone", 4177),
    ("wine_quality", 6497),
    ("cpu_activity", 8192),
    ("air_quality", 8991),
    ("bike_sharing", 17379),
    ("california_housing", 20640),
]
# Card rec7 (2026-08-26). Default runner still uses CORE_DATASETS only.
# delta_ailerons OpenML 803 is classification; ailerons 296 is the IR substitute.
EXPANSION_DATASETS = [
    ("kin8nm", 8192),
    ("ailerons", 13750),
    ("bank8fm", 8192),
    ("ccpp", 9568),
    ("puma32h", 8192),
    ("house_16h", 22784),
    ("diamonds", 53940),
]
DATASETS = CORE_DATASETS
_ALL_DATASETS = CORE_DATASETS + EXPANSION_DATASETS

WINDOW_SIZE = 500
LONG_STREAM_WINDOW = 1000
LONG_STREAM_MIN_N = 10000
RETRAIN_INTERVAL = 50
RELEVANCE_THRESHOLD = 0.5
BATCH_SIZE = 100
DRIFT_MAGNITUDE = 1.0

FAIR_METHODS = ("streamir", "smogn_sw", "smoter_sw")
ABLATION_METHODS = ("streamir_norecency", "streamir_w500")
# Gate controls: recency off, same window/learner/schedule as
# streamir_norecency; only the relevance-refit rule changes.
GATE_METHODS = ("streamir_nogate", "streamir_clockphi")
AMINIAN_METHODS = ("chebyos", "histos")
NATIVE_METHODS = ("hatr",)
ALL_METHODS = (FAIR_METHODS + ABLATION_METHODS + GATE_METHODS
               + AMINIAN_METHODS + NATIVE_METHODS)
STREAMIR_VARIANTS = ("streamir",) + ABLATION_METHODS + GATE_METHODS
_TARGET_GATE = {"streamir_nogate": "off", "streamir_clockphi": "clock"}


def adaptive_window(n_rows):
    """500 on short/medium streams, 1000 once the replay is at least 10k rows."""
    return LONG_STREAM_WINDOW if n_rows >= LONG_STREAM_MIN_N else WINDOW_SIZE


def _xgb(seed):
    import xgboost as xgb

    return xgb.XGBRegressor(
        n_estimators=100, max_depth=6, random_state=seed, verbosity=0)


def build_sw(seed, names):
    out = []
    if "smogn_sw" in names:
        out.append(SMOGNStreamingBaseline(
            _xgb(seed), name="smogn_sw",
            relevance_threshold=RELEVANCE_THRESHOLD,
            window_size=WINDOW_SIZE,
            retrain_interval=RETRAIN_INTERVAL))
    if "smoter_sw" in names:
        out.append(SMOTERStreamingBaseline(
            _xgb(seed), name="smoter_sw",
            relevance_threshold=RELEVANCE_THRESHOLD,
            window_size=WINDOW_SIZE,
            retrain_interval=RETRAIN_INTERVAL))
    return out


class HATRWarm(HATRBaseline):
    """River HATR behind an online standard scaler, warm-started.

    Raw features drive the linear leaf models to divergence on some
    streams, so the features pass through River's incremental scaler,
    the pipeline River documents for this tree.
    """

    def __init__(self, seed=42):
        super().__init__(seed=seed)
        from river import preprocessing
        self._model = preprocessing.StandardScaler() | self._model

    def fit_initial(self, X_train, y_train):
        self.partial_fit(np.asarray(X_train), np.asarray(y_train))

    def stream_update(self, X_b, y_b):
        self.partial_fit(X_b, y_b)

    n_retrains = 0


def build_native(seed, names):
    return [HATRWarm(seed=seed)] if "hatr" in names else []


def build_aminian(seed, names):
    out = []
    if "chebyos" in names:
        out.append(ChebyOSBaseline(
            _xgb(seed), window_size=WINDOW_SIZE,
            retrain_interval=RETRAIN_INTERVAL, seed=seed))
    if "histos" in names:
        out.append(HistOSBaseline(
            _xgb(seed), window_size=WINDOW_SIZE,
            retrain_interval=RETRAIN_INTERVAL, seed=seed))
    return out


def _tracking_metrics(y_true, y_pred, stream_offset, drift_point,
                      rel_pre, rel_post):
    """SERA and rare-region MSE with a relevance that follows the target law.

    Stream positions before the injected change point are scored with a
    relevance fitted on the pre-change targets of the drifted stream; later
    positions with one fitted on the post-change targets.
    """
    split = max(0, min(len(y_true), drift_point - stream_offset))
    parts = [(slice(0, split), rel_pre), (slice(split, len(y_true)), rel_post)]
    sera_sum, se_rare, n_rare = 0.0, 0.0, 0
    for sl, rel in parts:
        yt, yp = y_true[sl], y_pred[sl]
        if yt.size == 0:
            continue
        sera_sum += yt.size * sera(yt, yp, rel)
        mask = rel.get_rare_mask(yt)
        se_rare += float(np.sum((yt[mask] - yp[mask]) ** 2))
        n_rare += int(mask.sum())
    return {
        "sera_track": sera_sum / max(len(y_true), 1),
        "mse_rare_track": se_rare / n_rare if n_rare else float("nan"),
    }


def run_streamir(X_warmup, y_warmup, X_stream, y_stream, rel_fn_eval,
                 true_drift_point, seed, n_rows, variant="streamir",
                 track=None):
    t0 = time.time()
    if variant == "streamir_w500":
        wsize = WINDOW_SIZE
    else:
        wsize = adaptive_window(n_rows)
    if variant == "streamir_norecency" or variant in GATE_METHODS:
        decay = 0.0
        horizon = 0
    else:
        decay = 0.99
        horizon = wsize if n_rows >= LONG_STREAM_MIN_N else 0
    engine = StreamIR(
        base_model="xgboost",
        window_size=wsize,
        drift_method="adwin+ks",
        relevance_threshold=RELEVANCE_THRESHOLD,
        resample_strategy="smogn",
        seed=seed,
        retrain_cooldown=1,
        retrain_interval=RETRAIN_INTERVAL,
        xgb_simple=True,
        recency_decay=decay,
        recency_horizon=horizon,
        target_gate=_TARGET_GATE.get(variant, "ks"),
    )
    engine.fit_initial(X_warmup, y_warmup)
    yt, yp, err = [], [], []
    adwin_ok = True
    for X_b, y_b in create_stream(X_stream, y_stream, batch_size=BATCH_SIZE):
        pred = engine.predict(X_b)
        yt.append(y_b)
        yp.append(pred)
        err.extend(np.abs(y_b - pred).tolist())
        engine.partial_fit(X_b, y_b)
        mapped = engine.drift_manager.last_adwin_input
        if mapped is not None and mapped.size:
            if np.any(mapped < 0.0) or np.any(mapped > 1.0):
                adwin_ok = False
    state = engine.get_state()
    detect_pts = [e["timestamp"] for e in state["drift_history"]]
    metrics = _compute_metrics(
        np.concatenate(yt), np.concatenate(yp), rel_fn_eval, err,
        [true_drift_point], detect_pts)
    # Drift-manager timestamps count stream samples only (warm-up excluded),
    # so the injected change point is re-expressed on that axis.
    shift = true_drift_point - len(y_warmup)
    for key, kinds in (("delay_any", ("concept", "imbalance", "both")),
                       ("delay_target", ("imbalance", "both")),
                       ("delay_residual", ("concept", "both"))):
        pts = [e["timestamp"] for e in state["drift_history"]
               if e["type"] in kinds]
        metrics[key] = adaptation_delay([shift], pts)
    metrics["target_alarms_pre"] = sum(
        1 for e in state["drift_history"]
        if e["type"] in ("imbalance", "both") and e["timestamp"] < shift)
    metrics["shift_stream_pos"] = int(shift)
    if track is not None:
        metrics.update(_tracking_metrics(
            np.concatenate(yt), np.concatenate(yp), *track))
    metrics["n_relevance_fits"] = int(engine.relevance_fn.n_fits)
    metrics["n_retrains"] = int(state["n_retrains"])
    metrics["elapsed_s"] = round(time.time() - t0, 2)
    metrics["adwin_input_in_unit"] = int(adwin_ok)
    return metrics


def run_one_baseline(bl, X_warmup, y_warmup, X_stream, y_stream, rel_fn_eval,
                     true_drift_point, track=None):
    t0 = time.time()
    bl.fit_initial(X_warmup, y_warmup)
    yt, yp, err = [], [], []
    for X_b, y_b in create_stream(X_stream, y_stream, batch_size=BATCH_SIZE):
        pred = bl.predict(X_b)
        yt.append(y_b)
        yp.append(pred)
        err.extend(np.abs(y_b - pred).tolist())
        bl.stream_update(X_b, y_b)
    metrics = _compute_metrics(
        np.concatenate(yt), np.concatenate(yp), rel_fn_eval, err,
        [true_drift_point], [])
    if track is not None:
        metrics.update(_tracking_metrics(
            np.concatenate(yt), np.concatenate(yp), *track))
    metrics["n_retrains"] = int(getattr(bl, "n_retrains", -1))
    metrics["elapsed_s"] = round(time.time() - t0, 2)
    return metrics


def run_config(dataset_name, expected_n, drift_type, seed, methods):
    X_train, X_test, y_train, y_test = load_dataset(
        dataset_name, seed=seed, test_size=0.2)
    X_all = np.vstack([X_train, X_test])
    y_all = np.concatenate([y_train, y_test])
    if abs(X_all.shape[0] - expected_n) > max(1, expected_n // 20):
        raise RuntimeError(
            "row count %d does not match expected %d for %s"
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

    rel_pre = RelevanceFunction(threshold=RELEVANCE_THRESHOLD)
    rel_pre.fit(y_drift[:true_drift_point])
    rel_post = RelevanceFunction(threshold=RELEVANCE_THRESHOLD)
    rel_post.fit(y_drift[true_drift_point:])
    track = (n_warmup, true_drift_point, rel_pre, rel_post)

    out = {}
    for variant in STREAMIR_VARIANTS:
        if variant in methods:
            out[variant] = run_streamir(
                X_warmup, y_warmup, X_stream, y_stream, rel_fn_eval,
                true_drift_point, seed, expected_n, variant=variant,
                track=track)
    for bl in build_sw(seed, methods):
        out[bl.name] = run_one_baseline(
            bl, X_warmup, y_warmup, X_stream, y_stream, rel_fn_eval,
            true_drift_point, track=track)
    for bl in build_aminian(seed, methods) + build_native(seed, methods):
        out[bl.name] = run_one_baseline(
            bl, X_warmup, y_warmup, X_stream, y_stream, rel_fn_eval,
            true_drift_point, track=track)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", default="results_fair")
    ap.add_argument("--output_name", default="experiment_results.csv")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed_offset", type=int, default=0,
                    help="First seed index (seed = 42 + offset + i).")
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument(
        "--expansion", action="store_true",
        help="Run the seven extra datasets (rec7) instead of the SAC-8 default.")
    ap.add_argument("--drift_types", nargs="+", default=["sudden", "gradual"])
    ap.add_argument("--methods", nargs="+", default=list(FAIR_METHODS))
    ap.add_argument("--fresh", action="store_true",
                    help="Do not resume; overwrite the output CSV.")
    ap.add_argument("--backup_preclip", action="store_true",
                    help="Copy existing experiment_results.csv to the "
                         "preclip backup name before writing.")
    args = ap.parse_args()

    unknown = [m for m in args.methods if m not in ALL_METHODS]
    if unknown:
        print("ERROR: unknown methods: %s" % unknown)
        return 1

    if not _HAS_XGBOOST:
        print("ERROR: xgboost is required.")
        return 1

    if args.expansion and args.datasets:
        print("ERROR: pass --expansion or --datasets, not both.")
        return 1
    lookup = dict(_ALL_DATASETS)
    if args.expansion:
        datasets = list(EXPANSION_DATASETS)
    elif args.datasets:
        wanted = [_canonical_dataset_name(n) for n in args.datasets]
        missing = [n for n in wanted if n not in lookup]
        if missing:
            print("ERROR: unknown datasets: %s" % missing)
            return 1
        datasets = [(n, lookup[n]) for n in wanted]
    else:
        datasets = list(CORE_DATASETS)

    os.makedirs(args.output_dir, exist_ok=True)
    csv_path = os.path.join(args.output_dir, args.output_name)
    if args.backup_preclip and os.path.exists(csv_path):
        bak = os.path.join(
            args.output_dir, "experiment_results_preclip_2026-08-23.csv")
        if not os.path.exists(bak):
            shutil.copy2(csv_path, bak)
            print("BACKUP: %s -> %s" % (csv_path, bak))
        else:
            print("BACKUP exists, left untouched: %s" % bak)

    rows = []
    done = set()
    if args.fresh and os.path.exists(csv_path):
        os.remove(csv_path)
        print("FRESH: removed %s" % csv_path)
    elif os.path.exists(csv_path):
        prev = pd.read_csv(csv_path)
        rows = prev.to_dict("records")
        for _, r in prev.iterrows():
            done.add((str(r["dataset"]), str(r["drift_type"]),
                      int(r["seed"]), str(r["method"])))
        print("RESUME: %d rows already recorded" % len(done))

    total = len(datasets) * len(args.drift_types) * args.seeds
    idx = 0
    for ds, expected_n in datasets:
        for drift_type in args.drift_types:
            for si in range(args.seeds):
                seed = 42 + args.seed_offset + si
                idx += 1
                if all((ds, drift_type, seed, m) in done for m in args.methods):
                    continue
                print("[%d/%d] %s | %s | seed=%d methods=%s" % (
                    idx, total, ds, drift_type, seed,
                    ",".join(args.methods)), flush=True)
                try:
                    res = run_config(
                        ds, expected_n, drift_type, seed, args.methods)
                except Exception as exc:  # noqa: BLE001
                    print("   FAILED: %s" % exc, flush=True)
                    raise
                for method, metrics in res.items():
                    row = {"dataset": ds, "drift_type": drift_type,
                           "seed": seed, "method": method, **metrics}
                    rows.append(row)
                    done.add((ds, drift_type, seed, method))
                    print("   %-20s SERA=%.4f MSE_rare=%.4f n_retrain=%s (%.1fs)"
                          % (method, metrics["sera"], metrics["mse_rare"],
                             metrics.get("n_retrains", "?"),
                             metrics["elapsed_s"]), flush=True)
                pd.DataFrame(rows).to_csv(csv_path, index=False)

    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print("DONE: wrote %s (%d rows)" % (csv_path, len(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
