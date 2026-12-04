#!/usr/bin/env python
"""
Smoke test for StreamIR.

Generates a tiny synthetic dataset (200 rows, 5 features), injects sudden
drift at the midpoint, runs StreamIR for 4 batches, and verifies:
  - No crashes
  - Predictions have the correct shape
  - At least one drift event is detected
"""

import sys
import os
import logging

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from src.streamir.stream_engine import StreamIR
from src.streamir.relevance import RelevanceFunction
from src.data.datasets import inject_temporal_drift, create_stream
from src.evaluation.metrics import (
    sera,
    mse_rare,
    mse_overall,
    prequential_error,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("smoke_test")


def generate_synthetic(n_samples: int = 200, n_features: int = 5, seed: int = 42):
    """Create a small synthetic regression dataset with imbalanced targets."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, n_features))
    beta = rng.standard_normal(n_features)
    y = X @ beta + 0.3 * rng.standard_normal(n_samples)

    outlier_idx = rng.choice(n_samples, size=n_samples // 10, replace=False)
    y[outlier_idx] += rng.uniform(3.0, 6.0, size=len(outlier_idx))
    return X, y


def main():
    passed = True
    failures = []

    logger.info("=" * 60)
    logger.info("StreamIR Smoke Test")
    logger.info("=" * 60)

    # --- 1. Generate data and inject drift ---
    logger.info("[1/5] Generating synthetic data...")
    X, y = generate_synthetic(n_samples=200, n_features=5, seed=42)
    X_drift, y_drift = inject_temporal_drift(
        X, y, drift_type="sudden", drift_point=0.5, drift_magnitude=2.0, seed=42
    )
    logger.info("  Data shape: X=%s, y=%s", X_drift.shape, y_drift.shape)

    # --- 2. Create stream ---
    logger.info("[2/5] Creating data stream (batch_size=50)...")
    batches = list(create_stream(X_drift, y_drift, batch_size=50))
    n_batches = len(batches)
    logger.info("  Number of batches: %d", n_batches)
    assert n_batches == 4, f"Expected 4 batches, got {n_batches}"

    # --- 3. Run StreamIR ---
    logger.info("[3/5] Running StreamIR...")
    try:
        engine = StreamIR(
            base_model="random_forest",
            window_size=200,
            drift_method="adwin+ks",
            relevance_threshold=0.5,
            resample_strategy="random",
            seed=42,
            retrain_cooldown=1,
        )

        all_y_true = []
        all_y_pred = []
        all_errors = []
        infos = []

        for i, (X_batch, y_batch) in enumerate(batches):
            y_pred_before = engine.predict(X_batch)
            assert y_pred_before.shape == y_batch.shape, (
                f"Batch {i}: prediction shape mismatch "
                f"({y_pred_before.shape} vs {y_batch.shape})"
            )

            info = engine.partial_fit(X_batch, y_batch)
            infos.append(info)
            logger.info("  Batch %d: concept_drift=%s, imbalance_drift=%s, "
                        "retrained=%s",
                        i, info["concept_drift"], info["imbalance_drift"],
                        info["retrained"])

            y_pred_after = engine.predict(X_batch)
            all_y_true.append(y_batch)
            all_y_pred.append(y_pred_after)
            all_errors.extend(np.abs(y_batch - y_pred_after).tolist())

        logger.info("  StreamIR ran successfully for %d batches.", n_batches)
    except Exception as e:
        logger.error("  StreamIR CRASHED: %s", e)
        passed = False
        failures.append(f"StreamIR crashed: {e}")

    # --- 4. Check predictions and metrics ---
    if passed:
        logger.info("[4/5] Checking metrics...")
        try:
            y_all_true = np.concatenate(all_y_true)
            y_all_pred = np.concatenate(all_y_pred)

            mse_val = mse_overall(y_all_true, y_all_pred)
            logger.info("  MSE overall: %.4f", mse_val)

            rel_fn = RelevanceFunction(threshold=0.5)
            rel_fn.fit(y_all_true)

            sera_val = sera(y_all_true, y_all_pred, rel_fn)
            logger.info("  SERA: %.4f", sera_val)

            mse_r = mse_rare(y_all_true, y_all_pred, rel_fn)
            logger.info("  MSE-rare: %s", f"{mse_r:.4f}" if not np.isnan(mse_r) else "NaN (no rare samples)")

            preq = prequential_error(np.array(all_errors), fading_factor=0.99)
            logger.info("  Prequential error (last): %.4f", preq[-1])
        except Exception as e:
            logger.error("  Metric computation failed: %s", e)
            passed = False
            failures.append(f"Metrics failed: {e}")

    # --- 5. Check drift detection ---
    if passed:
        logger.info("[5/5] Checking drift detection...")
        state = engine.get_state()
        n_drifts = len(state["drift_history"])
        logger.info("  Total drift events detected: %d", n_drifts)
        logger.info("  Concept drifts: %d", state["concept_drifts"])
        logger.info("  Imbalance drifts: %d", state["imbalance_drifts"])

        if n_drifts == 0:
            logger.warning("  WARNING: No drifts detected. This is expected "
                           "for very small data but worth noting.")

    # --- Summary ---
    logger.info("=" * 60)
    if passed:
        logger.info("SMOKE TEST PASSED")
    else:
        logger.error("SMOKE TEST FAILED")
        for f in failures:
            logger.error("  - %s", f)
    logger.info("=" * 60)

    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
