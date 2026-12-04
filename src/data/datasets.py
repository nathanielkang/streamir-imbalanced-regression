"""
Dataset loading, temporal drift injection, and streaming utilities.

Supports standard imbalanced regression benchmarks from scikit-learn and
OpenML, plus synthetic drift injection for controlled experiments.
"""

import logging
import os
from typing import Generator, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing, fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)

_OPENML_IDS = {
    "abalone": 183,
    "bike_sharing": 42712,
    "wine_quality": 287,
    "cpu_activity": 197,
    "energy_efficiency": 1472,
    "concrete": 44959,
    # Expansion roster (card rec7, 2026-08-26). delta_ailerons OpenML 803 is
    # binaryClass — not usable for SERA; ailerons 296 is the IR regression set.
    "kin8nm": 189,
    "ailerons": 296,
    "bank8fm": 572,
    "house_16h": 574,
    "puma32h": 308,
    "diamonds": 42225,
}

_NAME_ALIASES = {
    "bank8fm": "bank8fm",
    "house_16h": "house_16h",
    "house16h": "house_16h",
    "puma32h": "puma32h",
    "combined_cycle": "ccpp",
    "power_plant": "ccpp",
    "ccpp": "ccpp",
}


def load_dataset(
    name: str,
    data_dir: Optional[str] = None,
    seed: int = 42,
    test_size: float = 0.2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load a regression dataset and return train/test splits.

    Parameters
    ----------
    name : str
        Dataset slug. Core SAC-8 plus expansion: kin8nm, ailerons,
        bank8fm, house_16h, ccpp, diamonds, puma32h.
    data_dir : str or None
        Directory for caching downloaded data.
    seed : int
        Random seed for the train/test split.
    test_size : float
        Fraction of data held out for testing.

    Returns
    -------
    X_train, X_test, y_train, y_test : np.ndarray
    """
    name = _canonical_dataset_name(name)
    logger.info("Loading dataset: %s", name)

    if name == "california_housing":
        data = fetch_california_housing()
        X, y = data.data, data.target
    elif name == "air_quality":
        X, y = _load_air_quality_uci()
    elif name == "ccpp":
        X, y = _load_ccpp_uci()
    elif name in _OPENML_IDS:
        X, y = _load_openml(name, data_dir)
    else:
        raise ValueError(
            f"Unknown dataset: {name!r}. "
            f"Supported: {', '.join(get_available_datasets())}"
        )

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).ravel()

    nan_mask = np.isnan(X).any(axis=1) | np.isnan(y)
    if nan_mask.any():
        X = X[~nan_mask]
        y = y[~nan_mask]
        logger.info("Dropped %d rows with NaN values.", int(nan_mask.sum()))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed,
    )
    logger.info("Dataset %s: train=%d, test=%d, features=%d",
                name, X_train.shape[0], X_test.shape[0], X_train.shape[1])
    return X_train, X_test, y_train, y_test


def _load_openml(
    name: str, data_dir: Optional[str] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Fetch a dataset from OpenML by its registered ID."""
    did = _OPENML_IDS[name]
    try:
        data = fetch_openml(data_id=did, as_frame=True, parser="auto")
        df = data.data
        y = data.target

        if isinstance(df, pd.DataFrame):
            df = df.copy()
            for col in df.columns:
                if df[col].dtype == object or isinstance(
                    df[col].dtype, pd.CategoricalDtype
                ):
                    le = LabelEncoder()
                    df[col] = le.fit_transform(df[col].astype(str))
            X = df.values.astype(np.float64)
        else:
            X = np.asarray(df, dtype=np.float64)

        if isinstance(y, pd.Series):
            try:
                y = pd.to_numeric(y, errors="raise").values.astype(np.float64)
            except (ValueError, TypeError):
                le = LabelEncoder()
                y = le.fit_transform(y.astype(str)).astype(np.float64)
        else:
            y = np.asarray(y, dtype=np.float64)

        return X, y

    except Exception as e:
        raise RuntimeError(
            f"OpenML fetch failed for {name} (id={did}): {e}. "
            "Refusing synthetic fallback (would be reported as a real stream)."
        ) from e


def _load_air_quality_uci() -> Tuple[np.ndarray, np.ndarray]:
    """Load UCI Air Quality dataset (ID 360) with target = C6H6(GT) benzene."""
    try:
        from ucimlrepo import fetch_ucirepo
        repo = fetch_ucirepo(id=360)
        df = repo.data.features.copy()

        y = df["C6H6(GT)"].astype(float).values

        drop_cols = [c for c in df.columns
                     if "date" in c.lower() or "time" in c.lower()
                     or c == "C6H6(GT)"]
        df = df.drop(columns=drop_cols, errors="ignore")

        # NMHC(GT) is >90 % missing; drop it
        if "NMHC(GT)" in df.columns:
            df = df.drop(columns=["NMHC(GT)"])

        df = df.replace(-200, np.nan).replace(-200.0, np.nan)

        # Filter rows where target is the missing sentinel
        valid = y != -200
        df = df[valid]
        y = y[valid]

        # Median-impute remaining NaN so downstream NaN filter keeps all rows
        X = df.values.astype(np.float64)
        col_medians = np.nanmedian(X, axis=0)
        nan_idx = np.where(np.isnan(X))
        X[nan_idx] = np.take(col_medians, nan_idx[1])

        return X, y
    except Exception as e:
        raise RuntimeError(
            f"UCI Air Quality fetch failed: {e}. Refusing synthetic fallback."
        ) from e


def _load_ccpp_uci() -> Tuple[np.ndarray, np.ndarray]:
    """UCI Combined Cycle Power Plant (ID 294); target = net hourly energy PE."""
    from ucimlrepo import fetch_ucirepo

    repo = fetch_ucirepo(id=294)
    X = repo.data.features.copy()
    y = repo.data.targets["PE"].astype(float).values
    if isinstance(X, pd.DataFrame):
        X = X.values.astype(np.float64)
    else:
        X = np.asarray(X, dtype=np.float64)
    return X, y


def _synthetic_fallback(
    name: str, n_samples: int = 2000, n_features: int = 8
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic regression dataset as a fallback."""
    rng = np.random.default_rng(hash(name) % (2**31))
    X = rng.standard_normal((n_samples, n_features))

    beta = rng.standard_normal(n_features)
    y = X @ beta + 0.5 * rng.standard_normal(n_samples)

    outlier_idx = rng.choice(n_samples, size=n_samples // 10, replace=False)
    y[outlier_idx] += rng.uniform(3.0, 6.0, size=len(outlier_idx)) * np.sign(
        rng.standard_normal(len(outlier_idx))
    )

    logger.info("Synthetic fallback for %s: %d samples, %d features",
                name, n_samples, n_features)
    return X, y


# ---------------------------------------------------------------------------
# Temporal drift injection
# ---------------------------------------------------------------------------

def inject_temporal_drift(
    X: np.ndarray,
    y: np.ndarray,
    drift_type: str = "gradual",
    drift_point: float = 0.5,
    drift_magnitude: float = 1.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Inject synthetic concept / distribution drift into data.

    The data is first shuffled then treated as a temporal stream.
    After the drift_point, the target distribution is shifted.

    Parameters
    ----------
    X : np.ndarray, shape (n, d)
    y : np.ndarray, shape (n,)
    drift_type : str
        One of 'sudden', 'gradual', 'incremental', 'reoccurring'.
    drift_point : float
        Fraction of the stream at which drift begins (0-1).
    drift_magnitude : float
        Strength of the drift (multiplicative factor on the shift).
    seed : int
        Random seed.

    Returns
    -------
    X_out, y_out : np.ndarray
        Temporally ordered arrays with drift injected.
    """
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    perm = rng.permutation(n)
    X = X[perm].copy()
    y = y[perm].copy()

    dp = int(n * drift_point)
    y_std = max(float(np.std(y)), 1e-8)
    shift = drift_magnitude * y_std

    drift_type = drift_type.lower().strip()

    if drift_type == "sudden":
        y[dp:] += shift

    elif drift_type == "gradual":
        n_trans = min(n - dp, max(n // 5, 50))
        blend = np.linspace(0.0, 1.0, n_trans)
        y[dp: dp + n_trans] += blend * shift
        y[dp + n_trans:] += shift

    elif drift_type == "incremental":
        n_after = n - dp
        if n_after > 0:
            increments = np.linspace(0.0, shift, n_after)
            y[dp:] += increments

    elif drift_type == "reoccurring":
        quarter = max(n // 4, 10)
        y[dp: dp + quarter] += shift
        end = min(dp + 3 * quarter, n)
        y[dp + 2 * quarter: end] += shift

    else:
        raise ValueError(f"Unknown drift_type: {drift_type!r}")

    logger.info("Injected %s drift at %.0f%% (magnitude=%.2f, shift=%.4f)",
                drift_type, drift_point * 100, drift_magnitude, shift)
    return X, y


# ---------------------------------------------------------------------------
# Streaming generator
# ---------------------------------------------------------------------------

def create_stream(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int = 100,
) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
    """Yield (X_batch, y_batch) sequentially from the data.

    Parameters
    ----------
    X : np.ndarray, shape (n, d)
    y : np.ndarray, shape (n,)
    batch_size : int
        Number of samples per batch.

    Yields
    ------
    X_batch, y_batch
    """
    n = X.shape[0]
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        yield X[start:end], y[start:end]


def _canonical_dataset_name(name: str) -> str:
    raw = name.strip()
    key = raw.lower().replace("-", "_")
    if key in ("delta_ailerons", "deltaailerons"):
        raise ValueError(
            "delta_ailerons (OpenML 803) is a binary classification dump "
            "(target=binaryClass). Use ailerons (OpenML 296, target=goal)."
        )
    if key in _NAME_ALIASES:
        return _NAME_ALIASES[key]
    return key


def get_available_datasets() -> List[str]:
    """Return the list of supported dataset names."""
    extra = ["california_housing", "air_quality", "ccpp"]
    return extra + list(_OPENML_IDS.keys())
