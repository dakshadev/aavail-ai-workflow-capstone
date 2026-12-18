"""Model training, loading and prediction for the AAVAIL revenue forecast.

One model is trained per series — ``all`` (all countries combined) plus one
per top-10 revenue country.  Candidate learners are a regularised linear model
(ridge), a random forest and gradient boosting.  Two trivially fitted baselines
(``naive_last_30``, ``seasonal_naive``) live alongside them and are scored with
the same folds so every report can show what machine learning adds over simple
persistence.

Artifacts are dictionary bundles saved with joblib so the metadata (feature
list, validation scores, model family, version) travels with the estimator.
Production files are named ``sl-<series>-<version>.joblib``; test files use
the ``test-sl-`` prefix and, by default, live in ``models_test/``.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from aavail import config
from aavail.errors import FeatureRangeError, ModelNotFoundError, UnknownSeriesError
from aavail.features import default_target_date, engineer_features, features_for_date
from aavail.ingestion import fetch_ts, read_cache_manifest, slugify
from aavail.logging_utils import format_runtime, update_predict_log, update_train_log

CANDIDATE_MODELS = ("ridge", "random_forest", "gradient_boosting")
BASELINE_MODELS = ("naive_last_30", "seasonal_naive")
ALL_MODELS = BASELINE_MODELS + CANDIDATE_MODELS

_MODEL_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}


def _resolve_test(test: bool | None) -> bool:
    return config.is_test_env() if test is None else bool(test)


def _resolve_model_dir(model_dir: str | Path | None) -> Path:
    return Path(model_dir) if model_dir is not None else config.model_dir()


# ---------------------------------------------------------------------------
# estimators and prediction
# ---------------------------------------------------------------------------
def make_estimator(name: str, fast: bool = False):
    """Build an unfitted estimator/pipeline for an ML candidate model."""
    if name == "ridge":
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("ridge", RidgeCV(alphas=(0.1, 1.0, 10.0, 100.0))),
            ]
        )
    if name == "random_forest":
        return RandomForestRegressor(
            n_estimators=40 if fast else 300,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=1,
        )
    if name == "gradient_boosting":
        return GradientBoostingRegressor(
            n_estimators=60 if fast else 350,
            learning_rate=0.05,
            max_depth=2,
            min_samples_leaf=4,
            subsample=0.9,
            random_state=42,
        )
    raise ValueError(f"unknown candidate model {name!r}; expected one of {CANDIDATE_MODELS}")


def baseline_predictions(name: str, X: pd.DataFrame) -> np.ndarray:
    """Predictions of a trivially fitted baseline from the feature matrix."""
    prev_30 = X["prev_30"].to_numpy(dtype=float)
    if name == "naive_last_30":
        return np.maximum(prev_30, 0.0)
    if name == "seasonal_naive":
        prev_year = X["prev_year_30"].to_numpy(dtype=float)
        # fall back to persistence when a year of history is not yet available
        return np.maximum(np.where(prev_year > 0, prev_year, prev_30), 0.0)
    raise ValueError(f"unknown baseline model {name!r}; expected one of {BASELINE_MODELS}")


def predict_from_bundle(bundle: dict[str, Any], X: pd.DataFrame) -> np.ndarray:
    """Predict with a fitted bundle (ML estimator or baseline), floored at 0."""
    features = list(bundle["features"])
    missing = [c for c in features if c not in X.columns]
    if missing:
        raise ValueError(f"feature matrix is missing columns required by the model: {missing}")
    X_model = X[features]
    name = bundle["model_name"]
    if name in BASELINE_MODELS:
        pred = baseline_predictions(name, X_model)
    else:
        pred = np.asarray(bundle["estimator"].predict(X_model), dtype=float).reshape(-1)
    if not np.isfinite(pred).all():
        raise ValueError("model produced a non-finite prediction")
    # revenue cannot be negative; floor predictions at zero
    return np.maximum(pred, 0.0)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | int]:
    """RMSE, MAE, MAPE (%) and total bias (%) for a set of forecasts."""
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    if y_true.size == 0 or y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must be non-empty and the same shape")
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    scale = np.abs(y_true)
    mask = scale > 1e-9
    mape = float(np.mean(np.abs(err[mask]) / scale[mask]) * 100.0) if mask.any() else float("nan")
    total_true = float(np.sum(y_true))
    bias_pct = float((np.sum(y_pred) - total_true) / total_true * 100.0) if abs(total_true) > 1e-9 else float("nan")
    return {"rmse": rmse, "mae": mae, "mape": mape, "bias_pct": bias_pct, "n": int(y_true.size)}


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------
def train_series(
    daily_df: pd.DataFrame,
    series: str = "all",
    model_name: str = "auto",
    test: bool | None = None,
    val_rows: int = 90,
) -> dict[str, Any]:
    """Train the model family for one series and return its artifact bundle.

    A time-ordered holdout (the most recent ``val_rows`` feature rows) scores
    every candidate; ``model_name='auto'`` selects the candidate with the
    lowest holdout RMSE.  The selected learner is then refit on all rows.
    """
    test = _resolve_test(test)
    fast = test
    if model_name not in ("auto", *ALL_MODELS):
        raise ValueError(f"model_name must be 'auto' or one of {ALL_MODELS}")

    X, y, dates = engineer_features(daily_df, training=True)
    if test:
        keep = max(60, int(0.5 * len(X)))
        X = X.iloc[-keep:].reset_index(drop=True)
        y = y[-keep:]
        dates = dates[-keep:]

    n = len(X)
    if n < 20:
        raise ValueError(f"not enough training rows for series '{series}' (got {n}, need >= 20)")

    n_val = min(val_rows, max(5, n // 4))
    n_val = min(n_val, n - 10)  # always keep at least 10 rows for fitting
    fit_idx = np.arange(0, n - n_val)
    val_idx = np.arange(n - n_val, n)

    X_fit, y_fit = X.iloc[fit_idx], y[fit_idx]
    X_val, y_val = X.iloc[val_idx], y[val_idx]

    candidates: dict[str, dict[str, float]] = {}
    for name in CANDIDATE_MODELS:
        estimator = make_estimator(name, fast=fast).fit(X_fit, y_fit)
        pred = np.maximum(np.asarray(estimator.predict(X_val), dtype=float), 0.0)
        candidates[name] = regression_metrics(y_val, pred)

    baseline_holdout = {
        base: regression_metrics(y_val, baseline_predictions(base, X_val))
        for base in BASELINE_MODELS
    }

    if model_name == "auto":
        chosen = min(CANDIDATE_MODELS, key=lambda name: candidates[name]["rmse"])
    else:
        chosen = model_name

    estimator = None
    if chosen in CANDIDATE_MODELS:
        estimator = make_estimator(chosen, fast=fast).fit(X, y)
    # validation score of the chosen family on the holdout rows
    if chosen in candidates:
        validation = dict(candidates[chosen])
    elif chosen in baseline_holdout:
        validation = dict(baseline_holdout[chosen])
    else:  # pragma: no cover - defensive
        validation = {}
    validation["baseline_rmse"] = float(baseline_holdout["naive_last_30"]["rmse"])
    validation["baseline_mape"] = float(baseline_holdout["naive_last_30"]["mape"])

    bundle: dict[str, Any] = {
        "series": series,
        "model_name": chosen,
        "estimator": estimator,
        "features": list(X.columns),
        "horizon_days": config.HORIZON_DAYS,
        "windows": list(config.LOOKBACK_WINDOWS),
        "model_version": config.MODEL_VERSION,
        "version_note": config.MODEL_VERSION_NOTE,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "train_rows": int(n),
        "train_start": str(dates[0]),
        "train_end": str(dates[-1]),
        "validation": validation,
        "candidates": candidates,
        "baseline_holdout": baseline_holdout,
        "target_mean": float(np.mean(y)),
        "target_std": float(np.std(y)),
    }
    return bundle


def model_path(
    series: str,
    test: bool | None = None,
    model_dir: str | Path | None = None,
    version: str | None = None,
) -> Path:
    """Canonical path of a saved model file."""
    test = _resolve_test(test)
    return _resolve_model_dir(model_dir) / config.model_filename(
        series, version or config.MODEL_VERSION, test
    )


def save_model(
    bundle: dict[str, Any],
    test: bool | None = None,
    model_dir: str | Path | None = None,
) -> Path:
    """Persist a model bundle to disk and return its path."""
    path = model_path(bundle["series"], test=test, model_dir=model_dir, version=bundle.get("model_version"))
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)
    return path


def load_model(
    series: str,
    test: bool | None = None,
    model_dir: str | Path | None = None,
    version: str | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Load a saved model bundle, raising a clear error when it is missing."""
    path = model_path(series, test=test, model_dir=model_dir, version=version)
    if not path.exists():
        raise ModelNotFoundError(
            f"no trained model for series '{series}' at {path}; "
            "train first with `python -m aavail.train` or POST /train"
        )
    if use_cache:
        stat = path.stat()
        key = (str(path), stat.st_mtime_ns, stat.st_size)
        cached = _MODEL_CACHE.get(key)
        if cached is not None:
            return cached
    bundle = joblib.load(path)
    if use_cache:
        _MODEL_CACHE[key] = bundle
    return bundle


def available_series(test: bool | None = None, model_dir: str | Path | None = None) -> list[str]:
    """Series ids that currently have a saved model file."""
    test = _resolve_test(test)
    directory = _resolve_model_dir(model_dir)
    if not directory.is_dir():
        return []
    prefix = config.model_prefix(test) + "-"
    found: set[str] = set()
    for path in directory.glob(f"{prefix}*.joblib"):
        stem = path.name[: -len(".joblib")]
        if not stem.startswith(prefix):
            continue
        remainder = stem[len(prefix) :]
        if "-" not in remainder:
            continue
        series, _version = remainder.rsplit("-", 1)
        if series:
            found.add(series)
    return sorted(found)


def _load_selection(selection: dict[str, Any] | None) -> dict[str, str]:
    """Per-series model families from an explicit dict or reports/model_selection.json."""
    if selection is not None:
        return {str(k): str(v) for k, v in selection.items()}
    path = config.reports_dir() / "model_selection.json"
    if not path.exists():
        return {}
    try:
        import json

        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return {}
    best = data.get("per_series_best") or {}
    return {str(k): str(v) for k, v in best.items() if isinstance(v, str)}


def model_train(
    data_dir: str | Path | None = None,
    test: bool | None = None,
    series: list[str] | None = None,
    clean: bool = False,
    model_name: str | None = None,
    selection: dict[str, str] | None = None,
    model_dir: str | Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train and save models for every requested series (default: top-10 + all).

    ``test=True`` subsets the candidate models and training rows so the unit
    tests stay fast, trains only ``all`` and ``united_kingdom``, and writes
    ``test-sl-*.joblib`` artifacts into the test model directory.
    """
    test = _resolve_test(test)
    data_dir = Path(data_dir) if data_dir is not None else config.data_dir()
    target_dir = _resolve_model_dir(model_dir)
    started = time.time()

    ts_data = fetch_ts(data_dir, clean=clean, verbose=verbose)
    chosen_series = list(series) if series is not None else list(ts_data)
    if test and series is None:
        preferred = [s for s in ("all", "united_kingdom") if s in ts_data]
        chosen_series = preferred if len(preferred) == 2 else list(ts_data)[: min(2, len(ts_data))]

    selection_map = _load_selection(selection) if model_name is None else {}

    summary: dict[str, Any] = {}
    for sid in chosen_series:
        if sid not in ts_data:
            raise UnknownSeriesError(sid, available=list(ts_data))
        family = model_name or selection_map.get(sid) or "auto"
        t0 = time.time()
        bundle = train_series(ts_data[sid], series=sid, model_name=family, test=test)
        artifact = save_model(bundle, test=test, model_dir=target_dir)
        runtime = format_runtime(time.time() - t0)

        update_train_log(
            sid,
            (bundle["train_start"], bundle["train_end"]),
            bundle["validation"],
            runtime,
            config.MODEL_VERSION,
            config.MODEL_VERSION_NOTE,
            test=test,
            model=bundle["model_name"],
            extra={"rows": bundle["train_rows"], "artifact": artifact.name},
        )
        summary[sid] = {
            "model": bundle["model_name"],
            "artifact": str(artifact),
            "train_rows": bundle["train_rows"],
            "train_start": bundle["train_start"],
            "train_end": bundle["train_end"],
            "validation": bundle["validation"],
            "candidates": bundle["candidates"],
        }
        if verbose:
            print(
                f"... trained {sid:<18} model={bundle['model_name']:<17} "
                f"rows={bundle['train_rows']:<4} holdout_rmse={bundle['validation']['rmse']:.0f} "
                f"({runtime})"
            )

    return {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_version": config.MODEL_VERSION,
        "version_note": config.MODEL_VERSION_NOTE,
        "test": test,
        "data_dir": str(data_dir),
        "model_dir": str(target_dir),
        "runtime": format_runtime(time.time() - started),
        "series": summary,
    }


# ---------------------------------------------------------------------------
# prediction
# ---------------------------------------------------------------------------
def normalize_series(series: str | None) -> str:
    """Map user input ('United Kingdom', 'all', ...) to a series id."""
    if series is None:
        return "all"
    text = str(series).strip()
    if not text or text.lower() == "all":
        return "all"
    return slugify(text)


def model_predict(
    series: str = "all",
    target_date: str | pd.Timestamp | None = None,
    data_dir: str | Path | None = None,
    test: bool | None = None,
    model_dir: str | Path | None = None,
    ts_data: dict[str, pd.DataFrame] | None = None,
    all_models: dict[str, dict[str, Any]] | None = None,
    log: bool = True,
) -> dict[str, Any]:
    """Predict revenue for the 30-day window starting at ``target_date``.

    ``target_date`` defaults to the first day after the last observed day
    (2019-08-01 with the training data — the first day of the next month).
    """
    test = _resolve_test(test)
    started = time.time()
    sid = normalize_series(series)
    if data_dir is None:
        data_dir = config.data_dir()
    data_dir = Path(data_dir)

    if ts_data is None:
        ts_data = fetch_ts(data_dir)
    if sid not in ts_data:
        raise UnknownSeriesError(sid, available=available_series(test=test, model_dir=model_dir) or list(ts_data))

    daily = ts_data[sid]
    if target_date is None:
        target = default_target_date(daily)
    else:
        try:
            target = pd.Timestamp(target_date).normalize()
        except (ValueError, TypeError) as exc:
            raise FeatureRangeError(f"invalid target date {target_date!r}") from exc
        if pd.isna(target):
            raise FeatureRangeError(f"invalid target date {target_date!r}")

    X_row, _ = features_for_date(daily, target)
    if all_models is not None and sid in all_models:
        bundle = all_models[sid]
    else:
        bundle = load_model(sid, test=test, model_dir=model_dir)

    y_pred = float(predict_from_bundle(bundle, X_row)[0])
    runtime = format_runtime(time.time() - started)

    try:
        display = read_cache_manifest(data_dir).get("series", {}).get(sid, sid)
    except Exception:  # cache manifest unavailable: fall back to the id
        display = "All countries" if sid == "all" else sid.replace("_", " ").title()

    if log:
        update_predict_log(
            sid,
            round(y_pred, 2),
            None,
            str(target.date()),
            runtime,
            bundle["model_version"],
            test=test,
            model=bundle["model_name"],
        )

    return {
        "series": sid,
        "country": display,
        "target_date": str(target.date()),
        "target_month": target.strftime("%Y-%m"),
        "window_days": int(bundle.get("horizon_days", config.HORIZON_DAYS)),
        "prediction": round(y_pred, 2),
        "model": bundle["model_name"],
        "model_version": bundle["model_version"],
        "runtime": runtime,
    }
