"""Structured JSON-lines logging for training, prediction and monitoring.

Logs are the audit trail the API exposes through ``/logfile``.  Every entry is
one JSON object per line so the files can be tailed, parsed or shipped to a
log collector without a custom reader.

Production and test runs are kept apart on three levels:

* ``AAVAIL_ENV=test`` (or a custom ``AAVAIL_LOG_DIR``) selects a different
  directory — ``logs_test/`` by default;
* the test flag selects a different file — ``<kind>-test.log`` instead of
  ``<kind>-prod.log``;
* tests additionally point ``AAVAIL_LOG_DIR`` at a throwaway directory.

Kinds: ``train``, ``predict``, ``monitor``.
"""

from __future__ import annotations

import json
import math
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from aavail import config

LOG_KINDS = ("train", "predict", "monitor")
_WRITE_LOCK = threading.Lock()


def log_path(kind: str, test: bool = False, log_dir: str | Path | None = None) -> Path:
    """Path of the log file for ``kind`` in the production or test stream."""
    if kind not in LOG_KINDS:
        raise ValueError(f"unknown log kind {kind!r}; expected one of {LOG_KINDS}")
    directory = Path(log_dir) if log_dir is not None else config.log_dir()
    stream = "test" if test else "prod"
    return directory / f"{kind}-{stream}.log"


def format_runtime(seconds: float) -> str:
    """Format a duration as ``HHH:MM:SS`` (hours may exceed 24)."""
    seconds = max(0.0, float(seconds))
    minutes, secs = divmod(seconds, 60)
    hours, minutes = divmod(int(minutes), 60)
    return f"{hours:03d}:{int(minutes):02d}:{int(secs):02d}"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json_safe(value: Any) -> Any:
    """Convert numpy/Path/Timestamp values to plain JSON, rejecting NaN/inf."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("log payload contains a non-finite float")
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "item"):  # numpy scalar
        return _json_safe(value.item())
    if hasattr(value, "isoformat"):  # datetime / Timestamp / date
        return value.isoformat()
    return str(value)


def log_event(
    kind: str,
    payload: dict[str, Any],
    test: bool | None = None,
    log_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Append one structured entry to the log stream and return it."""
    if kind not in LOG_KINDS:
        raise ValueError(f"unknown log kind {kind!r}; expected one of {LOG_KINDS}")
    if test is None:
        test = config.is_test_env()
    if not isinstance(payload, dict):
        raise TypeError("log payload must be a dict")

    entry = {
        "timestamp": _utc_now(),
        "level": "INFO",
        "kind": kind,
        "test": bool(test),
    }
    entry.update(_json_safe(payload))

    path = log_path(kind, test=test, log_dir=log_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(entry, allow_nan=False, default=str)
    with _WRITE_LOCK:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
    return entry


def update_train_log(
    series: str,
    date_range: tuple[str, str],
    metrics: dict[str, Any],
    runtime: str,
    model_version: str,
    version_note: str,
    test: bool | None = None,
    model: str | None = None,
    extra: dict[str, Any] | None = None,
    log_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Record a model-training event."""
    payload: dict[str, Any] = {
        "series": series,
        "dates": [str(date_range[0]), str(date_range[1])],
        "metrics": dict(metrics),
        "runtime": runtime,
        "model_version": str(model_version),
        "version_note": version_note,
    }
    if model is not None:
        payload["model"] = model
    if extra:
        payload.update(extra)
    return log_event("train", payload, test=test, log_dir=log_dir)


def update_predict_log(
    series: str,
    y_pred: float | list[float],
    y_proba: Any,
    target_date: str,
    runtime: str,
    model_version: str,
    test: bool | None = None,
    model: str | None = None,
    extra: dict[str, Any] | None = None,
    log_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Record a prediction event."""
    payload: dict[str, Any] = {
        "series": series,
        "target_date": str(target_date),
        "y_pred": y_pred,
        "y_proba": y_proba,
        "runtime": runtime,
        "model_version": str(model_version),
    }
    if model is not None:
        payload["model"] = model
    if extra:
        payload.update(extra)
    return log_event("predict", payload, test=test, log_dir=log_dir)


def update_monitor_log(
    status: str,
    metrics: dict[str, Any],
    runtime: str,
    model_version: str,
    test: bool | None = None,
    period: tuple[str, str] | None = None,
    extra: dict[str, Any] | None = None,
    log_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Record a performance-monitoring run."""
    payload: dict[str, Any] = {
        "status": str(status),
        "metrics": dict(metrics),
        "runtime": runtime,
        "model_version": str(model_version),
    }
    if period is not None:
        payload["period"] = [str(period[0]), str(period[1])]
    if extra:
        payload.update(extra)
    return log_event("monitor", payload, test=test, log_dir=log_dir)


def read_log(
    kind: str = "predict",
    test: bool | None = None,
    limit: int | None = 50,
    log_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return the most recent ``limit`` entries of a log stream (oldest first).

    A missing log file is treated as an empty stream.  Malformed lines are
    skipped so a single corrupt write cannot take down the ``/logfile``
    endpoint.
    """
    if kind not in LOG_KINDS:
        raise ValueError(f"unknown log kind {kind!r}; expected one of {LOG_KINDS}")
    if test is None:
        test = config.is_test_env()
    if limit is not None and (not isinstance(limit, int) or limit < 1):
        raise ValueError("limit must be a positive integer or None")
    path = log_path(kind, test=test, log_dir=log_dir)
    if not path.exists():
        return []

    entries: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                entries.append(parsed)
    if limit is not None:
        entries = entries[-limit:]
    return entries


def log_size(kind: str, test: bool | None = None, log_dir: str | Path | None = None) -> int:
    """Number of entries currently stored for a log stream."""
    return len(read_log(kind, test=test, limit=None, log_dir=log_dir))
