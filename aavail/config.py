"""Central configuration, overridable through environment variables.

Every path is resolved lazily (a function, not a module constant) so a test
process can point the package at disposable ``models_test``/``logs_test``
directories by setting ``AAVAIL_ENV=test`` (or the individual ``AAVAIL_*_DIR``
variables) after this module has been imported.

Environment variables
---------------------
AAVAIL_ENV                       "prod" (default) or "test"
AAVAIL_DATA_DIR                  invoice JSON directory for training (default: cs-train/)
AAVAIL_PRODUCTION_DATA_DIR       invoice JSON directory for monitoring (default: cs-production/)
AAVAIL_CACHE_DIR                 daily CSV cache root (default: data/cache/)
AAVAIL_MODEL_DIR                 model artifacts (default: models/, or models_test/ when env=test)
AAVAIL_LOG_DIR                   JSON-line logs (default: logs/, or logs_test/ when env=test)
AAVAIL_REPORTS_DIR               generated reports and figures (default: reports/)
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

MODEL_VERSION = "1.0"
MODEL_VERSION_NOTE = "AAVAIL 30-day-ahead monthly revenue forecaster"
TOP_N_COUNTRIES = 10
HORIZON_DAYS = 30
MIN_HISTORY_DAYS = 90
LOOKBACK_WINDOWS = (7, 14, 30, 60, 90)

# Monitoring thresholds (percent error on the all-countries forecast)
MONITOR_WARN_MAPE = 20.0
MONITOR_DRIFT_MAPE = 30.0


def is_test_env() -> bool:
    """True when running the isolated test configuration."""
    return os.environ.get("AAVAIL_ENV", "prod").lower() == "test"


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else Path(default)


def data_dir() -> Path:
    """Directory with the training invoice JSON files."""
    return _env_path("AAVAIL_DATA_DIR", REPO_ROOT / "cs-train")


def production_data_dir() -> Path:
    """Directory with the post-training (production) invoice JSON files."""
    return _env_path("AAVAIL_PRODUCTION_DATA_DIR", REPO_ROOT / "cs-production")


def cache_dir() -> Path:
    """Root for cached daily time-series CSVs."""
    return _env_path("AAVAIL_CACHE_DIR", REPO_ROOT / "data" / "cache")


def model_dir() -> Path:
    """Model directory; ``AAVAIL_ENV=test`` defaults to a separate models_test/."""
    if is_test_env() and not os.environ.get("AAVAIL_MODEL_DIR"):
        return REPO_ROOT / "models_test"
    return _env_path("AAVAIL_MODEL_DIR", REPO_ROOT / "models")


def log_dir() -> Path:
    """Log directory; ``AAVAIL_ENV=test`` defaults to a separate logs_test/."""
    if is_test_env() and not os.environ.get("AAVAIL_LOG_DIR"):
        return REPO_ROOT / "logs_test"
    return _env_path("AAVAIL_LOG_DIR", REPO_ROOT / "logs")


def reports_dir() -> Path:
    """Directory for generated reports, metrics and figures."""
    return _env_path("AAVAIL_REPORTS_DIR", REPO_ROOT / "reports")


def test_output_dir() -> Path:
    """Disposable output directory used by the test suite."""
    return _env_path("AAVAIL_TEST_OUTPUT_DIR", REPO_ROOT / "tests" / "_output")


def model_prefix(test: bool) -> str:
    """Filename prefix for saved models: ``sl`` (production) or ``test-sl``."""
    return "test-sl" if test else "sl"


def model_filename(series: str, version: str = MODEL_VERSION, test: bool = False) -> str:
    """Canonical model filename for a series, e.g. ``sl-all-1_0.joblib``."""
    clean_version = str(version).replace(".", "_")
    return f"{model_prefix(test)}-{series}-{clean_version}.joblib"
