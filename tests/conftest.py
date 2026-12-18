"""Pytest configuration for the AAVAIL test suite.

The whole suite runs with ``AAVAIL_ENV=test`` so that:

* models land in   ``tests/_output/models``  (never ``models/``)
* logs land in      ``tests/_output/logs``    (never ``logs/``)
* the daily cache lives in ``tests/_output/cache``

That is the read/write isolation the capstone rubric asks for: unit tests
exercise the real code paths but can never overwrite production artifacts.
"""

from __future__ import annotations

import os
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "_output"

os.environ["AAVAIL_ENV"] = "test"
os.environ["AAVAIL_TEST_OUTPUT_DIR"] = str(OUT)
os.environ["AAVAIL_CACHE_DIR"] = str(OUT / "cache")
os.environ["AAVAIL_MODEL_DIR"] = str(OUT / "models")
os.environ["AAVAIL_LOG_DIR"] = str(OUT / "logs")
os.environ["AAVAIL_REPORTS_DIR"] = str(OUT / "reports")

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def ts_data():
    """Daily time series for ``all`` and the top-10 countries (cached)."""
    from aavail import ingestion

    return ingestion.fetch_ts(ROOT / "cs-train")


@pytest.fixture(scope="session")
def trained_test_models():
    """Train a small, fast test-mode model set once for the whole session."""
    from aavail import model

    summary = model.model_train(test=True, verbose=False)
    return summary
