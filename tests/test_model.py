"""Unit tests for the model, feature-engineering and ingestion code."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

from aavail import config, features, ingestion, model
from aavail.errors import UnknownSeriesError

ROOT = pathlib.Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "cs-train"
PROD_DIR = ROOT / "cs-production"


# --------------------------------------------------------------------- ingestion
def test_fetch_ts_has_all_and_countries(ts_data):
    assert "all" in ts_data
    assert len(ts_data) >= 2
    frame = ts_data["all"]
    for col in ("date", "revenue", "purchases", "unique_invoices", "unique_streams", "total_views"):
        assert col in frame.columns
    # a gap-free daily series: one row per calendar day
    dates = frame["date"].sort_values().reset_index(drop=True)
    assert (dates.diff().dropna() == np.timedelta64(1, "D")).all()
    assert frame["revenue"].notna().all()


def test_fetch_ts_rejects_missing_directory(tmp_path):
    with pytest.raises(Exception):
        ingestion.fetch_ts(tmp_path / "does-not-exist")


def test_ingestion_cleans_letter_invoice_ids():
    raw = ingestion.fetch_data(TRAIN_DIR)
    # cleaned invoice ids are digits only
    assert raw["invoice"].str.fullmatch(r"\d+").all()
    assert raw["price"].notna().all()


# ---------------------------------------------------------------------- features
def test_engineer_features_shapes(ts_data):
    daily = ts_data["all"]
    X, y, dates = features.engineer_features(daily, training=True)
    assert len(X) == len(y) == len(dates)
    assert len(X) > 50
    assert not X.isna().any().any()
    assert np.isfinite(y).all()
    assert X.columns.tolist() == features.feature_names()


def test_features_for_date_produces_one_row(ts_data):
    daily = ts_data["all"]
    target = features.default_target_date(daily)
    X_row, _ = features.features_for_date(daily, target)
    assert len(X_row) == 1
    assert not X_row.isna().any().any()


# ------------------------------------------------------------------------ model
def test_train_compares_candidates_and_baselines(trained_test_models):
    summary = trained_test_models
    assert summary["test"] is True
    assert "all" in summary["series"]
    entry = summary["series"]["all"]
    assert entry["model"] in model.CANDIDATE_MODELS
    # multiple candidate models were compared, and baselines too
    assert set(entry["candidates"]) == set(model.CANDIDATE_MODELS)
    assert entry["validation"]["baseline_rmse"] > 0
    assert entry["validation"]["rmse"] >= 0


def test_test_models_use_test_prefix_and_separate_dir(trained_test_models):
    model_dir = pathlib.Path(config.model_dir())
    assert model_dir.name == "models" or "models_test" in str(model_dir) or "tests" in str(model_dir)
    files = sorted(model_dir.glob("*.joblib"))
    assert files, "expected trained test artifacts"
    assert all(f.name.startswith("test-sl-") for f in files)


def test_predict_for_all_and_country(trained_test_models):
    all_pred = model.model_predict("all", test=True)
    uk_pred = model.model_predict("united_kingdom", test=True)
    for pred in (all_pred, uk_pred):
        assert pred["prediction"] > 0
        assert pred["target_date"] == "2019-08-01"
        assert pred["model"] in model.CANDIDATE_MODELS
    assert all_pred["series"] == "all"
    assert uk_pred["series"] == "united_kingdom"


def test_predict_accepts_human_country_name(trained_test_models):
    by_name = model.model_predict("United Kingdom", test=True)
    by_slug = model.model_predict("united_kingdom", test=True)
    assert by_name["series"] == by_slug["series"] == "united_kingdom"
    assert by_name["prediction"] == by_slug["prediction"]


def test_predict_explicit_target_date(trained_test_models):
    pred = model.model_predict("all", target_date="2019-07-01", test=True)
    assert pred["target_date"] == "2019-07-01"
    assert pred["target_month"] == "2019-07"


def test_unknown_series_raises(trained_test_models):
    with pytest.raises(UnknownSeriesError):
        model.model_predict("atlantis", test=True)


def test_production_data_is_disjoint_from_training():
    train = ingestion.fetch_ts(TRAIN_DIR)
    prod = ingestion.fetch_ts(PROD_DIR)
    last_train = train["all"]["date"].max()
    first_prod = prod["all"]["date"].min()
    assert last_train < first_prod
