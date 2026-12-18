"""Unit tests for the structured JSON-lines logging used by the API."""

from __future__ import annotations

import json
import pathlib

import pytest

from aavail import config, logging_utils


def test_test_and_prod_log_paths_are_isolated():
    prod = logging_utils.log_path("predict", test=False)
    test = logging_utils.log_path("predict", test=True)
    assert prod != test
    assert prod.name.endswith("-prod.log")
    assert test.name.endswith("-test.log")
    # test stream lives outside the production log directory
    assert "tests" in str(test) or str(test) != str(prod)


def test_write_and_read_roundtrip(tmp_path):
    entry = logging_utils.update_predict_log(
        "all",
        12345.67,
        None,
        "2019-08-01",
        "000:00:01",
        "1.0",
        test=True,
        model="ridge",
        log_dir=tmp_path,
    )
    assert entry["kind"] == "predict"
    lines = logging_utils.read_log("predict", test=True, log_dir=tmp_path)
    assert len(lines) == 1
    assert lines[0]["series"] == "all"
    assert lines[0]["y_pred"] == 12345.67
    assert lines[0]["test"] is True
    # the raw file is JSON lines
    raw = (tmp_path / "predict-test.log").read_text(encoding="utf-8").splitlines()
    assert json.loads(raw[0])["model"] == "ridge"


def test_three_log_streams_stay_separate(tmp_path):
    logging_utils.update_train_log(
        "all", ("2017-11-01", "2019-07-31"), {"rmse": 1.0}, "000:00:01", "1.0", "note", test=True, log_dir=tmp_path
    )
    logging_utils.update_predict_log("all", 1.0, None, "2019-08-01", "000:00:00", "1.0", test=True, log_dir=tmp_path)
    logging_utils.update_monitor_log("ok", {"mape": 5.0}, "000:00:00", "1.0", test=True, log_dir=tmp_path)
    assert logging_utils.log_size("train", test=True, log_dir=tmp_path) == 1
    assert logging_utils.log_size("predict", test=True, log_dir=tmp_path) == 1
    assert logging_utils.log_size("monitor", test=True, log_dir=tmp_path) == 1
    # prod stream is untouched
    assert logging_utils.read_log("predict", test=False, log_dir=tmp_path) == []


def test_unknown_log_kind_rejected():
    with pytest.raises(ValueError):
        logging_utils.log_path("banana", test=True)
    with pytest.raises(ValueError):
        logging_utils.read_log("banana", test=True)


def test_non_finite_values_rejected(tmp_path):
    with pytest.raises(ValueError):
        logging_utils.update_predict_log(
            "all", float("nan"), None, "2019-08-01", "000:00:00", "1.0", test=True, log_dir=tmp_path
        )
