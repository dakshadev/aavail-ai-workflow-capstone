#!/usr/bin/env python3
"""Generate the capstone report figures and metrics (EDA, modelling, monitoring).

Run from the repository root:

    python scripts/generate_reports.py

Outputs (all under ``reports/`` unless ``AAVAIL_REPORTS_DIR`` is set):

* ``eda_monthly_revenue.png``        — monthly revenue across the training months
* ``eda_top_countries.png``          — top-10 countries by total revenue
* ``eda_daily_revenue.png``          — daily revenue with 30-day rolling mean
* ``model_comparison.png``           — holdout RMSE of baselines vs candidate models
* ``baseline_comparison.png``        — holdout actual vs chosen model vs naive baseline
* ``monitoring_actual_vs_predicted.png`` — 30-day revenue forecast vs actual (Aug–Nov 2019)
* ``metrics.json``                   — machine-readable summary of every number above
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aavail import config, features, ingestion, model  # noqa: E402

REPORTS = config.reports_dir()
REPORTS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"figure.autolayout": True, "axes.grid": True, "grid.alpha": 0.3})


def _save(fig, name: str) -> None:
    fig.tight_layout()
    out = REPORTS / name
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print("saved", out)


def main() -> dict:
    metrics: dict = {}

    # ---------------------------------------------------------------- data
    train_ts = ingestion.fetch_ts(ROOT / "cs-train")
    prod_ts = ingestion.fetch_ts(ROOT / "cs-production")
    daily = train_ts["all"]
    raw = ingestion.fetch_data(ROOT / "cs-train")

    # ---------------------------------------------------------------- EDA #1
    monthly = daily.groupby("year_month")["revenue"].sum().reset_index()
    monthly["month"] = pd.to_datetime(monthly["year_month"] + "-01")
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(monthly["month"], monthly["revenue"], marker="o", linewidth=2)
    ax.set_title("AAVAIL monthly revenue — all countries (training data, 2017-11 → 2019-07)")
    ax.set_xlabel("month")
    ax.set_ylabel("revenue")
    _save(fig, "eda_monthly_revenue.png")

    # ---------------------------------------------------------------- EDA #2
    top = ingestion.top_countries(raw, config.TOP_N_COUNTRIES)
    totals = raw.groupby("country")["price"].sum().reindex(top)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(list(totals.index[::-1]), totals.values[::-1])
    ax.set_title("Top-10 countries by total revenue (training data)")
    ax.set_xlabel("total revenue")
    _save(fig, "eda_top_countries.png")

    # ---------------------------------------------------------------- EDA #3
    dl = daily.copy()
    dl["date"] = pd.to_datetime(dl["date"])
    dl["rolling30"] = dl["revenue"].rolling(30, min_periods=1).mean()
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(dl["date"], dl["revenue"], alpha=0.35, label="daily revenue")
    ax.plot(dl["date"], dl["rolling30"], linewidth=2, label="30-day rolling mean")
    ax.set_title("Daily revenue — all countries (training data)")
    ax.set_ylabel("revenue")
    ax.legend()
    _save(fig, "eda_daily_revenue.png")

    metrics["eda"] = {
        "training_days": int(len(daily)),
        "training_months": int(len(monthly)),
        "total_revenue": round(float(daily["revenue"].sum()), 2),
        "top_country": str(totals.index[0]),
        "top_country_revenue": round(float(totals.iloc[0]), 2),
        "top_countries": [str(c) for c in totals.index],
    }

    # -------------------------------------------------- model comparison
    bundle = model.train_series(daily, series="all", model_name="auto", test=False)
    chosen = bundle["model_name"]
    cand = bundle["candidates"]
    base_holdout = bundle["baseline_holdout"]

    labels = ["naive_last_30", "seasonal_naive", *model.CANDIDATE_MODELS]
    rmse = [base_holdout["naive_last_30"]["rmse"], base_holdout["seasonal_naive"]["rmse"]]
    rmse += [cand[name]["rmse"] for name in model.CANDIDATE_MODELS]
    colors = ["#9e9e9e", "#bdbdbd"] + ["#1f77b4"] * len(model.CANDIDATE_MODELS)
    colors[2 + model.CANDIDATE_MODELS.index(chosen)] = "#2ca02c"

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(labels, rmse, color=colors)
    ax.set_title("Holdout RMSE — baselines vs candidate models (all countries)")
    ax.set_ylabel("RMSE (holdout)")
    ax.tick_params(axis="x", rotation=20)
    _save(fig, "model_comparison.png")

    metrics["model_comparison"] = {
        "chosen_model": chosen,
        "chosen_validation": bundle["validation"],
        "candidates": cand,
        "baselines": base_holdout,
        "train_rows": bundle["train_rows"],
        "train_start": bundle["train_start"],
        "train_end": bundle["train_end"],
    }

    # ------------------------------------------- baseline comparison chart
    X, y, dates = features.engineer_features(daily, training=True)
    n = len(X)
    n_val = min(90, max(5, n // 4))
    n_val = min(n_val, n - 10)
    X_fit, y_fit = X.iloc[: n - n_val], y[: n - n_val]
    X_val, y_val = X.iloc[n - n_val :], y[n - n_val :]
    val_dates = pd.to_datetime(pd.Series(dates[n - n_val :]))

    est = model.make_estimator(chosen, fast=False).fit(X_fit, y_fit)
    pred_model = np.maximum(np.asarray(est.predict(X_val), dtype=float), 0.0)
    pred_base = model.baseline_predictions("naive_last_30", X_val)

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(val_dates, y_val, label="actual 30-day revenue", linewidth=2)
    ax.plot(val_dates, pred_model, label=f"model ({chosen}) forecast", linewidth=2)
    ax.plot(val_dates, pred_base, label="baseline (naive last 30d)", linestyle="--")
    ax.set_title("Model vs baseline on the holdout window (all countries)")
    ax.set_ylabel("30-day revenue")
    ax.legend()
    _save(fig, "baseline_comparison.png")

    metrics["baseline_comparison"] = {
        "holdout_rows": int(n_val),
        "model_rmse": round(float(np.sqrt(np.mean((pred_model - y_val) ** 2))), 2),
        "baseline_rmse": round(float(np.sqrt(np.mean((pred_base - y_val) ** 2))), 2),
    }

    # -------------------------------------------------------- monitoring
    combined = ingestion.combine_ts(train_ts, prod_ts)
    combined_all = combined["all"]
    combined_all["date"] = pd.to_datetime(combined_all["date"])

    months = pd.date_range("2019-08-01", periods=4, freq="MS")
    rows = []
    for start in months:
        end = start + pd.Timedelta(days=29)
        window = combined_all[(combined_all["date"] >= start) & (combined_all["date"] <= end)]
        if len(window) < 30:
            continue
        actual = float(window["revenue"].sum())
        X_row, _ = features.features_for_date(combined_all, start)
        predicted = float(model.predict_from_bundle(bundle, X_row)[0])
        rows.append(
            {
                "target_month": start.strftime("%Y-%m"),
                "actual": round(actual, 2),
                "predicted": round(predicted, 2),
                "ape_pct": round(abs(predicted - actual) / actual * 100, 2),
            }
        )

    if rows:
        md = pd.DataFrame(rows)
        x = np.arange(len(md))
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.bar(x - 0.2, md["actual"], width=0.4, label="actual")
        ax.bar(x + 0.2, md["predicted"], width=0.4, label="forecast")
        ax.set_xticks(x)
        ax.set_xticklabels(md["target_month"])
        ax.set_title("Post-production monitoring — 30-day revenue forecast vs actual (all countries)")
        ax.set_ylabel("30-day revenue")
        ax.legend()
        _save(fig, "monitoring_actual_vs_predicted.png")
        metrics["monitoring"] = {
            "months": rows,
            "mean_ape_pct": round(float(md["ape_pct"].mean()), 2),
            "status": (
                "ok"
                if float(md["ape_pct"].mean()) < config.MONITOR_WARN_MAPE
                else "warn"
                if float(md["ape_pct"].mean()) < config.MONITOR_DRIFT_MAPE
                else "drift"
            ),
        }

    with open(REPORTS / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, default=str)
    print("saved", REPORTS / "metrics.json")
    print(json.dumps(metrics.get("monitoring", {}), indent=2, default=str)[:800])
    return metrics


if __name__ == "__main__":
    main()
