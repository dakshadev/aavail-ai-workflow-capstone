"""Data ingestion: monthly invoice JSON -> tidy daily time series.

The monthly exports are not uniform: column names switch between camelCase
(``StreamID``, ``TimesViewed``) and snake_case (``stream_id``, ``times_viewed``)
and the revenue column is sometimes called ``total_price``.  Invoice numbers
occasionally contain letters and should be reduced to digits so the same
invoice can be matched across rows.  Everything here is vectorised; the raw
training export (815k rows) aggregates in a couple of seconds.

Entry points
------------
``fetch_data(data_dir)``      raw, validated invoice rows for all files
``aggregate_daily(df, ...)``  daily revenue/invoice/view series for one scope
``fetch_ts(data_dir)``        dict of daily series for 'all' + top-10 countries
``python -m aavail.ingestion`` CLI wrapper that (re)builds the CSV cache
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from aavail import config
from aavail.errors import DataSourceError

#: canonical raw column order after normalisation
RAW_COLUMNS = [
    "country",
    "customer_id",
    "invoice",
    "price",
    "stream_id",
    "times_viewed",
    "year",
    "month",
    "day",
]

#: lower-cased / stripped source names mapped onto the canonical schema
_ALIASES = {
    "streamid": "stream_id",
    "stream_id": "stream_id",
    "timesviewed": "times_viewed",
    "times_viewed": "times_viewed",
    "total_price": "price",
    "totalprice": "price",
    "price": "price",
    "customerid": "customer_id",
    "customer_id": "customer_id",
    "country": "country",
    "invoice": "invoice",
    "year": "year",
    "month": "month",
    "day": "day",
}

DAILY_COLUMNS = [
    "date",
    "purchases",
    "unique_invoices",
    "unique_streams",
    "total_views",
    "year_month",
    "revenue",
]


def slugify(name: str) -> str:
    """Normalise a country name to a URL/model-friendly identifier."""
    slug = re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")
    if not slug:
        raise ValueError(f"cannot build a series id from {name!r}")
    return slug


def list_invoice_files(data_dir: str | Path) -> list[Path]:
    """Return the sorted JSON invoice files in ``data_dir`` with validation."""
    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise DataSourceError(f"invoice data directory does not exist: {data_dir}")
    files = sorted(
        p for p in data_dir.iterdir() if p.is_file() and p.suffix.lower() == ".json"
    )
    if not files:
        raise DataSourceError(f"no JSON invoice files found in: {data_dir}")
    return files


def normalise_columns(df: pd.DataFrame, source: str = "") -> pd.DataFrame:
    """Rename known column variants to the canonical schema and validate them."""
    renamed = {}
    for col in df.columns:
        key = str(col).strip()
        target = _ALIASES.get(key.lower().replace(" ", ""))
        if target is not None:
            renamed[col] = target
    out = df.rename(columns=renamed)

    # duplicates could appear if e.g. both 'price' and 'total_price' existed
    if out.columns.duplicated().any():
        dupes = sorted(set(out.columns[out.columns.duplicated()]))
        raise DataSourceError(f"duplicate columns after normalisation: {dupes} ({source})")

    missing = [c for c in RAW_COLUMNS if c not in out.columns]
    if missing:
        raise DataSourceError(
            f"missing required column(s) {missing} in {source or 'input'}; "
            f"found {list(df.columns)}"
        )
    return out[RAW_COLUMNS].copy()


def read_invoice_file(path: str | Path) -> pd.DataFrame:
    """Read one monthly invoice JSON file into the canonical column schema."""
    path = Path(path)
    try:
        with open(path, encoding="utf-8") as handle:
            records = json.load(handle)
    except json.JSONDecodeError as exc:
        raise DataSourceError(f"invalid JSON in {path.name}: {exc}") from exc
    if not isinstance(records, list) or not records:
        raise DataSourceError(f"{path.name} does not contain a non-empty list of invoices")
    return normalise_columns(pd.DataFrame(records), source=path.name)


def fetch_data(data_dir: str | Path) -> pd.DataFrame:
    """Load and validate every monthly invoice file in ``data_dir``.

    Returns a DataFrame sorted by invoice date with the raw columns plus
    ``invoice_date``.  Invoice ids are reduced to digits and price/views are
    coerced to numeric.  Raises :class:`DataSourceError` for missing folders,
    unreadable files, schema mismatches or unparseable dates.
    """
    files = list_invoice_files(data_dir)
    frames = [read_invoice_file(path) for path in files]
    df = pd.concat(frames, ignore_index=True)

    # invoice ids: strip letters/punctuation, keep digits only
    original_invoice = df["invoice"].astype(str)
    invoice = original_invoice.str.replace(r"\D+", "", regex=True)
    if (invoice == "").any():
        bad = int((invoice == "").sum())
        raise DataSourceError(f"{bad} invoice id(s) contain no digits and cannot be cleaned")
    df["invoice"] = invoice

    df["country"] = df["country"].astype(str).str.strip()
    if (df["country"] == "").any() or df["country"].str.lower().eq("nan").any():
        raise DataSourceError("rows with missing country found")

    df["stream_id"] = df["stream_id"].astype(str).str.strip()

    for col in ("price", "times_viewed", "customer_id"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df["price"].isna().any():
        raise DataSourceError(f"{int(df['price'].isna().sum())} row(s) have a non-numeric price")
    if df["times_viewed"].isna().any():
        raise DataSourceError(
            f"{int(df['times_viewed'].isna().sum())} row(s) have non-numeric times_viewed"
        )
    df["times_viewed"] = df["times_viewed"].astype(np.int64)

    for col in ("year", "month", "day"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    date_parts = df[["year", "month", "day"]]
    bad_dates = date_parts.isna().any(axis=1)
    if bad_dates.any():
        raise DataSourceError(f"{int(bad_dates.sum())} row(s) have non-numeric year/month/day")
    df["invoice_date"] = pd.to_datetime(
        {"year": df["year"].astype(int), "month": df["month"].astype(int), "day": df["day"].astype(int)},
        errors="coerce",
    )
    if df["invoice_date"].isna().any():
        bad = int(df["invoice_date"].isna().sum())
        raise DataSourceError(f"{bad} row(s) have an invalid calendar date")
    years = df["year"].astype(int)
    if years.min() < 2000 or years.max() > 2100:
        raise DataSourceError(f"year outside the plausible range: {years.min()}..{years.max()}")

    df["year"] = df["year"].astype(int)
    df["month"] = df["month"].astype(int)
    df["day"] = df["day"].astype(int)
    df["price"] = df["price"].astype(float)

    df = df.sort_values(["invoice_date", "invoice", "stream_id"], kind="mergesort")
    df = df.reset_index(drop=True)
    return df


def top_countries(df: pd.DataFrame, n: int = config.TOP_N_COUNTRIES) -> list[str]:
    """Countries ranked by total invoice revenue (descending)."""
    if "country" not in df.columns or "price" not in df.columns:
        raise DataSourceError("top_countries needs the raw 'country' and 'price' columns")
    totals = df.groupby("country", observed=True)["price"].sum().sort_values(ascending=False)
    return [str(name) for name in totals.index[:n]]


def aggregate_daily(df: pd.DataFrame, country: str | None = None) -> pd.DataFrame:
    """Aggregate raw invoices into a gap-free daily time series.

    When ``country`` is given only rows for that country are used.  Days with
    no invoices are kept with zero values so rolling windows always represent
    the same number of calendar days.
    """
    if "invoice_date" not in df.columns:
        raise DataSourceError("aggregate_daily expects the output of fetch_data() with 'invoice_date'")
    if country is not None:
        mask = df["country"] == country
        if not mask.any():
            raise DataSourceError(f"country {country!r} not found in the invoice data")
        df = df[mask]

    grouped = df.groupby("invoice_date", sort=True).agg(
        purchases=("price", "size"),
        unique_invoices=("invoice", "nunique"),
        unique_streams=("stream_id", "nunique"),
        total_views=("times_viewed", "sum"),
        revenue=("price", "sum"),
    )
    start = df["invoice_date"].min()
    end = df["invoice_date"].max()
    full_range = pd.date_range(start, end, freq="D", name="invoice_date")
    grouped = grouped.reindex(full_range, fill_value=0)
    daily = grouped.reset_index().rename(columns={"invoice_date": "date"})

    daily["purchases"] = daily["purchases"].astype(np.int64)
    daily["unique_invoices"] = daily["unique_invoices"].astype(np.int64)
    daily["unique_streams"] = daily["unique_streams"].astype(np.int64)
    daily["total_views"] = daily["total_views"].astype(np.int64)
    daily["revenue"] = daily["revenue"].astype(float)
    daily["year_month"] = daily["date"].dt.strftime("%Y-%m")
    return daily[DAILY_COLUMNS]


#: backwards-compatible alias used by the original starter code
convert_to_ts = aggregate_daily


def _cache_root(data_dir: Path, cache_dir: str | Path | None) -> Path:
    root = Path(cache_dir) if cache_dir is not None else config.cache_dir() / f"{data_dir.name}-ts"
    return root


def _read_daily_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    for col in ("purchases", "unique_invoices", "unique_streams", "total_views"):
        df[col] = df[col].astype(np.int64)
    df["revenue"] = df["revenue"].astype(float)
    df["year_month"] = df["year_month"].astype(str)
    return df[DAILY_COLUMNS]


def _write_daily_csv(df: pd.DataFrame, path: Path) -> None:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    out["revenue"] = out["revenue"].round(6)
    out.to_csv(path, index=False)


def _manifest_path(cache_root: Path) -> Path:
    return cache_root / "manifest.json"


def read_cache_manifest(data_dir: str | Path, cache_dir: str | Path | None = None) -> dict:
    """Read the manifest describing which series are cached for a data dir."""
    data_dir = Path(data_dir)
    path = _manifest_path(_cache_root(data_dir, cache_dir))
    if not path.exists():
        raise DataSourceError(f"no ingestion cache manifest at {path}; run fetch_ts() first")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def series_countries(data_dir: str | Path, cache_dir: str | Path | None = None) -> dict[str, str]:
    """Map cached series id (e.g. ``united_kingdom``) to its display name."""
    manifest = read_cache_manifest(data_dir, cache_dir)
    return dict(manifest.get("series", {}))


def fetch_ts(
    data_dir: str | Path,
    clean: bool = False,
    countries: list[str] | None = None,
    cache_dir: str | Path | None = None,
    verbose: bool = False,
) -> dict[str, pd.DataFrame]:
    """Load daily series for ``all`` plus the top-10 countries in ``data_dir``.

    Parameters
    ----------
    data_dir : directory with monthly invoice JSON files.
    clean : rebuild the CSV cache even if a valid one exists.
    countries : optional explicit list of country names/slugs to build instead
        of the top-10 by revenue in this directory (``all`` is always added).
    cache_dir : override the cache location (default ``data/cache/<dir>-ts``).

    Returns
    -------
    dict with ``'all'`` first, then one key per country slug, values are daily
    DataFrames with columns ``DAILY_COLUMNS``.
    """
    data_dir = Path(data_dir)
    files = list_invoice_files(data_dir)
    source_names = [p.name for p in files]
    cache_root = _cache_root(data_dir, cache_dir)
    manifest_path = _manifest_path(cache_root)

    requested: list[str] | None = None
    if countries is not None:
        requested = ["all"] + [slugify(c) for c in countries if slugify(c) != "all"]

    manifest: dict | None = None
    if not clean and manifest_path.exists():
        try:
            with open(manifest_path, encoding="utf-8") as handle:
                manifest = json.load(handle)
        except (OSError, json.JSONDecodeError):
            manifest = None

    cache_complete = False
    if manifest is not None and manifest.get("source_files") == source_names:
        cached_series = manifest.get("series", {})
        series_keys = list(cached_series)
        needed = requested if requested is not None else series_keys
        if set(needed).issubset(series_keys) and all(
            (cache_root / f"ts-{sid}.csv").exists() for sid in needed
        ):
            cache_complete = True

    if not cache_complete:
        if verbose:
            print(f"... processing {len(files)} invoice files from {data_dir}")
        raw = fetch_data(data_dir)
        names = top_countries(raw) if countries is None else list(countries)

        resolved: dict[str, str] = {"all": "all countries"}
        for name in names:
            slug = slugify(name)
            if slug == "all":
                continue
            # match case-insensitively against the raw values
            exact = raw.loc[raw["country"].str.lower() == str(name).strip().lower(), "country"]
            if exact.empty:
                raise DataSourceError(f"country {name!r} not found in {data_dir}")
            resolved[slug] = str(exact.iloc[0])

        if cache_root.exists():
            for old in cache_root.glob("ts-*.csv"):
                old.unlink()
        cache_root.mkdir(parents=True, exist_ok=True)

        for slug, country_name in resolved.items():
            daily = aggregate_daily(raw, None if slug == "all" else country_name)
            _write_daily_csv(daily, cache_root / f"ts-{slug}.csv")
            if verbose:
                print(f"... cached series {slug:<18} rows={len(daily)}")

        manifest = {
            "source": str(data_dir),
            "source_files": source_names,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "series": resolved,
        }
        with open(manifest_path, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)

    series_map: dict[str, str] = dict(manifest["series"])
    use = requested if requested is not None else list(series_map)
    missing = [s for s in use if s not in series_map]
    if missing:
        raise DataSourceError(f"series {missing} not available in cache {cache_root}")

    result = {sid: _read_daily_csv(cache_root / f"ts-{sid}.csv") for sid in use}
    return result


def combine_ts(
    train_ts: dict[str, pd.DataFrame], prod_ts: dict[str, pd.DataFrame]
) -> dict[str, pd.DataFrame]:
    """Stack two sets of daily series (e.g. train + production) per series id."""
    combined: dict[str, pd.DataFrame] = {}
    for sid, train_df in train_ts.items():
        if sid not in prod_ts:
            combined[sid] = train_df.copy()
            continue
        prod_df = prod_ts[sid]
        overlap = set(train_df["date"]).intersection(set(prod_df["date"]))
        if overlap:
            raise DataSourceError(
                f"train and production series '{sid}' overlap on {len(overlap)} date(s)"
            )
        merged = pd.concat([train_df, prod_df], ignore_index=True)
        merged = merged.sort_values("date").reset_index(drop=True)
        # re-index to a gap-free calendar range so zeros fill any missing days
        full = pd.date_range(merged["date"].min(), merged["date"].max(), freq="D")
        merged = merged.set_index("date").reindex(full)
        for col in ("purchases", "unique_invoices", "unique_streams", "total_views", "revenue"):
            merged[col] = merged[col].fillna(0).astype(np.int64 if col != "revenue" else float)
        merged["year_month"] = merged.index.strftime("%Y-%m")
        merged.index.name = "date"
        combined[sid] = merged.reset_index()[DAILY_COLUMNS]
    return combined


def build_cache_summary(data_dir: str | Path, cache_dir: str | Path | None = None) -> dict:
    """Small JSON-serialisable description of a cached data directory."""
    manifest = read_cache_manifest(data_dir, cache_dir)
    cache_root = _cache_root(Path(data_dir), cache_dir)
    rows = {}
    ranges = {}
    for sid in manifest["series"]:
        df = _read_daily_csv(cache_root / f"ts-{sid}.csv")
        rows[sid] = int(len(df))
        ranges[sid] = [str(df["date"].min().date()), str(df["date"].max().date())]
    return {
        "source": manifest["source"],
        "n_files": len(manifest["source_files"]),
        "source_files": manifest["source_files"],
        "generated_at": manifest["generated_at"],
        "series": manifest["series"],
        "rows": rows,
        "ranges": ranges,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest AAVAIL invoice JSON into daily series")
    parser.add_argument("--data-dir", default=None, help="invoice JSON directory (default cs-train)")
    parser.add_argument(
        "--all",
        action="store_true",
        help="build caches for both cs-train (top-10) and cs-production (same countries)",
    )
    parser.add_argument("--clean", action="store_true", help="rebuild the CSV cache")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.all:
        train_dir = config.data_dir()
        prod_dir = config.production_data_dir()
        train_ts = fetch_ts(train_dir, clean=args.clean, verbose=True)
        top_display = [read_cache_manifest(train_dir)["series"][sid] for sid in train_ts if sid != "all"]
        prod_ts = fetch_ts(prod_dir, clean=args.clean, countries=top_display, verbose=True)
        for sid, df in list(train_ts.items()) + [("prod:" + k, v) for k, v in prod_ts.items() if k != "all"]:
            print(f"{sid:<24} rows={len(df):<5} {df['date'].min().date()} .. {df['date'].max().date()}")
        return 0

    data_dir = Path(args.data_dir) if args.data_dir else config.data_dir()
    ts = fetch_ts(data_dir, clean=args.clean, verbose=True)
    manifest = read_cache_manifest(data_dir)
    print(f"data dir : {data_dir} ({len(manifest['source_files'])} monthly files)")
    print(f"series   : {', '.join(ts)}")
    for sid, df in ts.items():
        print(
            f"{sid:<18} rows={len(df):<5} revenue={df['revenue'].sum():,.2f} "
            f"{df['date'].min().date()} .. {df['date'].max().date()}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
