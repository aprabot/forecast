#!/usr/bin/env python3
"""
Forecast daily shipped units per SKU x postal_code (or SKU x site: put the site code in
the postal_code column).

Pipeline
--------
1. Load shipment-level data and aggregate to SKU x postal_code x ship_day.
2. Densify every series onto the full daily calendar from the first data day
   (zero-fill no-ship days) so lag/rolling features represent daily history.
3. Engineer lag, rolling-window, calendar, holiday and delivery features.
4. Train a single GLOBAL LightGBM regressor across all series.
5. Backtest with a time-based holdout and compare against
   Seasonal-Naive (lag-7) and Croston/TSB baselines.
6. Refit on all data and produce a forward forecast for HORIZON days.

Why this model
--------------
A single global gradient-boosted model shares strength across many sparse,
intermittent series, handles zero-sales days through zero-valued targets, and
captures trend and seasonality through engineered features.

Usage
-----
    python forecast.py --input sales.tsv --train-end 2026-08-25 --refresh-days 28
    python forecast.py --input sales.tsv --as-of 2026-11-26 --horizon 28
"""

from __future__ import annotations

import argparse
import json
import os
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

import lightgbm as lgb

import saved_models
from mem_utils import reduce_mem_usage

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
KEY = ["ASIN", "postal_code"]   # one series per SKU x postal code (or site)
TARGET = "shipment_units"
DATE = "ship_day"
PRODUCT_ID_OUTPUT_NAME = "ASIN"


HERE = os.path.dirname(os.path.abspath(__file__))
# Set by --train-min-stock: SKU x site x day rows left out of training (stockout days).
STOCKOUT_IDX: pd.MultiIndex | None = None
# Set by --weather-flags: one column per flag, indexed by postal_code x ship_day.
WEATHER: pd.DataFrame | None = None
# Set by --discounts: discount known before each day, SKU x postal_code (rows) by day (columns).
DISCOUNT: pd.DataFrame | None = None
FEATURE_CACHE_DIR = os.path.join(HERE, "forecast_runs", "feature_cache")
# Arguments that only affect what is done with the features, not the features themselves.
_CACHE_IGNORE_ARGS = {"outdir", "backtest_out", "refresh_days", "best_iter", "explain",
                      "no_feature_cache", "feature_cache_dir",
                      "train_min_stock", "train_stock_file", "weather_flags", "discounts",
                      "model_dir"}


def feature_cache_path(args) -> str:
    """Cache file for the feature frame, keyed on everything that can change it.

    The key covers every other CLI argument, the size and mtime of every input file an
    argument points to, and the source of forecast.py and mem_utils.py. Changing the data,
    a flag or the feature code therefore builds a new cache entry automatically.
    """
    import hashlib
    h = hashlib.sha256()
    for name in sorted(vars(args)):
        if name in _CACHE_IGNORE_ARGS:
            continue
        value = getattr(args, name)
        h.update(f"{name}={value!r};".encode())
        for v in (value if isinstance(value, (list, tuple)) else [value]):
            if isinstance(v, str) and os.path.isfile(v):
                st = os.stat(v)
                h.update(f"{os.path.abspath(v)}:{st.st_size}:{st.st_mtime_ns};".encode())
    for src in ("forecast.py", "mem_utils.py"):
        with open(os.path.join(HERE, src), "rb") as fh:
            h.update(fh.read())
    return os.path.join(args.feature_cache_dir, f"features_{h.hexdigest()[:16]}.pkl")


def save_feature_cache(frame: pd.DataFrame, path: str) -> None:
    """Save the feature frame. The cache only saves time, so a read-only or full disk is not an error."""
    tmp = path + ".tmp"
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        frame.to_pickle(tmp)
        os.replace(tmp, path)
        print(f"[cache] saved features to {path}")
    except OSError as err:
        print(f"[cache] features not saved: {err}")


def display_column_name(column: str) -> str:
    return PRODUCT_ID_OUTPUT_NAME if column == "ASIN" else column


def rename_output_keys(frame: pd.DataFrame) -> pd.DataFrame:
    """Name the product column as the input did (SKU or ASIN)."""
    return frame.rename(columns={"ASIN": PRODUCT_ID_OUTPUT_NAME})


LAGS = [1, 2, 3, 7, 14, 21, 28]
# Yearly-seasonality lags: same day / same weekday window one year back.
# These point at prior-year ACTUALS, so they anchor annual seasonality and
# the YoY growth trend that short lags + dayofyear cannot reconstruct well.
YEAR_LAGS = [364, 365, 371]
ROLL_WINDOWS = [7, 14, 28]
DEFAULT_HORIZON = 28          # days to forecast forward
DEFAULT_BACKTEST_DAYS = 28    # length of the holdout window

# Holiday / calendar features derived from the India holiday TSV.
HOLIDAY_COLS = ["is_holiday", "is_holiday_eve", "is_holiday_next",
                "days_to_holiday", "days_from_holiday"]
# Seasonal window flags. Golden Week and Obon come from the earlier pipeline, do not
# exist in India and are fixed at 0; the New Year window is real. They are kept so the
# model's feature set (and its results) stay unchanged.
SEASON_COLS = ["is_golden_week", "is_obon", "is_year_end_new_year"]
MIN_ROUNDS = 0         # --min-rounds: retrain with at least this many rounds

# Per-series receipt / stock features (opt-in: --receipts-feat receipts.tsv, with the
# site code in postal_code). Raw columns: rec (units received that day),
# rec_cum (cumulative received), ship_cum (cumulative shipped). ship_cum is rebuilt
# from the model's own predictions during a forecast block. REC_MODE "known" feeds
# test-period receipts as a known calendar (needs planned inbound / POs in
# production); "past" assumes no receipts after the origin.
REC_RAW = ["rec", "rec_cum"]
REC_FEATS = ["rec_today", "rec_7", "rec_28", "rec_cum", "days_since_rec", "stock_proxy"]
USE_REC = False
REC_MODE = "known"


# --------------------------------------------------------------------------- #
# 1. Load & aggregate
# --------------------------------------------------------------------------- #
def parse_ship_days(raw: pd.Series, source: str) -> pd.Series:
    """Parse ship_day strictly as ISO YYYY-MM-DD. A time of 00:00:00, which the website adds to
    dates from Excel uploads, is allowed.

    Fails loudly instead of silently dropping rows: the client's source Excel
    once had DD-MM-YYYY text partly auto-converted by Excel into swapped
    month/day dates, so any non-ISO value means the TSV export went wrong."""
    text = raw.astype("string").str.strip().str.replace(" 00:00:00", "", regex=False)
    parsed = pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")
    bad = parsed.isna()
    if bad.any():
        examples = text[bad].drop_duplicates().head(5).tolist()
        raise ValueError(f"{source}: {int(bad.sum()):,} ship_day value(s) are not "
                         f"YYYY-MM-DD, e.g. {examples}. Re-export the data with ISO dates.")
    return parsed.dt.normalize()


def read_sales(path: str, prices: bool = False) -> pd.DataFrame:
    """Shipments with ship_day, SKU, Site_Code, postal_code and shipped_units; with prices also
    avg_our_price and avg_discount_amt.

    The website writes uploaded files with lower-case headers and the product as asin, so headers
    are matched in any case and sku, sku_id and asin all mean SKU.
    """
    names = {"ship_day": "ship_day", "sku": "SKU", "sku_id": "SKU", "asin": "SKU",
             "site_code": "Site_Code", "postal_code": "postal_code",
             "shipped_units": "shipped_units"}
    numbers = ["shipped_units"]
    if prices:
        numbers += ["avg_our_price", "avg_discount_amt"]
        names.update({name: name for name in numbers})
    header = pd.read_csv(path, sep="\t", nrows=0).columns
    columns = {c: names[c.strip().lower()] for c in header if c.strip().lower() in names}
    missing = sorted(set(names.values()) - set(columns.values()))
    if missing or len(set(columns.values())) < len(columns):
        raise ValueError(f"{path}: " + (f"missing columns {missing}" if missing else
                                        f"repeated columns in {list(columns)}"))
    text = {c: str for c, name in columns.items() if name not in numbers}
    sales = pd.read_csv(path, sep="\t", dtype=text, usecols=list(columns)).rename(columns=columns)
    sales["ship_day"] = parse_ship_days(sales["ship_day"], path)
    for name in ("SKU", "Site_Code", "postal_code"):
        sales[name] = sales[name].str.strip()
    return sales


def load_and_aggregate(input_path: str) -> pd.DataFrame:
    """Read shipment-level TSV and aggregate to SKU x postal_code x day.

    If the file is already aggregated (has shipment_units), it is used as-is.
    """
    df = pd.read_csv(input_path, sep="\t", dtype={"asin": "string",
                                                  "postal_code": "string",
                                                  "ASIN": "string"})
    df.columns = [c.strip() for c in df.columns]

    # Keep ASIN as the internal key while preserving the source label in outputs.
    global PRODUCT_ID_OUTPUT_NAME
    product_alias = next(
        (alias for alias in ("asin", "SKU", "sku")
         if alias in df.columns and "ASIN" not in df.columns),
        None,
    )
    PRODUCT_ID_OUTPUT_NAME = (
        "SKU" if product_alias in ("SKU", "sku") else "ASIN"
    )
    if product_alias is not None:
        df = df.rename(columns={product_alias: "ASIN"})
    missing_keys = [column for column in KEY if column not in df.columns]
    if missing_keys:
        raise ValueError(f"Input is missing columns: {missing_keys}")
    unit_col = "shipped_units" if "shipped_units" in df.columns else TARGET
    df = df.rename(columns={unit_col: TARGET})

    df[DATE] = parse_ship_days(df[DATE], input_path)
    for c in KEY:
        df[c] = df[c].astype("string").str.strip()
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")

    df = df.dropna(subset=[DATE] + KEY + [TARGET])
    df = df[(df["ASIN"] != "") & (df["postal_code"] != "") & (df[TARGET] > 0)]

    # Price columns are not used here: they exist only on days with a sale, so they leak the
    # target. discount.py makes a discount input without that leak.
    agg = df.groupby(KEY + [DATE], as_index=False).agg({TARGET: "sum"})
    print(f"[load] aggregated to {len(agg):,} rows")
    return agg


# --------------------------------------------------------------------------- #
# 2. Densify onto full daily calendar
# --------------------------------------------------------------------------- #
def densify(agg: pd.DataFrame, end_date: pd.Timestamp | None = None) -> pd.DataFrame:
    """Zero-fill every series on the full daily calendar, from the first data day.

    Series that first sell later (new SKUs or sites) get zeros before their first sale,
    so they are forecast too.
    """
    start, end = agg[DATE].min(), agg[DATE].max()
    if end_date is not None:
        end = max(end, pd.Timestamp(end_date).normalize())

    full_idx = pd.date_range(start, end, freq="D", name=DATE)

    frames = []
    for (asin, pc), g in agg.groupby(KEY, sort=False):
        g = g.set_index(DATE).reindex(full_idx)
        g[TARGET] = g[TARGET].fillna(0.0)
        g["ASIN"] = asin
        g["postal_code"] = pc
        frames.append(g.reset_index())

    dense = pd.concat(frames, ignore_index=True)
    dense.attrs["origin"] = start
    print(f"[densify] {dense[KEY].drop_duplicates().shape[0]} series x "
          f"{full_idx.size} days = {len(dense):,} rows")
    return dense


# --------------------------------------------------------------------------- #
# 3. Feature engineering
# --------------------------------------------------------------------------- #
def load_holiday_calendar(path: str) -> pd.DataFrame:
    """Load and validate event rows from a forecast-compatible holiday TSV."""
    calendar = pd.read_csv(path, sep="\t", dtype="string")
    calendar.columns = [column.strip() for column in calendar.columns]
    required = {DATE, "holiday_name", "holiday_type"}
    missing = required - set(calendar.columns)
    if missing:
        raise ValueError(f"Holiday TSV is missing required columns: {sorted(missing)}")

    calendar[DATE] = pd.to_datetime(
        calendar[DATE].str.strip(), format="%Y-%m-%d", errors="coerce"
    ).dt.normalize()
    for column in ("holiday_name", "holiday_type"):
        calendar[column] = calendar[column].str.strip()
    invalid = calendar[[DATE, "holiday_name", "holiday_type"]].isna().any(axis=1)
    invalid |= calendar["holiday_name"].eq("") | calendar["holiday_type"].eq("")
    if invalid.any():
        rows = (calendar.index[invalid] + 2).tolist()
        raise ValueError(f"Holiday TSV has invalid event data on rows: {rows[:10]}")

    calendar = calendar[[DATE, "holiday_name", "holiday_type"]].drop_duplicates()
    if calendar.empty:
        raise ValueError(f"Holiday TSV contains no events: {path}")
    return calendar.sort_values([DATE, "holiday_name"]).reset_index(drop=True)


def _build_holiday_features(
    dates: pd.Series | pd.DatetimeIndex,
    holiday_calendar: pd.DataFrame,
) -> pd.DataFrame:
    """Encode holiday dates, adjacent days, and distances to the nearest holiday."""
    uniq = pd.DatetimeIndex(sorted(pd.unique(dates)))
    out = pd.DataFrame({DATE: uniq})
    ordinals = holiday_calendar[DATE].map(lambda value: value.toordinal())
    hol_set = set(ordinals)
    hol_ord = np.array(sorted(hol_set), dtype="int64")

    def _days_to(o):  # next holiday on/after o
        i = np.searchsorted(hol_ord, o, side="left")
        return int(hol_ord[i] - o) if i < len(hol_ord) else 99

    def _days_from(o):  # last holiday on/before o
        i = np.searchsorted(hol_ord, o, side="right") - 1
        return int(o - hol_ord[i]) if i >= 0 else 99

    recs = []
    for d in uniq:
        o = d.toordinal()
        recs.append({
            "is_holiday": int(o in hol_set),
            "is_holiday_eve": int((o + 1) in hol_set),
            "is_holiday_next": int((o - 1) in hol_set),
            "days_to_holiday": min(_days_to(o), 99),
            "days_from_holiday": min(_days_from(o), 99),
        })
    feat = pd.DataFrame(recs)
    return pd.concat([out, feat], axis=1)


def _group_roll(values: pd.Series, gid: np.ndarray, shift: int, window: int,
                how: str, min_periods: int = 1) -> pd.Series:
    """Per-series values.shift(shift).rolling(window).<how>(), vectorised.

    Equivalent to groupby(KEY).transform(lambda v: v.shift(s).rolling(w).how())
    but uses pandas' cythonised groupby-shift / groupby-rolling instead of a
    Python call per series (~50x faster on ~19k series; this runs once per
    forecast day inside the recursive roller)."""
    shifted = values.groupby(gid, sort=False).shift(shift)
    rolled = getattr(shifted.groupby(gid, sort=False)
                     .rolling(window, min_periods=min_periods), how)()
    return rolled.reset_index(level=0, drop=True).sort_index()


def add_features(dense: pd.DataFrame, holiday_calendar: pd.DataFrame) -> pd.DataFrame:
    # Fixed trend origin so features computed on a small recursive buffer
    # match those computed on the full training frame.
    origin = dense.attrs.get("origin", dense[DATE].min())
    df = dense.sort_values(KEY + [DATE]).reset_index(drop=True)
    grp = df.groupby(KEY, sort=False)[TARGET]
    gid = df.groupby(KEY, sort=False).ngroup().to_numpy()
    y = df[TARGET]

    # Lag features (short-horizon autocorrelation + weekly cycle).
    for lag in LAGS:
        df[f"lag_{lag}"] = grp.shift(lag)

    # Yearly-seasonality lags: same day/week one year back (prior-year actuals).
    for lag in YEAR_LAGS:
        df[f"lag_{lag}"] = grp.shift(lag)
    # Same-week-last-year level: mean of the 7 days ending ~1 year ago.
    df["ly_week_mean"] = _group_roll(y, gid, 365, 7, "mean")

    # Rolling stats computed on lagged values (shift(1) avoids leakage).
    for w in ROLL_WINDOWS:
        df[f"roll_mean_{w}"] = _group_roll(y, gid, 1, w, "mean")
        df[f"roll_std_{w}"] = _group_roll(y, gid, 1, w, "std")
        df[f"roll_max_{w}"] = _group_roll(y, gid, 1, w, "max")
        # Demand frequency: share of active days in the window (intermittency).
        active = y.gt(0).astype("float64").where(y.notna())
        df[f"active_rate_{w}"] = _group_roll(active, gid, 1, w, "mean")

    # YoY growth ratio: trailing-28d level now vs ~1 year ago (carries trend).
    ly_level = _group_roll(y, gid, 365, 28, "mean", min_periods=7)
    df["yoy_ratio"] = (df["roll_mean_28"] + 1.0) / (ly_level + 1.0)

    # Calendar / seasonality features
    d = df[DATE].dt
    df["dow"] = d.dayofweek
    df["is_weekend"] = (d.dayofweek >= 5).astype("int8")
    df["day"] = d.day
    df["month"] = d.month
    df["weekofyear"] = d.isocalendar().week.astype("int32")
    df["dayofyear"] = d.dayofyear
    # Trend index (days since global start) captures YoY growth.
    df["time_idx"] = (df[DATE] - origin).dt.days

    # Remove stale holiday columns before rebuilding on recursive buffers.
    df = df.drop(columns=[c for c in HOLIDAY_COLS if c in df.columns])
    df = df.merge(_build_holiday_features(df[DATE], holiday_calendar), on=DATE, how="left")

    df["is_golden_week"] = 0
    df["is_obon"] = 0
    dd = df[DATE].dt
    df["is_year_end_new_year"] = (((dd.month == 12) & (dd.day >= 28))
                                  | ((dd.month == 1) & (dd.day <= 5))).astype("int8")

    # Demand burstiness: recent 7-day peak relative to the 28-day level.
    df["burstiness"] = (df["roll_max_7"] + 1.0) / (df["roll_mean_28"] + 1.0)
    if USE_REC:
        rec = df["rec"].fillna(0.0)
        df["rec_today"] = rec
        df["rec_7"] = _group_roll(rec, gid, 0, 7, "sum", min_periods=1)
        df["rec_28"] = _group_roll(rec, gid, 0, 28, "sum", min_periods=1)
        # Days since the last receipt, capped at 60 (the recursive buffer is ~61 days).
        last = df[DATE].where(rec > 0).groupby(gid).ffill()
        df["days_since_rec"] = (df[DATE] - last).dt.days.clip(upper=60).fillna(60)
        # Stock proxy: cumulative received - cumulative shipped, end of previous day.
        net = df["rec_cum"] - df["ship_cum"]
        df["stock_proxy"] = net.groupby(gid).shift(1)

    # Categorical keys for the global model.
    df["ASIN"] = df["ASIN"].astype("category")
    df["postal_code"] = df["postal_code"].astype("category")

    df.attrs["origin"] = origin
    return df


def load_weather_flags(path: str) -> pd.DataFrame:
    """Flags written by weather.py: postal_code, ship_day and one column per flag."""
    flags = pd.read_csv(path, sep="\t", dtype={"postal_code": str})
    flags["ship_day"] = parse_ship_days(flags["ship_day"], path)
    return flags.set_index(["postal_code", "ship_day"], verify_integrity=True)


def add_weather(frame: pd.DataFrame) -> None:
    """Add the flags of each row's own site and day to frame, in place."""
    index = pd.MultiIndex.from_arrays([frame["postal_code"].astype(str), frame[DATE]])
    values = WEATHER.reindex(index)
    missing = values.isna().any(axis=1)
    if missing.any():
        site, day = missing.idxmax()
        raise ValueError(f"no weather flags for {int(missing.sum())} row(s), "
                         f"such as {site} on {day.date()}")
    for flag in WEATHER.columns:
        frame[flag] = values[flag].to_numpy(dtype="int8")


def add_discount(frame: pd.DataFrame) -> None:
    """Add the discount known before each row's day to frame, in place."""
    row = DISCOUNT.index.get_indexer(pd.MultiIndex.from_arrays(
        [frame["ASIN"].astype(str), frame["postal_code"].astype(str)]))
    column = DISCOUNT.columns.get_indexer(frame[DATE])
    if (row < 0).any() or (column < 0).any():
        raise ValueError(f"no discount for {int(((row < 0) | (column < 0)).sum())} row(s)")
    frame["discount"] = DISCOUNT.to_numpy()[row, column]


def feature_columns(df: pd.DataFrame) -> list[str]:
    return (
        [f"lag_{l}" for l in LAGS]
        + [f"lag_{l}" for l in YEAR_LAGS]
        + ["ly_week_mean", "yoy_ratio"]
        + [f"roll_mean_{w}" for w in ROLL_WINDOWS]
        + [f"roll_std_{w}" for w in ROLL_WINDOWS]
        + [f"roll_max_{w}" for w in ROLL_WINDOWS]
        + [f"active_rate_{w}" for w in ROLL_WINDOWS]
        + ["dow", "is_weekend", "day", "month", "weekofyear", "dayofyear", "time_idx"]
        + HOLIDAY_COLS
        + SEASON_COLS
        + ["burstiness"]
        + ["ASIN", "postal_code"]
        + (REC_FEATS if USE_REC else [])
        + (list(WEATHER.columns) if WEATHER is not None else [])
        + (["discount"] if DISCOUNT is not None else [])
    )


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def wape(y_true, y_pred):
    denom = np.sum(np.abs(y_true))
    return np.sum(np.abs(y_true - y_pred)) / denom if denom else np.nan


def mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))


def rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def bias(y_true, y_pred):
    return np.sum(y_pred - y_true) / np.sum(y_true) if np.sum(y_true) else np.nan


# --------------------------------------------------------------------------- #
# Baselines
# --------------------------------------------------------------------------- #
def seasonal_naive(df_hist: pd.DataFrame, eval_df: pd.DataFrame, season=7) -> np.ndarray:
    """Predict each holdout day with the value 'season' days earlier."""
    hist = df_hist.set_index(KEY + [DATE])[TARGET]
    preds = []
    for _, r in eval_df.iterrows():
        key = (r["ASIN"], r["postal_code"], r[DATE] - pd.Timedelta(days=season))
        preds.append(hist.get(key, 0.0))
    return np.array(preds, dtype=float)


def croston_tsb(series: np.ndarray, alpha=0.1, beta=0.1) -> float:
    """TSB (Teunter-Syntetos-Babai) one-step intermittent-demand forecast.
    Returns the steady-state demand-rate estimate (units/day)."""
    p = np.mean(series > 0) if len(series) else 0.0  # prob of demand
    nz = series[series > 0]
    z = nz.mean() if len(nz) else 0.0                 # demand size
    for x in series:
        if x > 0:
            z = z + alpha * (x - z)
            p = p + beta * (1 - p)
        else:
            p = p + beta * (0 - p)
    return p * z


# --------------------------------------------------------------------------- #
# 4-5. Train + backtest
# --------------------------------------------------------------------------- #
def trainable_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Rows usable as training labels: every lag feature filled, minus stockout days."""
    keep = df[f"lag_{max(LAGS)}"].notna()
    if STOCKOUT_IDX is not None:
        out = pd.MultiIndex.from_frame(df[KEY + [DATE]].astype({c: "string" for c in KEY})
                                       ).isin(STOCKOUT_IDX)
        dropped = int((keep & out).sum())
        keep &= ~out
        print(f"[train-stock] dropped {dropped:,} stockout rows, training on {int(keep.sum()):,}")
    return df[keep]


def load_stockout_index(path: str, min_stock: float) -> pd.MultiIndex:
    """(ASIN, postal_code, ship_day) rows whose available stock that day is below min_stock.

    Available stock = inventory_start + inbound from inventory.tsv. Only valid when the
    postal_code column holds the site code (SKU x site series), as baseline.py does.
    """
    iv = pd.read_csv(path, sep="\t", dtype={"SKU": "string", "site_code": "string"},
                     usecols=["date", "site_code", "SKU", "inbound", "inventory_start"])
    low = iv[(iv["inventory_start"] + iv["inbound"]) < min_stock]
    idx = pd.MultiIndex.from_arrays(
        [low["SKU"].str.strip(), low["site_code"].str.strip(),
         pd.to_datetime(low["date"]).dt.normalize()],
        names=KEY + [DATE])
    print(f"[train-stock] {len(idx):,} of {len(iv):,} SKU x site x days have stock < {min_stock:g} "
          f"(from {path}); they are left out of training only")
    return idx


def lgb_params() -> dict:
    return dict(
        objective="tweedie",          # handles non-negative, zero-inflated counts
        tweedie_variance_power=1.2,
        metric="mae",
        learning_rate=0.05,
        num_leaves=63,
        min_data_in_leaf=50,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        lambda_l2=1.0,
        num_threads=0,
        verbose=-1,
    )


def train_lgb(train_df, feats, valid_df=None, num_boost_round=1500):
    dtrain = lgb.Dataset(train_df[feats], label=train_df[TARGET],
                         categorical_feature=["ASIN", "postal_code"],
                         free_raw_data=False)
    callbacks = [lgb.log_evaluation(period=0)]
    valid_sets = [dtrain]
    if valid_df is not None:
        dvalid = lgb.Dataset(valid_df[feats], label=valid_df[TARGET],
                             reference=dtrain,
                             categorical_feature=["ASIN", "postal_code"],
                             free_raw_data=False)
        valid_sets.append(dvalid)
        callbacks.append(lgb.early_stopping(stopping_rounds=100, verbose=False))
    params = lgb_params()
    if "discount" in feats:            # more discount never lowers a prediction
        params["monotone_constraints"] = [int(f == "discount") for f in feats]
    model = lgb.train(params, dtrain, num_boost_round=num_boost_round,
                      valid_sets=valid_sets, callbacks=callbacks)
    return model


def print_model_weights(model, feats: list[str], out_path: str | None = None) -> pd.DataFrame:
    """Print and optionally save LightGBM feature importances (gain & split)."""
    gain = model.feature_importance(importance_type="gain")
    split = model.feature_importance(importance_type="split")
    total_gain = float(gain.sum()) or 1.0
    total_split = float(split.sum()) or 1.0
    wdf = pd.DataFrame({
        "feature": [display_column_name(feature) for feature in feats],
        "gain": gain,
        "gain_pct": 100.0 * gain / total_gain,
        "split": split,
        "split_pct": 100.0 * split / total_split,
    }).sort_values("gain", ascending=False).reset_index(drop=True)
    print("\n========== MODEL WEIGHTS (LightGBM Feature Importance) ==========")
    print(f"{'feature':<24}{'gain_pct':>10}{'split':>10}{'split_pct':>11}")
    for _, row in wdf.head(20).iterrows():
        print(f"{row['feature']:<24}{row['gain_pct']:>9.2f}%{int(row['split']):>10d}{row['split_pct']:>10.2f}%")
    if out_path:
        wdf.to_csv(out_path, sep="\t", index=False)
        print(f"[weights] wrote {len(wdf)} feature weights -> {out_path}")
    return wdf


BUFFER_DAYS = max(LAGS + YEAR_LAGS) + max(ROLL_WINDOWS) + 5  # history for features

# forecast_future()'s calibration curve: a real, uninterrupted 365-day
# forward forecast has no future actuals to periodically reseed lags with
# (unlike backtest_period()'s --refresh-days mode), so the model's short-
# term lag_*/roll_* features become entirely self-referential after ~28-56
# days and settle into a persistently-biased-low equilibrium — the model's
# feature importance is dominated by those short-term features, not the
# YEAR_LAGS features meant to carry YoY growth forward, so growth visible
# in the actuals largely doesn't make it into the forward forecast.
#
# Measured directly (2026-09-04) by truncating With_Price.tsv to
# 2024-12-31 and calling forecast_future() for the next 365 days — i.e.
# reproducing forecast_future()'s exact handicap (trained on everything
# available, no future calendar of known inputs, single uninterrupted
# recursive walk) — then scoring that forecast against the real, known
# 2025 actuals it never saw. Result (month of horizon -> actual/forecast):
# month 1 needed the least correction (+24%), growing to a plateau around
# +55-65% by months 6-12. These are MONTHLY buckets, not a smoothed daily
# curve, because the raw day-level actual/forecast ratio is far too noisy
# (217 heterogeneous, sometimes-lumpy series x lands-on-a-given-day) for a
# per-day lookup to be anything but overfit to that noise.
#
# Re-measure periodically as the underlying data/features drift (rerun the
# same truncate-and-score methodology) rather than assuming this stays
# accurate indefinitely.
MONTHLY_BIAS_CURVE = [1.239, 1.306, 1.316, 1.346, 1.479,
                      1.553, 1.567, 1.486, 1.499, 1.550, 1.629, 1.623]


# Series per pass of the day-by-day forecast. Every feature is computed within one series (plus the
# calendar), and LightGBM maps categories by value, so forecasting a few series at a time gives the
# same numbers while the working buffer, rebuilt every day, stays small. 0 = all series at once.
FORECAST_SERIES_CHUNK = int(os.environ.get("FORECAST_SERIES_CHUNK", "500"))


def recursive_forecast(model, dense_history, feats, start_day, end_day, best_iter,
                       known_calendar=None, explain=False, calibrate_factor=1.0,
                       holiday_calendar=None):
    """recursive_forecast_series() over groups of FORECAST_SERIES_CHUNK series, joined again."""
    keys = dense_history[KEY].drop_duplicates().reset_index(drop=True)
    size = FORECAST_SERIES_CHUNK
    if size <= 0 or len(keys) <= size:
        return recursive_forecast_series(model, dense_history, feats, start_day, end_day, best_iter,
                                         known_calendar, explain, calibrate_factor, holiday_calendar)
    origin = dense_history.attrs.get("origin", dense_history[DATE].min())
    attrs = dict(dense_history.attrs, origin=origin)
    rows, explain_out = [], ({} if explain else None)
    for start in range(0, len(keys), size):
        part = keys.iloc[start:start + size]
        hist = dense_history.merge(part, on=KEY, how="inner")
        hist.attrs.update(attrs)
        cal = known_calendar.merge(part, on=KEY, how="inner") if known_calendar is not None else None
        fc, ex = recursive_forecast_series(model, hist, feats, start_day, end_day, best_iter,
                                           cal, explain, calibrate_factor, holiday_calendar)
        rows.append(fc)
        if explain and ex:
            explain_out.update(ex)
        del hist, cal
    print(f"[forecast] {len(keys):,} series forecast in groups of {size}")
    out = pd.concat(rows, ignore_index=True).sort_values([DATE] + KEY, kind="stable").reset_index(drop=True)
    return out, explain_out


def recursive_forecast_series(model, dense_history, feats, start_day, end_day,
                              best_iter, known_calendar=None,
                              explain=False, calibrate_factor=1.0,
                              holiday_calendar=None):
    """Roll the model forward day-by-day from start_day..end_day inclusive.

    Each day's prediction is written back into the history so it feeds the
    lag/rolling features of subsequent days (true multi-step forecast — no
    future actuals are used). Only a trailing BUFFER_DAYS window is retained
    per step for speed, which is sufficient because every feature depends on
    at most ~max(LAGS)+max(ROLL_WINDOWS) prior days.

    known_calendar: deliveries (rec, rec_cum) per KEY x day. Without it, forecast
    days get no deliveries and the cumulative total received stays unchanged.

    calibrate_factor: a multiplicative bias correction applied ONLY to the
    returned/reported forecast_units — never to what's written back into
    the buffer, which stays the model's raw, uncorrected prediction. Either
    a single float (flat correction for the whole call) or a sequence
    indexed by day-offset-from-start_day (0-based; an index past the end of
    the sequence reuses its last value), for a horizon-dependent correction
    like forecast_future()'s own calibration curve.

    IMPORTANT: this must NOT be applied before the buf write-back. Tried
    that first (2026-09-04) reasoning it would also fix the compounding
    decay at its source, not just cosmetically rescale the output — instead
    it created a WORSE, opposite compounding problem: day N's inflated
    prediction becomes day N+1's dominant lag_1 feature, so day N+1 already
    predicts higher before its own factor is even applied, then gets
    multiplied again on top of that — a sustained >1 factor compounds like
    daily interest across the whole walk (a ~1.2-1.6x monthly factor this
    way produced +18% by month 1 growing to +103% by month 12). Output-only
    calibration matches how backtest_period()'s own calibration already
    works safely (it scales the completed block's output column, never
    feeds back into that block's own buffer) and matches how
    MONTHLY_BIAS_CURVE was actually measured (comparing raw model OUTPUT
    against real actuals, not a self-correcting walk).

    explain: if True, also computes LightGBM's exact per-feature contribution
    to each row's prediction (model.predict(..., pred_contrib=True) — exact
    for tree ensembles, not an approximation) and keeps the top 5 by absolute
    contribution per row. Real added per-step cost (roughly doubles each
    day's predict call), so it's off by default and meant for the forward
    horizon, not a 365-day backtest.

    IMPORTANT: this model uses objective="tweedie" (log link), so pred_contrib
    values are additive in LOG-space, not in forecast units — sum(contrib) ==
    log(raw_prediction), NOT raw_prediction itself (verified: exp(sum(contrib))
    matches the unclipped raw prediction to float precision). Reporting the raw
    log-space numbers as if they were unit contributions would be quantitatively
    wrong (e.g. -1.6 doesn't mean "-1.6 units"). Instead each feature's effect is
    converted to a multiplicative pct_effect = exp(contribution) - 1, which is
    exact and composable: raw_prediction == exp(base_value) * prod(1 + pct_effect_j)
    over ALL features j (not just the persisted top 5) — i.e. "this feature alone
    scaled the forecast by roughly (1 + pct_effect)x, holding every other factor's
    effect fixed."

    Returns (forecast_df, explain_dict) — explain_dict is None when
    explain=False, otherwise {ASIN: {ship_day_str: [{postal_code, units,
    features: [{feature, pct_effect}, ...top 5 by |log-space contribution|]},
    ...]}}. `units` is that row's own predicted volume (see note above on
    why it's needed to aggregate pct_effect across postal codes correctly).
    """
    exog_cols = REC_RAW if USE_REC else []
    origin = dense_history.attrs.get("origin", dense_history[DATE].min())
    keys = dense_history[KEY].drop_duplicates().reset_index(drop=True)
    explain_out = {} if explain else None

    # Seed the working buffer with the tail of real history before start_day.
    buf = dense_history[dense_history[DATE] >= start_day - pd.Timedelta(days=BUFFER_DAYS)].copy()

    # Fallback for future rows: last-known value per series (carry forward), no deliveries.
    future_values = {}
    if exog_cols:
        future_values = (dense_history.sort_values(DATE).groupby(KEY)[exog_cols]
                         .last().to_dict("index"))
        for values in future_values.values():
            values["rec"] = 0.0     # no deliveries unless the calendar says so
    # Known delivery calendar by day: {Timestamp -> DataFrame[KEY + cal_cols]}.
    known_by_day, cal_cols = {}, []
    if exog_cols and known_calendar is not None:
        cal_cols = [c for c in exog_cols if c in known_calendar.columns]
        known_by_day = {ts: sub[KEY + cal_cols]
                        for ts, sub in known_calendar.groupby(DATE)}

    # calibrate_factor may be a flat float or a per-horizon-day sequence
    # (see docstring) — normalize lookup into one closure either way.
    if isinstance(calibrate_factor, (int, float)):
        _cal_factor_for = lambda day_idx: calibrate_factor
    else:
        _cal_curve = calibrate_factor
        _cal_factor_for = lambda day_idx: _cal_curve[min(day_idx, len(_cal_curve) - 1)]

    out_rows = []
    day = start_day
    day_idx = 0
    while day <= end_day:
        block = keys.copy()
        block[DATE] = day
        block[TARGET] = np.nan
        if exog_cols:
            # Start from last-known value (carry-forward fallback).
            for c in exog_cols:
                block[c] = [future_values.get(k, {}).get(c, np.nan)
                            for k in zip(block["ASIN"], block["postal_code"])]
            # Override with the day's known values where available.
            pday = known_by_day.get(day)
            if pday is not None:
                block = block.merge(pday, on=KEY, how="left", suffixes=("", "_plan"))
                for c in cal_cols:
                    pc = f"{c}_plan"
                    if pc in block.columns:
                        block[c] = block[pc].combine_first(block[c])
                        block = block.drop(columns=[pc])
        if WEATHER is not None:
            add_weather(block)
        if DISCOUNT is not None:
            add_discount(block)
        buf = pd.concat([buf, block], ignore_index=True)
        buf.attrs["origin"] = origin

        fe = add_features(buf, holiday_calendar=holiday_calendar)
        mask = fe[DATE] == day
        # pred stays RAW (uncalibrated) — it's what gets written back into
        # buf below to feed subsequent days' lag_*/roll_* features, and it
        # must stay genuine model output for that. A day_factor != 1.0
        # applied here compounds: day N's inflated pred becomes day N+1's
        # dominant lag_1 feature, day N+1 predicts higher BEFORE its own
        # factor is even applied, then gets multiplied again — a sustained
        # >1 (or <1) factor compounds like daily interest across the whole
        # walk (confirmed 2026-09-04: a ~1.2-1.6x monthly factor applied
        # this way produced +18% by month 1 growing to +103% by month 12,
        # nowhere near the intended correction). The reported value is
        # calibrated separately, below, from this same raw pred.
        pred = np.clip(model.predict(fe.loc[mask, feats], num_iteration=best_iter), 0, None)
        day_factor = _cal_factor_for(day_idx)
        reported_pred = pred * day_factor if day_factor != 1.0 else pred

        if explain:
            # pred_contrib columns are in `feats` order, with one extra final
            # column (the base/expected value) — exclude it, since we only
            # want per-feature attribution, not the base itself. These are
            # additive in LOG-space (tweedie's link function) — see the
            # docstring for why they're converted to a multiplicative
            # pct_effect before being persisted, rather than reported raw.
            contrib = model.predict(fe.loc[mask, feats], num_iteration=best_iter, pred_contrib=True)
            rows_meta = fe.loc[mask, KEY + [DATE]].reset_index(drop=True)
            for i in range(contrib.shape[0]):
                row_contrib = contrib[i, :-1]
                top_idx = np.argsort(-np.abs(row_contrib))[:5]
                top = [{"feature": display_column_name(feats[j]),
                        "pct_effect": round(float(np.expm1(row_contrib[j])) * 100, 1)}
                       for j in top_idx]
                asin = rows_meta.loc[i, "ASIN"]
                day_str = rows_meta.loc[i, DATE].strftime("%Y-%m-%d")
                # units = this row's own predicted volume (postal_code x day),
                # carried alongside pct_effect so a consumer aggregating
                # multiple postal codes for the same SKU+day can convert each
                # ZIP's log-space percentage back to a real unit delta
                # (units - units / (1 + pct_effect/100)) BEFORE summing —
                # percentages themselves aren't additive across postal codes
                # since each ZIP has a different base prediction.
                explain_out.setdefault(asin, {}).setdefault(day_str, []).append(
                    {"postal_code": rows_meta.loc[i, "postal_code"],
                     "units": round(float(pred[i]), 3), "features": top})

        # Write the RAW prediction back so it feeds future lags — see the
        # comment above pred's computation for why this must not be the
        # calibrated value.
        buf.loc[buf[DATE] == day, TARGET] = pred
        if USE_REC:
            # Cumulative shipped = yesterday's + today's predicted units.
            prev = buf.loc[buf[DATE] == day - pd.Timedelta(days=1), KEY + ["ship_cum"]]
            today = buf.loc[buf[DATE] == day, KEY].merge(prev, on=KEY, how="left")
            today = today.merge(fe.loc[mask, KEY].assign(p=pred).astype({c: "string" for c in KEY}),
                                on=KEY, how="left")
            buf.loc[buf[DATE] == day, "ship_cum"] = (today["ship_cum"].fillna(0.0)
                                                    + today["p"].fillna(0.0)).to_numpy()
        out = fe.loc[mask, KEY + [DATE]].copy()
        out["forecast_units"] = reported_pred
        out_rows.append(out)

        # Trim buffer to a trailing window to keep each step cheap.
        buf = buf[buf[DATE] > day - pd.Timedelta(days=BUFFER_DAYS)].copy()
        day += pd.Timedelta(days=1)
        day_idx += 1

    return pd.concat(out_rows, ignore_index=True), (explain_out if explain else None)


def _metric_table(y_true, preds: dict):
    print(f"{'model':<20}{'WAPE':>9}{'MAE':>9}{'RMSE':>9}{'BIAS':>9}")
    for name, pred in preds.items():
        print(f"{name:<20}{wape(y_true, pred):>9.3f}{mae(y_true, pred):>9.3f}"
              f"{rmse(y_true, pred):>9.3f}{bias(y_true, pred):>9.3f}")


def backtest_period(df, feats, train_end, out_path, refresh_days=0,
                    calibrate=False, holiday_calendar=None):
    """Train on data <= train_end, forecast every day after it, and score
    against held-out actuals (e.g. train 2023-24, test all 2025).

    refresh_days = 0  -> single-shot recursive forecast for the whole horizon
                         (predictions feed their own lags; error compounds).
    refresh_days = N  -> rolling-origin: model stays trained on <=train_end,
                         but every N days the lag state is re-seeded with the
                         ACTUAL values up to that origin, then the next N days
                         are forecast recursively. Realistic operational backtest.
    """
    train_end = pd.Timestamp(train_end).normalize()
    test = df[df[DATE] > train_end].copy()
    if test.empty:
        raise SystemExit(f"No data after train_end={train_end.date()} to backtest.")
    test_start, test_end = test[DATE].min(), test[DATE].max()

    train = trainable_rows(df[df[DATE] <= train_end])
    val_cut = train_end - pd.Timedelta(days=28)
    tr, val = train[train[DATE] <= val_cut], train[train[DATE] > val_cut]

    mode = "single-shot recursive" if not refresh_days else f"rolling-origin (refresh {refresh_days}d)"
    print(f"\n[backtest] train <= {train_end.date()} ({len(tr):,} rows) | "
          f"val ({len(val):,}) | TEST {test_start.date()}..{test_end.date()} "
          f"({len(test):,} rows, {mode})")

    model = train_lgb(tr, feats, val)
    best_iter = model.best_iteration or model.current_iteration()
    if MIN_ROUNDS and best_iter < MIN_ROUNDS:
        print(f"[backtest] early stopping kept {best_iter} rounds; retraining with "
              f"--min-rounds {MIN_ROUNDS}")
        model = train_lgb(tr, feats, None, num_boost_round=MIN_ROUNDS)
        best_iter = MIN_ROUNDS

    base_attrs = {"origin": df.attrs.get("origin", df[DATE].min())}

    # --receipts-mode known: test-period deliveries are a known calendar (planned POs).
    cal_cols = REC_RAW if USE_REC and REC_MODE == "known" else []
    known_cal = test[KEY + [DATE] + cal_cols].copy() if cal_cols else None
    if cal_cols:
        print(f"[backtest] known delivery calendar: {cal_cols}")

    if not refresh_days:
        hist = df[df[DATE] <= train_end].copy()
        hist.attrs.update(base_attrs)
        fc, _ = recursive_forecast(model, hist, feats, test_start, test_end, best_iter,
                                   known_calendar=known_cal,
                                   holiday_calendar=holiday_calendar)
    else:
        # Walk origins through the test window, re-seeding lags with actuals.
        chunks = []
        origin = test_start
        cum_a = cum_f = 0.0   # cumulative realized actual vs RAW forecast
        while origin <= test_end:
            block_end = min(origin + pd.Timedelta(days=refresh_days - 1), test_end)
            seed = df[df[DATE] < origin].copy()      # ACTUALS up to this origin
            seed.attrs.update(base_attrs)
            bf, _ = recursive_forecast(model, seed, feats, origin, block_end,
                                       best_iter, known_calendar=known_cal,
                                       holiday_calendar=holiday_calendar)
            raw_sum = float(bf["forecast_units"].sum())
            # Rolling calibration: scale by the bias seen on already-realized
            # blocks only (leakage-free — uses past actuals, like real ops).
            if calibrate and cum_f > 0:
                factor = float(np.clip(cum_a / cum_f, 0.7, 1.3))
                bf["forecast_units"] = bf["forecast_units"] * factor
            chunks.append(bf)
            # Accumulate this block's realized actual vs its RAW forecast.
            blk_actual = float(df[(df[DATE] >= origin) & (df[DATE] <= block_end)][TARGET].sum())
            cum_a += blk_actual
            cum_f += raw_sum
            origin = block_end + pd.Timedelta(days=1)
        fc = pd.concat(chunks, ignore_index=True)

    # Align predictions to actuals.
    merged = test[KEY + [DATE, TARGET]].merge(fc, on=KEY + [DATE], how="left")
    merged["forecast_units"] = merged["forecast_units"].fillna(0.0)
    y_true = merged[TARGET].to_numpy()
    p_lgb = merged["forecast_units"].to_numpy()

    # Baseline 1: same-day-last-year (lag-365) — natural for a 1-year horizon.
    hist_idx = df.set_index(KEY + [DATE])[TARGET]
    p_ly = np.array([hist_idx.get((a, p, d - pd.Timedelta(days=365)), 0.0)
                     for a, p, d in zip(merged["ASIN"], merged["postal_code"], merged[DATE])])

    # Baseline 2: Croston/TSB flat rate from training history.
    hist_by_key = {k: g.sort_values(DATE)[TARGET].to_numpy()
                   for k, g in df[df[DATE] <= train_end].groupby(KEY, sort=False)}
    tsb_rate = {k: croston_tsb(v) for k, v in hist_by_key.items()}
    p_tsb = np.array([tsb_rate.get((a, p), 0.0)
                      for a, p in zip(merged["ASIN"], merged["postal_code"])])

    print(f"\n========== DAILY-LEVEL BACKTEST ({test_start.date()}..{test_end.date()}) ==========")
    _metric_table(y_true, {"LightGBM (global)": p_lgb,
                           "LastYear(lag365)": p_ly,
                           "Croston/TSB": p_tsb})
    tot_a, tot_f = y_true.sum(), p_lgb.sum()
    print(f"\nTotal actual units : {tot_a:,.0f}")
    print(f"Total forecast units (LGBM): {tot_f:,.0f}  "
          f"(total-volume error {100*(tot_f-tot_a)/tot_a:+.1f}%)")

    # Monthly-aggregated accuracy (per series -> month), more stable than daily.
    merged["month"] = merged[DATE].dt.to_period("M").astype(str)
    m = merged.groupby(KEY + ["month"]).agg(
        actual=(TARGET, "sum"), fcst=("forecast_units", "sum")).reset_index()
    print(f"\nMonthly-aggregated WAPE (per series x month): "
          f"{wape(m['actual'].to_numpy(), m['fcst'].to_numpy()):.3f}")

    # Month-by-month totals: actual vs forecast.
    mt = merged.groupby("month").agg(actual=(TARGET, "sum"),
                                     forecast=("forecast_units", "sum"))
    mt["err_%"] = (100 * (mt["forecast"] - mt["actual"]) / mt["actual"]).round(1)
    mt["wape"] = [round(wape(merged.loc[merged["month"] == mo, TARGET].to_numpy(),
                             merged.loc[merged["month"] == mo, "forecast_units"].to_numpy()), 3)
                  for mo in mt.index]
    mt["actual"] = mt["actual"].round(0)
    mt["forecast"] = mt["forecast"].round(0)
    print("\nMonth-by-month (totals):")
    print(mt.to_string())

    # Feature importance.
    imp = pd.DataFrame({"feature": [display_column_name(name)
                                    for name in model.feature_name()],
                        "gain": model.feature_importance("gain")}
                       ).sort_values("gain", ascending=False).head(15)
    print("\nTop 15 features by gain:")
    print(imp.to_string(index=False))

    # Save daily forecast vs actual for inspection.
    merged = merged.sort_values(KEY + [DATE])
    merged["forecast_units"] = merged["forecast_units"].round(2)
    backtest_output = merged[KEY + [DATE, TARGET, "forecast_units"]]
    backtest_output = backtest_output.rename(
        columns={TARGET: "actual_units"})
    rename_output_keys(backtest_output).to_csv(out_path, sep="\t", index=False)
    print(f"\n[backtest] wrote daily forecast vs actual -> {out_path}")

    # Sidecar with the actual run config, so downstream report generators can
    # describe what was really used instead of assuming a fixed methodology.
    meta_path = out_path[:-4] + ".meta.json" if out_path.endswith(".tsv") else out_path + ".meta.json"
    meta = {
        "model": "LightGBM (global, tweedie)",
        "train_end": str(train_end.date()),
        "test_start": str(test_start.date()),
        "test_end": str(test_end.date()),
        "mode": mode,
        "refresh_days": refresh_days,
        "calibrate": bool(calibrate),
        # Lets a later --forecast-future-only invocation (e.g. a dedicated
        # --explain pass) pass --best-iter <this value> to reuse the same
        # refit-on-all-data model this run already produced, instead of
        # deriving its own (possibly slightly different) best_iter.
        "best_iter": int(best_iter),
    }
    with open(meta_path, "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"[backtest] wrote run metadata -> {meta_path}")
    print_model_weights(model, feats, os.path.join(os.path.dirname(out_path), "model_weights.tsv"))
    return best_iter


def backtest_trailing(df, feats, backtest_days):
    """One-step-ahead holdout over the last `backtest_days` (uses actual lags)."""
    cutoff = df[DATE].max() - pd.Timedelta(days=backtest_days)
    train = trainable_rows(df[df[DATE] <= cutoff])
    test = df[df[DATE] > cutoff]
    val_cut = cutoff - pd.Timedelta(days=backtest_days)
    tr, val = train[train[DATE] <= val_cut], train[train[DATE] > val_cut]
    print(f"\n[backtest] (trailing 1-step) train<= {val_cut.date()} | "
          f"test> {cutoff.date()} ({len(test):,})")
    model = train_lgb(tr, feats, val)
    best_iter = model.best_iteration or model.current_iteration()
    y_true = test[TARGET].to_numpy()
    p_lgb = np.clip(model.predict(test[feats], num_iteration=best_iter), 0, None)
    p_sn = seasonal_naive(df[df[DATE] <= cutoff], test, season=7)
    print("\n========== 1-STEP-AHEAD BACKTEST ==========")
    _metric_table(y_true, {"LightGBM (global)": p_lgb, "SeasonalNaive(7)": p_sn})
    print_model_weights(model, feats)
    return best_iter


# --------------------------------------------------------------------------- #
# 6. Recursive forward forecast (future, beyond all data)
# --------------------------------------------------------------------------- #
def planned_receipts_calendar(receipts: pd.DataFrame, dense: pd.DataFrame,
                              horizon: int) -> pd.DataFrame | None:
    """Deliveries dated after the last history day, as a KEY x day calendar for the forecast.

    One row per series and horizon day, with that day's units (rec) and the running total
    received so far (rec_cum). None when nothing is planned for a known series; deliveries
    of SKU x site pairs that have never sold are ignored, as those pairs get no forecast.
    """
    last_day = dense[DATE].max()
    days = pd.date_range(last_day + pd.Timedelta(days=1), periods=horizon)
    base = dense.loc[dense[DATE] == last_day, KEY + ["rec_cum"]].astype({c: "string" for c in KEY})
    plan = receipts[receipts[DATE].isin(days)].astype({c: "string" for c in KEY})
    plan = plan.merge(base[KEY], on=KEY)
    if plan.empty:
        return None
    cal = (base.rename(columns={"rec_cum": "_received"})
           .merge(pd.DataFrame({DATE: days}), how="cross")
           .merge(plan[KEY + [DATE, "rec"]], on=KEY + [DATE], how="left")
           .sort_values(KEY + [DATE]))
    cal["rec"] = cal["rec"].fillna(0.0)
    cal["rec_cum"] = cal["_received"] + cal.groupby(KEY)["rec"].cumsum()
    return cal[KEY + [DATE] + REC_RAW].reset_index(drop=True)


def train_final(df, feats, best_iter):
    """The model of the forward forecast: trained on all history."""
    return train_lgb(trainable_rows(df), feats, valid_df=None, num_boost_round=max(best_iter, 200))


def saved_model_path(df, feats, args):
    """File of the forward model in --model-dir, named after everything that shapes it."""
    rows = trainable_rows(df)[[DATE, TARGET, *feats]]
    categories = [list(rows[c].cat.categories) for c in rows.select_dtypes("category")]
    key = saved_models.fingerprint(rows, categories, df[DATE].max(), args.backtest_days,
                                   args.best_iter, lgb_params(),
                                   saved_models.source_fingerprint(os.path.abspath(__file__)))
    return os.path.join(args.model_dir, f"client_{key}.txt")


def forecast_future(df, feats, horizon, best_iter, out_path,
                    explain=False, explain_path=None, calibrate=False,
                    holiday_calendar=None, receipts_calendar=None, model=None):
    """Refit on all history, then roll forward `horizon` days recursively.

    model (optional): a model already trained on all history, instead of the refit.

    explain (optional): also compute and write real per-feature contribution
    data (top 5 per SKU x postal_code x day) to explain_path — see
    recursive_forecast()'s own docstring. Deliberately only offered here,
    not in backtest_period(): a year of backtest days at full catalog scale
    would multiply the already-real cost of this by ~10x for no proven need.

    calibrate (optional): apply MONTHLY_BIAS_CURVE (see its own module-level
    comment for what it corrects and how it was measured) to every day of
    this call's recursive walk, indexed by month-of-horizon.

    receipts_calendar (optional): planned deliveries from planned_receipts_calendar().
    """
    if model is None:
        model = train_final(df, feats, best_iter)
    last_day = df[DATE].max()

    calibrate_factor = 1.0
    if calibrate:
        # One MONTHLY_BIAS_CURVE value per ~30-day bucket of the horizon,
        # reused (via recursive_forecast()'s "past the end" clamp) for any
        # day beyond the last bucket.
        calibrate_factor = [MONTHLY_BIAS_CURVE[min(d // 30, len(MONTHLY_BIAS_CURVE) - 1)]
                            for d in range(horizon)]
        print(f"[forecast] applying MONTHLY_BIAS_CURVE ({calibrate_factor[0]:.3f} -> "
              f"{calibrate_factor[-1]:.3f} over the horizon) to the forward forecast")

    fc, explain_data = recursive_forecast(model, df, feats,
                            last_day + pd.Timedelta(days=1),
                            last_day + pd.Timedelta(days=horizon), best_iter,
                            known_calendar=receipts_calendar, explain=explain,
                            calibrate_factor=calibrate_factor,
                            holiday_calendar=holiday_calendar)
    fc = fc.sort_values(KEY + [DATE])
    fc["forecast_units"] = fc["forecast_units"].round(2)
    forecast_output = rename_output_keys(
        fc[KEY + [DATE, "forecast_units"]]
    )
    forecast_output.to_csv(out_path, sep="\t", index=False)
    print(f"\n[forecast] wrote {len(fc):,} rows ({horizon} days x "
          f"{df[KEY].drop_duplicates().shape[0]} series) -> {out_path}")
    if explain and explain_data is not None:
        ep = explain_path or (os.path.join(os.path.dirname(out_path), "forecast_explain.json")
                               if os.path.dirname(out_path) else "forecast_explain.json")
        with open(ep, "w") as fh:
            json.dump(explain_data, fh)
        print(f"[forecast] wrote per-day explainability -> {ep}")
    print("\nForecast sample:")
    print(forecast_output.head(10).to_string(index=False))
    print_model_weights(model, feats, os.path.join(os.path.dirname(out_path), "model_weights.tsv"))
    return forecast_output


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "data", "client", "with_price.tsv"),
                    help="Shipment-level or pre-aggregated TSV "
                         "(defaults to data/client/with_price.tsv)")
    ap.add_argument("--outdir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"),
                    help="Directory for output files")
    ap.add_argument("--backtest-out", default="backtest.tsv",
                    help="Output filename (inside --outdir) for --train-end backtest TSV "
                         "(defaults to backtest.tsv)")
    ap.add_argument("--horizon", type=int, default=DEFAULT_HORIZON,
                    help="Forecast horizon in days")
    ap.add_argument("--backtest-days", type=int, default=DEFAULT_BACKTEST_DAYS,
                    help="Holdout window length for backtest")
    ap.add_argument("--no-reduce-mem", action="store_true",
                    help="Keep float64/int64 feature columns (skip reduce_mem_usage downcasting)")
    ap.add_argument("--feature-cache-dir", default=FEATURE_CACHE_DIR,
                    help="Where the built (and downcast) feature frame is saved and reused")
    ap.add_argument("--no-feature-cache", action="store_true",
                    help="Always rebuild features; do not read or write the feature cache")
    ap.add_argument("--train-min-stock", type=float, default=None,
                    help="Leave SKU x site x days with available stock (inventory_start + inbound) "
                         "below this out of TRAINING (e.g. 1). Features and scoring use every day.")
    ap.add_argument("--train-stock-file", default=os.path.join(HERE, "data", "client", "inventory.tsv"),
                    help="Daily stock per site x SKU for --train-min-stock")
    ap.add_argument("--as-of", default=None,
                    help="Exclude shipment rows after this date and include zero-shipment "
                         "days through it (YYYY-MM-DD)")
    ap.add_argument("--start-date", default=None,
                    help="Exclude shipment rows before this date (YYYY-MM-DD)")
    ap.add_argument("--holidays",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "data", "external", "holiday.tsv"),
                    help="Tab-separated holiday calendar with ship_day, holiday_name, "
                         "and holiday_type columns (defaults to data/external/holiday.tsv)")
    ap.add_argument("--train-end", default=None,
                    help="Train on data <= this date, recursively backtest all "
                         "data after it (e.g. 2024-12-31 to backtest 2025). "
                         "When set, overrides the trailing --backtest-days mode.")
    ap.add_argument("--refresh-days", type=int, default=0,
                    help="Rolling-origin re-seed cadence for --train-end backtest "
                         "(e.g. 28). 0 = single-shot recursive over the whole horizon.")
    ap.add_argument("--calibrate", action="store_true",
                    help="Rolling leakage-free bias correction: scale each "
                         "refresh block by the actual/forecast ratio of "
                         "already-realized blocks. Removes systematic volume bias.")
    ap.add_argument("--explain", action="store_true",
                    help="Also compute real per-feature contributions (LightGBM "
                         "pred_contrib, exact for tree ensembles) for each day of "
                         "the --forecast-future horizon, top 5 by |contribution| "
                         "per SKU x postal_code x day. Written to "
                         "forecast_explain.json alongside the forecast output. "
                         "Off by default — real added cost, and only applies to "
                         "the forward horizon, not the backtest.")
    ap.add_argument("--best-iter", type=int, default=None,
                    help="Skip backtesting (both --train-end and the trailing "
                         "default) and use this exact boosting-round count. For "
                         "a fast --forecast-future-only run (e.g. a dedicated "
                         "--explain pass) that reuses a prior run's best_iter "
                         "(see backtest_2025.meta.json's \"best_iter\" field) so "
                         "the refit-on-all-data model matches what that prior "
                         "run already produced, instead of drifting from an "
                         "independently-recomputed best_iter.")
    ap.add_argument("--receipts-feat", default=None,
                    help="receipts.tsv (receipt_date, site_code, SKU, units_received): add "
                         "per-series receipt and stock-proxy features. Needs the site code "
                         "in the postal_code column (one series per SKU x site)")
    ap.add_argument("--receipts-mode", choices=["known", "past"], default="known",
                    help="known: test-period receipts are a known calendar (planned "
                         "inbound); past: no receipts assumed after each origin")
    saved_models.add_argument(ap)
    ap.add_argument("--discounts", default=None,
                    help="Discount per SKU x postal_code and day, covering the history and every "
                         "forecast day (written by baseline.py --discount)")
    ap.add_argument("--weather-flags", default=None,
                    help="TSV of weather flags per postal_code and ship_day, covering the history "
                         "and every forecast day (written by baseline.py --weather)")
    ap.add_argument("--min-rounds", type=int, default=0,
                    help="If early stopping keeps fewer boosting rounds, retrain with this many")
    args = ap.parse_args()
    global MIN_ROUNDS
    MIN_ROUNDS = args.min_rounds
    os.makedirs(args.outdir, exist_ok=True)
    agg = load_and_aggregate(args.input)
    print(f"[data] {args.input}: ship_day {agg[DATE].min().date()}..{agg[DATE].max().date()} "
          f"({agg[DATE].nunique()} days with shipments)")
    holiday_calendar = load_holiday_calendar(args.holidays)
    print(f"[holidays] loaded {len(holiday_calendar)} events "
          f"({holiday_calendar[DATE].min().date()}.."
          f"{holiday_calendar[DATE].max().date()}) from {args.holidays}")
    start_date = pd.to_datetime(args.start_date).normalize() if args.start_date else None
    as_of = pd.to_datetime(args.as_of).normalize() if args.as_of else None
    if start_date is not None and as_of is not None and start_date > as_of:
        raise ValueError("--start-date must be on or before --as-of")
    if start_date is not None or as_of is not None:
        before = len(agg)
        date_mask = pd.Series(True, index=agg.index)
        if start_date is not None:
            date_mask &= agg[DATE] >= start_date
        if as_of is not None:
            date_mask &= agg[DATE] <= as_of
        agg = agg.loc[date_mask].copy()
        if agg.empty:
            raise ValueError("The requested --start-date/--as-of range leaves no shipment rows")
        print(f"[data] range {agg[DATE].min().date()}..{agg[DATE].max().date()} "
              f"excluded {before - len(agg):,} out-of-range rows")
    dense = densify(agg, end_date=as_of)

    global USE_REC, REC_MODE
    planned_receipts = None
    if args.receipts_feat:
        USE_REC, REC_MODE = True, args.receipts_mode
        rc = pd.read_csv(args.receipts_feat, sep="\t", dtype=str)
        rc = pd.DataFrame({"ASIN": rc["SKU"].str.strip(), "postal_code": rc["site_code"].str.strip(),
                           DATE: pd.to_datetime(rc["receipt_date"]),
                           "rec": pd.to_numeric(rc["units_received"], errors="coerce")})
        rc = rc.groupby(["ASIN", "postal_code", DATE], as_index=False)["rec"].sum()
        saved = dict(dense.attrs)
        for c in KEY:
            dense[c] = dense[c].astype("string")
        dense = dense.merge(rc, on=["ASIN", "postal_code", DATE], how="left")
        dense["rec"] = dense["rec"].fillna(0.0)
        dense = dense.sort_values(KEY + [DATE]).reset_index(drop=True)
        # Receipts before a series' first day count toward its cumulative total.
        first = dense.groupby(KEY)[DATE].min().rename("first").reset_index()
        pre = rc.merge(first, on=KEY)
        pre = (pre[pre[DATE] < pre["first"]].groupby(KEY)["rec"].sum()
               .rename("pre").reset_index())
        dense = dense.merge(pre, on=KEY, how="left")
        keys = [dense[c] for c in KEY]
        dense["rec_cum"] = dense["rec"].groupby(keys, sort=False).cumsum() + dense["pre"].fillna(0.0)
        dense["ship_cum"] = dense[TARGET].fillna(0.0).groupby(keys, sort=False).cumsum()
        dense = dense.drop(columns=["pre"])
        dense.attrs.update(saved)
        print(f"[receipts] {rc['rec'].sum():,.0f} units received; "
              f"{(dense['rec'] > 0).sum():,} series-days with receipts (mode: {REC_MODE})")
        if REC_MODE == "known" and not args.train_end:
            planned_receipts = planned_receipts_calendar(rc, dense, args.horizon)
            units = 0 if planned_receipts is None else planned_receipts["rec"].sum()
            print(f"[receipts] {units:,.0f} units planned in the {args.horizon}-day horizon"
                  + ("" if units else " - WARNING: no planned deliveries, so the forecast "
                                      "assumes none arrive"))

    global STOCKOUT_IDX
    if args.train_min_stock is not None:
        STOCKOUT_IDX = load_stockout_index(args.train_stock_file, args.train_min_stock)
    cache_path = None if args.no_feature_cache else feature_cache_path(args)
    if cache_path and os.path.exists(cache_path):
        feat_df = pd.read_pickle(cache_path)
        print(f"[cache] loaded features from {cache_path} ({len(feat_df):,} rows)")
    else:
        feat_df = add_features(dense, holiday_calendar=holiday_calendar)
        # Preserve metadata that pandas drops across operations.
        feat_df.attrs["origin"] = dense.attrs.get("origin", dense[DATE].min())
        if not args.no_reduce_mem:
            # Columns the recursive forecast writes back into stay float64 (exact feedback).
            feat_df = reduce_mem_usage(feat_df, exclude=[TARGET, "ship_cum"])
        if cache_path:
            save_feature_cache(feat_df, cache_path)
    global WEATHER
    if args.weather_flags:              # after the cache: other weather, same cached features
        WEATHER = load_weather_flags(args.weather_flags)
        add_weather(feat_df)
    global DISCOUNT
    if args.discounts:
        DISCOUNT = pd.read_pickle(args.discounts)
        add_discount(feat_df)
    feats = feature_columns(feat_df)
    print(f"[features] {len(feats)} features: "
          f"{[display_column_name(feature) for feature in feats]}")

    model, model_path = None, None
    if args.model_dir and not args.train_end:
        model_path = saved_model_path(feat_df, feats, args)
        model = saved_models.load(model_path)
    if model is not None:
        best_iter = model.num_trees()
        print(f"[models] using the saved model {model_path} ({best_iter} rounds), no training")
    elif args.best_iter is not None:
        best_iter = args.best_iter
        print(f"[config] skipping backtest — using given --best-iter {best_iter}")
    elif args.train_end:
        bt_path = os.path.join(args.outdir, args.backtest_out)
        best_iter = backtest_period(feat_df, feats, args.train_end, bt_path,
                                    refresh_days=args.refresh_days,
                                    calibrate=args.calibrate,
                                    holiday_calendar=holiday_calendar)
    else:
        best_iter = backtest_trailing(feat_df, feats, args.backtest_days)

    if not args.train_end:
        out_path = os.path.join(args.outdir, "forecast_output.tsv")
        if model_path and model is None:
            model = train_final(feat_df, feats, best_iter)
            saved_models.save(model, model_path, best_iter)
            print(f"[models] saved the model to {model_path}")
        forecast_future(feat_df, feats, args.horizon, best_iter, out_path,
                        explain=args.explain,
                        calibrate=args.calibrate,
                        holiday_calendar=holiday_calendar,
                        receipts_calendar=planned_receipts, model=model)


if __name__ == "__main__":
    main()
