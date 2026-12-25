#!/usr/bin/env python3
"""Demand model: daily units per SKU x site, up to 3 months ahead, without stock as an input.

One LightGBM model (tweedie) per day ahead. Each predicts its day straight from the sales known at
the cut-off; forecasts are never fed back as inputs, so errors do not build up day by day.
  training   every past day is a starting point: "sales up to day o -> sales on day o + h", for
             every o + h up to the cut-off. All days are used, stockout days included
  target     units relative to the item's own recent sales, with the growth of the whole business
             on the target day taken out, so that a past boom is not repeated
  features   last 7 days, last 8 weeks, recent averages and trends, days since the last sale, age,
             SKU and site ids and their recent sales, weekday and holiday flag of the target day
             with --weather also the temperature and rain flags of the target day (weather.py)
             with --discount also the discount known before the target day (discount.py)
Stock, deliveries and prices are never inputs.

Limits: sales are lower than demand while an item is out of stock, so items that are often out of
stock can be forecast too low. Campaigns and launches are not foreseen. A SKU x site pair without
a sale up to the cut-off gets no forecast.

Usage
  python demand.py backtest --train-end 2026-08-25 [--horizon 93]
  python demand.py forecast --as-of 2026-11-26 [--horizon 84] [--first-day 29]
Outputs go to forecast_runs/demand/<mode>_<date>/; backtests are scored with score_matrix.py.
"""
import argparse
import os
import subprocess
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

import baseline
import discount
import saved_models
import weather
from forecast import load_holiday_calendar, parse_ship_days

KEYS = ["SKU", "postal_code"]           # the site code sits in postal_code
MIN_HISTORY_DAYS = 56                   # sales needed before the first starting point
PRIOR_UNITS = 0.02                      # weekly units added to every item's recent level
ROUNDS = 200
PARAMS = dict(objective="tweedie", tweedie_variance_power=1.2, learning_rate=0.05,
              num_leaves=31, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=1.0, seed=0, verbose=-1)
HOLIDAYS = os.path.join(baseline.HERE, "data", "external", "holiday.tsv")


def load_sales(path):
    """Read the SKU x site x day input written by baseline.build_input."""
    sales = pd.read_csv(path, sep="\t", dtype={key: str for key in KEYS})
    sales["ship_day"] = parse_ship_days(sales["ship_day"], path)
    return sales[KEYS + ["ship_day", "shipped_units"]]


def daily_matrix(sales, cutoff):
    """Units per pair (rows) and day (columns) up to the cut-off; days without a sale are 0."""
    past = sales[sales["ship_day"] <= cutoff]
    if past.empty:
        raise ValueError(f"no sales up to {cutoff.date()}")
    days = pd.date_range(past["ship_day"].min(), cutoff)
    return (past.pivot_table(index=KEYS, columns="ship_day", values="shipped_units",
                             aggfunc="sum").reindex(columns=days).fillna(0.0))


def features_at(units, origin, sku, site):
    """Inputs known at the end of day `origin`, the recent daily level and the pairs seen so far."""
    x = units[:, :origin + 1]
    sold = x > 0
    seen = sold.any(axis=1)
    weeks = np.stack([x[:, origin + 1 - 7 * k:origin + 8 - 7 * k].sum(axis=1)
                      for k in range(1, 9)], axis=1)
    mean_4, mean_8 = weeks[:, :4].mean(axis=1), weeks.mean(axis=1)
    f = {f"day_{k}": x[:, -k] for k in range(1, 8)}
    f.update({f"week_{k}": weeks[:, k - 1] for k in range(1, 9)})
    f.update(mean_4=mean_4, mean_8=mean_8, max_8=weeks.max(axis=1),
             active_8=(weeks > 0).mean(axis=1),
             since_sale=np.where(seen, sold[:, ::-1].argmax(axis=1), 999),
             age=np.where(seen, origin - sold.argmax(axis=1), -1),
             sku_mean_4=np.bincount(sku, mean_4)[sku],
             site_mean_4=np.bincount(site, mean_4)[site],
             trend_1_4=np.full(len(x), weeks[:, 0].sum() / max(mean_4.sum(), 1)),
             trend_4_8=np.full(len(x), mean_4.sum() / max(mean_8.sum(), 1)),
             SKU=sku, site=site)
    recent = (2 * mean_4 + mean_8) / 3
    level = recent + PRIOR_UNITS        # the prior must not change the total of all items
    level = level * recent[seen].sum() / max(level[seen].sum(), 1e-9)
    return pd.DataFrame(f).astype(np.float32), level / 7, seen


def flags_by_pair(flags, matrix, calendar):
    """function(day number) -> {flag: value per pair} for the days of `calendar`."""
    if flags is None:
        return lambda day: {}
    pair_site = matrix.index.get_level_values("postal_code")
    tables = {name: flags.pivot(index="ship_day", columns="postal_code", values=name)
              .reindex(index=calendar, columns=pair_site.unique()) for name in weather.FLAGS}
    for table in tables.values():
        missing = table.index[table.isna().any(axis=1)]
        if len(missing):
            raise ValueError(f"no weather flags for {len(missing)} day(s), such as "
                             f"{missing[0].date()}")
    column = tables["rain"].columns.get_indexer(pair_site)
    values = {name: table.to_numpy(dtype=np.float32) for name, table in tables.items()}
    return lambda day: {name: table[day][column] for name, table in values.items()}


def predict_demand(matrix, holidays, first_day, last_day, flags=None, discounts=None,
                   model_dir=None):
    """Forecast for days first_day..last_day after the last column of `matrix` (pairs x days).

    flags: weather flags per site and day (weather.load_flags), or None.
    discounts: discount per pair and day (discount.load_discounts), or None.
    model_dir: folder of saved models (saved_models.py), or None to always train.
    """
    units = matrix.to_numpy(dtype=float)
    cutoff = units.shape[1] - 1
    if cutoff + 1 < MIN_HISTORY_DAYS + last_day:
        raise ValueError(f"{last_day} days ahead needs at least {MIN_HISTORY_DAYS + last_day} days "
                         f"of sales; there are {cutoff + 1}")
    if units[:, -56:].sum() <= 0:
        raise ValueError("no sales in the last 8 weeks before the cut-off")
    sku, site = (pd.factorize(matrix.index.get_level_values(key))[0] for key in KEYS)
    calendar = pd.date_range(matrix.columns[0], periods=cutoff + 1 + last_day)
    weekday, holiday = calendar.dayofweek.to_numpy(), calendar.isin(holidays).astype(int)
    weather_on = flags_by_pair(flags, matrix, calendar)

    if discounts is not None:
        discounts = discounts.reindex(index=matrix.index, columns=calendar).to_numpy()
        if np.isnan(discounts).any():
            raise ValueError("no discount for some items and days")

    def with_day(f, day):
        f = f.assign(weekday=weekday[day], holiday=holiday[day], **weather_on(day))
        return f if discounts is None else f.assign(discount=discounts[:, day])

    known = {}

    def features(origin):
        if origin not in known:
            known[origin] = features_at(units, origin, sku, site)
        return known[origin]

    def train(ahead):
        x, y, offset = [], [], []
        for origin in range(MIN_HISTORY_DAYS - 1, cutoff - ahead + 1):
            f, level, seen = features(origin)
            day = origin + ahead
            sold = units[seen, day]
            growth = sold.sum() / max(level[seen].sum(), 1e-9)
            if growth <= 0:             # nothing sold anywhere that day: nothing to learn
                continue
            x.append(with_day(f, day)[seen])
            y.append(sold)
            offset.append(np.log(level[seen] * growth))
        if not x:
            raise ValueError(f"no sales to learn {ahead} days ahead from")
        data = lgb.Dataset(pd.concat(x, ignore_index=True), np.concatenate(y),
                           init_score=np.concatenate(offset), categorical_feature=["SKU", "site"])
        params = PARAMS if discounts is None else {
            **PARAMS, "monotone_constraints": [int(c == "discount") for c in x[0].columns]}
        return lgb.train(params, data, ROUNDS)

    folder = None
    if model_dir:                       # named after the history only, not the forecast days
        history = None if flags is None else (flags[flags["ship_day"] <= matrix.columns[-1]]
                                              .sort_values(["postal_code", "ship_day"]))
        folder = os.path.join(model_dir, "demand_" + saved_models.fingerprint(
            units, list(matrix.index), weekday[:cutoff + 1], holiday[:cutoff + 1], history,
            None if discounts is None else discounts[:, :cutoff + 1], PARAMS, ROUNDS,
            saved_models.source_fingerprint(os.path.abspath(__file__))))
    out, loaded = np.zeros((len(units), last_day - first_day + 1)), 0
    f, level, seen = features(cutoff)
    for ahead in range(first_day, last_day + 1):
        path = os.path.join(folder, f"day_{ahead}.txt") if folder else None
        model = saved_models.load(path) if folder else None
        loaded += model is not None
        if model is None:
            model = train(ahead)
            if folder:
                saved_models.save(model, path, ROUNDS)
        day = cutoff + ahead
        raw = model.predict(with_day(f, day), raw_score=True)
        out[:, ahead - first_day] = np.exp(raw) * level * seen
    if folder:
        print(f"[models] {loaded} of {out.shape[1]} demand models loaded from {folder}, "
              f"{out.shape[1] - loaded} trained and saved")
    return pd.DataFrame(out, index=matrix.index, columns=calendar[cutoff + first_day:])


def forecast_table(sales, holidays, cutoff, first_day, last_day, flags=None, discounts=None,
                   model_dir=None):
    """One row per SKU x site x day, for days first_day..last_day after the cut-off."""
    forecast = predict_demand(daily_matrix(sales, cutoff), holidays, first_day, last_day,
                              flags, discounts, model_dir)
    table = forecast.rename_axis(columns="ship_day").stack().rename("forecast_units")
    return table.reset_index()[KEYS + ["ship_day", "forecast_units"]]


def add_actuals(table, sales):
    """Add actual_units. Pairs first sold after the cut-off are kept, with a forecast of 0."""
    days = table["ship_day"]
    actual = (sales[sales["ship_day"].between(days.min(), days.max())]
              .groupby(KEYS + ["ship_day"], as_index=False)["shipped_units"].sum()
              .rename(columns={"shipped_units": "actual_units"}))
    table = table.merge(actual, on=KEYS + ["ship_day"], how="outer")
    return table.fillna({"forecast_units": 0.0, "actual_units": 0.0})


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["backtest", "forecast"])
    ap.add_argument("--train-end", help="backtest: last day of training data")
    ap.add_argument("--as-of", help="forecast: last day of known data")
    ap.add_argument("--first-day", type=int, default=1, help="First day ahead to forecast")
    ap.add_argument("--horizon", type=int, default=84, help="Last day ahead to forecast")
    ap.add_argument("--sales", default=os.path.join(baseline.DATA, "with_price.tsv"))
    ap.add_argument("--sku-site-file", default=os.path.join(baseline.DATA, "sku_site_day.tsv"),
                    help="Where the aggregated SKU x site input is written")
    ap.add_argument("--holidays", default=HOLIDAYS)
    weather.add_arguments(ap)
    discount.add_arguments(ap)
    saved_models.add_argument(ap)
    ap.add_argument("--outdir", default=os.path.join(baseline.HERE, "forecast_runs", "demand"))
    args = ap.parse_args()
    date = args.train_end if args.mode == "backtest" else args.as_of
    if not date:
        ap.error("backtest needs --train-end" if args.mode == "backtest"
                 else "forecast needs --as-of")
    weather.check_arguments(ap, args, backtest=args.mode == "backtest")
    discount.check_arguments(ap, args, backtest=args.mode == "backtest")
    if args.mode == "backtest" and args.model_dir:
        ap.error("--model-dir is for forecast")
    if not 1 <= args.first_day <= args.horizon:
        ap.error("--first-day must be between 1 and --horizon")

    baseline.build_input(args.sales, args.sku_site_file)
    sales = load_sales(args.sku_site_file)
    cutoff = pd.Timestamp(date).normalize()
    left = (sales["ship_day"].max() - cutoff).days
    if args.mode == "backtest" and left < args.horizon:
        ap.error(f"{date} leaves {left} days to test on; lower --horizon")
    holidays = load_holiday_calendar(args.holidays)["ship_day"].unique()
    print(f"[demand] cut-off {date}: one model for each of days {args.first_day}-{args.horizon}")
    try:
        horizon = None if args.mode == "backtest" else args.horizon
        flags = weather.load_flags(args, cutoff, horizon)
        discounts = discount.load_discounts(args, cutoff, horizon)
        table = forecast_table(sales, holidays, cutoff, args.first_day, args.horizon, flags,
                               discounts, args.model_dir)
    except ValueError as err:
        sys.exit(f"[demand] {err}")
    suffix = discount.run_suffix(args) + weather.run_suffix(args)
    out = os.path.join(args.outdir, f"{args.mode}_{date}{suffix}")
    os.makedirs(out, exist_ok=True)
    if args.mode == "backtest":
        table = add_actuals(table, sales)
    path = os.path.join(out, "backtest.tsv" if args.mode == "backtest" else "forecast_output.tsv")
    table.to_csv(path, sep="\t", index=False, float_format="%.4f")
    print(f"[demand] wrote {path}")
    if args.mode == "backtest":
        subprocess.call([sys.executable, os.path.join(baseline.HERE, "score_matrix.py"),
                         "--run", f"demand, train up to {date}={path}"])


if __name__ == "__main__":
    main()
