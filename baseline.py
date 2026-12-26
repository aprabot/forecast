#!/usr/bin/env python3
"""Run the client model: backtests and forward forecasts of what will ship, given stock.

One global LightGBM model (tweedie 1.2) at SKU x site x day, for the next 4 weeks:
  series     every SKU x Site_Code pair, zero-filled from the first data day;
             the site code sits in the postal_code column
  features   lags 1-28, year-ago lags 364/365/371, ly_week_mean, yoy_ratio,
             rolling mean/std/max/active-rate over 7/14/28 days, burstiness,
             calendar (dow, weekend, day, month, weekofyear, dayofyear, time_idx),
             public holidays (eve/next/distance), season flags, SKU and site ids,
             deliveries and stock (rec_today, rec_7, rec_28, rec_cum, days_since_rec,
             stock_proxy = received - shipped)
  training   stockout days (inventory.tsv start + inbound < 1) are left out; early
             stopping on the last 28 days, at least 200 boosting rounds
  forecast   recursive; a backtest re-seeds the lags with actuals every 28 days and
             applies a rolling calibration (actual / forecast of realized blocks,
             clipped 0.7-1.3)

Future deliveries
  By default they are not known: the model uses the stock on hand and past deliveries, and
  assumes nothing else arrives. Rows of receipts.tsv after --as-of are ignored.
  forecast --planned-deliveries FILE adds purchase orders. Same columns as receipts.tsv:
  receipt_date (expected arrival, YYYY-MM-DD), site_code, SKU, units_received.
  An order without a receipt_date gets an estimated one. The lead time is the average gap between
  the vendor's deliveries in the 3 months up to --as-of, from receipts.tsv: a stand-in until real
  lead times are available. The order is expected that long after its order_date or, without one,
  after the vendor's previous delivery. --arrival early / late moves it by one standard deviation
  of the gaps. --lead-time-days uses a given lead time instead, and needs an order_date.
  backtest --deliveries known shows the model the deliveries that really arrived in the test
  period: the best case, with perfectly known orders. Do not quote it as live accuracy.
  The trained model is the same in every case; only the forecast inputs differ.

Weather
  --weather FILE adds temperature and rain flags as inputs (weather.py). Off by default.
  forecast --temperature high --rain yes forecasts a scenario; see weather.py.

Discount
  --discount adds the discount as an input (discount.py). Off by default.
  forecast --discount-file FILE forecasts a scenario with other discounts per item.

Prices themselves are never used: they exist only on days with a sale, so they leak the target.

Usage
  python baseline.py backtest --train-end 2026-07-25 2026-08-25
  python baseline.py forecast --as-of 2026-11-26 [--planned-deliveries orders.tsv]
Outputs go to forecast_runs/client/<mode>_<date>/; backtests are scored with
score_matrix.py (total / site / SKU x day / week / month WAPE).
"""
import argparse
import os
import subprocess
import sys

import pandas as pd

import discount
import saved_models
import weather
from forecast import read_sales

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
DATA = os.path.join(HERE, "data", "client")
DELIVERY_COLS = ["receipt_date", "site_code", "SKU", "units_received"]
GAP_MONTHS = 3        # history used for the gap between deliveries
SAME_DELIVERY = 3     # receipts at most this many days apart are one delivery


def build_input(sales, out):
    """One row per SKU x site x day (site code in postal_code), units summed."""
    if os.path.exists(out) and os.path.getmtime(out) >= os.path.getmtime(sales):
        print(f"[baseline] {out} is up to date")
        return
    try:
        d = read_sales(sales)
    except ValueError as err:
        sys.exit(f"[baseline] {err}")
    g = d.groupby(["ship_day", "SKU", "Site_Code"], as_index=False)["shipped_units"].sum()
    g.insert(2, "postal_code", g["Site_Code"])
    g.to_csv(out, sep="\t", index=False)
    print(f"[baseline] {len(g):,} SKU x site x day rows, "
          f"{g.groupby(['SKU', 'postal_code']).ngroups:,} series -> {out}")


def delivery_gaps(receipts_file, as_of):
    """Average gap between deliveries per site, from the last GAP_MONTHS up to as_of.

    Returns a frame indexed by site_code: previous (start of the last delivery), lead_days and
    sd_days. Deliveries are counted per vendor (the vendor that last delivered to the site), or
    per site without a vendor_code column. A vendor with fewer than two deliveries in the period
    gets the average over all vendors. Raises ValueError when no gap can be measured.
    """
    r = pd.read_csv(receipts_file, sep="\t", dtype=str)
    r["day"] = pd.to_datetime(r["receipt_date"])
    as_of = pd.Timestamp(as_of).normalize()
    r = r[r["day"] <= as_of].sort_values("day")
    r["site_code"] = r["site_code"].str.strip()
    r["vendor"] = r["vendor_code"].str.strip() if "vendor_code" in r.columns else r["site_code"]
    since = as_of - pd.DateOffset(months=GAP_MONTHS)
    previous, gaps = {}, {}
    for vendor, days in r.groupby("vendor")["day"]:
        days = days.drop_duplicates()
        recent = days[days > since]
        starts = recent[~(recent.diff().dt.days <= SAME_DELIVERY)]
        previous[vendor] = starts.iloc[-1] if len(starts) else days.iloc[-1]
        gaps[vendor] = starts.diff().dt.days.dropna()
    pooled = pd.concat(gaps.values()) if gaps else pd.Series(dtype=float)
    if pooled.empty:
        raise ValueError(f"{receipts_file}: no vendor has two deliveries in the {GAP_MONTHS} "
                         f"months up to {as_of.date()}; give --lead-time-days instead")
    rows = {}
    for site, vendor in r.groupby("site_code")["vendor"].last().items():
        g = gaps[vendor] if len(gaps[vendor]) else pooled
        rows[site] = {"previous": previous[vendor], "lead_days": g.mean(),
                      "sd_days": g.std() if len(g) > 1 else 0.0}
        print(f"[baseline] {site}: deliveries every {g.mean():.1f} days on average "
              f"(standard deviation {rows[site]['sd_days']:.1f}, {len(g)} gap(s)"
              f"{'' if len(gaps[vendor]) else ' of all vendors'}), "
              f"previous delivery {previous[vendor].date()}")
    return pd.DataFrame.from_dict(rows, orient="index")


def load_planned_deliveries(path, as_of, horizon, sku_site, lead_time_days=None, gaps=None):
    """Purchase orders that arrive in the forecast period, checked against the known series.

    sku_site is the SKU x site input written by build_input. Raises ValueError on bad rows.
    Orders without a receipt_date are expected lead_time_days after their order_date. Without
    lead_time_days, gaps() gives the delivery_gaps frame (called only when needed): the lead time
    is the site's average gap, and an order without an order_date counts from the previous
    delivery, but never arrives before the day after as_of.
    Orders the forecast cannot use (arriving after the horizon, estimated to have arrived
    already, or for a SKU x site pair with no sales up to as_of) are left out with a warning.
    """
    plan = pd.read_csv(path, sep="\t", dtype=str)
    if "receipt_date" not in plan.columns:
        plan["receipt_date"] = pd.NA
    missing = [c for c in DELIVERY_COLS if c not in plan.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    if "order_date" not in plan.columns:
        plan["order_date"] = pd.NA
    plan = plan[DELIVERY_COLS + ["order_date"]].apply(lambda c: c.astype("string").str.strip())
    as_of = pd.Timestamp(as_of).normalize()
    day = pd.to_datetime(plan["receipt_date"], format="%Y-%m-%d", errors="coerce")
    ordered = pd.to_datetime(plan["order_date"], format="%Y-%m-%d", errors="coerce")
    blank = plan["receipt_date"].fillna("").eq("")
    estimated = blank & ordered.notna()
    if blank.any() and lead_time_days is None:
        gaps = gaps()
        undated = blank & plan["order_date"].fillna("").eq("")
        lead = pd.to_timedelta(plan["site_code"].map(gaps["lead_days"]).round(), unit="D")
        expected = plan["site_code"].map(gaps["previous"]) + lead
        overdue_orders = undated & (expected <= as_of)
        if overdue_orders.any():
            print(f"[baseline] WARNING: {int(overdue_orders.sum())} order(s) were expected by "
                  f"{as_of.date()}; they are assumed to arrive the next day")
        expected = expected.where(~overdue_orders, as_of + pd.Timedelta(days=1))
        day = day.where(~undated, expected).where(~estimated, ordered + lead)
        plan["receipt_date"] = day.dt.strftime("%Y-%m-%d").where(undated | estimated,
                                                                 plan["receipt_date"])
    elif estimated.any():
        day = day.where(~estimated, ordered + pd.Timedelta(days=round(lead_time_days)))
        plan["receipt_date"] = day.dt.strftime("%Y-%m-%d").where(estimated, plan["receipt_date"])
    overdue = estimated & (day <= as_of)
    units = pd.to_numeric(plan["units_received"], errors="coerce").fillna(0)   # 0 is rejected
    known = sku_site[pd.to_datetime(sku_site["ship_day"]) <= as_of]
    pairs = set(zip(known["SKU"], known["postal_code"]))
    problems = {
        "no valid receipt_date or order_date (YYYY-MM-DD)": day.isna(),
        f"receipt_date is not after {as_of.date()}": (day <= as_of) & ~overdue,
        "units_received is not a positive number": ~units.between(0, float("inf"),
                                                                  inclusive="neither"),
        "SKU is empty": plan["SKU"].isna() | plan["SKU"].eq(""),
        "unknown site_code": ~plan["site_code"].isin({site for _, site in pairs}),
    }
    errors = [f"{text} (line {', '.join(str(i + 2) for i in plan.index[bad][:5])})"
              for text, bad in problems.items() if bad.any()]
    if errors:
        raise ValueError(f"{path}: " + "; ".join(errors))
    late = day > as_of + pd.Timedelta(days=horizon)
    unseen = pd.Series([p not in pairs for p in zip(plan["SKU"], plan["site_code"])],
                       index=plan.index, dtype=bool)
    if late.any():
        print(f"[baseline] WARNING: {int(late.sum())} order(s) arrive after the {horizon}-day "
              "horizon and are ignored")
    if overdue.any():
        print(f"[baseline] WARNING: {int(overdue.sum())} order(s) should have arrived by "
              f"{as_of.date()} and are ignored; give a receipt_date if they are still on the way")
    skip = late | overdue
    if (unseen & ~skip).any():
        names = sorted({f"{s} at {c}" for s, c in
                        plan.loc[unseen & ~skip, ["SKU", "site_code"]].itertuples(index=False)})
        print(f"[baseline] WARNING: no sales history, so no forecast, for {len(names)} ordered "
              f"SKU x site pair(s): {', '.join(names[:20])}{' ...' if len(names) > 20 else ''}")
    return plan.loc[~skip & ~unseen, DELIVERY_COLS].reset_index(drop=True)


def merge_deliveries(receipts_file, plan, as_of, out):
    """Write past deliveries (up to as_of) plus the planned ones; planned rows replace any
    later rows of receipts.tsv, so no delivery is counted twice."""
    past = pd.read_csv(receipts_file, sep="\t", dtype=str)[DELIVERY_COLS]
    past = past[pd.to_datetime(past["receipt_date"]) <= pd.Timestamp(as_of)]
    pd.concat([past, plan], ignore_index=True).to_csv(out, sep="\t", index=False)
    print(f"[baseline] {len(plan)} planned deliveries, "
          f"{pd.to_numeric(plan['units_received']).sum():,.0f} units -> {out}")


def forecast_args(deliveries_file, inventory_file, known=False):
    """forecast.py arguments of the client model (without dates and output folder)."""
    return ["--holidays", os.path.join(HERE, "data", "external", "holiday.tsv"),
            "--min-rounds", "200",
            "--calibrate",
            "--receipts-feat", deliveries_file,
            "--receipts-mode", "known" if known else "past",
            "--train-min-stock", "1",
            "--train-stock-file", inventory_file]


def weather_args(args, cutoff, out, horizon=None):
    """Write the weather flags next to the run's log; forecast.py arguments to use them."""
    try:
        flags = weather.load_flags(args, cutoff, horizon)
    except ValueError as err:
        sys.exit(f"[baseline] {err}")
    if flags is None:
        return []
    flags.to_csv(out + "_flags.tsv", sep="\t", index=False)
    return ["--weather-flags", out + "_flags.tsv"]


def discount_args(args, cutoff, out, horizon=None):
    """Write the discount table next to the run's log; forecast.py arguments to use it."""
    try:
        table = discount.load_discounts(args, cutoff, horizon)
    except ValueError as err:
        sys.exit(f"[baseline] {err}")
    if table is None:
        return []
    table.to_pickle(out + "_discount.pkl")
    return ["--discounts", out + "_discount.pkl"]


def run(cmd, log):
    print(f"[baseline] {' '.join(cmd)}\n           log: {log}")
    with open(log, "w", encoding="utf-8") as fh:
        code = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=HERE)
    if code:
        sys.exit(f"[baseline] failed (exit {code}), see {log}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["backtest", "forecast"])
    ap.add_argument("--train-end", nargs="+", default=["2026-08-25"],
                    help="backtest: one or more training cutoffs")
    ap.add_argument("--as-of", default=None, help="forecast: last day of known data")
    ap.add_argument("--horizon", type=int, default=28)
    ap.add_argument("--refresh-days", type=int, default=28)
    ap.add_argument("--deliveries", choices=["past", "known"], default="past",
                    help="backtest: past (default) assumes no deliveries after each origin; "
                         "known shows the model the ones that really arrived (best case)")
    ap.add_argument("--planned-deliveries", default=None,
                    help="forecast: TSV of purchase orders (receipt_date, site_code, SKU, "
                         "units_received). Without it no future deliveries are assumed")
    ap.add_argument("--lead-time-days", type=float, default=None,
                    help="forecast: days from order to arrival, for planned deliveries that have "
                         "an order_date but no receipt_date. Default: the average gap between the "
                         "vendor's deliveries in the last 3 months")
    ap.add_argument("--arrival", choices=["expected", "early", "late"], default="expected",
                    help="forecast: move arrivals estimated from the delivery gap one standard "
                         "deviation earlier or later")
    weather.add_arguments(ap)
    discount.add_arguments(ap)
    saved_models.add_argument(ap)
    ap.add_argument("--sales", default=os.path.join(DATA, "with_price.tsv"))
    ap.add_argument("--receipts-file", default=os.path.join(DATA, "receipts.tsv"))
    ap.add_argument("--inventory-file", default=os.path.join(DATA, "inventory.tsv"),
                    help="Daily stock per site x SKU")
    ap.add_argument("--sku-site-file", default=os.path.join(DATA, "sku_site_day.tsv"),
                    help="Where the aggregated SKU x site input is written")
    ap.add_argument("--outdir", default=os.path.join(HERE, "forecast_runs", "client"))
    args = ap.parse_args()
    if args.mode == "backtest" and args.planned_deliveries:
        ap.error("--planned-deliveries is for forecast; use --deliveries known in a backtest")
    if args.mode == "forecast" and args.deliveries == "known":
        ap.error("--deliveries is for backtest; use --planned-deliveries in a forecast")
    if args.arrival != "expected" and (not args.planned_deliveries
                                       or args.lead_time_days is not None):
        ap.error("--arrival needs --planned-deliveries, without --lead-time-days")
    if args.lead_time_days is not None:
        if not args.planned_deliveries:
            ap.error("--lead-time-days needs --planned-deliveries")
        if not 0 <= args.lead_time_days < float("inf"):
            ap.error("--lead-time-days must be 0 or more")
    weather.check_arguments(ap, args, backtest=args.mode == "backtest")
    discount.check_arguments(ap, args, backtest=args.mode == "backtest")
    if args.mode == "backtest" and args.model_dir:
        ap.error("--model-dir is for forecast")
    if args.mode == "forecast" and not args.as_of:
        ap.error("forecast needs --as-of")

    os.makedirs(args.outdir, exist_ok=True)
    build_input(args.sales, args.sku_site_file)
    base = [PY, "-u", os.path.join(HERE, "forecast.py"), "--input", args.sku_site_file]

    if args.mode == "backtest":
        common = base + forecast_args(args.receipts_file, args.inventory_file,
                                      known=args.deliveries == "known")
        runs = []
        for te in args.train_end:
            name = (f"backtest_{te}" + ("_known" if args.deliveries == "known" else "")
                    + discount.run_suffix(args) + weather.run_suffix(args))
            out = os.path.join(args.outdir, name)
            run(common + weather_args(args, te, out) + discount_args(args, te, out)
                + ["--train-end", te, "--refresh-days", str(args.refresh_days),
                          "--outdir", out], out + ".log")
            runs += ["--run", f"train up to {te}, deliveries {args.deliveries}="
                              f"{os.path.join(out, 'backtest.tsv')}"]
        subprocess.call([PY, os.path.join(HERE, "score_matrix.py")] + runs, cwd=HERE)
        return

    deliveries, known = args.receipts_file, False
    name = f"forecast_{args.as_of}"
    if args.planned_deliveries:
        sku_site = pd.read_csv(args.sku_site_file, sep="\t", dtype=str)
        def gaps():
            g = delivery_gaps(args.receipts_file, args.as_of)
            shift = {"early": -1, "expected": 0, "late": 1}[args.arrival]
            return g.assign(lead_days=(g["lead_days"] + shift * g["sd_days"]).clip(lower=0))

        try:
            plan = load_planned_deliveries(args.planned_deliveries, args.as_of, args.horizon,
                                           sku_site, args.lead_time_days, gaps)
        except ValueError as err:
            sys.exit(f"[baseline] {err}")
        name += "_planned" + ("" if args.arrival == "expected" else f"_{args.arrival}")
        if len(plan):
            deliveries, known = os.path.join(args.outdir, name + "_deliveries.tsv"), True
            merge_deliveries(args.receipts_file, plan, args.as_of, deliveries)
    if not known:
        print("[baseline] no future deliveries assumed")
    out = os.path.join(args.outdir, name + discount.run_suffix(args) + weather.run_suffix(args))
    run(base + forecast_args(deliveries, args.inventory_file, known)
        + weather_args(args, args.as_of, out, args.horizon)
        + discount_args(args, args.as_of, out, args.horizon)
        + (["--model-dir", os.path.abspath(args.model_dir)] if args.model_dir else [])
        + ["--as-of", args.as_of, "--horizon", str(args.horizon), "--outdir", out], out + ".log")
    print(f"[baseline] forecast written under {out}")


if __name__ == "__main__":
    main()
