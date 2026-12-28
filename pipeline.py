#!/usr/bin/env python3
"""One forecast from both models: the client model first, the demand model after it.

  days 1-28     client model (baseline.py): what will ship, given stock and any purchase orders
  days 29-84    demand model (demand.py): what customers buy, without stock as an input
Both start from the same last day of known data. The change on day 29 is a change of question, so
the total can jump there; the model column says which model made each row.

Usage
  python pipeline.py --as-of 2026-11-26 [--horizon 84] [--planned-deliveries orders.tsv]
Writes forecast_runs/pipeline/<as-of>/forecast.tsv: SKU, postal_code (site code), ship_day,
forecast_units, model. The --planned-deliveries, --lead-time-days and --arrival options are those
of baseline.py and only change the client part. --weather, --temperature and --rain (weather.py)
and --discount and --discount-file (discount.py) apply to both models; the output folder then gets
a suffix, so scenarios can be compared. With --model-dir (saved_models.py) both models are trained
once and reused by later scenarios of the same data.
With --stock-file (stock_plan.py) the stock needed and the units to order per SKU x site are written
next to the forecast, as stock_plan.tsv and stock_plan.json. The forecast itself does not change.
"""
import argparse
import os
import subprocess
import sys

import pandas as pd

import baseline
import demand
import discount
import saved_models
import stock_plan
import weather

CLIENT_DAYS = 28
COLUMNS = demand.KEYS + ["ship_day", "forecast_units", "model"]


def join_forecasts(client, later, as_of, horizon):
    """Stack the two forecasts; every day up to the horizon must come from exactly one model."""
    table = pd.concat([client.assign(model="client"), later.assign(model="demand")],
                      ignore_index=True)[COLUMNS]
    expected = pd.date_range(as_of + pd.Timedelta(days=1), periods=horizon)
    models = table.groupby("ship_day")["model"].agg(["nunique", "first"])
    wanted = ["client"] * CLIENT_DAYS + ["demand"] * (horizon - CLIENT_DAYS)
    if (not models.index.equals(expected) or models["nunique"].max() > 1
            or models["first"].tolist() != wanted):
        raise ValueError("the client and demand forecasts do not cover each day exactly once")
    return table.sort_values(demand.KEYS + ["ship_day"]).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--as-of", required=True, help="Last day of known data")
    ap.add_argument("--horizon", type=int, default=84, help="Days to forecast, more than 28")
    ap.add_argument("--planned-deliveries")
    ap.add_argument("--lead-time-days")
    ap.add_argument("--arrival", choices=["expected", "early", "late"], default="expected")
    weather.add_arguments(ap)
    discount.add_arguments(ap)
    saved_models.add_argument(ap)
    stock_plan.add_arguments(ap)
    ap.add_argument("--sales", default=os.path.join(baseline.DATA, "with_price.tsv"))
    ap.add_argument("--receipts-file", default=os.path.join(baseline.DATA, "receipts.tsv"))
    ap.add_argument("--inventory-file", default=os.path.join(baseline.DATA, "inventory.tsv"))
    ap.add_argument("--sku-site-file", default=os.path.join(baseline.DATA, "sku_site_day.tsv"))
    ap.add_argument("--outdir", default=os.path.join(baseline.HERE, "forecast_runs", "pipeline"))
    args = ap.parse_args()
    weather.check_arguments(ap, args)
    discount.check_arguments(ap, args)
    stock_plan.check_arguments(ap, args)
    if args.horizon <= CLIENT_DAYS:
        ap.error(f"--horizon must be more than {CLIENT_DAYS}; use baseline.py for the client "
                 "model alone")

    as_of = pd.Timestamp(args.as_of).normalize()
    suffix = discount.run_suffix(args) + weather.run_suffix(args)
    out = os.path.abspath(os.path.join(args.outdir, args.as_of + suffix))
    os.makedirs(out, exist_ok=True)
    files = ["--sales", args.sales, "--sku-site-file", args.sku_site_file]
    start = ["forecast", "--as-of", args.as_of]
    if args.weather:
        start += ["--weather", args.weather, "--temperature", args.temperature, "--rain", args.rain]
    if args.discount:
        start += ["--discount"]
    if args.discount_file:
        start += ["--discount-file", args.discount_file]
    if args.model_dir:
        start += ["--model-dir", args.model_dir]
    client = [*start, *files, "--outdir", os.path.join(out, "client"),
              "--horizon", str(CLIENT_DAYS), "--receipts-file", args.receipts_file,
              "--inventory-file", args.inventory_file, "--arrival", args.arrival]
    name = f"forecast_{args.as_of}"                 # folder names of baseline.py
    if args.planned_deliveries:
        client += ["--planned-deliveries", args.planned_deliveries]
        name += "_planned" + ("" if args.arrival == "expected" else f"_{args.arrival}")
    if args.lead_time_days is not None:
        client += ["--lead-time-days", args.lead_time_days]
    # The stock plan needs demand without a stock limit from the first day on.
    first_day = 1 if args.stock_file else CLIENT_DAYS + 1
    later = [*start, *files, "--outdir", os.path.join(out, "demand"),
             "--first-day", str(first_day), "--horizon", str(args.horizon)]
    for script, options in (("baseline.py", client), ("demand.py", later)):
        code = subprocess.call([sys.executable, os.path.join(baseline.HERE, script), *options])
        if code:
            sys.exit(f"[pipeline] {script} failed (exit {code})")

    parts = [pd.read_csv(os.path.join(out, folder, run, "forecast_output.tsv"), sep="\t",
                         dtype={key: str for key in demand.KEYS}, parse_dates=["ship_day"])
             for folder, run in (("client", name + suffix),
                                 ("demand", f"forecast_{args.as_of}{suffix}"))]
    client_table, demand_table = parts
    later_days = demand_table["ship_day"] > as_of + pd.Timedelta(days=CLIENT_DAYS)
    table = join_forecasts(client_table, demand_table[later_days], as_of, args.horizon)
    path = os.path.join(out, "forecast.tsv")
    table.to_csv(path, sep="\t", index=False)
    week = (table["ship_day"] - as_of).dt.days.sub(1) // 7 + 1
    print(table.groupby([week.rename("week"), "model"])["forecast_units"].sum().round().to_string())
    print(f"[pipeline] wrote {path}")
    if args.stock_file:
        try:
            plan = stock_plan.make_plan(demand.load_sales(args.sku_site_file), demand_table,
                                        args.stock_file, args.receipts_file, as_of,
                                        args.lead_time_cap, args.planned_deliveries)
        except ValueError as err:
            sys.exit(f"[stock] {err}")
        stock_plan.write(*plan, out)


if __name__ == "__main__":
    main()
