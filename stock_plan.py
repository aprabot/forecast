"""Stock needed and units to order per SKU x site and day (pipeline.py --stock-file).

  lead time     average days between deliveries of the SKU (all sites), at most --lead-time-cap.
                Receipts up to 3 days apart are one delivery. A SKU with fewer than 2 deliveries
                gets the median of its vendor's SKUs.
  daily demand  forecast average over the next lead time: half demand model (no stock input), half
                mean of the last 30 days of sales. The client model is held down by low stock and
                would order too little of what is running out.
  safety stock  = Z x sqrt(lead time x sd_demand^2 + daily demand^2 x sd_lead_time^2)
  stock needed  = daily demand x lead time / 2 + safety stock      (average stock held)
  order target  = daily demand x lead time + safety stock
  future stock  = yesterday's stock - yesterday's demand + arrivals, never below 0
  to order      = order target - future stock - units on the way
The order date is the first day with something to order. The order target already covers the wait
for the delivery, so the lead time is not taken off that date again.

The gap between deliveries says how often stock comes, not how long a supplier takes. Items without
a sale so far have no forecast, so nothing is ordered for them.
"""
import json
import os
from statistics import NormalDist

import numpy as np
import pandas as pd

from baseline import SAME_DELIVERY
from demand import KEYS, daily_matrix

LEVELS = {"50": 0.5, "75": 0.75, "90": 0.9}     # chance that stock covers demand
LEAD_TIME_CAP = 60
ROLLING_DAYS = 30       # sales averaged with the demand model
SPREAD_DAYS = 90        # sales used for sd_demand
SELLING_DAYS = 28       # a site with sales this recent can't be out of everything
DAY = pd.Timedelta(days=1)
COLUMNS = {             # accepted headers, as in the website's stock upload
    "SKU": ("sku", "sku_id", "asin"),
    "postal_code": ("site_code", "site", "warehouse_code", "warehouse", "location_code"),
    "on_hand": ("on_hand", "on_hand_units", "stock_on_hand", "inventory_units", "inventory", "stock"),
    "as_of": ("as_of", "as_of_date", "snapshot_date", "stock_date", "date"),
    "in_transit": ("in_transit", "in_transit_units", "intransit"),
    "open_po": ("open_po", "open_po_units", "on_order", "open_orders"),
}


def add_arguments(ap):
    ap.add_argument("--stock-file", help="CSV or TSV of the stock on hand (sku, site_code, on_hand, "
                    "as_of; optional in_transit, open_po): also write the stock plan")
    ap.add_argument("--lead-time-cap", type=int, default=LEAD_TIME_CAP,
                    help="Stock plan: most days a lead time can be")


def check_arguments(ap, args):
    if args.stock_file and not 1 <= args.lead_time_cap <= args.horizon:
        ap.error("--lead-time-cap must be between 1 and --horizon")


def read_stock(path, as_of):
    """Stock per pair (on_hand, coming) and the day it was counted; only the newest day is used."""
    table = pd.read_csv(path, sep=None, engine="python", dtype=str, encoding="utf-8-sig")
    table.columns = table.columns.str.strip().str.lower().str.replace(r"[ -]", "_", regex=True)
    found = {name: next((c for c in names if c in table), None) for name, names in COLUMNS.items()}
    missing = [name for name in ("SKU", "postal_code", "on_hand") if found[name] is None]
    if missing:
        wanted = {"SKU": "sku", "postal_code": "site_code"}
        raise ValueError(f"{path}: missing columns {[wanted.get(m, m) for m in missing]}")
    table = table[[c for c in found.values() if c]].rename(
        columns={c: name for name, c in found.items() if c})
    for key in KEYS:
        table[key] = table[key].str.strip()
    units = [c for c in ("on_hand", "in_transit", "open_po") if c in table]
    for c in units:
        text = table[c].str.replace(",", "").str.strip()
        number = pd.to_numeric(text, errors="coerce")
        bad = number.isna() & text.fillna("").ne("")
        if bad.any():
            raise ValueError(f"{path}: {c} is not a number (line {table.index[bad][0] + 2})")
        table[c] = number.fillna(0.0)
    counted = pd.Timestamp(as_of)
    if "as_of" in table:
        day = pd.to_datetime(table["as_of"], format="%Y-%m-%d", errors="coerce")
        if day.isna().any():
            raise ValueError(f"{path}: as_of must be YYYY-MM-DD (line {table.index[day.isna()][0] + 2})")
        counted = day.max()
        table = table[day == counted]
    table = table.dropna(subset=KEYS).groupby(KEYS)[units].sum()
    return (table["on_hand"].clip(lower=0),
            table[units[1:]].sum(axis=1).clip(lower=0), counted)


def read_receipts(path):
    r = pd.read_csv(path, sep="\t", dtype=str)
    vendor = r["vendor_code"].str.strip() if "vendor_code" in r else "all"
    r = pd.DataFrame({"SKU": r["SKU"].str.strip(), "postal_code": r["site_code"].str.strip(),
                      "vendor": vendor, "day": pd.to_datetime(r["receipt_date"]),
                      "units": pd.to_numeric(r["units_received"], errors="coerce")})
    return r[r["units"] > 0]


def lead_times(receipts, skus, as_of, cap=LEAD_TIME_CAP):
    """Per SKU: deliveries, lead_time_uncapped, lead_time, sd_lead_time and source."""
    r = receipts[receipts["day"] <= as_of]
    a = r[["SKU", "day"]].drop_duplicates().sort_values(["SKU", "day"])
    a = a[~(a.groupby("SKU")["day"].diff() <= SAME_DELIVERY * DAY)]
    g = a.groupby("SKU")["day"].diff().dt.days.groupby(a["SKU"])
    t = pd.DataFrame({"deliveries": g.size(), "raw": g.mean(), "sd": g.std(ddof=0),
                      "gaps": g.count()})
    if not t["gaps"].sum():
        raise ValueError(f"no SKU has two deliveries up to {as_of.date()}, so there is no lead time")
    t["vendor"] = (r.dropna(subset=["vendor"]).groupby("SKU")["vendor"]
                   .agg(lambda v: v.mode().iloc[0]))
    t = t.reindex(pd.Index(sorted(set(skus) | set(t.index)), name="SKU"))
    # Spread relative to the lead time; SKUs with fewer than 2 gaps get the average of the others.
    spread = (t["sd"] / t["raw"]).where(t["gaps"] >= 2)
    spread = spread.fillna(spread.mean() if spread.notna().any() else 0.0)
    vendor = t["vendor"].map(t.groupby("vendor")["raw"].median())
    t["source"] = np.where(t["raw"].notna(), "own", np.where(vendor.notna(), "vendor", "all"))
    t["lead_time_uncapped"] = t["raw"].fillna(vendor).fillna(t["raw"].median())
    t["lead_time"] = t["lead_time_uncapped"].round().clip(1, cap).astype(int)
    t["sd_lead_time"] = spread * t["lead_time"]
    t["deliveries"] = t["deliveries"].fillna(0).astype(int)
    return t[["deliveries", "lead_time_uncapped", "lead_time", "sd_lead_time", "source"]]


def read_orders(path, first, lead):
    """Purchase orders as pair, day and units; undated ones arrive one lead time later."""
    o = pd.read_csv(path, sep="\t", dtype=str)
    o = o.reindex(columns=o.columns.union(["receipt_date", "order_date"]))
    o = pd.DataFrame({"SKU": o["SKU"].str.strip(), "postal_code": o["site_code"].str.strip(),
                      "units": pd.to_numeric(o["units_received"]).to_numpy(),
                      "day": pd.to_datetime(o["receipt_date"]),
                      "ordered": pd.to_datetime(o["order_date"])})
    wait = pd.to_timedelta(o["SKU"].map(lead).fillna(LEAD_TIME_CAP), unit="D")
    o["day"] = o["day"].fillna(o["ordered"] + wait).fillna(first - DAY + wait).clip(lower=first)
    return o[KEYS + ["day", "units"]]


def project(stock, demand, arrivals):
    """Pairs x days: stock at the start of each day (arrivals included) and demand not met."""
    start, unmet = np.zeros(demand.shape), np.zeros(demand.shape)
    level = np.array(stock, dtype=float)
    for day in range(demand.shape[1]):
        level += arrivals[:, day]
        start[:, day] = level
        unmet[:, day] = np.maximum(demand[:, day] - level, 0)
        level = np.maximum(level - demand[:, day], 0)
    return start, unmet


def daily_average(demand, lead, days):
    """Average daily demand over the next `lead` days, for each of the first `days` days."""
    total = np.concatenate([np.zeros((len(demand), 1)), demand.cumsum(axis=1)], axis=1)
    row, day = np.arange(len(demand))[:, None], np.arange(days)[None, :]
    return (total[row, day + lead[:, None]] - total[:, :days]) / lead[:, None]


def stock_levels(average, lead, sd_lead, sd_demand, level):
    """(stock needed, order target) for pairs x days; the lead times and spreads are per pair."""
    lead, sd_lead, sd_demand = (np.asarray(v, dtype=float)[:, None]
                                for v in (lead, sd_lead, sd_demand))
    safety = NormalDist().inv_cdf(level) * np.sqrt(lead * sd_demand ** 2
                                                   + average ** 2 * sd_lead ** 2)
    return average * lead / 2 + safety, average * lead + safety


def whole(units):
    return np.floor(np.maximum(units, 0) + 0.5)


def make_plan(sales, forecast, stock_file, receipts_file, as_of, cap=LEAD_TIME_CAP, orders_file=None):
    """The stock plan as (pairs, daily, info).

    sales: demand.load_sales; forecast: demand model for every day after as_of.
    A count from before as_of is brought up to date with the sales and receipts since; after a
    count from later than as_of the plan starts on the day after the count.
    """
    as_of = pd.Timestamp(as_of).normalize()
    on_hand, coming, counted = read_stock(stock_file, as_of)
    past = daily_matrix(sales, as_of)
    receipts = read_receipts(receipts_file)
    model = forecast.pivot(index=KEYS, columns="ship_day", values="forecast_units")
    if not model.columns.equals(pd.date_range(as_of + DAY, periods=model.shape[1], name="ship_day")):
        raise ValueError("the demand forecast must cover every day after --as-of")
    known = model.index.union(past.index)
    mean = past.iloc[:, -ROLLING_DAYS:].mean(axis=1).reindex(known).fillna(0.0)
    demand = (0.5 * model.reindex(known).fillna(0.0)).add(0.5 * mean, axis=0)
    pairs = on_hand.index.union(known)
    demand = demand.reindex(pairs).fillna(0.0)

    stock = on_hand.reindex(pairs).fillna(0.0)
    if counted < as_of:
        sold = past.loc[:, counted + DAY:].sum(axis=1)
        since = receipts[receipts["day"].between(counted + DAY, as_of)]
        got = since.groupby(KEYS)["units"].sum()
        stock = (stock + got.reindex(pairs).fillna(0.0) - sold.reindex(pairs).fillna(0.0)).clip(lower=0)
    demand = demand.loc[:, max(counted, as_of) + DAY:]
    days = demand.columns
    shown = len(days) - cap + 1             # later days have no forecast for a whole lead time
    if shown < 1:
        raise ValueError(f"the stock count of {counted.date()} leaves {len(days)} forecast days; "
                         f"a lead time of up to {cap} days needs {cap}")
    first = days[0]

    skus = pairs.get_level_values("SKU")
    table = lead_times(receipts, skus, as_of, cap)
    mine = table.loc[skus]
    lead = mine["lead_time"].to_numpy()
    if orders_file:                         # instead of the totals in the stock file
        orders = read_orders(orders_file, first, table["lead_time"])
    else:
        orders = coming[coming > 0].rename("units").reset_index()
        orders["day"] = first - DAY + pd.to_timedelta(orders["SKU"].map(table["lead_time"]), unit="D")
    total = orders.groupby(KEYS)["units"].sum().reindex(pairs).fillna(0.0).to_numpy()
    arrivals = (orders.pivot_table(index=KEYS, columns="day", values="units", aggfunc="sum")
                .reindex(index=pairs, columns=days).fillna(0.0).to_numpy(dtype=float)
                if len(orders) else np.zeros(demand.shape))

    units = demand.to_numpy()
    start, unmet = project(stock, units, arrivals)
    on_the_way = (total[:, None] - arrivals.cumsum(axis=1))[:, :shown]
    average = daily_average(units, lead, shown)
    sd = past.iloc[:, -SPREAD_DAYS:].std(axis=1, ddof=0).reindex(pairs).fillna(0.0).to_numpy()

    empty = unmet > 1e-9
    out = pd.DataFrame({
        "on_hand": stock, "on_order": total, "sold_before": pairs.isin(past.index),
        "deliveries": mine["deliveries"].to_numpy(), "lead_time": lead,
        "lead_time_uncapped": mine["lead_time_uncapped"].to_numpy(),
        "lead_time_source": mine["source"].to_numpy(),
        "daily_demand": average[:, 0], "demand_28d": units[:, :28].sum(axis=1),
        "stockout_date": pd.Series(days[empty.argmax(axis=1)], index=pairs).where(empty.any(axis=1)),
    }, index=pairs)
    daily = {"demand": units[:, :shown], "future_stock": start[:, :shown]}
    for name, level in LEVELS.items():
        needed, target = stock_levels(average, lead, mine["sd_lead_time"], sd, level)
        order = whole(target - start[:, :shown] - on_the_way)
        due, at = (order > 0).any(axis=1), (order > 0).argmax(axis=1)
        daily.update({f"stock_needed_{name}": needed, f"order_target_{name}": target,
                      f"to_order_{name}": order})
        out[f"stock_needed_{name}"], out[f"order_target_{name}"] = needed[:, 0], target[:, 0]
        out[f"to_order_{name}"] = order[:, 0]
        out[f"order_date_{name}"] = pd.Series(days[at], index=pairs).where(due)
        out[f"order_date_units_{name}"] = np.where(due, order[np.arange(len(order)), at], 0)

    site = pairs.get_level_values("postal_code")
    selling = past.iloc[:, -SELLING_DAYS:].sum(axis=1).groupby(level="postal_code").sum()
    held = on_hand.reindex(pairs).fillna(0.0).groupby(site).sum()
    doubtful = [s for s in held.index if held[s] == 0 and selling.get(s, 0) > 0]
    info = {"counted_on": counted, "days": days[:shown], "cap": cap, "doubtful_sites": doubtful}
    return out, daily, info


def to_json(pairs, daily, info):
    """The plan for the website; see "Stock plan" in README.md for the fields."""
    def number(value, digits=1):
        return None if pd.isna(value) else round(float(value), digits)

    def date(value):
        return None if pd.isna(value) else str(value.date())

    items = []
    for i, ((sku, site), row) in enumerate(zip(pairs.index, pairs.to_dict("records"))):
        item = {"sku": sku, "site_code": site, "on_hand": number(row["on_hand"]),
                "on_order": number(row["on_order"]), "sold_before": bool(row["sold_before"]),
                "lead_time": int(row["lead_time"]),
                "lead_time_uncapped": number(row["lead_time_uncapped"]),
                "lead_time_source": row["lead_time_source"]}
        if row["sold_before"]:
            item.update({
                "daily_demand": number(row["daily_demand"], 2), "demand_28d": number(row["demand_28d"]),
                "stockout_date": date(row["stockout_date"]),
                "future_stock": daily["future_stock"][i].round(1).tolist(),
                "levels": {name: {
                    "to_order": int(row[f"to_order_{name}"]),
                    "order_date": date(row[f"order_date_{name}"]),
                    "order_date_units": int(row[f"order_date_units_{name}"]),
                    "stock_needed": daily[f"stock_needed_{name}"][i].round(1).tolist(),
                    "order_target": daily[f"order_target_{name}"][i].round(1).tolist(),
                } for name in LEVELS}})
        items.append(item)
    return {"schema_version": 1, "stock_counted_on": str(info["counted_on"].date()),
            "days": [str(day.date()) for day in info["days"]], "lead_time_cap": info["cap"],
            "service_levels": list(LEVELS), "doubtful_sites": info["doubtful_sites"], "items": items}


def write(pairs, daily, info, folder):
    pairs.reset_index().rename(columns={"postal_code": "site_code"}).to_csv(
        os.path.join(folder, "stock_plan.tsv"), sep="\t", index=False, float_format="%.3f",
        date_format="%Y-%m-%d")
    path = os.path.join(folder, "stock_plan.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(to_json(pairs, daily, info), fh, separators=(",", ":"), allow_nan=False)
    trusted = ~pairs.index.get_level_values("postal_code").isin(info["doubtful_sites"])
    totals = ", ".join(f"{name}%: {pairs.loc[trusted, f'to_order_{name}'].sum():,.0f}" for name in LEVELS)
    print(f"[stock] units to order on {info['days'][0].date()} by availability: {totals}")
    if info["doubtful_sites"]:
        print(f"[stock] WARNING: left out of these totals, counted as empty but still selling: "
              f"{', '.join(info['doubtful_sites'])}")
    print(f"[stock] wrote {path}")
