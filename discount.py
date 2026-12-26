"""Discount as an input of the client and demand models: one value per SKU x site and day.

discount = discount amount / (selling price + discount amount), from 0 to 1.

Prices exist only on days with a sale, so the discount of a day itself would give the sale away.
Each day therefore gets the last discount seen BEFORE it: of the item at the site, else of the item
at any site, else the average of all sales in the 28 days before, else 0. The models are built so
that a higher discount of a day never lowers the forecast of that day by itself.

Forecast days keep the last discount known at the cut-off. --discount-file sets another one for
some or all items (a scenario). Columns of that TSV, headers in any case:
  sku (or asin)           the item
  discount_pct            0 to below 100; 0 means no discount, 30 means 30% off
  site_code               optional: only at this site; empty means every site
  postal_code             optional: only for customers there; empty means all of them
  start_date, end_date    optional (YYYY-MM-DD): only on these days; empty means every forecast day
Items that are not in the file keep their last known discount. The models work per site, so the
discount of one postal code counts by its share of the item's past units at the site.

The price file that the website's scenario runner makes from discount schemes and price changes
works too (--future-prices): asin, postal_code, ship_day, avg_our_price, avg_discount_amt. There the
discount is the new price against the item's last known price before discount.

Limits: the discount of days without a sale is not known, only guessed, and discounts became
common while the business grew. The effect in a scenario is an estimate, not a proven one.
"""
import os

import numpy as np
import pandas as pd

from forecast import read_sales

KEYS = ["SKU", "postal_code"]           # the site code sits in postal_code
RECENT_DAYS = 28
PRICES = ["avg_our_price", "avg_discount_amt"]


def add_arguments(ap):
    ap.add_argument("--discount", action="store_true",
                    help="Add the discount to the models (discount.py). Off by default")
    ap.add_argument("--discount-file", "--future-prices", default=None,
                    help="forecast: TSV with the discount of the forecast days per item (sku, "
                         "discount_pct, optional site_code, postal_code, start_date, end_date), or "
                         "the website's price file. Turns --discount on")


def check_arguments(ap, args, backtest=False):
    if args.discount_file and backtest:
        ap.error("--discount-file is for forecast")
    args.discount = args.discount or bool(args.discount_file)


def run_suffix(args):
    """Added to output names, so that runs with other discounts do not overwrite each other."""
    if not args.discount_file:
        return "_discount" if args.discount else ""
    return "_discount-" + os.path.splitext(os.path.basename(args.discount_file))[0]


def read_discounts(path):
    """All sales (pin = postal code), and the discount amount (off) and list price value (full)
    per SKU x site x day.

    Rows without a usable price are left out of the second table only.
    """
    sales = read_sales(path, prices=True)
    sales = sales.rename(columns={"postal_code": "pin", "Site_Code": "postal_code"})
    sales["pin"] = sales["pin"].str.upper()
    price, off, units = (pd.to_numeric(sales[c], errors="coerce")
                         for c in (*PRICES, "shipped_units"))
    usable = (price > 0) & (off >= 0) & (units > 0)
    priced = sales.loc[usable, KEYS + ["ship_day"]].assign(off=off * units,
                                                           full=(price + off) * units)
    sales = sales.assign(units=units, list_price=(price + off).where(usable))
    return (sales.loc[units > 0, KEYS + ["ship_day", "pin", "units", "list_price"]],
            priced.groupby(KEYS + ["ship_day"], as_index=False)[["off", "full"]].sum())


def discount_table(sales, priced, cutoff, last_day):
    """SKU x site (rows) by day (columns): the discount known before each day, none after cutoff."""
    priced = priced[priced["ship_day"] <= cutoff]
    days = pd.date_range(sales["ship_day"].min(), last_day)
    index = pd.MultiIndex.from_frame(sales[KEYS].drop_duplicates().sort_values(KEYS))

    def last_before(keys):
        g = priced.groupby([*keys, "ship_day"])[["off", "full"]].sum()
        ratio = (g["off"] / g["full"]).unstack("ship_day").reindex(columns=days)
        return ratio.ffill(axis=1).shift(1, axis=1)

    own = last_before(KEYS).reindex(index).to_numpy(dtype=float)
    item = last_before(["SKU"]).reindex(index.get_level_values("SKU")).to_numpy(dtype=float)
    total = priced.groupby("ship_day")[["off", "full"]].sum().reindex(days).fillna(0.0)
    recent = total.rolling(RECENT_DAYS, min_periods=1).sum().shift(1)
    recent = (recent["off"] / recent["full"]).where(days <= cutoff + pd.Timedelta(days=1)).ffill()
    out = np.where(np.isnan(own), item, own)
    out = np.where(np.isnan(out), recent.fillna(0.0).to_numpy()[None, :], out)
    return pd.DataFrame(out.astype(np.float32), index=index, columns=days)


def read_scenario(path, known):
    """The rows of a --discount-file, checked: SKU, site, pin (the customer's postal code), start,
    end and discount. known: past sales, for the list prices. Raises ValueError on bad rows."""
    d = pd.read_csv(path, sep="\t", dtype=str)
    d.columns = d.columns.str.strip().str.lower()
    d = d.rename(columns={"sku": "SKU", "sku_id": "SKU", "asin": "SKU", "site_code": "site",
                          "postal_code": "pin", "start_date": "start", "end_date": "end"})
    prices = "discount_pct" not in d.columns and "avg_our_price" in d.columns
    needed = ["SKU", "pin", "ship_day", *PRICES] if prices else ["SKU", "discount_pct"]
    if not set(needed) <= set(d.columns) or d.columns.duplicated().any():
        raise ValueError(f"{path}: needs the columns sku and discount_pct, or asin, postal_code, "
                         f"ship_day, {' and '.join(PRICES)}")
    d = d.apply(lambda c: c.astype("string").str.strip()
                .str.replace(" 00:00:00", "", regex=False).replace("", pd.NA))
    problems = {"SKU is empty": d["SKU"].isna()}
    if prices:                          # one row per item, postal code and day
        problems["postal_code or ship_day is empty"] = d["pin"].isna() | d["ship_day"].isna()
        d["start"] = d["end"] = d["ship_day"]
    d = d.reindex(columns=["SKU", "site", "pin", "start", "end", "discount_pct", *PRICES]).astype("string")
    d["pin"] = d["pin"].str.upper()
    if prices:
        price, off = (pd.to_numeric(d[c], errors="coerce").astype(float) for c in PRICES)
        problems["avg_our_price or avg_discount_amt is not a valid amount"] = ~(price.gt(0)
                                                                                & off.ge(0))
        # Against the last known list price, so that a changed price counts as a discount too.
        usable = known[known["list_price"].notna()].sort_values("ship_day", kind="stable")
        listed = usable.groupby(["SKU", "pin"])["list_price"].last().rename("known")
        listed = d[["SKU", "pin"]].merge(listed.reset_index(), how="left")["known"]
        d["discount"] = (1 - price / listed.fillna(price + off)).clip(lower=0)
    else:
        d["discount"] = pd.to_numeric(d["discount_pct"], errors="coerce").astype(float) / 100
        problems["discount_pct is not from 0 to below 100"] = ~d["discount"].between(
            0, 1, inclusive="left")
    for name in ("start", "end"):
        day = pd.to_datetime(d[name], format="%Y-%m-%d", errors="coerce")
        problems[f"{name} date is not YYYY-MM-DD"] = d[name].notna() & day.isna()
        d[name] = day
    problems["end date is before start date"] = d["end"] < d["start"]
    errors = [f"{text} (line {', '.join(str(i + 2) for i in d.index[bad][:5])})"
              for text, bad in problems.items() if bad.any()]
    if errors:
        raise ValueError(f"{path}: " + "; ".join(errors))
    return d[["SKU", "site", "pin", "start", "end", "discount"]]


def apply_scenario(table, scenario, known, cutoff):
    """Set a scenario's discounts on the days after cutoff.

    Rows without a postal code set the discount of the site. Rows with one then move it by that
    postal code's share of the item's past units there: 10% at the site and 30% for a postal code
    with a quarter of the units make 15%. Among rows for the same thing, the last one wins.
    """
    pairs = table.index.to_frame(index=False).set_axis(["SKU", "at"], axis=1)
    pairs["pair"] = np.arange(len(pairs))
    units = known.groupby(["SKU", "postal_code", "pin"])["units"].sum().rename("share")
    shares = (units / units.groupby(level=[0, 1]).transform("sum")).reset_index()
    shares = shares.rename(columns={"postal_code": "at"}).merge(pairs, on=["SKU", "at"])
    first = table.columns.get_loc(cutoff) + 1
    days = table.columns[first:]
    rows = scenario.assign(row=np.arange(len(scenario)),
                           start=days.searchsorted(scenario["start"].fillna(days[0])),
                           end=days.searchsorted(scenario["end"].fillna(days[-1]), side="right"))
    whole = rows[rows["pin"].isna()].drop(columns="pin").merge(pairs, on="SKU")
    part = rows[rows["pin"].notna()].merge(shares, on=["SKU", "pin"])
    whole, part = (r[r["site"].isna() | r["site"].eq(r["at"])].sort_values("row")
                   for r in (whole, part))
    unknown = len(rows) - len(set(whole["row"]) | set(part["row"]))
    if unknown:
        print(f"[discount] WARNING: {unknown} row(s) of the discount file match no item with past "
              "sales there, so they change nothing")

    def by_day(r):
        r = r.loc[r.index.repeat((r["end"] - r["start"]).clip(lower=0))].copy()
        r["day"] = first + r["start"] + r.groupby(["row", "pair"]).cumcount()
        return r

    whole = by_day(whole).drop_duplicates(["pair", "day"], keep="last")
    part = by_day(part).drop_duplicates(["pair", "pin", "day"], keep="last")
    values = table.to_numpy(dtype=float, copy=True)
    values[whole["pair"], whole["day"]] = whole["discount"]
    change = part["share"] * (part["discount"] - values[part["pair"], part["day"]])
    np.add.at(values, (part["pair"].to_numpy(), part["day"].to_numpy()), change.to_numpy())
    changed = len(set(whole["pair"]) | set(part["pair"]))
    if not changed:
        raise ValueError("the discount file changes no forecast day of any known item")
    print(f"[discount] scenario: {changed:,} of {len(table):,} SKU x site pairs changed")
    return pd.DataFrame(values.clip(0, 1).astype(np.float32), index=table.index,
                        columns=table.columns)


def load_discounts(args, cutoff, horizon=None):
    """Table for a run of baseline.py or demand.py, or None without --discount.

    horizon: days to forecast. None (a backtest) covers every day of the sales file, for all items.
    """
    if not args.discount:
        return None
    cutoff = pd.Timestamp(cutoff).normalize()
    sales, priced = read_discounts(args.sales)
    if horizon is None:
        last = sales["ship_day"].max()
        table = discount_table(sales, priced, cutoff, last)
        refresh = getattr(args, "refresh_days", 0)      # blocks use the newest discounts
        for origin in pd.date_range(cutoff, last, freq=f"{refresh}D")[1:] if refresh else []:
            later = table.columns > origin
            table.loc[:, later] = discount_table(sales, priced, origin, last).loc[:, later]
        return table
    known = sales[sales["ship_day"] <= cutoff]
    table = discount_table(known, priced, cutoff,
                           cutoff + pd.Timedelta(days=horizon))
    if args.discount_file:
        table = apply_scenario(table, read_scenario(args.discount_file, known), known, cutoff)
    return table
