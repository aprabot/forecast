"""Weather flags for the client and demand models, one set per site and day.

  temp_high / temp_medium / temp_low   daily mean temperature above the site's 80th percentile,
                                       between the two, or below its 20th percentile
  rain                                 1 when the site gets at least 2.5 mm that day, else 0

Input: a TSV with one row per postal code and day: postal_code, ship_day (YYYY-MM-DD), temp_mean
(Celsius) and precip_mm. A site's weather is the average over the postal codes it ships to, weighted
by their units. The weights and percentiles use only days up to the cut-off.

Weather after the cut-off
  backtest  the weather that really happened. That is the best case: live, nobody knows it.
  forecast  days after --as-of use the file as far as it goes: real weather when the sales data
            is older than today, or a weather forecast. Later days get the flags of the same date
            a year earlier. --temperature or --rain sets every forecast day instead (a scenario).
            For a past --as-of, leave later weather out of the file to see what was knowable.

Limits: with about a year of sales, cold days come in one season only, so a temperature effect
cannot be told apart from other changes at that time. The demand model also takes the growth of the whole
business on each day out of training, so it cannot learn an effect that is the same for all items.
Small corrections of recent weather can move a forecast a lot: use final data where it exists, and
treat scenarios as estimates.
"""
import pandas as pd

from forecast import parse_ship_days, read_sales

TEMPERATURE = {"high": "temp_high", "medium": "temp_medium", "low": "temp_low"}
FLAGS = [*TEMPERATURE.values(), "rain"]
RAIN_MM = 2.5
COLUMNS = ["postal_code", "ship_day", "temp_mean", "precip_mm"]


def add_arguments(ap):
    ap.add_argument("--weather", default=None,
                    help="TSV of daily weather per postal code (postal_code, ship_day, temp_mean, "
                         "precip_mm): adds the weather flags of weather.py. Off by default")
    ap.add_argument("--temperature", choices=["expected", *TEMPERATURE], default="expected",
                    help="forecast with --weather: temperature of every forecast day. "
                         "expected = from the file, then same date last year")
    ap.add_argument("--rain", choices=["expected", "yes", "no"], default="expected",
                    help="forecast with --weather: rain on every forecast day. "
                         "expected = from the file, then same date last year")


def check_arguments(ap, args, backtest=False):
    if (args.temperature, args.rain) != ("expected", "expected"):
        if not args.weather:
            ap.error("--temperature and --rain need --weather")
        if backtest:
            ap.error("--temperature and --rain are for forecast; a backtest uses the real weather")


def run_suffix(args):
    """Added to output names, so that runs with other weather do not overwrite each other."""
    if not args.weather:
        return ""
    return ("_weather" + ("" if args.temperature == "expected" else f"_temp-{args.temperature}")
            + ("" if args.rain == "expected" else f"_rain-{args.rain}"))


def site_flags(weather, sales, cutoff):
    """Flags per site (in postal_code) and day, for every day of `weather`.

    sales: Site_Code, postal_code, ship_day, shipped_units. A site without sales up to the cut-off
    gets the postal codes of all sites.
    """
    past = sales[sales["ship_day"] <= cutoff]
    units = (past.groupby(["Site_Code", "postal_code"])["shipped_units"].sum().clip(lower=0)
             .rename("weight").reset_index())
    pooled = units.groupby("postal_code", as_index=False)["weight"].sum()
    tables = []
    for site in sorted(sales["Site_Code"].unique()):
        weights = units[units["Site_Code"] == site]
        if weights["weight"].sum() <= 0:
            weights = pooled
        rows = weather.merge(weights[["postal_code", "weight"]], on="postal_code")
        if rows["weight"].sum() <= 0:
            raise ValueError(f"no weather for the postal codes of site {site}")
        values = rows[["temp_mean", "precip_mm"]].mul(rows["weight"], axis=0)
        total = rows.groupby("ship_day")["weight"].sum()
        daily = values.groupby(rows["ship_day"]).sum().div(total, axis=0)
        low, high = daily.loc[daily.index <= cutoff, "temp_mean"].quantile([0.2, 0.8])
        flags = pd.DataFrame({"postal_code": site,
                              "temp_high": daily["temp_mean"] > high,
                              "temp_medium": daily["temp_mean"].between(low, high),
                              "temp_low": daily["temp_mean"] < low,
                              "rain": daily["precip_mm"] >= RAIN_MM})
        tables.append(flags.astype({flag: "int8" for flag in FLAGS}).reset_index())
    return pd.concat(tables, ignore_index=True)[["postal_code", "ship_day", *FLAGS]]


def future_flags(flags, cutoff, horizon, temperature="expected", rain="expected"):
    """Fill the forecast days: weather in the file, else last year's; or the chosen weather."""
    past = flags[flags["ship_day"] <= cutoff]
    days = pd.DataFrame({"ship_day": pd.date_range(cutoff + pd.Timedelta(days=1), periods=horizon)})
    days["last_year"] = days["ship_day"] - pd.DateOffset(years=1)
    future = (past[["postal_code"]].drop_duplicates().merge(days, how="cross")
              .merge(past.rename(columns={"ship_day": "last_year"}),
                     on=["postal_code", "last_year"], how="left"))
    in_file = future[["postal_code", "ship_day"]].merge(flags, how="left")
    future[FLAGS] = in_file[FLAGS].combine_first(future[FLAGS])
    known = in_file.loc[in_file["rain"].notna(), "ship_day"]
    print(f"[weather] {known.nunique()} of {horizon} forecast days are in the weather file"
          + (f" (up to {known.max().date()})" if len(known) else "")
          + "; the others use the same date last year")
    if temperature != "expected":
        for name, flag in TEMPERATURE.items():
            future[flag] = int(name == temperature)
    if rain != "expected":
        future["rain"] = int(rain == "yes")
    unknown = future[FLAGS].isna().any(axis=1)
    if unknown.any():
        first = future.loc[unknown, "ship_day"].min().date()
        raise ValueError(f"no weather for {first} or a year before it: "
                         "add it to the file, or set both --temperature and --rain")
    future[FLAGS] = future[FLAGS].astype("int8")
    return pd.concat([past, future[past.columns]], ignore_index=True)


def load_flags(args, cutoff, horizon=None):
    """Flags for a run of baseline.py or demand.py, or None without --weather.

    horizon: days to forecast. None (a backtest) keeps the real weather after the cut-off.
    """
    if not args.weather:
        return None
    cutoff = pd.Timestamp(cutoff).normalize()
    weather = pd.read_csv(args.weather, sep="\t", dtype={"postal_code": str}, usecols=COLUMNS)
    weather["ship_day"] = parse_ship_days(weather["ship_day"], args.weather)
    weather["postal_code"] = weather["postal_code"].str.strip()
    sales = read_sales(args.sales)
    if weather[COLUMNS].isna().any().any() or weather.duplicated(["postal_code", "ship_day"]).any():
        raise ValueError(f"{args.weather}: empty values or repeated postal_code and ship_day")
    flags = site_flags(weather, sales, cutoff)
    if horizon is None:
        print("[weather] backtest with the real weather of the test period: the best case")
        return flags
    print(f"[weather] forecast days: temperature {args.temperature}, rain {args.rain}")
    return future_flags(flags, cutoff, horizon, args.temperature, args.rain)
