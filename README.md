# Demand forecast

Daily demand forecast with LightGBM (Python 3.13).

> This repository is public. Never commit client data or results. `data/client/`, `forecast_runs/`
> and `outputs/` are ignored by git.

## Set up

Install [uv](https://docs.astral.sh/uv/), then from the repo root:

```bash
uv sync
uv run python forecast.py --help
```

`uv run python <script>` runs a script in the project environment the same way on Windows, macOS
and Linux.

Run the tests:

```bash
uv run python -m unittest
```

## Client model

`baseline.py` runs the client model (SKU x site LightGBM): what will ship in the next 4 weeks,
given stock. It reads `with_price.tsv`, `receipts.tsv` and `inventory.tsv` from `data/client/`.

```bash
uv run python baseline.py backtest --train-end 2026-07-25 2026-08-25
uv run python baseline.py forecast --as-of 2026-11-26
```

**Future deliveries are not known by default**: the model uses the stock on hand and past
deliveries, and assumes nothing else arrives. To include purchase orders, pass a TSV with the
columns `receipt_date` (expected arrival), `site_code`, `SKU` and `units_received`:

```bash
uv run python baseline.py forecast --as-of 2026-11-26 --planned-deliveries orders.tsv
```

If an order has no arrival date, leave `receipt_date` empty: it is estimated. The order is expected
one average delivery gap after its `order_date` or, without one, after the vendor's previous
delivery. The gap is measured per vendor over the last 3 months of `receipts.tsv`. `--arrival early`
or `--arrival late` moves the estimate by one standard deviation, and `--lead-time-days 14` uses a
known lead time instead.

`backtest --deliveries known` shows the model the deliveries that really arrived. That is the best
case, not the accuracy to expect live.

Results go to `forecast_runs/client/`. Backtests are scored with `score_matrix.py`
(WAPE for total, site and SKU by day, week and month).

## Demand model

`demand.py` forecasts daily sales per SKU x site up to 3 months ahead, without stock or delivery
inputs. It trains one small LightGBM model per day ahead, on all days, and reads only
`with_price.tsv`.

```bash
uv run python demand.py backtest --train-end 2026-08-25 --horizon 93
uv run python demand.py forecast --as-of 2026-11-26
```

Sales are lower than demand while an item is out of stock, so items that are often out of stock can
be forecast too low.

## Both models together

`pipeline.py` makes one forecast: the client model for the first 4 weeks, then the demand model up
to 12 weeks. The `model` column says which model made each row.

```bash
uv run python pipeline.py --as-of 2026-11-26
uv run python pipeline.py --as-of 2026-11-26 --planned-deliveries orders.tsv
```

The result is `forecast_runs/pipeline/<as-of>/forecast.tsv`. The two models answer different
questions, so the total can jump on day 29.

## Weather

`--weather FILE` adds weather to `baseline.py`, `demand.py` and `pipeline.py`. It is off by default,
and without it the forecasts do not change. The file is a TSV with one row per postal code and day:
`postal_code`, `ship_day`, `temp_mean` (Celsius) and `precip_mm`. Each site and day gets four flags:

- `temp_high`, `temp_medium`, `temp_low`: above the site's 80th percentile, in between, or below its
  20th percentile
- `rain`: at least 2.5 mm that day

On the website this is the "Use weather signal" box of a scenario: ticked, the runner passes
`--weather` and both models use all four flags; not ticked, it leaves the option out. Sales and weather
files are accepted as the website writes them (lower-case headers, `asin` for the SKU).

Forecast days use the file as far as it goes: add the real weather when the sales data is older than
today, or a weather forecast. Later days use the same date last year, so the file must reach back a
year before them. To compare scenarios, set the weather of all forecast days yourself:

```bash
uv run python pipeline.py --as-of 2026-11-26 --weather data/client/weather.tsv
uv run python pipeline.py --as-of 2026-11-26 --weather data/client/weather.tsv --temperature high --rain yes
```

Every combination is saved in its own folder. Treat scenarios as rough
estimates: a year of sales has one cold season, and small corrections of recent weather can move a
forecast a lot. Download the last months again before a run, because weather services correct them.
A backtest uses the real weather of the test period. That is the best case, not the accuracy to
expect live.

## Discount

`--discount` adds the discount to `baseline.py`, `demand.py` and `pipeline.py`. It is off by default,
and without it the forecasts do not change. The sales file then also needs `avg_our_price` (the price
after the discount) and `avg_discount_amt`. The input is the discount as a share of the price before
discount. A price exists only on days with a sale, so each day gets the last discount known before it.
Forecast days keep the last discount known at `--as-of`.

To compare scenarios, pass the discount of each item for the forecast days. `--discount-file` turns
`--discount` on, so it is the only option the website has to add for a scenario:

```bash
uv run python pipeline.py --as-of 2026-11-26 --discount
uv run python pipeline.py --as-of 2026-11-26 --discount-file plan.tsv
```

`plan.tsv` is tab-separated, one row per item:

| Column | Meaning |
|---|---|
| `sku` (or `asin`) | the item |
| `discount_pct` | 0 to below 100: 0 is no discount, 30 is 30% off |
| `site_code` | optional: only this site; empty means every site |
| `postal_code` | optional: only customers there; empty means all of them |
| `start_date`, `end_date` | optional, YYYY-MM-DD: only these days; empty means every forecast day |

Items that are not in the file keep their last known discount. The models work per site, so the discount
of one postal code counts by its share of the item's past units at that site.

The price file that the website makes from discount schemes (percent or flat amount off) and price
changes works too, under its own option name: `--future-prices scenario_prices.tsv`, with `asin`,
`postal_code`, `ship_day`, `avg_our_price` and `avg_discount_amt`.

Compare a scenario with a `--discount`
run, not with a run without discounts: those are different models. A higher discount never lowers the
forecast of a day by itself. Treat the size of the effect as an estimate: the discount on days without
a sale is not known, and little changes above the discounts seen in the past. The output folder is
named after the file, so give every scenario its own file name.

## Saved models

`--model-dir DIR` on `baseline.py forecast`, `demand.py forecast` and `pipeline.py` trains once and
reuses the models for later scenarios:

```bash
uv run python pipeline.py --as-of 2026-11-26 --discount --model-dir models
uv run python pipeline.py --as-of 2026-11-26 --discount-file plan.tsv --model-dir models
```

The first run trains and saves. The second one only forecasts, and gives the same result as training
again. Other discounts, weather or purchase orders on the forecast days use the same models. New sales,
another `--as-of`, turning weather or discounts on or off, or changed code train new ones. The log
says `[models] using the saved model` or `[models] saved the model`. Train and forecast in the same
environment: another system can round the training data differently and would then train again.

The files list item codes: keep them as private as the sales data. Old models are never deleted.

## Stock plan

`--stock-file FILE` on `pipeline.py` also works out the stock needed and the units to order for every
SKU x site and day. It is off by default, and the forecast itself does not change.

```bash
uv run python pipeline.py --as-of 2026-11-26 --stock-file stock.csv
```

`stock.csv` (or TSV) is the file of the website's stock upload:

| Column | Meaning |
|---|---|
| `sku`, `site_code` | the item and the site, spelled as in the sales file |
| `on_hand` | units in stock |
| `as_of` | day of the count, YYYY-MM-DD. Without it, the count is taken as of `--as-of` |
| `in_transit`, `open_po` | optional units on the way, arriving one lead time after the count |

Only the newest count in the file is used. An older count is brought up to date with the sales and
receipts since. `--planned-deliveries` replaces `in_transit` and `open_po`.

- **Lead time**: average days between deliveries of the SKU in `receipts.tsv`, at most 60
  (`--lead-time-cap`). A SKU with fewer than two deliveries gets the median of its vendor.
- **Stock needed**: daily demand x lead time / 2 + safety stock.
- **Order target**: daily demand x lead time + safety stock.
- **To order**: order target - future stock - units on the way.
- **Safety stock**: Z x sqrt(lead time x sd_demand^2 + daily demand^2 x sd_lead_time^2), for stock
  availability of 50%, 75% and 90%.

Demand is half the demand model from day 1 and half the mean of the last 30 days. The client model is
not used, because it is held down by low stock.

The results are next to `forecast.tsv`: `stock_plan.tsv` has one row per SKU x site, and
`stock_plan.json` is for the website:

| Field | Meaning |
|---|---|
| `schema_version`, `stock_counted_on`, `lead_time_cap`, `service_levels` | settings |
| `days` | the days of the lists below. The last 59 forecast days have no full lead time left |
| `doubtful_sites` | sites counted as empty that sold in the last 28 days: check the count |
| `items[]` | one per `sku` x `site_code`: `on_hand`, `on_order`, `lead_time`, `lead_time_uncapped`, `lead_time_source` (`own`, `vendor` or `all`), `sold_before` |
| only if `sold_before` | `daily_demand`, `demand_28d`, `stockout_date`, `future_stock[]`, `levels` |
| `levels["50"]`, `["75"]`, `["90"]` | `to_order` on the first day, `order_date` and `order_date_units`, `stock_needed[]`, `order_target[]` |

Limits: the days between deliveries say how often stock comes, not how long a supplier takes. An item
that never sold at a site has no forecast, so nothing is ordered for it. The forecast can be too high
after a sales peak, and then so are the orders. Treat stockout dates as a rough guide.

## Data rules

- Input: one TSV row per shipment with `ship_day` (YYYY-MM-DD), `SKU` (or `asin`), `postal_code`
  and `shipped_units`. To forecast per SKU x site, put the site code in `postal_code`.
- Put client input files in `data/client/` and write results to `forecast_runs/`.
- Holidays come from `data/external/holiday.tsv` (`ship_day`, `holiday_name`, `holiday_type`).
  Add the next year's holidays before forecasting into that year.
- Prices are never a model input: they exist only on days with a sale, so they leak the answer.
  `--discount` uses only the discount known before each day.
