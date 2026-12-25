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

## Data rules

- Input: one TSV row per shipment with `ship_day` (YYYY-MM-DD), `SKU` (or `asin`), `postal_code`
  and `shipped_units`. To forecast per SKU x site, put the site code in `postal_code`.
- Put client input files in `data/client/` and write results to `forecast_runs/`.
- Holidays come from `data/external/holiday.tsv` (`ship_day`, `holiday_name`, `holiday_type`).
  Add the next year's holidays before forecasting into that year.
- Price columns in the input are ignored: prices exist only on days with a sale, so they leak
  the answer.
