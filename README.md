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

## Data rules

- Put client input files in `data/client/` and write results to `forecast_runs/`.
- Holidays come from `data/external/holiday.tsv` (`ship_day`, `holiday_name`, `holiday_type`).
  Add the next year's holidays before forecasting into that year.
- Price columns in the input are ignored: prices exist only on days with a sale, so they leak
  the answer.
