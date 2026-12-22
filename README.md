# Demand forecast

Daily demand forecast with LightGBM (Python 3.13). The forecast model, data tools and deployment are
added in follow-up pull requests; this README grows with them.

> This repository is public. Never commit client data or results: `data/client/`, `forecast_runs/` and
> `outputs/` (apart from the sample files listed in `.gitignore`) are ignored by git.

## Set up

Install [uv](https://docs.astral.sh/uv/), then from the repo root:

```bash
uv sync
```

`uv run python <script>` runs a script in the project environment, the same way on Windows, macOS and Linux.

## Run it

```bash
# Score the sample backtest in outputs/ at day, SKU x day and SKU x PIN x day
uv run python wape_levels.py
uv run python peak_wape.py
uv run python generate_report.py           # writes outputs/wape_report.html

# Backtest the model. On this version the input is a shipment-level TSV with ASIN, postal_code,
# ship_day and shipped_units columns; SKU-keyed data comes with the model PR. Keep results in an
# ignored folder: outputs/backtest_2025.tsv is a tracked sample and would be overwritten.
uv run python forecast.py --input <shipments.tsv> --no-price --outdir forecast_runs/legacy
uv run python forecast.py --help           # all options
```

Always pass `--no-price`: prices exist only on days with a sale, so they leak the answer.

## Layout

| Path | Contents |
|---|---|
| `forecast.py` | Features, training, backtest and forecast |
| `wape_levels.py`, `peak_wape.py`, `generate_report.py` | Scoring and the HTML report |
| `data/client/` | Client input files (not in git) |
| `outputs/` | Results (not in git, apart from the sample backtest) |
