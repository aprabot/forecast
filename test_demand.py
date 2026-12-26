import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

import demand
import pipeline
import weather

DAYS = pd.date_range("2026-01-01", periods=120)
CUTOFF = DAYS[-1]
HOLIDAYS = pd.DatetimeIndex(["2026-01-26"])


def sales(days=DAYS, skus=12, seed=0):
    """Made-up sales of a few SKUs at two sites, about 4 units a day each."""
    rng = np.random.default_rng(seed)
    index = pd.MultiIndex.from_product([[f"SKU-{i:02d}" for i in range(skus)], ["S1", "S2"], days],
                                       names=demand.KEYS + ["ship_day"])
    frame = index.to_frame(index=False)
    return frame.assign(shipped_units=rng.poisson(4, len(frame)).astype(float))


class DemandTests(unittest.TestCase):
    def test_steady_sales_give_a_steady_forecast(self):
        table = demand.forecast_table(sales(), HOLIDAYS, CUTOFF, 1, 3)
        self.assertEqual(table["ship_day"].nunique(), 3)
        self.assertEqual(len(table), 24 * 3)
        self.assertAlmostEqual(table["forecast_units"].mean(), 4, delta=0.4)

    def test_nothing_after_the_cutoff_is_used(self):
        later = sales(pd.date_range(CUTOFF + pd.Timedelta(days=1), periods=10), skus=20)
        later["shipped_units"] = 999
        expected = demand.forecast_table(sales(), HOLIDAYS, CUTOFF, 2, 2)
        result = demand.forecast_table(pd.concat([sales(), later]), HOLIDAYS, CUTOFF, 2, 2)
        pd.testing.assert_frame_equal(result, expected)

    def test_days_can_be_forecast_separately(self):
        both = demand.forecast_table(sales(), HOLIDAYS, CUTOFF, 1, 2)
        second = demand.forecast_table(sales(), HOLIDAYS, CUTOFF, 2, 2)
        np.testing.assert_allclose(both.loc[both["ship_day"] > both["ship_day"].min(),
                                            "forecast_units"], second["forecast_units"])

    def test_days_without_a_sale_count_as_zero(self):
        matrix = demand.daily_matrix(sales(DAYS[:-5]), CUTOFF)
        self.assertEqual(matrix.shape[1], len(DAYS))
        self.assertEqual(matrix.iloc[:, -5:].to_numpy().sum(), 0)

    def test_new_pairs_are_scored_with_a_zero_forecast(self):
        day = CUTOFF + pd.Timedelta(days=1)
        table = pd.DataFrame({"SKU": ["A"], "postal_code": ["S1"], "ship_day": [day],
                              "forecast_units": [2.0]})
        new = pd.DataFrame({"SKU": ["B"], "postal_code": ["S1"], "ship_day": [day],
                            "shipped_units": [5.0]})
        scored = demand.add_actuals(table, new).set_index("SKU")
        self.assertEqual(scored.loc["B", ["forecast_units", "actual_units"]].tolist(), [0, 5])
        self.assertEqual(scored.loc["A", ["forecast_units", "actual_units"]].tolist(), [2, 0])

    def test_too_little_history_fails_loudly(self):
        with self.assertRaisesRegex(ValueError, "at least 140 days"):
            demand.forecast_table(sales(), HOLIDAYS, CUTOFF, 1, 84)


class PipelineTests(unittest.TestCase):
    def part(self, first, last):
        return pd.DataFrame({"SKU": "A", "postal_code": "S1", "forecast_units": 1.0,
                             "ship_day": [CUTOFF + pd.Timedelta(days=d)
                                          for d in range(first, last + 1)]})

    def test_client_first_then_demand(self):
        table = pipeline.join_forecasts(self.part(1, 28), self.part(29, 84), CUTOFF, 84)
        self.assertEqual(table["model"].tolist(), ["client"] * 28 + ["demand"] * 56)

    def test_gaps_and_overlaps_are_rejected(self):
        for client, later in [((1, 28), (30, 84)), ((1, 28), (28, 84)), ((1, 27), (28, 84))]:
            with self.subTest(client=client, later=later), self.assertRaises(ValueError):
                pipeline.join_forecasts(self.part(*client), self.part(*later), CUTOFF, 84)

    def test_both_models_run_end_to_end(self):
        self.assertEqual(self.run_both_models(str(CUTOFF.date())), [])

    def test_weather_box_ticked_on_the_website(self):
        """Ticked, the website adds --weather FILE; the demand flags are tested in test_weather."""
        used = self.run_both_models(f"{CUTOFF.date()}_weather", website=True)
        self.assertEqual(sorted(used), sorted(weather.FLAGS))

    def test_weather_box_not_ticked_on_the_website(self):
        self.assertEqual(self.run_both_models(str(CUTOFF.date()), website=True, ticked=False), [])

    def test_discount_scenario_reaches_both_models(self):
        used = self.run_both_models(f"{CUTOFF.date()}_discount-plan", website=True, ticked=False,
                                    discount_file=True)
        self.assertEqual(used, ["discount"])

    def run_both_models(self, folder, website=False, ticked=True, discount_file=False):
        """Run pipeline.py on made-up data; returns the weather and discount inputs the client
        model used."""
        with tempfile.TemporaryDirectory() as d:
            path = {name: os.path.join(d, name + ".tsv")
                    for name in ("sales", "receipts", "inventory", "sku_site")}
            data = sales(skus=4).rename(columns={"postal_code": "Site_Code"})
            upload = data.assign(postal_code="560001", avg_our_price=80.0, avg_discount_amt=20.0)
            if website:         # headers and dates as the website writes an Excel upload
                upload = upload.rename(columns={"SKU": "asin", "Site_Code": "site_code"})
                upload["ship_day"] = upload["ship_day"].dt.strftime("%Y-%m-%d 00:00:00")
            upload.to_csv(path["sales"], sep="\t", index=False)
            stock = data.rename(columns={"ship_day": "date", "Site_Code": "site_code"})
            stock.assign(inventory_start=50, inbound=0).to_csv(path["inventory"], sep="\t",
                                                               index=False)
            pd.DataFrame({"receipt_date": ["2026-01-05"], "site_code": ["S1"], "SKU": ["SKU-00"],
                          "units_received": [100]}).to_csv(path["receipts"], sep="\t", index=False)
            box = ()
            if website and ticked:
                days = pd.date_range("2025-01-01", CUTOFF)
                path["weather"] = os.path.join(d, "weather.tsv")
                pd.DataFrame({"postal_code": "560001", "precip_mm": 0.0, "is_hot": 0,
                              "ship_day": days.strftime("%Y-%m-%d 00:00:00"),
                              "temp_mean": np.arange(len(days)) % 40}
                             ).to_csv(path["weather"], sep="\t", index=False)
                box = ("--weather", path["weather"])
            if discount_file:
                path["plan"] = os.path.join(d, "plan.tsv")
                pd.DataFrame({"sku": ["SKU-00"], "discount_pct": [50]}).to_csv(
                    path["plan"], sep="\t", index=False)
                box += ("--discount-file", path["plan"])
            subprocess.run([sys.executable, pipeline.__file__, "--as-of", str(CUTOFF.date()),
                            "--horizon", "30", "--sales", path["sales"],
                            "--receipts-file", path["receipts"],
                            "--inventory-file", path["inventory"],
                            "--sku-site-file", path["sku_site"], "--outdir", d, *box],
                           check=True, capture_output=True, text=True)
            weights = pd.read_csv(os.path.join(d, folder, "client", f"forecast_{folder}",
                                               "model_weights.tsv"), sep="\t")
            table = pd.read_csv(os.path.join(d, folder, "forecast.tsv"), sep="\t")
        self.assertEqual(table.groupby("model")["ship_day"].nunique().to_dict(),
                         {"client": 28, "demand": 2})
        self.assertEqual(len(table), 8 * 30)
        self.assertTrue(table["forecast_units"].between(0, 20).all())
        return [name for name in weights.iloc[:, 0] if name in [*weather.FLAGS, "discount"]]


if __name__ == "__main__":
    unittest.main()
