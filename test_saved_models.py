import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

import demand
import pipeline
import saved_models

DAYS = pd.date_range("2026-01-01", "2026-04-30")
CUTOFF = DAYS[-1]


def sales(seed=0):
    rng = np.random.default_rng(seed)
    pairs = pd.MultiIndex.from_product([[f"SKU-{i}" for i in range(6)], ["S1", "S2"], DAYS],
                                       names=demand.KEYS + ["ship_day"])
    table = pairs.to_frame(index=False)
    table["off"] = rng.choice([0.0, 20.0, 50.0], len(table))
    return table.assign(shipped_units=rng.poisson(3 + table["off"] / 10) + 1.0)


class DemandTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        days = DAYS.append(pd.date_range(CUTOFF + pd.Timedelta(days=1), periods=2))
        self.discounts = (sales().pivot(index=demand.KEYS, columns="ship_day", values="off")
                          .reindex(columns=days).fillna(0.0) / 100).astype(np.float32)

    def run_model(self, table=None, discounts=None, model_dir="same", last_day=2):
        return demand.forecast_table(
            sales() if table is None else table, pd.DatetimeIndex([]), CUTOFF, 1, last_day,
            discounts=self.discounts if discounts is None else discounts,
            model_dir=self.folder if model_dir == "same" else None)

    def files(self):
        return {os.path.join(folder, name): os.stat(os.path.join(folder, name)).st_mtime_ns
                for folder, _, names in os.walk(self.folder) for name in names}

    def test_scenario_reuses_the_models_and_gives_the_same_forecast_as_training(self):
        self.run_model()
        files = self.files()
        self.assertEqual(len(files), 2)
        scenario = self.discounts.copy()
        scenario.loc[:, scenario.columns > CUTOFF] = 0.5
        reused = self.run_model(discounts=scenario)
        self.assertEqual(self.files(), files)                   # nothing trained or rewritten
        pd.testing.assert_frame_equal(reused, self.run_model(discounts=scenario, model_dir=None),
                                      check_exact=True)
        self.assertGreater(reused["forecast_units"].sum(),
                           self.run_model()["forecast_units"].sum())

    def test_other_history_trains_new_models(self):
        self.run_model(last_day=1)
        self.run_model(sales(seed=1), last_day=1)
        history = self.discounts.copy()
        history.iloc[0, 0] = 0.9
        self.run_model(discounts=history, last_day=1)
        self.assertEqual(len(self.files()), 3)


class FingerprintTests(unittest.TestCase):
    def test_every_change_gives_another_name(self):
        table = pd.DataFrame({"a": [1.0, 2.0], "b": pd.Categorical(["x", "y"])})
        names = {saved_models.fingerprint(*parts) for parts in (
            (table,), (table.assign(a=[1.0, 3.0]),), (table.assign(b=pd.Categorical(["x", "x"])),),
            (table.rename(columns={"a": "c"}),), (table, 1), (table, None),
            (table.to_numpy(dtype=object).astype(str),))}
        self.assertEqual(len(names), 7)
        self.assertEqual(saved_models.fingerprint(table, 1),
                         saved_models.fingerprint(table.copy(), 1))


class PipelineTests(unittest.TestCase):
    def test_both_models_are_trained_once_for_all_scenarios(self):
        with tempfile.TemporaryDirectory() as d:
            path = {name: os.path.join(d, name + ".tsv")
                    for name in ("sales", "receipts", "inventory", "plan")}
            data = sales().rename(columns={"postal_code": "Site_Code", "off": "avg_discount_amt"})
            data.assign(postal_code="560001", avg_our_price=100 - data["avg_discount_amt"]).to_csv(
                path["sales"], sep="\t", index=False)
            data.rename(columns={"ship_day": "date", "Site_Code": "site_code"}).assign(
                inventory_start=50, inbound=0).to_csv(path["inventory"], sep="\t", index=False)
            pd.DataFrame({"receipt_date": ["2026-01-05"], "site_code": ["S1"], "SKU": ["SKU-0"],
                          "units_received": [100]}).to_csv(path["receipts"], sep="\t", index=False)
            pd.DataFrame({"sku": ["SKU-0"], "discount_pct": [50]}).to_csv(
                path["plan"], sep="\t", index=False)

            def run(out, *options):
                folder = os.path.join(d, out)
                log = subprocess.run(
                    [sys.executable, pipeline.__file__, "--as-of", str(CUTOFF.date()),
                     "--horizon", "30", "--sales", path["sales"],
                     "--receipts-file", path["receipts"], "--inventory-file", path["inventory"],
                     "--sku-site-file", os.path.join(d, "sku_site.tsv"), "--outdir", folder,
                     *options], check=True, capture_output=True, text=True).stdout
                name = next(n for n in os.listdir(folder) if n.startswith(str(CUTOFF.date())))
                return log, pd.read_csv(os.path.join(folder, name, "forecast.tsv"), sep="\t")

            models = ("--model-dir", os.path.join(d, "models"))
            run("plan", "--discount", *models)
            saved = {n for _, _, names in os.walk(models[1]) for n in names}
            self.assertEqual(len(saved), 3)                     # 1 client model, 2 demand days
            log, reused = run("scenario", "--discount-file", path["plan"], *models)
            self.assertIn("2 of 2 demand models loaded", log)
            self.assertEqual({n for _, _, names in os.walk(models[1]) for n in names}, saved)
            _, trained = run("trained", "--discount-file", path["plan"])
            pd.testing.assert_frame_equal(reused, trained, check_exact=True)


if __name__ == "__main__":
    unittest.main()
