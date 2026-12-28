import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

import pipeline
import stock_plan
from test_demand import CUTOFF, DAYS, sales

DAY = pd.Timedelta(days=1)


def receipts(rows):
    table = pd.DataFrame(rows, columns=["SKU", "vendor", "day"])
    return table.assign(day=pd.to_datetime(table["day"]), postal_code="S1", units=1.0)


class LeadTimeTests(unittest.TestCase):
    def test_average_gap_capped_with_vendor_and_overall_fallback(self):
        r = receipts([("a", "V", "2026-01-01"), ("a", "V", "2026-01-03"),       # one delivery
                      ("a", "V", "2026-01-21"), ("a", "V", "2026-02-20"),       # gaps 20 and 30
                      ("b", "W", "2026-01-01"), ("b", "W", "2026-04-11"),       # gap 100
                      ("c", "V", "2026-01-01")])
        t = stock_plan.lead_times(r, ["a", "b", "c", "d"], pd.Timestamp("2026-06-01"))
        self.assertEqual(t["lead_time"].tolist(), [25, 60, 25, 60])
        self.assertEqual(t["lead_time_uncapped"].tolist(), [25, 100, 25, 62.5])
        self.assertEqual(t["source"].tolist(), ["own", "own", "vendor", "all"])
        np.testing.assert_allclose(t["sd_lead_time"], [5, 12, 5, 12])           # 20% of each

    def test_later_deliveries_are_ignored(self):
        r = receipts([("a", "V", "2026-01-01"), ("a", "V", "2026-01-11"), ("a", "V", "2026-03-11")])
        t = stock_plan.lead_times(r, ["a"], pd.Timestamp("2026-02-01"))
        self.assertEqual(t["lead_time"].tolist(), [10])
        with self.assertRaisesRegex(ValueError, "two deliveries"):
            stock_plan.lead_times(r, ["a"], pd.Timestamp("2026-01-05"))


class FormulaTests(unittest.TestCase):
    def test_stock_needed_and_order_target(self):
        needed, target = stock_plan.stock_levels(np.array([[4.0]]), [14], [10.5], [5], 0.95)
        self.assertAlmostEqual(needed[0, 0], 28 + 75.6, delta=0.1)
        self.assertAlmostEqual(target[0, 0], 56 + 75.6, delta=0.1)
        self.assertAlmostEqual(stock_plan.stock_levels(np.array([[4.0]]), [14], [10.5], [5], 0.5)[0][0, 0], 28)

    def test_future_stock(self):
        start, unmet = stock_plan.project([5], np.full((1, 4), 3.0), np.array([[0, 0, 4.0, 0]]))
        self.assertEqual(start.tolist(), [[5, 2, 4, 1]])
        self.assertEqual(unmet.tolist(), [[0, 1, 0, 2]])

    def test_average_uses_the_lead_time_of_each_item(self):
        units = np.array([[1.0, 2, 3, 4], [1.0, 2, 3, 4]])
        self.assertEqual(stock_plan.daily_average(units, np.array([1, 3]), 2).tolist(), [[1, 2], [2, 3]])


class PlanTests(unittest.TestCase):
    """Two sites sell 4 units a day of every SKU; deliveries come every 10 days."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = lambda name: os.path.join(folder.name, name)
        self.sales = sales(skus=2).assign(shipped_units=4.0)
        days = pd.date_range(CUTOFF + DAY, periods=30)
        pairs = self.sales[["SKU", "postal_code"]].drop_duplicates()
        self.forecast = pairs.merge(pd.DataFrame({"ship_day": days, "forecast_units": 4.0}), how="cross")
        rows = [(d, "S1", sku, 5) for sku in ("SKU-00", "SKU-01") for d in ("2026-01-05", "2026-01-15", "2026-04-28")]
        pd.DataFrame(rows, columns=["receipt_date", "site_code", "SKU", "units_received"]).query(
            "receipt_date != '2026-04-28' or SKU == 'SKU-01'").to_csv(self.path("receipts.tsv"), sep="\t", index=False)

    def plan(self, lines, header="sku,site_code,on_hand,as_of", **options):
        with open(self.path("stock.csv"), "w") as fh:
            fh.write("\n".join([header, *lines]))
        return stock_plan.make_plan(self.sales, self.forecast, self.path("stock.csv"),
                                    self.path("receipts.tsv"), CUTOFF, cap=12, **options)

    def test_order_fills_up_to_the_target(self):
        out, daily, info = self.plan([f"SKU-00,S1,30,{CUTOFF.date()}", f"SKU-00,S2,100,{CUTOFF.date()}",
                                      f"NEW,S1,7,{CUTOFF.date()}"])
        low, high, new = out.loc[("SKU-00", "S1")], out.loc[("SKU-00", "S2")], out.loc[("NEW", "S1")]
        self.assertEqual(low["lead_time"], 10)
        self.assertEqual((low["to_order_50"], low["order_date_50"]), (10, CUTOFF + DAY))    # 4 x 10 - 30
        self.assertEqual(low["stockout_date"], CUTOFF + 8 * DAY)
        # 100 units: below the target of 40 after 16 days of 4 units.
        self.assertEqual((high["to_order_50"], high["order_date_50"], high["order_date_units_50"]),
                         (0, CUTOFF + 17 * DAY, 4))
        self.assertGreater(low["to_order_90"], low["to_order_75"])
        self.assertEqual((new["sold_before"], new["to_order_90"]), (False, 0))
        self.assertEqual(len(info["days"]), 30 - 12 + 1)

    def test_units_on_the_way_are_not_ordered_again(self):
        header = "sku,site_code,on_hand,as_of,open_po"
        lines = [f"SKU-00,S1,30,{CUTOFF.date()},10"]
        out, daily, _ = self.plan(lines, header)
        self.assertEqual(out.loc[("SKU-00", "S1"), "to_order_50"], 0)
        with open(self.path("orders.tsv"), "w") as fh:
            fh.write(f"site_code\tSKU\tunits_received\torder_date\nS1\tSKU-00\t4\t{CUTOFF.date()}\n")
        out, daily, _ = self.plan(lines, header, orders_file=self.path("orders.tsv"))
        row = out.index.get_loc(("SKU-00", "S1"))
        self.assertEqual(out.iloc[row]["to_order_50"], 6)                       # orders replace open_po
        self.assertEqual(daily["future_stock"][row][8:10].tolist(), [0, 4])     # arrives on day 10

    def test_old_and_new_counts(self):
        old = CUTOFF - 4 * DAY                          # 26 April; SKU-01 got 5 units on the 28th
        out, _, info = self.plan([f"SKU-01,S1,50,{old.date()}", "SKU-01,S1,999,2026-01-01"])
        self.assertEqual(out.loc[("SKU-01", "S1"), "on_hand"], 50 + 5 - 4 * 4)
        self.assertEqual(info["counted_on"], old)
        out, _, info = self.plan([f"SKU-01,S1,50,{(CUTOFF + 3 * DAY).date()}"])
        self.assertEqual(out.loc[("SKU-01", "S1"), "on_hand"], 50)
        self.assertEqual(info["days"][0], CUTOFF + 4 * DAY)
        with self.assertRaisesRegex(ValueError, "leaves 10 forecast days"):
            self.plan([f"SKU-01,S1,50,{(CUTOFF + 20 * DAY).date()}"])

    def test_empty_site_that_still_sells_is_doubtful(self):
        _, _, info = self.plan([f"SKU-00,S1,1,{CUTOFF.date()}", f"SKU-00,S2,0,{CUTOFF.date()}"])
        self.assertEqual(info["doubtful_sites"], ["S2"])

    def test_bad_files_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "on_hand"):
            self.plan(["SKU-00,S1"], header="sku,site_code")
        with self.assertRaisesRegex(ValueError, "not a number .line 2"):
            self.plan([f"SKU-00,S1,ten,{CUTOFF.date()}"])
        with self.assertRaisesRegex(ValueError, "as_of"):
            self.plan(["SKU-00,S1,1,30/04/2026"])


class PipelineTests(unittest.TestCase):
    def test_stock_file_adds_the_plan_and_keeps_the_forecast(self):
        with tempfile.TemporaryDirectory() as d:
            path = {n: os.path.join(d, n + ".tsv") for n in ("sales", "receipts", "inventory", "stock")}
            data = sales(skus=4).rename(columns={"postal_code": "Site_Code"})
            data.assign(postal_code="560001").to_csv(path["sales"], sep="\t", index=False)
            data.rename(columns={"ship_day": "date", "Site_Code": "site_code"}).assign(
                inventory_start=50, inbound=0).to_csv(path["inventory"], sep="\t", index=False)
            pd.DataFrame({"receipt_date": ["2026-01-05", "2026-01-15"], "site_code": "S1", "SKU": "SKU-00",
                          "units_received": 100}).to_csv(path["receipts"], sep="\t", index=False)
            pd.DataFrame({"sku": ["SKU-00", "NEW"], "site_code": "S1", "on_hand": [20, 3],
                          "as_of": CUTOFF.date()}).to_csv(path["stock"], sep="\t", index=False)

            def run(name, *options):
                subprocess.run([sys.executable, pipeline.__file__, "--as-of", str(CUTOFF.date()),
                                "--horizon", "30", "--sales", path["sales"], "--receipts-file", path["receipts"],
                                "--inventory-file", path["inventory"], "--outdir", os.path.join(d, name),
                                "--sku-site-file", os.path.join(d, "sku_site.tsv"), *options],
                               check=True, capture_output=True, text=True)
                return os.path.join(d, name, str(CUTOFF.date()))
            plain = run("plain")
            planned = run("planned", "--stock-file", path["stock"], "--lead-time-cap", "20")
            frames = [pd.read_csv(os.path.join(f, "forecast.tsv"), sep="\t") for f in (plain, planned)]
            self.assertFalse(os.path.exists(os.path.join(plain, "stock_plan.json")))
            with open(os.path.join(planned, "stock_plan.json"), encoding="utf-8") as fh:
                plan = json.load(fh)
        pd.testing.assert_frame_equal(*frames)
        self.assertEqual(len(plan["days"]), 11)
        items = {(i["sku"], i["site_code"]): i for i in plan["items"]}
        self.assertEqual(len(items), 9)
        self.assertNotIn("levels", items["NEW", "S1"])
        level = items["SKU-00", "S1"]["levels"]["75"]
        self.assertGreater(level["to_order"], 10)
        self.assertEqual((level["order_date"], len(level["order_target"])), (plan["days"][0], 11))


if __name__ == "__main__":
    unittest.main()
