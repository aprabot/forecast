import os
import tempfile
import unittest
from argparse import Namespace

import numpy as np
import pandas as pd

import demand
import discount
import forecast

CUTOFF = pd.Timestamp("2026-04-30")
FIRST = CUTOFF + pd.Timedelta(days=1)


def sales(rows):
    """rows: SKU, site, day, units, selling price, discount amount."""
    return pd.DataFrame(rows, columns=["SKU", "Site_Code", "ship_day", "shipped_units",
                                       "avg_our_price", "avg_discount_amt"]).assign(
                                           postal_code="560001")


ROWS = [("A", "S1", "2026-04-01", 1, 90, 10), ("A", "S1", "2026-04-10", 3, 60, 40),
        ("A", "S1", "2026-04-10", 1, 100, 0), ("A", "S2", "2026-04-20", 1, 0, 50),
        ("B", "S1", "2026-04-15", 1, 50, 50), ("A", "S1", "2026-05-05", 1, 10, 90)]


class DiscountTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def args(self, rows=ROWS, scenario=None, **options):
        path = os.path.join(self.folder, "sales.tsv")
        sales(rows).to_csv(path, sep="\t", index=False)
        file = None
        if scenario is not None:
            file = os.path.join(self.folder, "plan.tsv")
            with open(file, "w", encoding="utf-8") as fh:
                fh.write(scenario)
        return Namespace(sales=path, discount=True, discount_file=file, **options)

    def test_each_day_gets_the_discount_known_before_it(self):
        a = discount.load_discounts(self.args(), CUTOFF, 5).loc[("A", "S1")]
        self.assertEqual(a["2026-04-01"], 0)                    # its own sale is not known yet
        self.assertAlmostEqual(a["2026-04-02"], 0.1, places=5)
        self.assertAlmostEqual(a["2026-04-10"], 0.1, places=5)
        self.assertAlmostEqual(a["2026-04-11"], 0.3, places=5)  # (3 x 40 + 0) / (4 x 100)
        self.assertAlmostEqual(a["2026-05-05"], 0.3, places=5)  # nothing after the cut-off
        self.assertEqual(a.index[-1], CUTOFF + pd.Timedelta(days=5))

    def test_item_without_a_usable_price_at_the_site_uses_other_sites_then_all_items(self):
        table = discount.load_discounts(self.args(), CUTOFF, 5)
        self.assertAlmostEqual(table.loc[("A", "S2"), "2026-04-30"], 0.3, places=5)
        self.assertAlmostEqual(table.loc[("B", "S1"), "2026-04-12"], 130 / 500, places=5)

    def test_backtest_blocks_start_from_the_newest_discounts(self):
        rows = [*ROWS, ("C", "S1", "2026-05-20", 1, 100, 0)]
        table = discount.load_discounts(self.args(rows, refresh_days=10), CUTOFF)
        self.assertAlmostEqual(table.loc[("A", "S1"), "2026-05-10"], 0.3, places=5)
        self.assertAlmostEqual(table.loc[("A", "S1"), "2026-05-11"], 0.9, places=5)
        self.assertIn(("C", "S1"), table.index)
        self.assertFalse(table.isna().any().any())

    def test_scenario_changes_only_its_items_sites_and_forecast_days(self):
        plan = discount.load_discounts(self.args(), CUTOFF, 5)
        text = ("asin\tdiscount_pct\tsite_code\tstart_date\tend_date\n"
                "A\t0\tS1\t2026-01-01 00:00:00\t2026-05-02\nB\t40\t\t\t\nUNKNOWN\t10\t\t\t\n")
        table = discount.load_discounts(self.args(scenario=text), CUTOFF, 5)
        pd.testing.assert_frame_equal(table.loc[:, :CUTOFF], plan.loc[:, :CUTOFF])
        pd.testing.assert_series_equal(table.loc[("A", "S2")], plan.loc[("A", "S2")])
        self.assertTrue((table.loc[("A", "S1"), FIRST:"2026-05-02"] == 0).all())
        self.assertAlmostEqual(table.loc[("A", "S1"), "2026-05-03"], 0.3, places=5)
        np.testing.assert_allclose(table.loc[("B", "S1"), FIRST:], 0.4, atol=1e-6)

    def test_postal_code_counts_by_its_share_of_the_units(self):
        path = self.args(scenario="SKU\tdiscount_pct\tpostal_code\nA\t70\t110001\n").sales
        pins = sales([("A", "S1", "2026-04-11", 3, 90, 10), ("A", "S1", "2026-04-11", 1, 90, 10),
                      ("A", "S2", "2026-04-11", 1, 90, 10)]).assign(
                          postal_code=["560001", "110001", "560001"])
        pins.to_csv(path, sep="\t", index=False)
        args = Namespace(sales=path, discount=True,
                         discount_file=os.path.join(self.folder, "plan.tsv"))
        table = discount.load_discounts(args, CUTOFF, 5)
        np.testing.assert_allclose(table.loc[("A", "S1"), FIRST:], 0.1 + 0.25 * 0.6, atol=1e-6)
        np.testing.assert_allclose(table.loc[("A", "S2"), FIRST:], 0.1, atol=1e-6)
        with open(args.discount_file, "a", encoding="utf-8") as fh:
            fh.write("A\t30\t\n")                      # everyone else gets 30%
        table = discount.load_discounts(args, CUTOFF, 5)
        np.testing.assert_allclose(table.loc[("A", "S1"), FIRST:], 0.3 + 0.25 * 0.4, atol=1e-6)

    def test_price_file_of_the_website(self):
        """New price against the last known list price (100 for A), only on the days in the file."""
        text = ("asin\tpostal_code\tship_day\tavg_our_price\tavg_discount_amt\n"
                "A\t560001\t2026-05-01\t60.0\t40.0\n"      # a scheme with 40% or 40 off
                "A\t560001\t2026-05-02\t50.0\t0.0\n"       # a lower price, no discount amount
                "A\t560001\t2026-05-03\t120.0\t0.0\n")     # above the list price: no discount
        a = discount.load_discounts(self.args(scenario=text), CUTOFF, 5).loc[("A", "S1")]
        np.testing.assert_allclose(a["2026-05-01":"2026-05-04"], [0.4, 0.5, 0, 0.3], atol=1e-6)

    def test_bad_scenario_files_are_rejected(self):
        for text, message in (("SKU\tdiscount_pct\nA\t100\n", "below 100 .line 2"),
                              ("SKU\tdiscount_pct\nA\tten\n", "below 100"),
                              ("SKU\tdiscount\nA\t10\n", "needs the columns"),
                              ("SKU\tdiscount_pct\tstart_date\nA\t5\t1/5/2026\n", "start date is"),
                              ("SKU\tdiscount_pct\nZ\t10\n", "changes no forecast day")):
            with self.subTest(text), self.assertRaisesRegex(ValueError, message):
                discount.load_discounts(self.args(scenario=text), CUTOFF, 5)

    def test_off_by_default(self):
        self.assertIsNone(discount.load_discounts(Namespace(discount=False), CUTOFF, 5))
        self.assertEqual(discount.run_suffix(Namespace(discount=False, discount_file=None)), "")


class ModelTests(unittest.TestCase):
    """Both models must learn from the discount and never forecast less for a higher one."""

    def setUp(self):
        self.addCleanup(setattr, forecast, "DISCOUNT", None)
        days = pd.date_range("2026-01-01", CUTOFF)
        pairs = pd.MultiIndex.from_product([[f"SKU-{i}" for i in range(12)], ["S1", "S2"]],
                                           names=demand.KEYS)
        rng = np.random.default_rng(0)
        self.table = pd.DataFrame(rng.choice([0.0, 0.3, 0.6], (len(pairs), len(days) + 1)),
                                  index=pairs, columns=days.append(pd.DatetimeIndex([FIRST])))
        units = 4 + 10 * self.table[days].rename_axis(columns="ship_day")
        self.sales = units.stack().rename("shipped_units").reset_index()

    def scenario(self, value):
        table = self.table.copy()
        table[FIRST] = value
        return table

    def check(self, forecast_of):
        none, some, more = (forecast_of(self.scenario(v)) for v in (0.0, 0.3, 0.6))
        self.assertTrue((none <= some).all() and (some <= more).all())
        self.assertGreater(more.sum(), 1.3 * none.sum())

    def test_demand_model(self):
        self.check(lambda table: demand.forecast_table(
            self.sales, pd.DatetimeIndex([]), CUTOFF, 1, 1, discounts=table)["forecast_units"])

    def test_client_model(self):
        history = self.sales.rename(columns={"SKU": "ASIN", "shipped_units": forecast.TARGET})
        calendar = forecast.load_holiday_calendar(demand.HOLIDAYS)

        def forecast_of(table):
            forecast.DISCOUNT = table
            frame = forecast.add_features(history, calendar)
            forecast.add_discount(frame)
            feats = forecast.feature_columns(frame)
            self.assertEqual(feats[-1], "discount")
            model = forecast.train_lgb(forecast.trainable_rows(frame), feats, num_boost_round=60)
            return forecast.recursive_forecast(model, frame, feats, FIRST, FIRST, 60,
                                               holiday_calendar=calendar)[0]["forecast_units"]
        self.check(forecast_of)

    def test_items_without_a_discount_fail_loudly(self):
        with self.assertRaisesRegex(ValueError, "no discount"):
            demand.forecast_table(self.sales, pd.DatetimeIndex([]), CUTOFF, 1, 1,
                                  discounts=self.table.iloc[1:])
        forecast.DISCOUNT = self.table
        with self.assertRaisesRegex(ValueError, "no discount"):
            forecast.add_discount(pd.DataFrame({"ASIN": ["X"], "postal_code": ["S1"],
                                                "ship_day": [CUTOFF]}))


if __name__ == "__main__":
    unittest.main()
