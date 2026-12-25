import os
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import pandas as pd

import baseline
import forecast

HOLIDAYS = str(Path(__file__).parent / "data" / "external" / "holiday.tsv")


def series(dates, target=1.0, sku="A", site="S1", **cols):
    """One SKU x site series on the given dates."""
    return pd.DataFrame({"ASIN": sku, "postal_code": site, forecast.DATE: dates,
                         forecast.TARGET: target, **cols})


class HolidayFeatureTests(unittest.TestCase):
    def setUp(self):
        self.calendar = forecast.load_holiday_calendar(HOLIDAYS)
        dates = pd.to_datetime(["2026-01-26", "2026-03-03", "2026-03-04", "2026-03-05"])
        self.features = forecast.add_features(series(dates), self.calendar).set_index(forecast.DATE)

    def test_calendar_encodes_event_and_adjacent_days(self):
        f = self.features
        self.assertEqual(f.loc["2026-03-04", "is_holiday"], 1)
        self.assertEqual(f.loc["2026-03-03", "is_holiday_eve"], 1)
        self.assertEqual(f.loc["2026-03-05", "is_holiday_next"], 1)
        self.assertEqual(f.loc["2026-03-03", "days_to_holiday"], 1)
        self.assertEqual(f.loc["2026-03-05", "days_from_holiday"], 1)
        self.assertEqual(f.loc["2026-01-26", "is_holiday"], 1)

    def test_only_generic_holiday_flags(self):
        names = forecast.feature_columns(self.features)
        self.assertEqual([n for n in names if "holiday" in n], forecast.HOLIDAY_COLS)

    def test_bad_calendar_fails_loudly(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "bad.tsv")
            pd.DataFrame({"ship_day": ["26-01-2026"], "holiday_name": ["X"],
                          "holiday_type": ["Fixed date"]}).to_csv(path, sep="\t", index=False)
            with self.assertRaises(ValueError):
                forecast.load_holiday_calendar(path)


class DateParsingTests(unittest.TestCase):
    def test_iso_dates_parse_unchanged(self):
        raw = pd.Series(["2025-11-26", "2026-05-12", "2026-12-05"])
        parsed = forecast.parse_ship_days(raw, "test")
        self.assertEqual([str(d.date()) for d in parsed],
                         ["2025-11-26", "2026-05-12", "2026-12-05"])

    def test_non_iso_dates_fail_loudly(self):
        with self.assertRaises(ValueError):
            forecast.parse_ship_days(pd.Series(["2025-11-26", "26-11-2025"]), "test")


class LoadTests(unittest.TestCase):
    def test_price_columns_are_ignored_and_units_summed(self):
        raw = pd.DataFrame({"ship_day": ["2026-01-01", "2026-01-01"], "SKU": ["A", "A"],
                            "postal_code": ["S1", "S1"], "shipped_units": [1, 2],
                            "avg_our_price": [10.0, 12.0], "avg_discount_amt": [1.0, 0.0]})
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "sales.tsv")
            raw.to_csv(path, sep="\t", index=False)
            agg = forecast.load_and_aggregate(path)
        self.assertEqual(sorted(agg.columns), sorted(forecast.KEY + [forecast.DATE, forecast.TARGET]))
        self.assertEqual(agg[forecast.TARGET].tolist(), [3])
        self.assertEqual(forecast.PRODUCT_ID_OUTPUT_NAME, "SKU")

    def test_series_are_zero_filled_through_as_of(self):
        agg = pd.concat([series(pd.to_datetime(["2026-01-01"]), sku="A"),
                         series(pd.to_datetime(["2026-01-03"]), sku="B")])
        dense = forecast.densify(agg, end_date=pd.Timestamp("2026-01-04"))
        b = dense[dense["ASIN"] == "B"]
        self.assertEqual(b[forecast.TARGET].tolist(), [0.0, 0.0, 1.0, 0.0])


class RollingFeatureTests(unittest.TestCase):
    def test_windows_stay_within_each_series(self):
        days = pd.date_range("2026-01-01", periods=5)
        frame = pd.concat([series(days, target=10.0, sku="A"), series(days, target=0.0, sku="B")])
        f = forecast.add_features(frame, forecast.load_holiday_calendar(HOLIDAYS))
        b = f[f["ASIN"] == "B"]
        # B's first day has no history: nothing may leak in from the end of series A.
        self.assertTrue(pd.isna(b["roll_mean_7"].iloc[0]))
        self.assertEqual(b["roll_max_28"].iloc[1:].tolist(), [0.0] * 4)
        self.assertEqual(b["active_rate_7"].iloc[1:].tolist(), [0.0] * 4)


class DeliveryFeatureTests(unittest.TestCase):
    def setUp(self):
        self.previous = forecast.USE_REC
        forecast.USE_REC = True
        self.calendar = forecast.load_holiday_calendar(HOLIDAYS)

    def tearDown(self):
        forecast.USE_REC = self.previous

    def frame(self):
        d = series(pd.date_range("2026-01-01", periods=6),
                   target=[0.0, 2.0, 3.0, 1.0, 1.0, 0.0], rec=[0.0, 5.0, 0.0, 0.0, 4.0, 0.0])
        d["rec_cum"], d["ship_cum"] = d["rec"].cumsum(), d[forecast.TARGET].cumsum()
        return d

    def test_values_and_no_look_ahead(self):
        full = forecast.add_features(self.frame(), self.calendar)
        self.assertEqual(full["rec_7"].tolist(), [0, 5, 5, 5, 9, 9])
        self.assertEqual(full["days_since_rec"].tolist(), [60, 0, 1, 2, 0, 1])
        # Received - shipped at the end of the previous day.
        self.assertEqual(full["stock_proxy"].tolist()[1:], [0, 3, 0, -1, 2])
        cols = forecast.REC_FEATS
        for n in range(1, 6):
            cut = forecast.add_features(self.frame().iloc[:n], self.calendar)
            pd.testing.assert_frame_equal(cut[cols], full[cols].iloc[:n])


class PlannedDeliveryTests(unittest.TestCase):
    AS_OF = "2026-03-01"

    def load(self, rows, horizon=28, columns=baseline.DELIVERY_COLS, lead_time_days=None,
             gaps=None):
        sku_site = pd.DataFrame({"ship_day": ["2026-02-01", "2026-02-01", "2026-03-10"],
                                 "SKU": ["A", "B", "C"], "postal_code": ["S1", "S2", "S1"]})
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "orders.tsv")
            pd.DataFrame(rows, columns=columns).to_csv(path, sep="\t", index=False)
            return baseline.load_planned_deliveries(path, self.AS_OF, horizon, sku_site,
                                                    lead_time_days, lambda: gaps)

    def test_future_deliveries_are_not_known_by_default(self):
        args = baseline.forecast_args("r.tsv", "i.tsv")
        self.assertEqual(args[args.index("--receipts-mode") + 1], "past")
        self.assertEqual(args[args.index("--train-min-stock") + 1], "1")

    def test_bad_orders_are_rejected(self):
        good = ["2026-03-05", "S1", "A", "10"]
        self.assertEqual(len(self.load([good])), 1)
        for column, value in [(0, "05-03-2026"), (0, self.AS_OF), (1, "S9"), (2, ""),
                              (3, "-1"), (3, "0"), (3, "many")]:
            row = list(good)
            row[column] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.load([good, row])

    def test_orders_without_history_or_after_the_horizon_are_left_out(self):
        # A never sold at S2, and C first sells after the as-of date.
        plan = self.load([["2026-03-05", "S1", "A", "10"], ["2026-03-05", "S2", "A", "10"],
                          ["2026-03-05", "S1", "C", "10"], ["2026-03-30", "S2", "B", "10"]])
        self.assertEqual(plan["receipt_date"].tolist(), ["2026-03-05"])
        self.assertEqual(plan["SKU"].tolist(), ["A"])

    def test_arrival_is_estimated_from_the_order_date(self):
        columns = baseline.DELIVERY_COLS + ["order_date"]
        rows = [["", "S1", "A", "10", "2026-02-25"],             # estimated
                ["2026-03-20", "S1", "A", "20", "2026-02-25"],   # a given arrival date wins
                ["", "S1", "A", "30", "2026-02-01"]]             # overdue: left out
        plan = self.load(rows, columns=columns, lead_time_days=14)
        self.assertEqual(plan["receipt_date"].tolist(), ["2026-03-11", "2026-03-20"])
        self.assertEqual(plan["units_received"].tolist(), ["10", "20"])
        late_case = self.load(rows[:1], columns=columns, lead_time_days=18)
        self.assertEqual(late_case["receipt_date"].tolist(), ["2026-03-15"])
        only_order_date = self.load([["S1", "A", "10", "2026-02-25"]], columns=columns[1:],
                                    lead_time_days=14)
        self.assertEqual(only_order_date["receipt_date"].tolist(), ["2026-03-11"])

    def test_missing_or_bad_dates_are_rejected(self):
        columns = baseline.DELIVERY_COLS + ["order_date"]
        with self.assertRaises(ValueError):                      # no order date to count from
            self.load([["", "S1", "A", "10", ""]], columns=columns, lead_time_days=14)
        for receipt, order in [("", ""), ("", "25-02-2026"), ("soon", "2026-02-25")]:
            with self.subTest(receipt=receipt, order=order), self.assertRaises(ValueError):
                self.load([[receipt, "S1", "A", "10", order]], columns=columns, lead_time_days=14)

    def gaps(self, rows, as_of="2026-03-01"):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "receipts.tsv")
            pd.DataFrame(rows, columns=["receipt_date", "site_code", "vendor_code"]).to_csv(
                path, sep="\t", index=False)
            return baseline.delivery_gaps(path, as_of)

    def test_gap_between_deliveries_per_vendor(self):
        g = self.gaps([["2025-10-01", "S1", "V1"],                               # too old
                       ["2026-01-10", "S1", "V1"], ["2026-01-12", "S1", "V1"],   # one delivery
                       ["2026-01-30", "S1", "V1"], ["2026-02-09", "S1", "V1"],
                       ["2026-03-05", "S1", "V1"],                               # after as_of
                       ["2026-02-20", "S2", "V2"]])                              # no gap of its own
        self.assertEqual(g.loc["S1", "lead_days"], 15)                           # 20 and 10 days
        self.assertAlmostEqual(g.loc["S1", "sd_days"], 7.07, places=2)
        self.assertEqual(str(g.loc["S1", "previous"].date()), "2026-02-09")
        self.assertEqual(g.loc["S2", "lead_days"], 15)                           # all vendors
        self.assertEqual(str(g.loc["S2", "previous"].date()), "2026-02-20")
        with self.assertRaisesRegex(ValueError, "lead-time-days"):
            self.gaps([["2026-02-20", "S2", "V2"]])

    def test_undated_orders_arrive_one_gap_after_the_previous_delivery(self):
        gaps = pd.DataFrame({"previous": pd.to_datetime(["2026-02-20", "2026-01-01"]),
                             "lead_days": [14.6, 10.0]}, index=["S1", "S2"])
        columns = baseline.DELIVERY_COLS + ["order_date"]
        plan = self.load([["", "S1", "A", "10", ""],             # 20 Feb + 15 days
                          ["", "S2", "B", "20", ""],             # overdue: the next day
                          ["", "S1", "A", "30", "2026-02-27"],   # its own order date
                          ["2026-03-20", "S1", "A", "40", ""]],  # a given arrival date wins
                         columns=columns, gaps=gaps)
        self.assertEqual(plan["receipt_date"].tolist(),
                         ["2026-03-07", "2026-03-02", "2026-03-14", "2026-03-20"])
        no_dates = self.load([["S1", "A", "10"]], columns=baseline.DELIVERY_COLS[1:], gaps=gaps)
        self.assertEqual(no_dates["receipt_date"].tolist(), ["2026-03-07"])
        for row in (["", "S1", "A", "10", "25-02-2026"], ["", "S9", "A", "10", ""]):
            with self.subTest(row=row), self.assertRaises(ValueError):
                self.load([row], columns=columns, gaps=gaps)

    def test_orders_replace_later_rows_of_the_receipts_file(self):
        plan = self.load([["2026-03-05", "S1", "A", "10"]])
        with tempfile.TemporaryDirectory() as d:
            receipts, out = os.path.join(d, "r.tsv"), os.path.join(d, "out.tsv")
            pd.DataFrame([["2026-02-01", "S1", "A", "7"], ["2026-03-05", "S1", "A", "10"]],
                         columns=baseline.DELIVERY_COLS).to_csv(receipts, sep="\t", index=False)
            baseline.merge_deliveries(receipts, plan, self.AS_OF, out)
            merged = pd.read_csv(out, sep="\t")
        self.assertEqual(merged["units_received"].tolist(), [7, 10])


class TrainMinStockTests(unittest.TestCase):
    def setUp(self):
        self.previous_idx = forecast.STOCKOUT_IDX

    def tearDown(self):
        forecast.STOCKOUT_IDX = self.previous_idx

    def test_stockout_days_left_out_of_training_only(self):
        days = pd.date_range("2026-01-01", periods=40, freq="D")
        df = series(days, target=0.0).astype({"ASIN": "string", "postal_code": "string"})
        df["lag_28"] = df[forecast.TARGET].shift(28)
        iv = pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "site_code": "S1", "SKU": "A",
                           "inbound": 0.0, "inventory_start": 5.0})
        iv.loc[35, "inventory_start"] = 0.0                      # stockout, no delivery
        iv.loc[36, ["inventory_start", "inbound"]] = [0.0, 3.0]   # empty at start but restocked
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "inv.tsv")
            iv.to_csv(path, sep="\t", index=False)
            forecast.STOCKOUT_IDX = forecast.load_stockout_index(path, 1)
        kept = set(forecast.trainable_rows(df)[forecast.DATE])
        self.assertNotIn(days[35], kept)
        self.assertIn(days[36], kept)
        self.assertNotIn(days[27], kept)                         # lag_28 not filled yet
        forecast.STOCKOUT_IDX = None
        self.assertIn(days[35], set(forecast.trainable_rows(df)[forecast.DATE]))


class FeatureCacheTests(unittest.TestCase):
    def test_unwritable_cache_folder_is_not_an_error(self):
        with tempfile.TemporaryDirectory() as d:
            blocked = os.path.join(d, "file")
            Path(blocked).touch()
            forecast.save_feature_cache(pd.DataFrame({"a": [1]}), os.path.join(blocked, "c.pkl"))
            saved = os.path.join(d, "cache", "c.pkl")
            forecast.save_feature_cache(pd.DataFrame({"a": [1]}), saved)
            self.assertTrue(os.path.exists(saved))

    def test_cache_key_follows_options_and_ignores_output_paths(self):
        with tempfile.TemporaryDirectory() as d:
            base = dict(input=HOLIDAYS, refresh_days=28, outdir="a", feature_cache_dir=d)
            path = forecast.feature_cache_path(Namespace(**base))
            self.assertEqual(path, forecast.feature_cache_path(Namespace(**{**base, "outdir": "b"})))
            self.assertNotEqual(path, forecast.feature_cache_path(Namespace(**{**base, "input": "x"})))
            self.assertTrue(path.startswith(d))


if __name__ == "__main__":
    unittest.main()
