import os
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import pandas as pd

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
    def test_cache_key_follows_options_and_ignores_output_paths(self):
        with tempfile.TemporaryDirectory() as d:
            base = dict(input=HOLIDAYS, refresh_days=28, outdir="a", feature_cache_dir=d)
            path = forecast.feature_cache_path(Namespace(**base))
            self.assertEqual(path, forecast.feature_cache_path(Namespace(**{**base, "outdir": "b"})))
            self.assertNotEqual(path, forecast.feature_cache_path(Namespace(**{**base, "input": "x"})))
            self.assertTrue(path.startswith(d))


if __name__ == "__main__":
    unittest.main()
