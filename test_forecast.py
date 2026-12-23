import os
import tempfile
import unittest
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


if __name__ == "__main__":
    unittest.main()
