import os
import tempfile
import unittest
from argparse import Namespace

import numpy as np
import pandas as pd

import demand
import forecast
import weather

CUTOFF = pd.Timestamp("2026-04-30")
DAYS = pd.date_range("2025-01-01", "2026-05-31")


def made_up_weather():
    """Two postal codes. Temperature 0-99 in turn; rain every 5th day at the first one only."""
    n = np.arange(len(DAYS))
    return pd.concat([
        pd.DataFrame({"postal_code": "560001", "ship_day": DAYS, "temp_mean": n % 100.0,
                      "precip_mm": np.where(n % 5 == 0, 10.0, 0.1)}),
        pd.DataFrame({"postal_code": "110001", "ship_day": DAYS, "temp_mean": 20.0 + n % 7,
                      "precip_mm": 0.0})], ignore_index=True)


def shipments(**changes):
    """S1 ships to 560001, S2 to 110001."""
    days = pd.date_range("2026-01-01", "2026-05-31")
    return pd.concat([pd.DataFrame({"Site_Code": site, "postal_code": pin, "ship_day": days,
                                    "SKU": "A", "shipped_units": 2.0})
                      for site, pin in (("S1", "560001"), ("S2", "110001"))],
                     ignore_index=True).assign(**changes)


def one_site(flags, site="S1"):
    return flags[flags["postal_code"] == site].set_index("ship_day")


class SiteFlagTests(unittest.TestCase):
    def setUp(self):
        self.flags = weather.site_flags(made_up_weather(), shipments(), CUTOFF)

    def test_exactly_one_temperature_flag_at_the_right_share_of_days(self):
        temperature = self.flags[list(weather.TEMPERATURE.values())]
        self.assertTrue((temperature.sum(axis=1) == 1).all())
        past = one_site(self.flags)[:CUTOFF]
        self.assertAlmostEqual(past["temp_high"].mean(), 0.2, delta=0.02)
        self.assertAlmostEqual(past["temp_low"].mean(), 0.2, delta=0.02)

    def test_tiny_amounts_are_not_rain(self):
        self.assertAlmostEqual(one_site(self.flags)["rain"].mean(), 0.2, delta=0.01)
        self.assertEqual(one_site(self.flags, "S2")["rain"].sum(), 0)

    def test_postal_codes_are_weighted_by_units(self):
        both = pd.concat([shipments(), pd.DataFrame({
            "Site_Code": ["S1"], "postal_code": ["110001"], "ship_day": [CUTOFF],
            "SKU": ["A"], "shipped_units": [100000.0]})])
        flags = weather.site_flags(made_up_weather(), both, CUTOFF)
        self.assertEqual(one_site(flags)["rain"].sum(), 0)      # S1 now mostly ships to 110001

    def test_nothing_after_the_cutoff_changes_the_flags_up_to_it(self):
        later_weather, later_sales = made_up_weather(), shipments()
        later_weather.loc[later_weather["ship_day"] > CUTOFF, ["temp_mean", "precip_mm"]] = 99.0
        later_sales.loc[later_sales["ship_day"] > CUTOFF, "shipped_units"] = 999.0
        changed = weather.site_flags(later_weather, later_sales, CUTOFF)
        pd.testing.assert_frame_equal(one_site(changed)[:CUTOFF], one_site(self.flags)[:CUTOFF])

    def test_site_without_sales_yet_uses_all_postal_codes(self):
        sales = shipments()
        sales = sales[(sales["Site_Code"] == "S1") | (sales["ship_day"] > CUTOFF)]
        self.assertEqual(set(weather.site_flags(made_up_weather(), sales, CUTOFF)["postal_code"]),
                         {"S1", "S2"})


class FutureFlagTests(unittest.TestCase):
    def setUp(self):
        self.flags = weather.site_flags(made_up_weather(), shipments(), CUTOFF)

    def test_expected_weather_is_the_file_then_last_year(self):
        flags = self.flags[self.flags["ship_day"] <= "2026-05-10"]      # file ends on day 10
        for site in ("S1", "S2"):
            future = one_site(weather.future_flags(flags, CUTOFF, 28), site)["2026-05-01":]
            real = one_site(flags, site)
            self.assertEqual(len(future), 28)
            np.testing.assert_array_equal(future.loc[:"2026-05-10", weather.FLAGS],
                                          real.loc["2026-05-01":"2026-05-10", weather.FLAGS])
            np.testing.assert_array_equal(future.loc["2026-05-11":, weather.FLAGS],
                                          real.loc["2025-05-11":"2025-05-28", weather.FLAGS])

    def test_scenario_sets_only_the_chosen_flags_and_only_future_days(self):
        plan = weather.future_flags(self.flags, CUTOFF, 28)
        hot = weather.future_flags(self.flags, CUTOFF, 28, temperature="high")
        wet = weather.future_flags(self.flags, CUTOFF, 28, rain="yes")
        after = plan["ship_day"] > CUTOFF
        pd.testing.assert_frame_equal(hot[~after], plan[~after])
        pd.testing.assert_series_equal(hot["rain"], plan["rain"])
        self.assertTrue((hot.loc[after, ["temp_high", "temp_medium", "temp_low"]]
                         == [1, 0, 0]).all().all())
        self.assertTrue((wet.loc[after, "rain"] == 1).all())
        pd.testing.assert_series_equal(wet["temp_low"], plan["temp_low"])

    def test_missing_last_year_fails_unless_the_scenario_sets_everything(self):
        recent = self.flags[self.flags["ship_day"].between("2026-01-01", CUTOFF)]
        with self.assertRaisesRegex(ValueError, "2026-05-01 or a year before"):
            weather.future_flags(recent, CUTOFF, 28, rain="no")
        weather.future_flags(recent, CUTOFF, 28, temperature="medium", rain="no")


class ModelTests(unittest.TestCase):
    """Both models must learn from the flags and react to them on forecast days."""

    def setUp(self):
        self.addCleanup(setattr, forecast, "WEATHER", None)
        days = pd.date_range("2026-01-01", CUTOFF)
        rng = np.random.default_rng(0)
        rain = pd.DataFrame({"ship_day": DAYS, "rain": rng.integers(0, 2, len(DAYS))})
        self.flags = pd.concat([rain.assign(postal_code=s, temp_high=0, temp_medium=1, temp_low=0)
                                for s in ("S1", "S2")])[["postal_code", "ship_day", *weather.FLAGS]]
        index = pd.MultiIndex.from_product([[f"SKU-{i}" for i in range(12)], ["S1", "S2"], days],
                                           names=demand.KEYS + ["ship_day"])
        self.sales = index.to_frame(index=False).merge(rain, on="ship_day")
        # Rain moves half of the SKUs, because the demand model takes business-wide growth out.
        # Rainy days sell 16 per pair of SKUs against a usual 12, dry days 8, so the most it can
        # learn for a rain SKU is (12 / (8 * 16/12)) / (4 / (8 * 8/12)) = 1.5 times.
        up = self.sales["SKU"].str[-1].astype(int) % 2 == 0
        self.sales["shipped_units"] = np.where(up & (self.sales["rain"] == 1), 12.0, 4.0)

    def scenario(self, rain):
        return weather.future_flags(self.flags, CUTOFF, 3, rain=rain)

    def test_demand_model_uses_the_target_days_weather(self):
        holidays = pd.DatetimeIndex([])
        wet, dry = (demand.forecast_table(self.sales, holidays, CUTOFF, 1, 1, self.scenario(rain))
                    .set_index("SKU").loc["SKU-0", "forecast_units"].mean()
                    for rain in ("yes", "no"))
        self.assertGreater(wet, 1.3 * dry)

    def test_client_model_uses_the_forecast_days_weather(self):
        history = (self.sales.rename(columns={"SKU": "ASIN", "shipped_units": forecast.TARGET})
                   .drop(columns="rain"))
        calendar = forecast.load_holiday_calendar(demand.HOLIDAYS)
        total = {}
        for rain in ("yes", "no"):
            forecast.WEATHER = self.scenario(rain).set_index(["postal_code", "ship_day"])
            frame = forecast.add_features(history, calendar)
            forecast.add_weather(frame)
            feats = forecast.feature_columns(frame)
            self.assertEqual(feats[-4:], weather.FLAGS)
            model = forecast.train_lgb(forecast.trainable_rows(frame), feats, num_boost_round=60)
            out, _ = forecast.recursive_forecast(model, frame, feats,
                                                 CUTOFF + pd.Timedelta(days=1),
                                                 CUTOFF + pd.Timedelta(days=1), 60,
                                                 holiday_calendar=calendar)
            total[rain] = out.loc[out["ASIN"] == "SKU-0", "forecast_units"].mean()
        self.assertGreater(total["yes"], 1.5 * total["no"])

    def test_days_without_flags_fail_loudly(self):
        short = self.flags[self.flags["ship_day"] <= CUTOFF]
        with self.assertRaisesRegex(ValueError, "no weather flags"):
            demand.forecast_table(self.sales, pd.DatetimeIndex([]), CUTOFF, 1, 1, short)
        forecast.WEATHER = short.set_index(["postal_code", "ship_day"])
        with self.assertRaisesRegex(ValueError, "no weather flags"):
            forecast.add_weather(pd.DataFrame({"postal_code": ["S1"],
                                               "ship_day": [CUTOFF + pd.Timedelta(days=1)]}))


class LoadTests(unittest.TestCase):
    def test_files_are_read_and_bad_rows_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            args = Namespace(weather=os.path.join(d, "weather.tsv"), temperature="expected",
                             rain="expected", sales=os.path.join(d, "sales.tsv"))
            shipments().to_csv(args.sales, sep="\t", index=False)
            table = made_up_weather()
            table.to_csv(args.weather, sep="\t", index=False)
            self.assertEqual(weather.load_flags(args, CUTOFF)["ship_day"].max(), DAYS[-1])
            self.assertEqual(weather.load_flags(args, CUTOFF, 7)["ship_day"].max(),
                             CUTOFF + pd.Timedelta(days=7))
            pd.concat([table, table.head(1)]).to_csv(args.weather, sep="\t", index=False)
            with self.assertRaisesRegex(ValueError, "repeated"):
                weather.load_flags(args, CUTOFF)
            self.assertIsNone(weather.load_flags(Namespace(weather=None), CUTOFF))


if __name__ == "__main__":
    unittest.main()
