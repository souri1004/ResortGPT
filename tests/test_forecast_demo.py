"""Regression tests for demo data and action windows."""

import unittest
from datetime import date, timedelta

from src.resortgpt.ui.forecast_demo import ForecastDay, RESORTS, forecast_for, longest_action_window


class ForecastDemoTests(unittest.TestCase):
    def test_forecast_covers_90_consecutive_nights_with_valid_intervals(self) -> None:
        for resort in RESORTS:
            with self.subTest(resort=resort.name):
                days = forecast_for(resort)
                self.assertEqual(len(days), 90)
                for previous, current in zip(days, days[1:]):
                    self.assertEqual(current.date - previous.date, timedelta(days=1))
                for day in days:
                    self.assertTrue(0 <= day.occupancy_p10 <= day.occupancy <= day.occupancy_p90 <= 1)
                    self.assertEqual(
                        day.projected_revenue_usd,
                        round(day.occupancy * resort.rooms * resort.nightly_rate, 2),
                    )

    def test_action_windows_preserve_gaps_and_exclude_thresholds(self) -> None:
        values = [0.95, 0.90, 0.92, 0.94, 0.55, 0.52, 0.49, 0.70, 0.50]
        days = [
            ForecastDay(date(2027, 1, 1) + timedelta(days=index), occupancy, 0, 1, 0)
            for index, occupancy in enumerate(values)
        ]
        self.assertEqual(longest_action_window(days, promotion=False), days[2:4])
        self.assertEqual(longest_action_window(days, promotion=True), days[5:7])
        self.assertEqual(longest_action_window(days[:5], promotion=True), [])
