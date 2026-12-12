import unittest

from experiments.online_quality import score_rows, strategy_metrics


class OnlineQualityTests(unittest.TestCase):
    def test_score_rows_calculates_forecast_and_zero_baseline_metrics(self):
        metrics = score_rows([
            {
                "predicted_return": 0.02,
                "realized_return_clipped": 0.01,
                "realized_return": 0.01,
            },
            {
                "predicted_return": -0.02,
                "realized_return_clipped": -0.01,
                "realized_return": -0.01,
            },
        ])

        self.assertEqual(metrics["evaluated_count"], 2)
        self.assertAlmostEqual(metrics["forecast_mae"], 0.01)
        self.assertAlmostEqual(metrics["forecast_rmse"], 0.01)
        self.assertAlmostEqual(metrics["forecast_bias"], 0.0)
        self.assertEqual(metrics["directional_accuracy"], 1.0)
        self.assertAlmostEqual(metrics["baseline_zero_mae"], 0.01)

    def test_score_rows_ignores_invalid_outcomes(self):
        metrics = score_rows([
            {
                "predicted_return": float("nan"),
                "realized_return_clipped": 0.01,
                "realized_return": 0.01,
            },
            {
                "predicted_return": 0.0,
                "realized_return_clipped": None,
                "realized_return": None,
            },
        ])

        self.assertEqual(metrics, {"evaluated_count": 0})

    def test_strategy_metrics_reports_cost_adjusted_benchmarks(self):
        metrics = strategy_metrics([
            {
                "ticker": "AAPL",
                "as_of_date": "2025-01-02",
                "rl_action": 0.5,
                "realized_return": 0.01,
            },
            {
                "ticker": "AAPL",
                "as_of_date": "2025-01-03",
                "rl_action": -0.5,
                "realized_return": -0.01,
            },
        ])

        self.assertIn("strategy_net_return", metrics)
        self.assertIn("strategy_max_drawdown", metrics)
        self.assertIn("buy_hold_return", metrics)
        self.assertEqual(metrics["cash_return"], 0.0)


if __name__ == "__main__":
    unittest.main()
