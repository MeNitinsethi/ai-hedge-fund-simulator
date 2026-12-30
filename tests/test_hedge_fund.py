import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from hedge_fund import (  # noqa: E402
    DISCLAIMER, ensemble_position, momentum_signal, risk_metrics,
    run_simulation, sentiment_signal, synthetic_prices, synthetic_sentiment,
    value_signal,
)


class TestHedgeFundSimulator(unittest.TestCase):
    def test_disclaimer_is_explicit(self):
        self.assertIn("PAPER", DISCLAIMER)
        self.assertIn("No real orders", DISCLAIMER)

    def test_prices_positive_and_sized(self):
        prices = synthetic_prices(seed=1, days=100)
        self.assertEqual(len(prices), 100)
        self.assertTrue(np.all(prices > 0))

    def test_prices_deterministic_by_seed(self):
        np.testing.assert_allclose(synthetic_prices(3, 60), synthetic_prices(3, 60))

    def test_too_few_days_raises(self):
        with self.assertRaises(ValueError):
            synthetic_prices(days=10)

    def test_signals_are_ternary(self):
        prices = synthetic_prices(seed=2, days=120)
        for signal in (value_signal(prices), momentum_signal(prices),
                       sentiment_signal(synthetic_sentiment(2, 120))):
            self.assertTrue(set(np.unique(signal)).issubset({-1, 0, 1}))

    def test_ensemble_position_ternary(self):
        prices = synthetic_prices(seed=4, days=120)
        position = ensemble_position(prices, synthetic_sentiment(4, 120))
        self.assertTrue(set(np.unique(position)).issubset({-1, 0, 1}))

    def test_simulation_shapes_and_metrics(self):
        result = run_simulation(seed=42, days=252)
        self.assertEqual(len(result["equity"]), 252)
        self.assertLessEqual(result["metrics"]["max_drawdown_pct"], 0)
        self.assertGreaterEqual(result["metrics"]["win_rate_pct"], 0)
        self.assertLessEqual(result["metrics"]["win_rate_pct"], 100)

    def test_risk_metrics_flat_equity(self):
        metrics = risk_metrics(np.zeros(50), np.full(50, 100.0))
        self.assertEqual(metrics["max_drawdown_pct"], 0.0)
        self.assertEqual(metrics["sharpe_ratio"], 0.0)


if __name__ == "__main__":
    unittest.main()
