"""Small offline checks for the functions defined in the notebook."""
import ast
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from scipy import stats

NOTEBOOK = Path(__file__).resolve().parents[1] / "portfolio_risk_analysis.ipynb"


def load_functions():
    # Keep the research code in the notebook, and test the actual function
    # definitions rather than duplicating them in a separate Python module.
    notebook = json.loads(NOTEBOOK.read_text())
    context = {
        "np": np, "pd": pd, "stats": stats,
        "trading_days": 252, "risk_free_rate": 0.02, "seed": 42,
    }
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            tree = ast.parse("".join(cell["source"]))
            functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
            exec(compile(ast.Module(body=functions, type_ignores=[]),
                         str(NOTEBOOK), "exec"), context)
    return context


class RiskMetricsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.f = staticmethod(load_functions())
        rng = np.random.default_rng(42)
        cls.returns = pd.DataFrame(
            rng.multivariate_normal([0.0003, 0.0008],
                                    [[0.0001, 0.00012], [0.00012, 0.0009]],
                                    size=3000),
            columns=["A", "B"],
        )
        cls.weights = pd.Series({"B": 0.3, "A": 0.7})

    def test_ticker_alignment(self):
        actual = self.f["daily_portfolio_returns"](self.returns, self.weights)
        expected = 0.7 * self.returns.A + 0.3 * self.returns.B
        np.testing.assert_allclose(actual, expected)
        with self.assertRaises(ValueError):
            self.f["aligned_weights"](pd.Series({"A": 0.5, "B": 0.4}), self.returns)

    def test_markowitz_and_variance(self):
        returns = self.f["daily_portfolio_returns"](self.returns, self.weights)
        self.assertAlmostEqual(self.f["sample_variance"](self.returns, self.weights),
                               returns.var(ddof=1))
        self.assertAlmostEqual(self.f["markowitz"](self.weights, self.returns),
                               returns.var(ddof=1) * 252)

    def test_cholesky(self):
        C = self.returns.corr().to_numpy()
        L = self.f["cholesky"](C)
        np.testing.assert_allclose(L @ L.T, C, atol=1e-12)

    def test_monte_carlo_matches_covariance_and_parametric_var(self):
        sim = self.f["monte_carlo"](self.returns, self.weights, n_simulations=100000,
                                    rng=np.random.default_rng(7))
        expected_sigma = self.f["daily_portfolio_returns"](self.returns, self.weights).std(ddof=1)
        self.assertAlmostEqual(sim.std(ddof=1), expected_sigma, delta=0.0002)
        parametric = self.f["parametric_var"](self.returns, self.weights)
        self.assertAlmostEqual(np.quantile(-sim, 0.99), parametric, delta=0.0007)

    def test_historical_loss_quantile(self):
        returns = pd.DataFrame({"A": [-0.20, -0.10, 0.0, 0.05]})
        w = pd.Series({"A": 1.0})
        self.assertAlmostEqual(self.f["historical_var"](returns, w, alpha=0.25), 0.10)

    def test_drawdown_includes_first_loss(self):
        p = pd.DataFrame({"A": [-0.20, 0.10]})
        self.assertAlmostEqual(self.f["max_drawdown"](p, pd.Series({"A": 1.0})), -0.20)

    def test_stress_draws_are_independent(self):
        rng = np.random.default_rng(9)
        shocks = pd.Series({"B": -0.20, "A": 0.10})
        sim1 = self.f["stress_simulation"](self.returns, shocks, rng=rng)
        sim2 = self.f["stress_simulation"](self.returns, shocks, rng=rng)
        self.assertEqual(list(sim1.columns), ["A", "B"])
        self.assertEqual(sim1.shape, (252, 2))
        self.assertFalse(np.array_equal(sim1.to_numpy(), sim2.to_numpy()))

    def test_no_backward_fill_and_currency_conversion(self):
        dates = pd.date_range("2020-01-01", periods=5, freq="B")
        prices = pd.DataFrame({
            "SPY": [100, 101, 102, 103, 104],
            "IBCX.DE": [np.nan, 100, np.nan, 110, 110],
            "EURUSD=X": [1.0, 1.1, 1.2, 1.2, 1.2],
        }, index=dates)
        converted, returns = self.f["prepare_returns"](prices, ["SPY", "IBCX.DE"])
        self.assertTrue(pd.isna(converted["IBCX.DE"].iloc[0]))
        self.assertAlmostEqual(converted["IBCX.DE"].iloc[1], 110)
        self.assertAlmostEqual(converted["IBCX.DE"].iloc[2], 120)
        self.assertAlmostEqual(returns["IBCX.DE"].iloc[2], 120/110 - 1)

    def test_allocations(self):
        result = self.f["simulate_allocations"](self.returns, n_simulations=1000)
        w, _, _, sr = result["max_sharpe"]
        self.assertAlmostEqual(w.sum(), 1)
        self.assertTrue((w >= 0).all())
        self.assertAlmostEqual(sr, np.max(result["sharpes"]))


if __name__ == "__main__":
    unittest.main()
