"""
Offline tests for options_backtester.py (no network): pricing helpers, expiry selection without look-ahead,
split handling, the simulated broker against the live Executor, and stop-first exit evaluation.
"""
import datetime as dt
import os
import sys
import types
import unittest
from unittest.mock import patch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import options_backtester as ob

RISK_ENV = {"SIZING_MODE": "risk", "STRESS_LOSS_PCT": "0.50", "MAX_RISK_PER_TRADE_PCT": "0.01",
            "MAX_NOTIONAL_PER_TRADE_PCT": "0.05", "MIN_ONE_CONTRACT_MAX_RISK_MULT": "2.0",
            "MAX_TOTAL_PREMIUM_PCT": "0.15", "MAX_DAILY_COMMITTED_RISK_PCT": "0.03",
            "MAX_OPEN_POSITIONS": "5", "MAX_POSITIONS_PER_TICKER": "1", "MAX_DAILY_LOSS_PCT": "0.03",
            "MAX_TICKER_EXPOSURE_PCT": "0.15"}


class TestPricingHelpers(unittest.TestCase):
    def test_implied_vol_round_trip(self):
        for is_call in (True, False):
            price = ob.bs_price(100.0, 105.0, 20 / 365, 0.04, 0.35, is_call)
            self.assertAlmostEqual(ob.implied_vol(price, 100.0, 105.0, 20 / 365, 0.04, is_call), 0.35, places=3)

    def test_implied_vol_rejects_arbitrage_prices(self):
        self.assertIsNone(ob.implied_vol(0.0, 100, 100, 0.1, 0.04, True))
        self.assertIsNone(ob.implied_vol(150.0, 100, 100, 0.1, 0.04, True))  # above the underlying

    def test_bs_delta_signs(self):
        self.assertTrue(0.4 < ob.bs_delta(100, 100, 0.1, 0.04, 0.3, True) < 0.6)
        self.assertTrue(-0.6 < ob.bs_delta(100, 100, 0.1, 0.04, 0.3, False) < -0.4)

    def test_model_quote(self):
        self.assertEqual(ob.model_quote(2.00, 0.03), (1.94, 2.06))
        bid, ask = ob.model_quote(0.02, 0.03)
        self.assertGreaterEqual(bid, 0.01)
        self.assertGreater(ask, bid)


class TestExpiryAndSplits(unittest.TestCase):
    def test_standard_expirations_drop_daily_expiries(self):
        exps = [dt.date(2025, 9, d) for d in (15, 16, 17, 18, 19, 22, 26)]  # Mon-Fri dailies + next Mon + Fri
        std = ob.standard_expirations(exps)
        self.assertEqual(std, [dt.date(2025, 9, 19), dt.date(2025, 9, 26)])
        # Thursday is used when the Friday expiry does not exist (Good Friday 2026-04-03)
        self.assertIn(dt.date(2026, 4, 2), ob.standard_expirations([dt.date(2026, 4, 2), dt.date(2026, 4, 10)]))

    def test_target_expiration_is_future_and_nearest_to_target(self):
        exps = [dt.date(2025, 9, 19), dt.date(2025, 9, 26), dt.date(2025, 10, 3)]
        self.assertEqual(ob.target_expiration(dt.date(2025, 9, 5), exps, 20), dt.date(2025, 9, 26))
        self.assertEqual(ob.target_expiration(dt.date(2025, 9, 19), exps, 0), dt.date(2025, 9, 26))  # strictly after
        self.assertIsNone(ob.target_expiration(dt.date(2025, 10, 3), exps, 20))

    def test_split_factor(self):
        splits = [(dt.date(2024, 6, 10), 10.0)]
        self.assertEqual(ob.split_factor(dt.date(2024, 6, 7), splits), 10.0)
        self.assertEqual(ob.split_factor(dt.date(2024, 6, 10), splits), 1.0)

    def test_occ_symbol(self):
        self.assertEqual(ob.occ_symbol("INTC", dt.date(2026, 11, 20), "put", 95.0), "INTC261120P00095000")


class TestSimBrokerWithLiveExecutor(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, RISK_ENV)
        self.env.start()
        self.addCleanup(self.env.stop)
        from execution import Executor
        self.pf = ob.SimPortfolio(25000.0, 0.05)
        self.ex = Executor()
        self.ex.trading_client = ob.SimTradingClient(self.pf)
        self.ex.committed_risk_provider = lambda: self.pf.committed_today

    def _buy(self, symbol, ticker, price=4.0, qty=None):
        qty = qty or self.ex.calculate_position_size(option_price=price)
        return qty, self.ex.execute_trade(ticker=ticker, symbol=symbol, quantity=qty, side="buy", delta=0.5,
                                          gamma=0.02, theta=-0.05, price=price, limit_price=price)

    def test_sizing_and_submission_through_live_executor(self):
        qty, order = self._buy("NVDA261218C00200000", "NVDA")
        self.assertEqual(qty, 1)          # $250 budget / ($400 x 50% stress) -> 1
        self.assertIsNotNone(order)

    def test_per_ticker_and_max_position_caps(self):
        self.pf.positions["NVDA261218C00200000"] = {"qty": 1, "mark": 4.0, "entry": 4.0}
        _, order = self._buy("NVDA261218C00210000", "NVDA", qty=1)
        self.assertIsNone(order)          # one position per ticker
        for i, t in enumerate(["IWM", "TLT", "GDX", "SLV"]):
            self.pf.positions[f"{t}261218C0010{i}000"] = {"qty": 1, "mark": 1.0, "entry": 1.0}
        _, order = self._buy("XOM261218C00110000", "XOM", qty=1)
        self.assertIsNone(order)          # max 5 open positions
        self.assertEqual(self.ex.last_veto_scope, "portfolio")

    def test_daily_loss_limit_uses_sim_equity(self):
        self.pf.last_equity = 27000.0     # equity 25,000 is -7.4% on the day
        _, order = self._buy("NVDA261218C00200000", "NVDA", qty=1)
        self.assertIsNone(order)


class TestStopFirstExitEvaluation(unittest.TestCase):
    def test_bar_touching_stop_and_target_exits_at_stop(self):
        with patch.dict(os.environ, {"TAKE_PROFIT_PCT": "0.30", "STOP_LOSS_PCT": "-0.20", "MIN_DAYS_TO_EXPIRY": "7"}):
            from exit_manager import ExitManager
            em = ExitManager()
            decision = None
            for px in (7.5, 13.5, 10.0):   # low hits -25%, high hits +35% in the same bar
                bid, ask = ob.model_quote(px, 0.03)
                decision = em.evaluate_exit(symbol="X261218C00100000", entry_price=10.0, entry_delta=0.5, entry_theta=-0.05,
                                            current_mid=px, current_bid=bid, current_ask=ask, current_delta=0.4,
                                            current_theta=None, days_to_expiry=20, vix=15.0, macro_ok=True,
                                            rsi=50.0, macd_hist=0.0)
                if decision:
                    break
            self.assertEqual(decision["exit_type"], "STOP_LOSS")


class TestStats(unittest.TestCase):
    def test_trade_stats_and_drawdown(self):
        trades = [{"pnl_pct": 30.0, "pnl": 120.0, "days_held": 3}, {"pnl_pct": -20.0, "pnl": -80.0, "days_held": 2},
                  {"pnl_pct": -20.0, "pnl": -80.0, "days_held": 5}]
        s = ob.trade_stats(trades)
        self.assertAlmostEqual(s["win_rate"], 1 / 3)
        self.assertAlmostEqual(s["break_even_win_rate"], 20.0 / 50.0)
        self.assertAlmostEqual(s["profit_factor"], 120.0 / 160.0)
        self.assertAlmostEqual(ob.max_drawdown([100, 120, 90, 130]), 90 / 120 - 1)
        b = ob.bootstrap_mean([1.0, 2.0, 3.0], n=500)
        self.assertTrue(b["ci95"][0] <= 2.0 <= b["ci95"][1])


if __name__ == "__main__":
    unittest.main()
