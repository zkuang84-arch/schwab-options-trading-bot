import datetime as dt
import os
import sys
import unittest
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import data_fetcher as df_mod
from data_fetcher import DataFetcher
import scanner_rules as sr
from signal_generator import SignalGenerator
from strategy import TradingStrategy
import stage3_anti_overfit as s3


class TestStage3AntiOverfit(unittest.TestCase):
    def tearDown(self):
        for k in ("ENTRY_SIGNAL_MODE", "SCANNER_DELTA_BAND", "BEARISH_SMA_HYSTERESIS_PCT"):
            os.environ.pop(k, None)

    def test_deflated_sharpe_monotonicity_and_bounds(self):
        self.assertEqual(s3.expected_max_sr(1, var_sr=1.0), 0.0)
        e3 = s3.expected_max_sr(3, var_sr=0.25)
        e18 = s3.expected_max_sr(18, var_sr=0.25)
        e100 = s3.expected_max_sr(100, var_sr=0.25)
        self.assertTrue(0.0 < e3 < e18 < e100)

        rng = np.random.default_rng(42)
        rets_pos = rng.normal(loc=0.001, scale=0.01, size=500)
        rets_zero = rng.normal(loc=0.0, scale=0.01, size=500)

        d1 = s3.deflated_sharpe_ratio(rets_pos, n_trials=1)
        d18 = s3.deflated_sharpe_ratio(rets_pos, n_trials=18)
        d_zero = s3.deflated_sharpe_ratio(rets_zero, n_trials=18)

        self.assertGreater(d1["dsr"], d18["dsr"])
        self.assertGreater(d18["dsr"], d_zero["dsr"])
        self.assertTrue(0.0 <= d18["dsr"] <= 1.0)
        self.assertEqual(d1["sr0_ann"], 0.0)
        self.assertGreater(d18["sr0_ann"], 0.0)

    def test_scanner_delta_band_and_rsi2_side_selection(self):
        self.assertEqual(sr.parse_delta_band(), (0.40, 0.70))
        os.environ["SCANNER_DELTA_BAND"] = "0.65,0.85"
        self.assertEqual(sr.parse_delta_band(), (0.65, 0.85))
        os.environ["SCANNER_DELTA_BAND"] = "0.90,0.40"
        self.assertEqual(sr.parse_delta_band(), (0.40, 0.70))

        # Momentum mode preserves original SMA_20 downtrend put logic
        self.assertEqual(
            sr.choose_option_side(95.0, 100.0, 96.0, puts_available=True, entry_mode="momentum"),
            "put",
        )
        # RSI(2) pullback selects puts only on bear-market bounces (<= SMA200 ceiling and RSI2 > 90)
        self.assertEqual(
            sr.choose_option_side(95.0, 100.0, 96.0, puts_available=True, sma_200=100.0, entry_mode="rsi2_pullback", rsi_2=93.0),
            "put",
        )
        self.assertEqual(
            sr.choose_option_side(95.0, 100.0, 96.0, puts_available=True, sma_200=100.0, entry_mode="rsi2_pullback", rsi_2=85.0),
            "call",
        )
        self.assertEqual(
            sr.choose_option_side(105.0, 100.0, 104.0, puts_available=True, sma_200=100.0, entry_mode="rsi2_pullback", rsi_2=95.0),
            "call",
        )

    def test_signal_generator_and_strategy_rsi2_pullback_mode(self):
        os.environ["ENTRY_SIGNAL_MODE"] = "rsi2_pullback"
        sg = SignalGenerator()

        # Call allowed when above 200-SMA floor & RSI(2) < 10 even if RSI14=25, MACD=-0.5, S < SMA20
        sig_call = sg.generate_signal(
            ticker="AAPL", option_symbol="AAPL260116C00180000", S=180.0, K=175.0, T=45 / 365.0,
            market_price=8.0, bid=7.9, ask=8.1, r=0.04, sigma=0.22,
            vol_min=0.25, vol_max=0.35, realized_vol=0.30,
            macro_ok=True, vix_ok=True, rsi=25.0, macd_hist=-0.50,
            sma_200=175.0, sma_20=186.0, today_open=182.0, option_type="call",
            earnings_known=True, days_to_earnings=60, planned_hold_days=21, rsi_2=4.5,
        )
        self.assertEqual(sig_call["action"], "BUY")

        # Call vetoed when RSI(2) >= 10
        veto_call = sg.generate_signal(
            ticker="AAPL", option_symbol="AAPL260116C00180000", S=180.0, K=175.0, T=45 / 365.0,
            market_price=8.0, bid=7.9, ask=8.1, r=0.04, sigma=0.22,
            vol_min=0.25, vol_max=0.35, realized_vol=0.30,
            macro_ok=True, vix_ok=True, rsi=25.0, macd_hist=-0.50,
            sma_200=175.0, sma_20=186.0, today_open=182.0, option_type="call",
            earnings_known=True, days_to_earnings=60, planned_hold_days=21, rsi_2=14.0,
        )
        self.assertEqual(veto_call["action"], "VETO")
        self.assertIn("RSI(2)", veto_call["reason"])

        # Put allowed below 200-SMA ceiling with RSI(2) > 90; vetoed if RSI(2) <= 90
        sig_put = sg.generate_signal(
            ticker="INTC", option_symbol="INTC260116P00030000", S=30.0, K=32.0, T=45 / 365.0,
            market_price=2.2, bid=2.1, ask=2.3, r=0.04, sigma=0.28,
            vol_min=0.35, vol_max=0.45, realized_vol=0.40,
            macro_ok=True, vix_ok=True, rsi=62.0, macd_hist=0.40,
            sma_200=33.0, sma_20=29.0, today_open=29.2, option_type="put",
            earnings_known=True, days_to_earnings=60, planned_hold_days=21, rsi_2=94.0,
        )
        self.assertEqual(sig_put["action"], "BUY")

        # DataFetcher caches rsi_2 on synthetic OHLCV history & TradingStrategy forwards it only in non-momentum mode
        idx = pd.bdate_range("2023-01-02", periods=220)
        closes = 100.0 + np.linspace(0.0, 20.0, len(idx))
        closes[-2:] = [118.0, 114.0]  # sharp 2-day dip for low RSI_2
        hist = pd.DataFrame({
            "Open": closes + 0.2,
            "High": closes + 1.0,
            "Low": closes - 1.0,
            "Close": closes,
            "Volume": np.full(len(idx), 1_000_000.0),
        }, index=idx)

        fake_ticker = MagicMock()
        fake_ticker.history.return_value = hist
        fake_ticker.dividends = pd.Series(dtype=float)
        orig_yf = df_mod.yf.Ticker
        df_mod.yf.Ticker = lambda *_a, **_k: fake_ticker
        try:
            fetcher = DataFetcher()
            ok = fetcher.update_technicals_cache("TEST")
            self.assertTrue(ok)
            rsi2_cached = fetcher.get_cached_rsi_2("TEST")
            self.assertIsNotNone(rsi2_cached)
            self.assertLess(rsi2_cached, 25.0)
        finally:
            df_mod.yf.Ticker = orig_yf

        strat = TradingStrategy(fetcher)
        strat.signal_generator = MagicMock()
        strat.signal_generator.generate_signal.return_value = {"action": "HOLD", "reason": "test"}
        fetcher.technicals_cache["TEST"] = {
            "rsi": 40.0, "rsi_2": 6.5, "macd_hist": -0.1,
            "vol_min": 0.2, "vol_max": 0.3, "realized_vol": 0.25,
            "sma_200": 100.0, "sma_20": 110.0, "today_open": 108.0,
            "atr_14": 1.5, "dividend_yield": 0.0, "timestamp": 9e9,
        }
        strat.evaluate_option(
            ticker="TEST", option_symbol="TEST260116C00110000", strike=110.0,
            expiration=(dt.date.today() + dt.timedelta(days=45)).isoformat(),
            market_price=3.0, bid=2.9, ask=3.1, options_age_seconds=1.0, implied_vol=0.22,
        )
        self.assertEqual(strat.signal_generator.generate_signal.call_args.kwargs.get("rsi_2"), 6.5)

        os.environ["ENTRY_SIGNAL_MODE"] = "momentum"
        strat.evaluate_option(
            ticker="TEST", option_symbol="TEST260116C00110000", strike=110.0,
            expiration=(dt.date.today() + dt.timedelta(days=45)).isoformat(),
            market_price=3.0, bid=2.9, ask=3.1, options_age_seconds=1.0, implied_vol=0.22,
        )
        self.assertNotIn("rsi_2", strat.signal_generator.generate_signal.call_args.kwargs)

    def test_phase1_synthetic_evaluation_and_strict_oos_gate(self):
        # Verify strict OOS gate rejects weak candidates and selects single best mid_fp010 Sharpe when multiple pass
        p1_fail = {
            "momentum_1abc": {"passed_phase1": False},
            "rsi2_pullback": {"passed_phase1": True},
        }
        p2_mixed = {
            "H1_no_breakeven_20dte": {"ask_fp100": {"total_return": 0.10, "sharpe_daily": 1.2}, "mid_fp010": {"total_return": 0.05, "sharpe_daily": 1.0}},
            "H2_rsi2_pullback_45dte": {"ask_fp100": {"total_return": -0.02, "sharpe_daily": -0.2}, "mid_fp010": {"total_return": 0.08, "sharpe_daily": 0.9}},
            "H3_stock_replace_45dte_high_delta": {"ask_fp100": {"total_return": 0.04, "sharpe_daily": 0.4}, "mid_fp010": {"total_return": -0.01, "sharpe_daily": -0.1}},
        }
        self.assertIsNone(s3.select_oos_candidate(p1_fail, p2_mixed))

        p2_pass_both_rsi = {
            **p2_mixed,
            "H2_rsi2_pullback_45dte": {"ask_fp100": {"total_return": 0.05, "sharpe_daily": 0.6}, "mid_fp010": {"total_return": 0.08, "sharpe_daily": 0.9}},
            "H3_stock_replace_45dte_high_delta": {"ask_fp100": {"total_return": 0.07, "sharpe_daily": 0.8}, "mid_fp010": {"total_return": 0.12, "sharpe_daily": 1.4}},
        }
        chosen = s3.select_oos_candidate(p1_fail, p2_pass_both_rsi)
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen["id"], "H3_stock_replace_45dte_high_delta")

        # Synthetic Phase 1 daily evaluation across 2015-2023 dates: verify 4 bps cost reduces net return vs gross
        dates = pd.bdate_range("2014-01-02", "2024-01-10")
        n = len(dates)
        spy_c = 200.0 * np.cumprod(1.0 + np.full(n, 0.0002))
        spy_df = pd.DataFrame({
            "Open": spy_c * 0.999, "High": spy_c * 1.005, "Low": spy_c * 0.995, "Close": spy_c, "Volume": np.ones(n) * 1e6,
        }, index=dates)
        # Stock trends above 200-SMA with periodic 3-day dips + rebounds
        rets = np.full(n, 0.0003)
        for k in range(250, n - 10, 30):
            rets[k:k + 3] = -0.025
            rets[k + 3:k + 8] = +0.020
        stk_c = 100.0 * np.cumprod(1.0 + rets)
        stk_o = np.where(np.arange(n) % 2 == 0, stk_c * 0.998, stk_c * 1.001)
        stk_df = pd.DataFrame({
            "Open": stk_o, "High": stk_c * 1.01, "Low": stk_c * 0.99, "Close": stk_c, "Volume": np.ones(n) * 1e6,
        }, index=dates)
        ind_frames = {"SYNTH": s3._compute_daily_indicators(stk_df)}
        res = s3.evaluate_phase1_rule("rsi2_pullback", ind_frames, spy_df, None)
        self.assertGreater(res["n_signals"], 20)
        cs = res["cohort_stats"]
        self.assertAlmostEqual(
            cs["open_5d_excess_gross"]["cohort_mean"] - cs["open_5d_excess_net"]["cohort_mean"],
            s3.SWING_ROUND_TRIP_COST,
            places=6,
        )


if __name__ == "__main__":
    unittest.main()
