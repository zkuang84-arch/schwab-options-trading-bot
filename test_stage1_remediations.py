import asyncio
import datetime
import json
import os
import tempfile
import threading
import time
import types
import unittest
import zoneinfo
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd


NY = zoneinfo.ZoneInfo("America/New_York")


class TestStage1Remediations(unittest.TestCase):
    def _ny(self, y, m, d, hh, mm, ss=0):
        return datetime.datetime(y, m, d, hh, mm, ss, tzinfo=NY)

    # --- B1 & Critique 4b: Schwab token lock, atomic write, cross-process/thread refresh & generation counter ---

    def test_reentrant_lock_and_concurrent_atomic_writes(self):
        from credential_paths import (
            atomic_write_schwab_token,
            locked_read_schwab_token,
            schwab_token_file_lock,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            token_path = os.path.join(tmpdir, "schwab_token.json")
            # Nested/re-entrant lock on the same thread must not self-deadlock OS file lock
            with schwab_token_file_lock(token_path, timeout=2.0):
                atomic_write_schwab_token(token_path, {"creation_timestamp": 100, "token": {"access_token": "init"}})
                loaded = locked_read_schwab_token(token_path)
                self.assertEqual(loaded["token"]["access_token"], "init")

            errors = []

            def writer(idx):
                try:
                    for step in range(5):
                        atomic_write_schwab_token(
                            token_path,
                            {"creation_timestamp": 100 + idx, "token": {"access_token": f"tok_{idx}_{step}"}},
                        )
                        data = locked_read_schwab_token(token_path)
                        assert "token" in data and "access_token" in data["token"]
                except Exception as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=writer, args=(i,)) for i in range(6)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            self.assertEqual(errors, [])
            leftover_tmps = [f for f in os.listdir(tmpdir) if f.endswith(".tmp")]
            self.assertEqual(leftover_tmps, [])

    def test_locked_schwab_client_deduplicates_concurrent_refresh_and_adopts_disk_token(self):
        from credential_paths import atomic_write_schwab_token, build_locked_schwab_client

        with tempfile.TemporaryDirectory() as tmpdir:
            token_path = os.path.join(tmpdir, "schwab_token.json")
            now = int(time.time())
            # Token inside 300s leeway -> expired for ensure_active_token
            atomic_write_schwab_token(
                token_path,
                {
                    "creation_timestamp": now - 1000,
                    "token": {
                        "access_token": "old_acc",
                        "refresh_token": "rt_1",
                        "token_type": "Bearer",
                        "expires_at": now + 60,
                    },
                },
            )

            client = build_locked_schwab_client(token_path, "key", "secret")
            refresh_calls = []

            def fake_refresh(url, refresh_token=None, **kwargs):
                time.sleep(0.05)
                refresh_calls.append(refresh_token)
                new_tok = {
                    "access_token": "refreshed_inproc",
                    "refresh_token": "rt_2",
                    "token_type": "Bearer",
                    "expires_at": int(time.time()) + 1800,
                }
                client.session.token = new_tok
                atomic_write_schwab_token(
                    token_path, {"creation_timestamp": now - 1000, "token": new_tok}
                )
                return new_tok

            client.session.refresh_token = fake_refresh

            # 8 concurrent threads hit ensure_active_token simultaneously -> only 1 refresh POST executes
            results = []
            threads = [
                threading.Thread(target=lambda: results.append(client.session.ensure_active_token()))
                for _ in range(8)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            self.assertEqual(len(refresh_calls), 1)
            self.assertTrue(all(results))
            self.assertEqual(client.session.token["access_token"], "refreshed_inproc")

            # Simulate another OS process refreshing schwab_token.json on disk while in-memory token expires
            client.session.token = {
                "access_token": "stale_mem",
                "refresh_token": "rt_2",
                "token_type": "Bearer",
                "expires_at": int(time.time()) + 30,
            }
            atomic_write_schwab_token(
                token_path,
                {
                    "creation_timestamp": now - 500,
                    "token": {
                        "access_token": "fresh_from_other_proc",
                        "refresh_token": "rt_3",
                        "token_type": "Bearer",
                        "expires_at": int(time.time()) + 1800,
                    },
                },
            )
            self.assertTrue(client.session.ensure_active_token())
            self.assertEqual(len(refresh_calls), 1)  # did NOT call refresh_token a second time!
            self.assertEqual(client.session.token["access_token"], "fresh_from_other_proc")

    def test_data_fetcher_generation_aware_recovery_skips_duplicate_relogin_and_disable(self):
        from data_fetcher import DataFetcher

        df = DataFetcher()
        df.schwab_logged_in = True
        df._schwab_client_gen = 1

        login_calls = []

        def fake_login():
            login_calls.append(1)
            df._schwab_client_gen += 1
            df.schwab_logged_in = True
            return True

        df.login_schwab = fake_login
        ok_resp = MagicMock(status_code=200)

        # Simulate a thread whose request failed with invalid_grant AFTER another thread already advanced _schwab_client_gen
        calls = {"n": 0}

        def req_fn():
            calls["n"] += 1
            if calls["n"] == 1:
                df._schwab_client_gen = 2  # peer thread already refreshed client to gen 2
                raise RuntimeError("OAuth error: invalid_grant")
            return ok_resp

        res = df._execute_schwab_request(req_fn, context="concurrent test")
        self.assertIs(res, ok_resp)
        self.assertEqual(login_calls, [])
        self.assertTrue(df.schwab_logged_in)
        self.assertIsNone(df._schwab_disabled_token_mtime)

    # --- B2.1 & B2.2: Continuous RV benchmark & RV_FORECAST_MODE switch ---

    def test_signal_generator_fair_value_is_continuous_across_sigma_equals_rv(self):
        from signal_generator import SignalGenerator

        sg = SignalGenerator()
        common = dict(
            ticker="NVDA",
            option_symbol="NVDA261218C00140000",
            S=140.0,
            K=140.0,
            T=30.0 / 365.0,
            market_price=3.00,
            bid=2.95,
            ask=3.05,
            r=0.04,
            realized_vol=0.30,
            vol_min=0.15,
            vol_max=0.60,
            macro_ok=True,
            vix_ok=True,
            rsi=55.0,
            macd_hist=0.10,
            options_age_seconds=2.0,
            sma_200=120.0,
            sma_20=135.0,
            today_open=139.8,
            options_source="schwab",
        )
        below = sg.generate_signal(**common, sigma=0.30 - 1e-5)
        above = sg.generate_signal(**common, sigma=0.30 + 1e-5)
        self.assertAlmostEqual(below["fair_value"], above["fair_value"], places=5)

    def test_rv_forecast_mode_env_switch_and_dividend_yield_caching(self):
        from data_fetcher import DataFetcher

        dates = pd.bdate_range("2025-06-01", periods=250)
        rng = np.random.default_rng(42)
        # Quiet first 240 days (~1% daily), volatile final 10 days (~3% daily) so vol_10 > vol_20
        rets = np.concatenate([rng.normal(0.0005, 0.01, 240), rng.normal(0.0, 0.03, 10)])
        closes = 100.0 * np.exp(np.cumsum(rets))
        divs = np.zeros(250)
        divs[[50, 110, 170, 230]] = float(closes[-1]) * 0.0075  # ~3.0% annual yield
        hist_1y = pd.DataFrame(
            {
                "Open": closes * 0.999,
                "High": closes * 1.01,
                "Low": closes * 0.99,
                "Close": closes,
                "Volume": 1_000_000,
                "Dividends": divs,
            },
            index=dates,
        )
        hist_3mo = hist_1y.iloc[-65:].copy()

        fake_ticker = MagicMock()
        fake_ticker.history.side_effect = lambda period="3mo", **kw: hist_1y.copy() if period == "1y" else hist_3mo.copy()

        df = DataFetcher()
        with patch("data_fetcher.yf.Ticker", return_value=fake_ticker):
            with patch.dict(os.environ, {"RV_FORECAST_MODE": "max"}, clear=False):
                self.assertTrue(df.update_technicals_cache("XOM"))
                rv_max = df.get_cached_realized_vol("XOM")
                div_q = df.get_cached_dividend_yield("XOM")
            with patch.dict(os.environ, {"RV_FORECAST_MODE": "min"}, clear=False):
                self.assertTrue(df.update_technicals_cache("XOM"))
                rv_min = df.get_cached_realized_vol("XOM")

        self.assertGreater(rv_max, rv_min)
        self.assertAlmostEqual(div_q, 0.03, places=3)

    # --- B5b & B5c: Dividend yield q & INCLUDE_MERTON_JUMP propagation ---

    def test_dividend_yield_and_jump_toggle_affect_pricing_and_scanner(self):
        from pricing_models import PricingModels
        from scanner_rules import rank_option_candidates

        pm_no_div = PricingModels(S=100.0, K=100.0, T=45 / 365.0, r=0.04, sigma=0.25, q=0.0)
        pm_div = PricingModels(S=100.0, K=100.0, T=45 / 365.0, r=0.04, sigma=0.25, q=0.04)
        self.assertLess(pm_div.ensemble_fair_value("call"), pm_no_div.ensemble_fair_value("call"))
        self.assertGreater(pm_div.ensemble_fair_value("put"), pm_no_div.ensemble_fair_value("put"))
        self.assertNotAlmostEqual(
            pm_no_div.ensemble_fair_value("call", include_jump=True),
            pm_no_div.ensemble_fair_value("call", include_jump=False),
            places=3,
        )

        chain = pd.DataFrame(
            [{"contractSymbol": "XOM261218C00100000", "strike": 100.0, "bid": 2.90, "ask": 3.10,
              "lastPrice": 3.00, "impliedVolatility": 0.25, "volume": 100, "openInterest": 500}]
        )
        c0 = rank_option_candidates(chain, 100.0, 60, "call", 0.04, 0.25, dividend_yield=0.0)
        cq = rank_option_candidates(chain, 100.0, 60, "call", 0.04, 0.25, dividend_yield=0.06)
        self.assertLess(cq[0]["delta"], c0[0]["delta"])

    # --- B5d & B5e: Put SMA-200 regime filter, Put bad-macro panic exemption, ATR-normalized MACD exit ---

    def test_put_sma200_filter_and_exit_switches(self):
        from exit_manager import ExitManager
        from scanner_rules import choose_option_side
        from signal_generator import SignalGenerator

        # S=190 < SMA20=195 (short-term dip), but S=190 >> SMA200=150 (strong bull trend)
        self.assertEqual(
            choose_option_side(190.0, 195.0, 191.0, puts_available=True, enable_puts=True,
                               sma_200=150.0, put_sma200_filter=False),
            "put",
        )
        self.assertEqual(
            choose_option_side(190.0, 195.0, 191.0, puts_available=True, enable_puts=True,
                               sma_200=150.0, put_sma200_filter=True, sma_hysteresis_pct=0.01),
            "call",
        )

        sg = SignalGenerator()
        with patch.dict(os.environ, {"PUT_SMA200_REGIME_FILTER": "True"}, clear=False):
            res = sg.generate_signal(
                ticker="NVDA", option_symbol="NVDA261218P00190000", S=190.0, K=190.0, T=30 / 365.0,
                market_price=4.0, bid=3.9, ask=4.1, r=0.04, sigma=0.25, realized_vol=0.35,
                sma_200=150.0, sma_20=195.0, today_open=191.0, rsi=45.0, macd_hist=-0.2,
                options_source="schwab", option_type="put",
            )
            self.assertEqual(res["action"], "VETO")
            self.assertIn("Bullish Regime for Put", res["reason"])

        # Put bad-macro panic check: entry=$4.00, TP=40% ($5.60), SL=25%, bid=$5.10 (+27.5%)
        with patch.dict(os.environ, {"TAKE_PROFIT_PCT": "0.40", "STOP_LOSS_PCT": "-0.25", "PUT_PANIC_ON_BAD_MACRO": "False"}, clear=False):
            em = ExitManager()
            dec_put = em.evaluate_exit(
                "NVDA261218P00190000", 4.00, -0.50, -0.05, 5.15, 5.10, 5.20, -0.58, -0.05,
                25, vix=22.0, macro_ok=False, rsi=40.0, macd_hist=-0.2,
            )
            self.assertIsNone(dec_put)  # Put keeps full 40% TP during global selloff!
            dec_call = em.evaluate_exit(
                "NVDA261218C00190000", 4.00, 0.50, -0.05, 5.15, 5.10, 5.20, 0.58, -0.05,
                25, vix=22.0, macro_ok=False, rsi=60.0, macd_hist=0.2,
            )
            self.assertEqual(dec_call["exit_type"], "PROFIT_TARGET")  # Call still takes panic TP at 25%

        # ATR-normalized MACD reversal: high-priced stock (ATR=$10 -> threshold 0.50), macd_hist=-0.20 should NOT exit
        with patch.dict(os.environ, {"MACD_EXIT_ATR_NORM": "True", "MACD_EXIT_ATR_THRESHOLD": "0.05"}, clear=False):
            em_atr = ExitManager()
            no_exit = em_atr.evaluate_exit(
                "NVDA261218C00190000", 4.00, 0.50, -0.05, 3.55, 3.50, 3.60, 0.42, -0.05,
                25, vix=18.0, macro_ok=True, rsi=48.0, macd_hist=-0.20, atr=10.0,
            )
            self.assertIsNone(no_exit)
            yes_exit = em_atr.evaluate_exit(
                "NVDA261218C00190000", 4.00, 0.50, -0.05, 3.55, 3.50, 3.60, 0.42, -0.05,
                25, vix=18.0, macro_ok=True, rsi=48.0, macd_hist=-0.60, atr=10.0,
            )
            self.assertEqual(yes_exit["exit_type"], "MOMENTUM_REVERSAL")

    # --- B5f, Critique 5, B5g: Full NYSE calendar, conservative entry clock gate, short-first PDT ---

    def test_nyse_calendar_holidays_early_closes_and_clock_failure_gate(self):
        from main import TradingBot
        from market_calendar import is_nyse_holiday, is_nyse_regular_session, nyse_session_close_time

        # Full holiday coverage (2026): New Year, MLK, Presidents, Good Friday (Apr 3), Memorial, Juneteenth,
        # Independence Observed (Fri Jul 3 since Jul 4 is Sat!), Labor, Thanksgiving, Christmas
        for hol in [
            datetime.date(2026, 1, 1),
            datetime.date(2026, 1, 19),
            datetime.date(2026, 2, 16),
            datetime.date(2026, 4, 3),
            datetime.date(2026, 5, 25),
            datetime.date(2026, 6, 19),
            datetime.date(2026, 7, 3),
            datetime.date(2026, 9, 7),
            datetime.date(2026, 11, 26),
            datetime.date(2026, 12, 25),
        ]:
            self.assertTrue(is_nyse_holiday(hol), f"Expected {hol} to be NYSE holiday")

        # Early closes in 2026: Black Friday (Nov 27) and Christmas Eve (Thu Dec 24) close at 13:00 ET
        self.assertEqual(nyse_session_close_time(datetime.date(2026, 11, 27)), datetime.time(13, 0))
        self.assertEqual(nyse_session_close_time(datetime.date(2026, 12, 24)), datetime.time(13, 0))
        self.assertTrue(is_nyse_regular_session(self._ny(2026, 11, 27, 12, 59)))
        self.assertFalse(is_nyse_regular_session(self._ny(2026, 11, 27, 13, 0)))

        # Early-close entry cutoff falls back to 12:30 ET even without broker clock
        bot = TradingBot.__new__(TradingBot)
        bot.market_next_close = None
        bot.market_clock_checked_at = 0.0
        self.assertEqual(bot._entry_cutoff_time(self._ny(2026, 11, 27, 10, 0)), datetime.time(12, 30))

        # Failed clock lookup blocks new entries (_is_entry_clock_healthy False) while keeping exit session active!
        bot.executor = MagicMock(trading_client=MagicMock())
        bot.executor.trading_client.get_clock.side_effect = RuntimeError("broker clock 503")
        asyncio.run(bot.refresh_market_clock())
        self.assertTrue(bot.market_clock_failed)
        self.assertFalse(bot._is_entry_clock_healthy())
        self.assertTrue(bot._is_regular_session(self._ny(2026, 11, 17, 11, 0)))  # exits remain active!

    def test_pdt_counts_same_day_short_to_cover_round_trips(self):
        from execution import Executor

        fills = [
            {"transaction_time": "2026-11-17T15:00:00Z", "symbol": "SPY", "side": "sell_short", "qty": "10", "order_id": "so1"},
            {"transaction_time": "2026-11-17T16:30:00Z", "symbol": "SPY", "side": "buy", "qty": "10", "order_id": "bc1"},
            {"transaction_time": "2026-11-17T15:10:00Z", "symbol": "NVDA261218C00140000", "side": "sell",
             "position_intent": "sell_to_open", "qty": "1", "order_id": "so2"},
            {"transaction_time": "2026-11-17T17:00:00Z", "symbol": "NVDA261218C00140000", "side": "buy",
             "position_intent": "buy_to_close", "qty": "1", "order_id": "bc2"},
        ]
        self.assertEqual(Executor.count_day_trades_from_fills(fills), 2)

    # --- B5a, B3.3, B5i, B7c: Underlying midpoint/spread, startup sell reconciliation, watchdog exemptions ---

    def test_on_quote_uses_midpoint_and_rejects_wide_stock_spread(self):
        import gc
        from main import TradingBot

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            with patch.dict(os.environ, {"TRADE_DB_PATH": os.path.join(tmpdir, "t.db")}, clear=False):
                bot = TradingBot()
                bot.logger.db_file = os.path.join(tmpdir, "t.db")
                bot.logger._init_db()
                bot.get_ny_now = MagicMock(return_value=self._ny(2026, 11, 17, 11, 0))
                bot.data_fetcher.update_realtime_price = MagicMock()
                bot.data_fetcher.get_cached_options_chain = MagicMock(return_value=(pd.DataFrame(), pd.DataFrame(), time.time(), "2026-12-18"))

                # Wide spread: bid=99.0, ask=101.0 -> 200 bps > 50 bps limit -> rejected!
                wide_q = types.SimpleNamespace(symbol="NVDA", bid_price=99.0, ask_price=101.0)
                asyncio.run(bot.on_quote(wide_q))
                bot.data_fetcher.update_realtime_price.assert_not_called()

                # Tight spread: bid=99.90, ask=100.10 -> 20 bps <= 50 bps -> updates midpoint 100.00!
                bot.last_evaluated.clear()
                tight_q = types.SimpleNamespace(symbol="NVDA", bid_price=99.90, ask_price=100.10)
                asyncio.run(bot.on_quote(tight_q))
                bot.data_fetcher.update_realtime_price.assert_called_once_with("NVDA", 100.0)
            gc.collect()

    def test_reconcile_adopts_in_session_protective_sell_and_cancels_orphan_sell(self):
        import gc
        from main import TradingBot

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
            with patch.dict(os.environ, {"TRADE_DB_PATH": os.path.join(tmpdir, "reconcile.db")}, clear=False):
                bot = TradingBot()
            bot.logger.db_file = os.path.join(tmpdir, "reconcile.db")
            bot.logger._init_db()
            bot.executor.trading_client = MagicMock()
            bot.executor.cancel_order = MagicMock(return_value=True)
            bot.monitor_exit_telemetry = MagicMock(return_value=asyncio.sleep(0))

            # Open position for INTC261218C00025000 (qty=2), NO position for NVDA261218C00140000
            pos = types.SimpleNamespace(symbol="INTC261218C00025000", qty="2", avg_entry_price="2.50")
            valid_sell = types.SimpleNamespace(
                id="sell_valid", symbol="INTC261218C00025000", side="sell", client_order_id="bot_exit_1",
                qty="2", filled_qty="0", limit_price="2.10", filled_avg_price=None,
            )
            orphan_sell = types.SimpleNamespace(
                id="sell_orphan", symbol="NVDA261218C00140000", side="sell", client_order_id="bot_exit_2",
                qty="1", filled_qty="0", limit_price="4.00", filled_avg_price=None,
            )
            bot.executor.trading_client.get_orders.return_value = [valid_sell, orphan_sell]
            bot.executor.trading_client.get_all_positions.return_value = [pos]
            bot.executor.trading_client.get_order_by_id.return_value = types.SimpleNamespace(
                id="sell_orphan", status="canceled", filled_qty="0", filled_avg_price=None
            )
            bot.get_ny_now = MagicMock(return_value=self._ny(2026, 11, 17, 11, 0))  # in regular session!

            async def _run():
                await bot.reconcile_broker_state()
                await asyncio.sleep(0)

            with patch("main.push_webhook"):
                asyncio.run(_run())

            # Orphan sell was canceled; valid in-session protective sell was ADOPTED, not canceled!
            bot.executor.cancel_order.assert_called_once_with("sell_orphan")
            bot.monitor_exit_telemetry.assert_called_once()
            self.assertEqual(bot.monitor_exit_telemetry.call_args.kwargs["order_id"], "sell_valid")
            gc.collect()

    def test_watchdog_cooldown_cutoff_exemption_and_midday_veto_streak(self):
        from main import TICKERS_TO_WATCH, TradingBot

        bot = TradingBot.__new__(TradingBot)
        bot.is_running = True
        bot.executor = MagicMock(trading_client=None)
        bot.data_fetcher = MagicMock()
        bot.data_fetcher.get_cached_options_source.return_value = "schwab"
        now_ts = time.time()
        bot.last_quote_time = now_ts
        bot.last_quote_time_by_ticker = {t: now_ts for t in TICKERS_TO_WATCH}
        bot.last_successful_options_refresh = {t: now_ts for t in TICKERS_TO_WATCH}
        bot.evaluations_count = 0
        bot.last_evaluation_time = now_ts - 600.0  # 10m ago (> 180s)
        bot.last_health_metrics_time = now_ts - 60.0
        bot.last_health_metrics_count = 0
        bot.last_health_alert_time = 0.0
        bot.last_token_alert_time = now_ts
        bot._reset_session_conversion_stats(datetime.date(2026, 11, 17))

        # During 09:35 ET open cooldown, evaluation_age > 180s must NOT trigger HEALTH_DEGRADED
        bot.get_ny_now = MagicMock(return_value=self._ny(2026, 11, 17, 9, 35))

        async def _one_beat():
            orig_sleep = asyncio.sleep

            async def stop_after_first(_s):
                bot.is_running = False
                await orig_sleep(0)

            with patch("asyncio.sleep", side_effect=stop_after_first):
                await bot.heartbeat()

        with patch("main.push_webhook") as mock_wh:
            asyncio.run(_one_beat())
            mock_wh.assert_not_called()

        # Mid-day veto streak after 1 morning order MUST be flagged by _conversion_and_source_issues
        bot._reset_session_conversion_stats(datetime.date(2026, 11, 17))
        bot.session_buy_signals = 25
        bot.session_orders_submitted = 1
        bot.session_execution_vetoes = 24
        bot.consecutive_execution_vetoes = 24
        issues = bot._conversion_and_source_issues(self._ny(2026, 11, 17, 13, 0))
        self.assertEqual(len(issues), 1)
        self.assertIn("24 consecutive BUY signals blocked", issues[0])


if __name__ == "__main__":
    unittest.main()
