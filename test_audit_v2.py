"""
Tests for the Day Trader Skill Audit V2 changes:
  risk-budget sizing, premium cap, committed-risk budget, event gate, chase guard, panic min-R, frozen exit plan,
  completed-bar indicators, entry cutoff/throttle, Schwab token age alert, trade journal report, and a recorded
  real Alpaca account fixture.
"""
import contextlib
import datetime
import json
import os
import sqlite3
import sys
import tempfile
import time
import unittest
import zoneinfo
from unittest.mock import MagicMock, patch

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from execution import Executor
from exit_manager import ExitManager
from signal_generator import SignalGenerator

NY = zoneinfo.ZoneInfo("America/New_York")
RISK_ENV_KEYS = ("SIZING_MODE", "STRESS_LOSS_PCT", "MAX_RISK_PER_TRADE_PCT", "MAX_NOTIONAL_PER_TRADE_PCT",
                 "MIN_ONE_CONTRACT_MAX_RISK_MULT", "MAX_TOTAL_PREMIUM_PCT", "MAX_DAILY_COMMITTED_RISK_PCT")


def clean_risk_env():
    """Patch os.environ so risk-sizing defaults apply regardless of the local .env."""
    env = {k: v for k, v in os.environ.items() if k not in RISK_ENV_KEYS}
    return patch.dict(os.environ, env, clear=True)


def dry_executor(equity=100000.0, bp=None):
    ex = Executor()  # dry-run (no keys)
    ex.get_portfolio_value = lambda: equity
    ex.get_options_buying_power = lambda: equity if bp is None else bp
    return ex


class TestRiskBudgetSizing(unittest.TestCase):
    def test_risk_mode_contract_counts(self):
        with clean_risk_env():
            ex = dry_executor(100000.0)
            # $5.00 ask: stressed loss $250/contract, budget $1,000 -> 4 (notional cap $5,000 allows 10)
            self.assertEqual(ex.calculate_position_size(option_price=5.00), 4)
            # $30.00 ask: $1,500 stressed > $1,000 budget -> min-one rule ($3,000 <= $5,000 cap, $1,500 <= 2x budget)
            self.assertEqual(ex.calculate_position_size(option_price=30.00), 1)
            # $45.00 ask: $2,250 stressed > 2x budget -> 0
            self.assertEqual(ex.calculate_position_size(option_price=45.00), 0)
            # $60.00 ask: $6,000 > notional cap -> 0
            self.assertEqual(ex.calculate_position_size(option_price=60.00), 0)
            # size modifier 0 and invalid prices -> 0
            self.assertEqual(ex.calculate_position_size(option_price=5.00, size_modifier=0.0), 0)
            self.assertEqual(ex.calculate_position_size(option_price=0.0), 0)
            self.assertEqual(ex.calculate_position_size(option_price=float("nan")), 0)

    def test_expensive_contract_cliff_removed_at_live_account_size(self):
        """At ~$24k equity the legacy Quarter-Kelly (~3.52%) sized a $9.00 option to 0; risk mode allows 1."""
        with clean_risk_env():
            ex = dry_executor(23989.0)
            legacy = ex.calculate_position_size(option_price=9.00, win_rate=0.55, avg_win=1.1, avg_loss=1.0, max_cap_pct=0.04)
            self.assertEqual(legacy, 0)
            self.assertEqual(ex.calculate_position_size(option_price=9.00), 1)

    def test_risk_mode_respects_buying_power(self):
        with clean_risk_env():
            ex = dry_executor(100000.0, bp=290.0)
            self.assertEqual(ex.calculate_position_size(option_price=2.00), 1)  # floor(275.5 / 200)
            ex = dry_executor(100000.0, bp=150.0)
            self.assertEqual(ex.calculate_position_size(option_price=2.00), 0)

    def test_kelly_mode_via_env(self):
        with clean_risk_env(), patch.dict(os.environ, {"SIZING_MODE": "kelly"}):
            ex = dry_executor(100000.0)
            self.assertEqual(ex.calculate_position_size(option_price=5.00), ex._calculate_kelly_position_size(5.00))

    def test_stressed_loss_dollars(self):
        with clean_risk_env():
            self.assertAlmostEqual(dry_executor().stressed_loss_dollars(4.0, 2), 400.0)


class TestPortfolioRiskCaps(unittest.TestCase):
    def _live_executor(self, open_premium=0.0, committed=None):
        ex = Executor()
        client = MagicMock()
        pos = MagicMock()
        pos.symbol = "SPY261218C00600000"
        pos.market_value = open_premium
        client.get_all_positions.return_value = [pos] if open_premium else []
        client.get_orders.return_value = []
        account = MagicMock()
        account.equity = 100000.0
        account.last_equity = 100000.0
        account.options_buying_power = 100000.0
        client.get_account.return_value = account
        client.submit_order.return_value = MagicMock(id="order-1")
        ex.trading_client = client
        if committed is not None:
            ex.committed_risk_provider = lambda: committed
        return ex

    def _buy(self, ex):
        return ex.execute_trade(ticker="AAPL", symbol="AAPL261218C00200000", quantity=2, side="buy",
                                delta=0.5, gamma=0.02, theta=-0.05, price=5.0, limit_price=5.0)

    def test_total_premium_cap(self):
        with clean_risk_env():
            self.assertIsNotNone(self._buy(self._live_executor(open_premium=14000.0)))  # 14k + 1k = 15k <= 15%
            ex = self._live_executor(open_premium=14500.0)
            self.assertIsNone(self._buy(ex))
            self.assertEqual(ex.last_veto_scope, "contract")

    def test_daily_committed_risk_budget(self):
        with clean_risk_env():
            self.assertIsNotNone(self._buy(self._live_executor(committed=2400.0)))  # 2,400 + 500 <= 3,000
            ex = self._live_executor(committed=2800.0)
            self.assertIsNone(self._buy(ex))
            self.assertEqual(ex.last_veto_scope, "contract")


BASE_SIGNAL = dict(
    ticker="AAPL", option_symbol="AAPL261120C00100000", S=105.0, K=105.0, T=30 / 365.0,
    market_price=2.20, bid=2.15, ask=2.25, r=0.04, sigma=0.20, realized_vol=0.35,
    vol_min=0.15, vol_max=0.45, macro_ok=True, vix_ok=True, quiver_signal="Neutral",
    rsi=55.0, macd_hist=0.05, options_age_seconds=5.0, sma_200=95.0, sma_20=102.0, today_open=104.0,
    options_source="schwab",
)


class TestEventGateAndChaseGuard(unittest.TestCase):
    def setUp(self):
        self.sg = SignalGenerator()
        self.env = patch.dict(os.environ, {"EARNINGS_GATE_ENABLED": "True", "EARNINGS_BUFFER_DAYS": "2",
                                           "MACRO_EVENT_BLACKOUT_DAYS": "1", "CHASE_ATR_MULT": "0.75",
                                           "EARNINGS_UNKNOWN_POLICY": "allow"})
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_baseline_is_buy(self):
        self.assertEqual(self.sg.generate_signal(**BASE_SIGNAL)["action"], "BUY")

    def test_earnings_inside_holding_window_vetoes(self):
        res = self.sg.generate_signal(**BASE_SIGNAL, days_to_earnings=10, planned_hold_days=15)
        self.assertEqual(res["action"], "VETO")
        self.assertIn("Earnings inside holding window", res["reason"])
        # Earnings just after the planned exit + buffer is allowed
        self.assertEqual(self.sg.generate_signal(**BASE_SIGNAL, days_to_earnings=18, planned_hold_days=15)["action"], "BUY")
        # Past earnings are ignored
        self.assertEqual(self.sg.generate_signal(**BASE_SIGNAL, days_to_earnings=-1, planned_hold_days=15)["action"], "BUY")

    def test_unknown_earnings_policy(self):
        self.assertEqual(self.sg.generate_signal(**BASE_SIGNAL, earnings_known=False)["action"], "BUY")
        with patch.dict(os.environ, {"EARNINGS_UNKNOWN_POLICY": "block"}):
            self.assertEqual(self.sg.generate_signal(**BASE_SIGNAL, earnings_known=False)["action"], "VETO")

    def test_macro_event_blackout(self):
        res = self.sg.generate_signal(**BASE_SIGNAL, days_to_macro_event=1, macro_event_label="FOMC")
        self.assertEqual(res["action"], "VETO")
        self.assertIn("FOMC", res["reason"])
        self.assertEqual(self.sg.generate_signal(**BASE_SIGNAL, days_to_macro_event=3, macro_event_label="FOMC")["action"], "BUY")

    def test_chase_guard(self):
        # S=105 vs open 104 = +1.0; ATR 1.0 -> 1.0 ATR > 0.75 -> veto
        res = self.sg.generate_signal(**BASE_SIGNAL, atr=1.0)
        self.assertEqual(res["action"], "VETO")
        self.assertIn("Chased entry", res["reason"])
        self.assertEqual(self.sg.generate_signal(**BASE_SIGNAL, atr=2.0)["action"], "BUY")  # 0.5 ATR
        with patch.dict(os.environ, {"CHASE_ATR_MULT": "0"}):
            self.assertEqual(self.sg.generate_signal(**BASE_SIGNAL, atr=1.0)["action"], "BUY")


class TestExitManagerChanges(unittest.TestCase):
    def _eval(self, em, bid, **kw):
        args = dict(symbol="AAPL261218C00200000", entry_price=10.0, entry_delta=0.5, entry_theta=-0.05,
                    current_mid=bid + 0.1, current_bid=bid, current_ask=bid + 0.2, current_delta=0.55, current_theta=-0.05,
                    days_to_expiry=30, vix=35.0, macro_ok=True, rsi=50.0, macd_hist=0.0)
        args.update(kw)
        return em.evaluate_exit(**args)

    def test_panic_take_profit_never_below_one_r(self):
        with patch.dict(os.environ, {"TAKE_PROFIT_PCT": "0.40", "STOP_LOSS_PCT": "-0.25", "MIN_REWARD_RISK": "1.0"}):
            em = ExitManager()
            self.assertIsNone(self._eval(em, 12.2))  # +22% < 25% panic TP
            em2 = ExitManager()
            self.assertEqual(self._eval(em2, 12.6)["exit_type"], "PROFIT_TARGET")  # +26%

    def test_frozen_plan_overrides_env(self):
        with patch.dict(os.environ, {"TAKE_PROFIT_PCT": "0.40", "STOP_LOSS_PCT": "-0.25"}):
            em = ExitManager()
            # -20% with env stop 25% -> hold; with plan stop 15% -> stop out
            self.assertIsNone(self._eval(em, 8.0, vix=15.0))
            res = self._eval(ExitManager(), 8.0, vix=15.0, plan={"stop_loss_pct": 0.15})
            self.assertEqual(res["exit_type"], "STOP_LOSS")
            # plan min DTE 10 means 12 DTE is not yet a time exit even though env says 15
            self.assertIsNone(self._eval(ExitManager(), 10.0, vix=15.0, days_to_expiry=12, plan={"min_days_to_expiry": 10}))
            self.assertEqual(self._eval(ExitManager(), 10.0, vix=15.0, days_to_expiry=12)["exit_type"], "TIME_DECAY")


class TestDataFetcherAdditions(unittest.TestCase):
    def setUp(self):
        from data_fetcher import DataFetcher
        self.df_cls = DataFetcher
        self.fetcher = DataFetcher()

    def _bars(self, last_date, n=40):
        idx = pd.date_range(end=pd.Timestamp(last_date), periods=n, freq="B", tz=NY)
        return pd.DataFrame({"Open": 1.0, "High": 1.0, "Low": 1.0, "Close": 1.0}, index=idx)

    def test_completed_daily_bars(self):
        today = datetime.date(2026, 11, 13)  # Friday
        bars = self._bars(today)
        during = datetime.datetime(2026, 11, 13, 11, 0, tzinfo=NY)
        after = datetime.datetime(2026, 11, 13, 16, 30, tzinfo=NY)
        self.assertEqual(len(self.df_cls._completed_daily_bars(bars, during)), len(bars) - 1)
        self.assertEqual(len(self.df_cls._completed_daily_bars(bars, after)), len(bars))
        older = self._bars(datetime.date(2026, 11, 12))
        self.assertEqual(len(self.df_cls._completed_daily_bars(older, during)), len(older))

    def test_earnings_lookup_and_etf_skip(self):
        future = datetime.date.today() + datetime.timedelta(days=12)
        mock_ticker = MagicMock()
        mock_ticker.calendar = {"Earnings Date": [future]}
        with patch("data_fetcher.yf.Ticker", return_value=mock_ticker):
            self.assertEqual(self.fetcher.get_next_earnings_date("NVDA", force_refresh=True), (future, True))
        self.assertEqual(self.fetcher.get_next_earnings_date("TLT"), (None, True))
        with patch("data_fetcher.yf.Ticker", side_effect=RuntimeError("down")):
            self.assertEqual(self.fetcher.get_next_earnings_date("ORCL", force_refresh=True), (None, False))

    def test_macro_calendar(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "cal.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump({"macro_sensitive_tickers": ["TLT"],
                           "macro_events": [{"date": "2026-12-09", "type": "FOMC"}, {"date": "2026-11-01", "type": "OLD"}]}, fh)
            with patch.dict(os.environ, {"EVENT_CALENDAR_PATH": path}):
                self.assertEqual(self.fetcher.get_next_macro_event("TLT", datetime.date(2026, 12, 8)), (1, "FOMC"))
                self.assertEqual(self.fetcher.get_next_macro_event("NVDA", datetime.date(2026, 12, 8)), (None, None))

    def test_repo_event_calendar_is_valid(self):
        with open(os.path.join(HERE, "event_calendar.json"), encoding="utf-8") as fh:
            data = json.load(fh)
        for event in data["macro_events"]:
            datetime.date.fromisoformat(event["date"])
        self.assertIn("TLT", data["macro_sensitive_tickers"])


def bare_bot():
    """TradingBot without __init__ side effects (no broker clients, no DB writes)."""
    from main import TradingBot
    bot = TradingBot.__new__(TradingBot)
    bot.market_clock_open = None
    bot.market_clock_checked_at = 0.0
    bot.market_next_close = None
    bot.data_fetcher = MagicMock()
    bot.logger = MagicMock()
    bot.executor = MagicMock()
    return bot


class TestBotGuards(unittest.TestCase):
    def test_entry_cutoff_default_and_early_close(self):
        bot = bare_bot()
        now = datetime.datetime(2026, 11, 13, 15, 29, tzinfo=NY)
        self.assertFalse(bot._past_entry_cutoff(now))
        self.assertTrue(bot._past_entry_cutoff(now.replace(minute=31)))
        # Early close at 13:00 ET -> cutoff 12:30
        bot.market_next_close = datetime.datetime(2026, 11, 27, 13, 0, tzinfo=NY)
        bot.market_clock_checked_at = time.time()
        half_day = datetime.datetime(2026, 11, 27, 12, 45, tzinfo=NY)
        self.assertTrue(bot._past_entry_cutoff(half_day))
        self.assertFalse(bot._past_entry_cutoff(half_day.replace(hour=12, minute=0)))

    def test_entry_throttle(self):
        bot = bare_bot()
        now = datetime.datetime(2026, 11, 13, 11, 0, tzinfo=NY)
        with patch.dict(os.environ, {"MAX_ENTRY_ORDERS_PER_TICKER_PER_DAY": "2", "ENTRY_RETRY_COOLDOWN_SECONDS": "900"}):
            self.assertIsNone(bot._entry_throttle_reason("NVDA", "NVDA261218C00200000", now))
            bot._register_unfilled_entry("NVDA261218C00200000")
            self.assertIn("retry cooldown", bot._entry_throttle_reason("NVDA", "NVDA261218C00200000", now))
            self.assertIsNone(bot._entry_throttle_reason("NVDA", "NVDA261218C00210000", now))
            bot._record_entry_attempt("NVDA", now)
            bot._record_entry_attempt("NVDA", now)
            self.assertIn("limit 2", bot._entry_throttle_reason("NVDA", None, now))
            # New day resets the counter
            self.assertIsNone(bot._entry_throttle_reason("NVDA", None, now + datetime.timedelta(days=1)))

    def test_schwab_token_age_alert(self):
        bot = bare_bot()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "schwab_token.json")
            bot.data_fetcher.schwab_token_path = path
            with open(path, "w", encoding="utf-8") as fh:
                json.dump({"creation_timestamp": time.time() - 2 * 86400, "token": {}}, fh)
            with patch("main.push_webhook") as hook:
                self.assertIsNone(bot._check_schwab_token_age())
                with open(path, "w", encoding="utf-8") as fh:
                    json.dump({"creation_timestamp": time.time() - 5.5 * 86400, "token": {}}, fh)
                self.assertIn("expires in", bot._check_schwab_token_age())
                self.assertEqual(hook.call_args[1]["status"], "WARNING")
                bot.last_token_alert_time = 0.0
                with open(path, "w", encoding="utf-8") as fh:
                    json.dump({"creation_timestamp": time.time() - 9 * 86400, "token": {}}, fh)
                self.assertIn("EXPIRED", bot._check_schwab_token_age())
                self.assertEqual(hook.call_args[1]["status"], "ERROR")
                calls = hook.call_count
                bot._check_schwab_token_age()  # throttled (6h)
                self.assertEqual(hook.call_count, calls)

    def test_entry_record_fields_freeze_plan_and_risk(self):
        bot = bare_bot()
        bot.data_fetcher.get_cached_options_source = MagicMock(return_value="schwab")
        bot.executor.stressed_loss_dollars = MagicMock(return_value=250.0)
        with patch.dict(os.environ, {"TAKE_PROFIT_PCT": "0.40", "STOP_LOSS_PCT": "-0.25", "MIN_DAYS_TO_EXPIRY": "15"}):
            fields = bot._entry_record_fields("AAPL", "call", 4.9, 5.1, 5.0, 5.1, 1, "2026-12-18")
        self.assertEqual(fields["options_source"], "schwab")
        self.assertAlmostEqual(fields["plan_take_profit_pct"], 0.40)
        self.assertAlmostEqual(fields["plan_stop_loss_pct"], 0.25)
        self.assertEqual(fields["plan_min_days_to_expiry"], 15)
        self.assertEqual(fields["planned_risk_dollars"], 250.0)


class TestLedgerAndJournal(unittest.TestCase):
    def setUp(self):
        from logger import TradeLogger
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # TradeLogger leaves sqlite handles open on Windows
        self.addCleanup(self.tmp.cleanup)
        self.db = os.path.join(self.tmp.name, "t.db")
        self.tl = TradeLogger(db_file=self.db)

    def test_plan_round_trip_and_committed_risk(self):
        self.tl.log_trade_submitted("o1", "AAPL", "AAPL261218C00200000", 5.0, 50.0, 0.5, -0.05, qty=1,
                                    extra={"plan_stop_loss_pct": 0.2, "plan_min_days_to_expiry": 12,
                                           "planned_risk_dollars": 250.0, "entry_ask": 5.0, "bogus": 1})
        self.assertIsNone(self.tl.get_trade_plan("AAPL261218C00200000"))  # not filled yet
        self.tl.log_trade_filled("o1", 5.0, "2026-11-13 15:00:00", 0.5, -0.05, 100, filled_qty=1)
        self.assertEqual(self.tl.get_trade_plan("AAPL261218C00200000"), {"stop_loss_pct": 0.2, "min_days_to_expiry": 12})
        self.tl.log_trade_submitted("o2", "NVDA", "NVDA261218C00200000", 4.0, 50.0, 0.5, -0.05,
                                    extra={"planned_risk_dollars": 100.0})
        self.tl.log_trade_status_update("o2", "CANCELED")  # unfilled entries don't consume budget
        self.assertAlmostEqual(self.tl.get_committed_risk_since("2000-01-01 00:00:00"), 250.0)

    def test_journal_report(self):
        import trade_journal_report as tjr
        self.assertAlmostEqual(tjr.break_even_win_rate(40.0, 25.0), 25.0 / 65.0)
        stats = tjr.expectancy_stats([40.0, -25.0, -25.0, 10.0])
        self.assertEqual(stats["n"], 4)
        self.assertAlmostEqual(stats["win_rate"], 0.5)
        self.assertAlmostEqual(stats["profit_factor"], 1.0)

        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with contextlib.closing(sqlite3.connect(self.db)) as conn, conn:
            rows = [
                ("a1", "AAPL", "AAPL261218C00200000", "CANCELED", now, None, None),
                ("a2", "AAPL", "AAPL261218C00200000", "CANCELED", now, None, None),
                ("a3", "AAPL", "AAPL261218C00200000", "CLOSED", now, "Stop loss reached (x)", -25.0),
                ("b1", "NVDA", "NVDA261218C00200000", "CLOSED", now, "Profit target reached (y)", 40.0),
                ("c1", "SPY", "SPY261218C00600000", "CLOSED", now, "Reconciled on startup", 0.0),
            ]
            for oid, tk, sym, st, ts, reason, pct in rows:
                conn.execute("INSERT INTO trades (order_id, ticker, option_symbol, status, signal_timestamp, exit_reason, "
                             "realized_pnl_pct, realized_pnl, exit_timestamp) VALUES (?,?,?,?,?,?,?,?,?)",
                             (oid, tk, sym, st, ts, reason, pct, pct, ts))
        report = tjr.build_report(self.db, 30)
        self.assertEqual(report["fill_rate_overall"]["submitted"], 5)
        cd = report["fill_rate_contract_days"]
        self.assertEqual((cd["contract_days"], cd["filled"]), (3, 3))
        self.assertEqual(report["excluded_reconciled_rows"], 1)
        self.assertEqual(report["expectancy_overall"]["n"], 2)
        self.assertFalse(report["kelly_ready"])


class TestExitBugFixes(unittest.TestCase):
    """Regression tests for the stuck INTC 95P exit (stale chain, shadowed time exit, weekend orders)."""

    def test_take_profit_inside_time_window_is_urgent_time_exit(self):
        with patch.dict(os.environ, {"TAKE_PROFIT_PCT": "0.30", "STOP_LOSS_PCT": "-0.20", "MIN_DAYS_TO_EXPIRY": "7"}):
            em = ExitManager()
            args = dict(symbol="INTC261120P00095000", entry_price=7.85, entry_delta=-0.5, entry_theta=-0.05,
                        current_mid=34.9, current_bid=34.6, current_ask=35.2, current_delta=-0.98, current_theta=-0.01,
                        vix=18.0, macro_ok=True, rsi=40.0, macd_hist=0.0)
            res = em.evaluate_exit(days_to_expiry=6, **args)
            self.assertEqual(res["exit_type"], "TIME_DECAY")
            self.assertIn("with profit", res["reason"])
            from main import TradingBot
            self.assertIn(res["exit_type"], TradingBot.URGENT_EXIT_TYPES)
            # Outside the window it stays a normal profit target
            self.assertEqual(ExitManager().evaluate_exit(days_to_expiry=20, **args)["exit_type"], "PROFIT_TARGET")

    def test_explicit_expiration_fetch_does_not_replace_default_chain(self):
        from data_fetcher import DataFetcher
        fetcher = DataFetcher()
        fetcher.robinhood_logged_in = False
        fetcher.schwab_logged_in = True
        chain = pd.DataFrame([{"contractSymbol": "X", "strike": 1.0, "bid": 1.0, "ask": 1.1}])
        with patch.object(fetcher, "_fetch_options_from_schwab", return_value=(chain, chain, "2026-12-18")):
            self.assertTrue(fetcher.update_options_cache("INTC"))
        with patch.object(fetcher, "_fetch_options_from_schwab", return_value=(chain, chain, "2026-11-20")):
            self.assertTrue(fetcher.update_options_cache("INTC", "2026-11-20"))
        self.assertEqual(fetcher.get_cached_options_chain("INTC")[3], "2026-12-18")
        self.assertEqual(fetcher.get_cached_options_chain("INTC", "2026-11-20")[3], "2026-11-20")


def _poller_bot(chain_ts, refreshed_ts=None, session_open=True):
    """Bare TradingBot wired for exactly one position_exit_poller iteration with one INTC put position."""
    import asyncio  # noqa: F401
    bot = bare_bot()
    bot.is_running = True
    bot.active_exit_symbols = set()
    bot.exit_cooldowns = {}
    bot.last_successful_options_refresh = {}
    bot.URGENT_EXIT_TYPES = type(bot).URGENT_EXIT_TYPES
    pos = MagicMock(symbol="INTC261218P00095000", qty="1", avg_entry_price="7.85", current_price="34.80")
    bot.executor.trading_client = MagicMock()
    bot.executor.trading_client.get_all_positions.return_value = [pos]
    bot.executor.close_position = MagicMock(return_value=None)
    puts = pd.DataFrame([{"contractSymbol": "INTC261218P00095000", "bid": 42.22, "ask": 44.5, "impliedVolatility": 0.5}])
    state = {"ts": chain_ts}
    bot.data_fetcher.get_cached_options_chain = MagicMock(side_effect=lambda *a, **k: (pd.DataFrame(), puts, state["ts"], "2026-12-18"))

    def refresh(*args, **kwargs):
        if refreshed_ts is not None:
            state["ts"] = refreshed_ts
        return refreshed_ts is not None
    bot.data_fetcher.update_options_cache = MagicMock(side_effect=refresh)
    bot.data_fetcher.get_vix_value = MagicMock(return_value=18.0)
    bot.data_fetcher.check_macro_weather = MagicMock(return_value=True)
    bot.data_fetcher.fetch_stock_price = MagicMock(return_value=60.0)
    bot.data_fetcher.get_cached_technicals = MagicMock(return_value=(40.0, 0.0, 0.1, 0.9, time.time()))
    bot.data_fetcher.TICKER_SPREAD_LIMITS = {}
    bot.logger.db_file = os.path.join(tempfile.mkdtemp(), "p.db")
    from logger import TradeLogger
    bot.logger = TradeLogger(db_file=bot.logger.db_file)
    bot.get_ny_now = MagicMock(return_value=datetime.datetime(2026, 11, 16, 10, 0, tzinfo=NY))
    bot._is_regular_session = MagicMock(return_value=session_open)
    return bot


def _run_one_poll(bot):
    import asyncio
    calls = {"n": 0}

    async def fake_sleep(_):
        calls["n"] += 1
        if calls["n"] > 1:
            raise asyncio.CancelledError()  # poller catches CancelledError and exits after exactly one iteration
    with patch("main.asyncio.sleep", side_effect=fake_sleep), patch("main.push_webhook"):
        asyncio.run(bot.position_exit_poller())


class TestExitPollerFixes(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"TAKE_PROFIT_PCT": "0.30", "STOP_LOSS_PCT": "-0.20",
                                           "MIN_DAYS_TO_EXPIRY": "7", "MAX_EXIT_QUOTE_AGE_SECONDS": "60"})
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_stale_chain_is_refreshed_then_used(self):
        bot = _poller_bot(chain_ts=time.time() - 8 * 86400, refreshed_ts=time.time())
        _run_one_poll(bot)
        bot.data_fetcher.update_options_cache.assert_called_once_with("INTC", "2026-12-18")
        bot.executor.close_position.assert_called_once()
        self.assertTrue(bot.executor.close_position.call_args[1]["replace_existing"])

    def test_stale_chain_that_cannot_refresh_is_not_traded(self):
        bot = _poller_bot(chain_ts=time.time() - 8 * 86400, refreshed_ts=None)
        _run_one_poll(bot)
        bot.data_fetcher.update_options_cache.assert_called_once()
        bot.executor.close_position.assert_not_called()

    def test_no_exit_orders_outside_regular_session(self):
        bot = _poller_bot(chain_ts=time.time(), session_open=False)
        _run_one_poll(bot)
        bot.executor.trading_client.get_all_positions.assert_not_called()
        bot.executor.close_position.assert_not_called()

    def test_profit_exit_escalates_to_bid_after_repeated_timeouts(self):
        with patch.dict(os.environ, {"PROFIT_EXIT_ESCALATE_AFTER": "3"}):
            bot = _poller_bot(chain_ts=time.time())
            _run_one_poll(bot)
            self.assertEqual(bot.executor.close_position.call_args[1]["limit_price"], round((42.22 + 44.5) / 2, 2))
            bot = _poller_bot(chain_ts=time.time())
            bot.profit_exit_timeouts = {"INTC261218P00095000": 3}
            _run_one_poll(bot)
            self.assertEqual(bot.executor.close_position.call_args[1]["limit_price"], 42.22)


class TestRecordedAlpacaFixture(unittest.TestCase):
    """Parses a real recorded /v2/account response through alpaca-py, so field shape changes are caught."""

    def setUp(self):
        with open(os.path.join(HERE, "fixtures", "alpaca_account_2026-11-14.json"), encoding="utf-8") as fh:
            self.raw = json.load(fh)["account"]

    def _account(self, **overrides):
        from alpaca.trading.models import TradeAccount
        return TradeAccount(**{**self.raw, **overrides})

    def test_pdt_check_with_real_account_shape(self):
        ex = Executor()
        ex.trading_client = MagicMock()
        account = self._account()
        self.assertIsNone(getattr(account, "daytrade_count", None))
        self.assertEqual(ex.check_pdt_rule_safety(account), (True, ""))  # equity >= $25k

        small = self._account(equity="20000", portfolio_value="20000")
        with patch.object(ex, "count_recent_day_trades", return_value=1):
            self.assertTrue(ex.check_pdt_rule_safety(small)[0])
        with patch.object(ex, "count_recent_day_trades", return_value=3):
            ok, reason = ex.check_pdt_rule_safety(small)
            self.assertFalse(ok)
            self.assertIn("fill activities", reason)

    def test_buying_power_parses_from_real_shape(self):
        ex = Executor()
        ex.trading_client = MagicMock()
        ex.trading_client.get_account.return_value = self._account()
        self.assertAlmostEqual(ex.get_options_buying_power(), 22273.09)


if __name__ == "__main__":
    unittest.main()
