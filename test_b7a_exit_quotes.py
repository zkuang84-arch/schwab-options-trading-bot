"""
Unit tests for Bug B7a:
  Deep-ITM / deep-OTM open option positions (e.g. INTC261120P00095000 at $95 strike with INTC near $53-$56)
  must remain visible for exit evaluation and urgent exit escalation even when outside near-ATM scan windows.
"""
import asyncio
import datetime
import os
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

from data_fetcher import DataFetcher
from logger import TradeLogger
from main import TradingBot

NY = zoneinfo.ZoneInfo("America/New_York")


class TestB7aDeepItmExitQuotes(unittest.TestCase):
    def test_parse_occ_symbol(self):
        parsed = DataFetcher.parse_occ_symbol("INTC261120P00095000")
        self.assertEqual(parsed, {
            "compact_symbol": "INTC261120P00095000",
            "schwab_symbol": "INTC  261120P00095000",
            "ticker": "INTC",
            "expiration_date": "2026-11-20",
            "option_type": "put",
            "strike": 95.0,
        })
        padded = DataFetcher.parse_occ_symbol("SPY   261218C00600500")
        self.assertEqual(padded["compact_symbol"], "SPY261218C00600500")
        self.assertEqual(padded["schwab_symbol"], "SPY   261218C00600500")
        self.assertEqual(padded["option_type"], "call")
        self.assertAlmostEqual(padded["strike"], 600.5)
        self.assertIsNone(DataFetcher.parse_occ_symbol("INVALID"))
        self.assertIsNone(DataFetcher.parse_occ_symbol(None))

    def test_schwab_chain_uses_full_strikes_for_explicit_expiration_and_30_for_default(self):
        fetcher = DataFetcher()
        fetcher.schwab_logged_in = True
        fetcher.schwab_client = MagicMock()

        resp = MagicMock(status_code=200)
        resp.json.return_value = {
            "status": "SUCCESS",
            "callExpDateMap": {
                "2026-11-20:4": {
                    "55.0": [{"symbol": "INTC  261120C00055000", "strikePrice": 55.0, "bid": 1.2, "ask": 1.3, "mark": 1.25, "volatility": 45.0}]
                }
            },
            "putExpDateMap": {
                "2026-11-20:4": {
                    "95.0": [{"symbol": "INTC  261120P00095000", "strikePrice": 95.0, "bid": 38.7, "ask": 40.35, "mark": 39.53, "volatility": 175.25}]
                }
            },
        }
        fetcher.schwab_client.get_option_chain.return_value = resp

        # 1. Default scan keeps strike_count=30
        fetcher._fetch_options_from_schwab("INTC")
        fetcher.schwab_client.get_option_chain.assert_called_once_with("INTC", strike_count=30)

        # 2. Explicit expiration queries single date without strike_count=30 truncation
        fetcher.schwab_client.get_option_chain.reset_mock()
        _, puts_df, exp_used = fetcher._fetch_options_from_schwab("INTC", expiration_date="2026-11-20")
        fetcher.schwab_client.get_option_chain.assert_called_once_with(
            "INTC",
            from_date=datetime.date(2026, 11, 20),
            to_date=datetime.date(2026, 11, 20),
        )
        self.assertEqual(exp_used, "2026-11-20")
        self.assertIn("INTC261120P00095000", puts_df["contractSymbol"].values)
        row = puts_df[puts_df["contractSymbol"] == "INTC261120P00095000"].iloc[0]
        self.assertAlmostEqual(row["bid"], 38.7)
        self.assertAlmostEqual(row["ask"], 40.35)
        self.assertAlmostEqual(row["impliedVolatility"], 1.5)

        # 3. Non-listed target date falls back cleanly to strike_count=30
        empty_resp = MagicMock(status_code=200)
        empty_resp.json.return_value = {"status": "SUCCESS", "callExpDateMap": {}, "putExpDateMap": {}}
        fetcher.schwab_client.get_option_chain.reset_mock()
        fetcher.schwab_client.get_option_chain.side_effect = [empty_resp, resp]
        _, _, exp_fallback = fetcher._fetch_options_from_schwab("INTC", expiration_date="2026-11-19")
        self.assertEqual(exp_fallback, "2026-11-20")
        self.assertEqual(fetcher.schwab_client.get_option_chain.call_count, 2)

    def test_alpaca_chain_omits_spot_strike_bounds_for_explicit_expiration(self):
        fetcher = DataFetcher()
        fetcher.alpaca_logged_in = True
        fetcher.alpaca_options_client = MagicMock()
        fetcher.update_realtime_price("INTC", 53.63)

        snap = MagicMock()
        snap.symbol = "INTC261120P00095000"
        snap.latest_quote = MagicMock(bid_price=38.63, ask_price=40.90)
        snap.latest_trade = MagicMock(price=38.90, size=1)
        snap.daily_bar = MagicMock(volume=10)
        snap.implied_volatility = 0.85
        snap.open_interest = 50
        fetcher.alpaca_options_client.get_option_chain.return_value = {"INTC261120P00095000": snap}

        # Explicit expiration must NOT clip strike_price_lte at 53.63 * 1.30 = 69.72
        _, puts_df, _ = fetcher._fetch_options_from_alpaca("INTC", expiration_date="2026-11-20")
        req_explicit = fetcher.alpaca_options_client.get_option_chain.call_args[0][0]
        self.assertIsNone(getattr(req_explicit, "strike_price_gte", None))
        self.assertIsNone(getattr(req_explicit, "strike_price_lte", None))
        self.assertIn("INTC261120P00095000", puts_df["contractSymbol"].values)

        # Default scan (expiration_date=None) still applies 0.70x..1.30x bounds
        fetcher.alpaca_options_client.get_option_chain.reset_mock()
        fetcher._fetch_options_from_alpaca("INTC", expiration_date=None)
        req_default = fetcher.alpaca_options_client.get_option_chain.call_args[0][0]
        self.assertIsNotNone(getattr(req_default, "strike_price_gte", None))
        self.assertIsNotNone(getattr(req_default, "strike_price_lte", None))

    def test_get_option_contract_quote_schwab_and_alpaca_fallback(self):
        fetcher = DataFetcher()
        fetcher.schwab_logged_in = True
        fetcher.schwab_client = MagicMock()
        resp = MagicMock(status_code=200)
        resp.json.return_value = {
            "INTC  261120P00095000": {
                "realtime": True,
                "quote": {
                    "bidPrice": 38.70,
                    "askPrice": 40.35,
                    "mark": 39.525,
                    "volatility": 175.251,
                    "underlyingPrice": 53.63,
                },
            }
        }
        fetcher.schwab_client.get_quotes.return_value = resp
        q = fetcher.get_option_contract_quote("INTC261120P00095000")
        fetcher.schwab_client.get_quotes.assert_called_once_with(["INTC  261120P00095000"])
        self.assertEqual(q["source"], "schwab")
        self.assertAlmostEqual(q["bid"], 38.70)
        self.assertAlmostEqual(q["ask"], 40.35)
        self.assertAlmostEqual(q["impliedVolatility"], 1.50)

        # Fallback to Alpaca when Schwab fails
        fetcher.schwab_client.get_quotes.side_effect = RuntimeError("schwab down")
        fetcher.alpaca_logged_in = True
        fetcher.alpaca_options_client = MagicMock()
        snap = MagicMock()
        snap.latest_quote = MagicMock(bid_price=38.63, ask_price=40.90)
        snap.implied_volatility = None
        fetcher.alpaca_options_client.get_option_snapshot.return_value = {"INTC261120P00095000": snap}
        fetcher.update_realtime_price("INTC", 53.63)

        q2 = fetcher.get_option_contract_quote("INTC261120P00095000")
        self.assertTrue(q2["source"].startswith("alpaca_"))
        self.assertAlmostEqual(q2["bid"], 38.63)
        self.assertAlmostEqual(q2["ask"], 40.90)
        self.assertTrue(0.01 <= q2["impliedVolatility"] <= 1.50)

    def test_position_exit_poller_rescues_deep_itm_contract_absent_from_chain(self):
        bot = TradingBot.__new__(TradingBot)
        bot.is_running = True
        bot.active_exit_symbols = set()
        bot.exit_cooldowns = {}
        bot.last_successful_options_refresh = {}
        bot.URGENT_EXIT_TYPES = TradingBot.URGENT_EXIT_TYPES
        bot.executor = MagicMock()
        bot.executor.trading_client = MagicMock()

        pos = MagicMock(symbol="INTC261120P00095000", qty="1", avg_entry_price="7.85", current_price="38.70")
        bot.executor.trading_client.get_all_positions.return_value = [pos]
        bot.executor.close_position = MagicMock(return_value=None)

        # Cached & refreshed chain only has near-ATM strikes (55P), omitting 95P
        near_atm_puts = pd.DataFrame([
            {"contractSymbol": "INTC261120P00055000", "bid": 1.80, "ask": 1.90, "impliedVolatility": 0.45}
        ])
        bot.data_fetcher = MagicMock()
        bot.data_fetcher.get_cached_options_chain = MagicMock(
            return_value=(pd.DataFrame(), near_atm_puts, time.time(), "2026-11-20")
        )
        bot.data_fetcher.update_options_cache = MagicMock(return_value=True)
        bot.data_fetcher.get_option_contract_quote = MagicMock(return_value={
            "contractSymbol": "INTC261120P00095000",
            "strike": 95.0,
            "bid": 38.70,
            "ask": 40.35,
            "lastPrice": 39.525,
            "impliedVolatility": 1.50,
            "timestamp": time.time(),
            "expiration_date": "2026-11-20",
            "source": "schwab",
        })
        bot.data_fetcher.get_vix_value = MagicMock(return_value=18.0)
        bot.data_fetcher.check_macro_weather = MagicMock(return_value=True)
        bot.data_fetcher.fetch_stock_price = MagicMock(return_value=53.63)
        bot.data_fetcher.get_cached_technicals = MagicMock(return_value=(35.0, -0.05, 0.2, 0.8, time.time()))
        bot.data_fetcher.TICKER_SPREAD_LIMITS = {}

        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        bot.logger = TradeLogger(db_file=os.path.join(tmp.name, "b7a.db"))
        bot.get_ny_now = MagicMock(return_value=datetime.datetime(2026, 11, 17, 10, 0, tzinfo=NY))
        bot._is_regular_session = MagicMock(return_value=True)

        calls = {"n": 0}

        async def fake_sleep(_):
            calls["n"] += 1
            if calls["n"] > 1:
                raise asyncio.CancelledError()

        with patch.dict(os.environ, {"TAKE_PROFIT_PCT": "0.30", "STOP_LOSS_PCT": "-0.20", "MIN_DAYS_TO_EXPIRY": "7"}), \
             patch("main.asyncio.sleep", side_effect=fake_sleep), \
             patch("main.push_webhook"):
            asyncio.run(bot.position_exit_poller())

        bot.data_fetcher.get_option_contract_quote.assert_called_once_with("INTC261120P00095000")
        bot.executor.close_position.assert_called_once_with(
            "INTC261120P00095000", 1, limit_price=38.70, replace_existing=True
        )

    def test_get_latest_option_bid_uses_direct_quote_when_absent_from_chain(self):
        bot = TradingBot.__new__(TradingBot)
        bot.data_fetcher = MagicMock()
        bot.data_fetcher.get_cached_options_chain = MagicMock(return_value=(pd.DataFrame(), pd.DataFrame(), time.time(), "2026-11-20"))
        bot.data_fetcher.get_option_contract_quote = MagicMock(return_value={"bid": 38.70, "ask": 40.35})
        self.assertAlmostEqual(bot._get_latest_option_bid("INTC", "INTC261120P00095000", 35.0), 38.70)


if __name__ == "__main__":
    unittest.main()
