import sys
import os
import time
import unittest

workspace_dir = os.path.dirname(os.path.abspath(__file__))
if workspace_dir not in sys.path:
    sys.path.insert(0, workspace_dir)

from pricing_models import PricingModels
from signal_generator import SignalGenerator
from exit_manager import ExitManager
from execution import Executor

from unittest.mock import patch as _patch
import datetime as _dt

# Option expiries in scanner tests are relative to today: a fixed date drifts toward expiry over time and
# pushes the test strikes out of the 0.40-0.70 delta band.
_TEST_EXPIRATION = (_dt.date.today() + _dt.timedelta(days=35)).isoformat()

_ORIGINAL_IS_REGULAR_SESSION = None
_session_patcher = None
_cutoff_patcher = None


def setUpModule():
    """Existing on_quote tests run at arbitrary wall-clock times, so hold the regular-session gate open.
    Tests of the gate itself call _ORIGINAL_IS_REGULAR_SESSION or patch it explicitly."""
    global _ORIGINAL_IS_REGULAR_SESSION, _session_patcher, _cutoff_patcher
    from main import TradingBot
    _ORIGINAL_IS_REGULAR_SESSION = TradingBot._is_regular_session
    _session_patcher = _patch.object(TradingBot, "_is_regular_session", return_value=True)
    _session_patcher.start()
    # Same for the late-session entry cutoff (tested directly in test_audit_v2.py)
    _cutoff_patcher = _patch.object(TradingBot, "_past_entry_cutoff", return_value=False)
    _cutoff_patcher.start()


def tearDownModule():
    if _session_patcher is not None:
        _session_patcher.stop()
    if _cutoff_patcher is not None:
        _cutoff_patcher.stop()


class TestTradingBotOverhaul(unittest.TestCase):
    def test_pricing_no_hallucinated_edge(self):
        """Verify that feeding identical market IV to BS does not create a false edge."""
        S = 230.0
        K = 230.0
        T = 45 / 365.0
        r = 0.04
        market_iv = 0.25

        pm = PricingModels(S=S, K=K, T=T, r=r, sigma=market_iv)
        fair_val = pm.ensemble_fair_value('call')
        bs_core = pm._black_scholes_core(S, K, T, r, market_iv, 'call')

        # Fair value should match Bjerksund-Stensland closely, no artificial +10% jump boost
        self.assertLess(abs(fair_val - bs_core) / bs_core, 0.01)

    def test_fair_value_ensemble_uses_all_three_models_by_default(self):
        import numpy as np
        S, K, T, r, sigma = 100.0, 102.0, 45 / 365.0, 0.04, 0.25
        pm = PricingModels(S=S, K=K, T=T, r=r, sigma=sigma)
        prices = [
            pm.american_option_proxy("call"),
            pm.binomial_tree("call", steps=200),
            pm.merton_jump_diffusion("call", m=0, v=0.15, lam=0.2)
        ]
        self.assertAlmostEqual(pm.ensemble_fair_value("call"), np.mean(prices))
        self.assertAlmostEqual(
            pm.ensemble_fair_value("call", include_jump=False),
            np.mean(prices[:2])
        )

    def test_volatility_edge_detection(self):
        """Verify statistical volatility edge when RV > IV vs IV > RV."""
        S = 230.0
        K = 230.0
        T = 45 / 365.0
        r = 0.04

        # Case A: Market IV is cheap (IV = 20%, Realized Vol = 30%)
        cheap_edge = PricingModels.calculate_volatility_edge(
            S=S, K=K, T=T, r=r, market_price=6.0, market_iv=0.20, realized_vol=0.30, option_type='call'
        )
        self.assertLess(cheap_edge['iv_rv_spread'], 0) # Negative spread = cheap
        self.assertGreater(cheap_edge['price_discount_pct'], 0) # Positive discount

        # Case B: Market IV is overpriced (IV = 35%, Realized Vol = 20%)
        expensive_edge = PricingModels.calculate_volatility_edge(
            S=S, K=K, T=T, r=r, market_price=12.0, market_iv=0.35, realized_vol=0.20, option_type='call'
        )
        self.assertGreater(expensive_edge['iv_rv_spread'], 0) # Overpriced
        self.assertLess(expensive_edge['price_discount_pct'], 0)

    def test_signal_generator_rejects_expensive_iv(self):
        """Verify signal generator vetoes options when IV > RV."""
        sig_gen = SignalGenerator()
        S = 230.0
        K = 230.0
        T = 45 / 365.0
        r = 0.04

        # When IV is 35% and RV is only 20%, buying calls is negative expectancy
        pm = PricingModels(S=S, K=K, T=T, r=r, sigma=0.35)
        market_price = pm.ensemble_fair_value('call')

        res = sig_gen.generate_signal(
            ticker="AAPL",
            option_symbol="AAPL260918C00230000",
            S=S, K=K, T=T,
            market_price=market_price,
            bid=market_price * 0.98,
            ask=market_price * 1.02,
            r=r,
            sigma=0.35, # Market IV
            vol_min=0.15,
            vol_max=0.50,
            macro_ok=True,
            vix_ok=True,
            quiver_signal='Neutral',
            rsi=55.0,
            macd_hist=0.05,
            options_age_seconds=10.0,
            sma_200=210.0,
            realized_vol=0.20 # Lower RV -> IV is expensive
        )
        self.assertEqual(res['action'], 'VETO')
        self.assertIn("Not undervalued", res['reason'])

    def test_signal_generator_rejects_overpriced_quote_even_if_iv_below_rv(self):
        """Verify signal generator rejects options when market price is overpriced, even if IV < RV."""
        sig_gen = SignalGenerator()
        S = 100.0
        K = 100.0
        T = 30 / 365.0
        r = 0.04
        iv = 0.20
        rv = 0.30

        # Compute fair value at RV
        pm_rv = PricingModels(S=S, K=K, T=T, r=r, sigma=rv)
        fair_value_rv = pm_rv.ensemble_fair_value('call')

        # Quoted market price is 35% above fair value at RV
        quoted_price = fair_value_rv * 1.35

        res = sig_gen.generate_signal(
            ticker="AAPL",
            option_symbol="AAPL261108C00100000",
            S=S, K=K, T=T,
            market_price=quoted_price,
            bid=quoted_price * 0.99,
            ask=quoted_price * 1.01,
            r=r,
            sigma=iv, # Market IV is 20% (< RV of 30%)
            vol_min=0.10,
            vol_max=0.50,
            macro_ok=True,
            vix_ok=True,
            quiver_signal='Neutral',
            rsi=55.0,
            macd_hist=0.10,
            options_age_seconds=5.0,
            sma_200=95.0,
            realized_vol=rv
        )
        self.assertEqual(res['action'], 'VETO')
        self.assertIn("Not undervalued", res['reason'])

    def test_kelly_sizing_mathematical_expectancy(self):
        """Verify Kelly fraction returns 0 on negative expectancy and sizes properly on positive expectancy."""
        executor = Executor()

        # 1. Negative expectancy (45% win rate, 1.1 win/loss) MUST yield 0.0
        neg_kelly = executor.calculate_kelly_fraction(win_rate=0.45, avg_win=1.1, avg_loss=1.0)
        self.assertEqual(neg_kelly, 0.0)

        # 2. Positive expectancy (55% win rate, 1.2 win/loss):
        # b = 1.2, full kelly = (1.2 * 0.55 - 0.45) / 1.2 = 0.21 / 1.2 = 0.175
        # quarter kelly = 0.175 * 0.25 = 0.04375
        pos_kelly = executor.calculate_kelly_fraction(win_rate=0.55, avg_win=1.2, avg_loss=1.0)
        self.assertAlmostEqual(pos_kelly, 0.04375, places=5)

        # 3. Position size calculation on mock $100k dry-run portfolio
        # With max_cap_pct=0.03, risk_pct = min(0.04375, 0.03) = 0.03
        # Max alloc = $100,000 * 0.03 = $3,000
        # For option_price = $5.00 ($500/contract): quantity = 3000 // 500 = 6 contracts
        qty_500 = executor.calculate_position_size(
            option_price=5.00, size_modifier=1.0, win_rate=0.55, avg_win=1.2, avg_loss=1.0, max_cap_pct=0.03
        )
        self.assertEqual(qty_500, 6)

        # 4. Verify negative expectancy produces 0 contracts
        qty_neg = executor.calculate_position_size(
            option_price=5.00, size_modifier=1.0, win_rate=0.45, avg_win=1.1, avg_loss=1.0
        )
        self.assertEqual(qty_neg, 0)

    def test_exit_manager_no_5pct_panic_trap(self):
        """Verify panic mode does NOT tighten stop loss to 5%."""
        em = ExitManager()

        # Position is down 8% (entry: $10.00, current mid: $9.20) under panic mode (VIX = 35)
        decision = em.evaluate_exit(
            symbol="AAPL260918C00230000",
            entry_price=10.00,
            entry_delta=0.50,
            entry_theta=-0.05,
            current_mid=9.20,
            current_bid=9.10,
            current_ask=9.30,
            current_delta=0.48,
            current_theta=-0.05,
            days_to_expiry=35,
            vix=35.0, # Panic
            macro_ok=True,
            rsi=50.0,
            macd_hist=0.0
        )
        # Should NOT exit at -8% (the old 5% panic trap would have triggered a loss)
        self.assertIsNone(decision)

    def test_quarter_kelly_sizing(self):
        """Verify Quarter-Kelly sizing allocates conservatively."""
        ex = Executor()
        kelly_50 = ex.calculate_kelly_fraction(win_rate=0.50, avg_win=1.1, avg_loss=1.0)
        self.assertLessEqual(kelly_50, 0.025)
        self.assertGreater(kelly_50, 0.0)

    def test_close_position_limit_order(self):
        """Verify close_position generates limit order with given limit_price."""
        ex = Executor() # dry run mode
        order = ex.close_position("AAPL260918C00230000", 2, limit_price=7.50)
        self.assertIsNotNone(order)
        self.assertEqual(order.side, "sell")

    def test_exit_manager_guards_against_zero_or_negative_price(self):
        """Verify exit manager rejects current_mid <= 0 without triggering false stop-loss."""
        em = ExitManager()
        # Missing or zero mid price (data fetch blip)
        decision_zero = em.evaluate_exit(
            symbol="AAPL260918C00230000",
            entry_price=10.00,
            entry_delta=0.50,
            entry_theta=-0.05,
            current_mid=0.0,
            current_bid=0.0,
            current_ask=0.0,
            current_delta=0.50,
            current_theta=-0.05,
            days_to_expiry=35,
            vix=20.0,
            macro_ok=True,
            rsi=50.0,
            macd_hist=0.0
        )
        self.assertIsNone(decision_zero, "Zero mid price should NOT trigger a stop-loss")

        decision_none = em.evaluate_exit(
            symbol="AAPL260918C00230000",
            entry_price=10.00,
            entry_delta=0.50,
            entry_theta=-0.05,
            current_mid=None,
            current_bid=None,
            current_ask=None,
            current_delta=0.50,
            current_theta=-0.05,
            days_to_expiry=35,
            vix=20.0,
            macro_ok=True,
            rsi=50.0,
            macd_hist=0.0
        )
        self.assertIsNone(decision_none, "None mid price should NOT trigger a stop-loss")

    def test_exit_manager_returns_exit_type(self):
        """Verify exit manager specifies structured exit_type."""
        em = ExitManager()
        # Stop loss
        sl_decision = em.evaluate_exit(
            symbol="AAPL260918C00230000",
            entry_price=10.00,
            entry_delta=0.50,
            entry_theta=-0.05,
            current_mid=7.00, # -30% vs -25% SL
            current_bid=6.90,
            current_ask=7.10,
            current_delta=0.50,
            current_theta=-0.05,
            days_to_expiry=35,
            vix=20.0,
            macro_ok=True,
            rsi=50.0,
            macd_hist=0.0
        )
        self.assertIsNotNone(sl_decision)
        self.assertEqual(sl_decision.get("exit_type"), "STOP_LOSS")

        # Take profit
        tp_decision = em.evaluate_exit(
            symbol="AAPL260918C00230000",
            entry_price=10.00,
            entry_delta=0.50,
            entry_theta=-0.05,
            current_mid=15.00, # +50% vs +40% TP
            current_bid=14.90,
            current_ask=15.10,
            current_delta=0.50,
            current_theta=-0.05,
            days_to_expiry=35,
            vix=20.0,
            macro_ok=True,
            rsi=50.0,
            macd_hist=0.0
        )
        self.assertIsNotNone(tp_decision)
        self.assertEqual(tp_decision.get("exit_type"), "PROFIT_TARGET")

    def test_logger_log_trade_closed(self):
        """Verify TradeLogger records closed trade with exit price and realized PnL."""
        from logger import TradeLogger
        import sqlite3
        test_db = "test_exit_logger.db"
        try:
            tl = TradeLogger(db_file=test_db)
            tl.log_trade_submitted("order-test-1", "AAPL", "AAPL260918C00230000", 10.0, 50.0, 0.5, -0.05)
            tl.log_trade_filled("order-test-1", 10.0, "2026-09-01 10:00:00", 0.5, -0.05, 120)

            # Log exit
            tl.log_trade_closed(
                option_symbol="AAPL260918C00230000",
                exit_order_id="exit-order-1",
                exit_price=14.0,
                exit_timestamp="2026-09-02 11:00:00",
                exit_reason="Profit target reached",
                realized_pnl=400.0,
                realized_pnl_pct=40.0
            )

            with sqlite3.connect(test_db) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT status, exit_price, realized_pnl, realized_pnl_pct FROM trades WHERE order_id = 'order-test-1'")
                row = cursor.fetchone()
                self.assertIsNotNone(row)
                self.assertEqual(row[0], "CLOSED")
                self.assertEqual(row[1], 14.0)
                self.assertEqual(row[2], 400.0)
                self.assertEqual(row[3], 40.0)
        finally:
            import os, gc
            gc.collect()
            try:
                if os.path.exists(test_db):
                    os.remove(test_db)
            except Exception:
                pass

    def test_client_order_id_generation(self):
        """Verify execute_trade creates deterministic client_order_id for idempotency."""
        ex = Executor() # dry run mode
        order = ex.execute_trade("AAPL", "AAPL260918C00230000", 1, side='buy', delta=0.5, gamma=0.05, theta=-0.05)
        self.assertIsNotNone(order)
        self.assertTrue(hasattr(order, 'client_order_id'))
        self.assertTrue(order.client_order_id.startswith("bot_"))

    def test_execute_trade_recovery_on_network_error(self):
        """Verify execute_trade recovers in-flight order via client_order_id if submit throws network error."""
        from unittest.mock import MagicMock
        ex = Executor()
        ex.trading_client = MagicMock()

        # Simulate network failure during order submit
        ex.trading_client.submit_order.side_effect = Exception("Connection reset by peer")

        # But order actually reached Alpaca
        mock_recovered_order = MagicMock()
        mock_recovered_order.id = "recovered-order-999"
        mock_recovered_order.status = "new"
        ex.trading_client.get_order_by_client_id.return_value = mock_recovered_order

        order = ex.execute_trade(
            ticker="AAPL",
            symbol="AAPL260918C00230000",
            quantity=1,
            side='buy',
            delta=0.5,
            gamma=0.05,
            theta=-0.05,
            client_order_id="test_custom_cid_123"
        )
        self.assertIsNotNone(order)
        self.assertEqual(order.id, "recovered-order-999")
        ex.trading_client.get_order_by_client_id.assert_called_once_with("test_custom_cid_123")

    def test_reconcile_broker_state_resolves_pending_trades(self):
        """Verify reconcile_broker_state updates in-flight 'SENT' trades on startup."""
        import asyncio
        from unittest.mock import MagicMock
        from main import TradingBot
        import sqlite3

        bot = TradingBot()
        bot.executor.trading_client = MagicMock()
        test_db = "test_reconcile.db"
        bot.logger.db_file = test_db

        try:
            bot.logger._init_db()
            bot.logger.log_trade_submitted("order-pending-1", "AAPL", "AAPL260918C00230000", 10.0, 50.0, 0.5, -0.05)

            # Broker reports it was actually filled
            mock_order = MagicMock()
            mock_order.status.value = "filled"
            mock_order.filled_avg_price = "10.25"
            mock_order.filled_at = None
            mock_pos = MagicMock()
            mock_pos.symbol = "AAPL260918C00230000"
            mock_pos.qty = 1
            bot.executor.trading_client.get_order_by_id.return_value = mock_order
            bot.executor.trading_client.get_orders.return_value = []
            bot.executor.trading_client.get_all_positions.return_value = [mock_pos]

            asyncio.run(bot.reconcile_broker_state())

            with sqlite3.connect(test_db) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT status, fill_price FROM trades WHERE order_id = 'order-pending-1'")
                row = cursor.fetchone()
                self.assertIsNotNone(row)
                self.assertEqual(row[0], "FILLED")
                self.assertEqual(row[1], 10.25)
        finally:
            import os, gc
            gc.collect()
            try:
                if os.path.exists(test_db):
                    os.remove(test_db)
            except Exception:
                pass

    def test_dry_run_non_positive_limit_guard(self):
        """Verify limit_price <= 0 is rejected in both DRY-RUN and live mode."""
        ex = Executor() # dry run mode
        self.assertIsNone(ex.trading_client)

        # Test close_position with 0.0 limit price
        res_zero = ex.close_position("AAPL260918C00230000", 2, limit_price=0.0)
        self.assertIsNone(res_zero, "close_position with limit_price=0.0 should return None in dry run")

        # Test close_position with negative limit price
        res_neg = ex.close_position("AAPL260918C00230000", 2, limit_price=-1.5)
        self.assertIsNone(res_neg, "close_position with negative limit_price should return None in dry run")

        # Test execute_trade with 0.0 limit price
        res_trade_zero = ex.execute_trade("AAPL", "AAPL260918C00230000", 1, side='buy', delta=0.5, limit_price=0.0)
        self.assertIsNone(res_trade_zero, "execute_trade with limit_price=0.0 should return None in dry run")

    def test_replace_existing_aborts_if_cancel_cannot_be_confirmed(self):
        """Verify close_position aborts replacement if old sell order cannot be confirmed canceled."""
        from unittest.mock import MagicMock
        from alpaca.trading.enums import OrderSide
        ex = Executor()
        ex.trading_client = MagicMock()

        # Active open sell order exists
        old_order = MagicMock()
        old_order.id = "old-order-123"
        old_order.symbol = "AAPL260918C00230000"
        old_order.side = OrderSide.SELL
        ex.trading_client.get_orders.return_value = [old_order]

        # Cancel call throws an error or order status remains 'new'
        ex.trading_client.cancel_order_by_id.side_effect = Exception("Cancel rejected")
        unconfirmed_order = MagicMock()
        unconfirmed_order.status = "new"
        ex.trading_client.get_order_by_id.return_value = unconfirmed_order

        # Attempt replace_existing
        result = ex.close_position("AAPL260918C00230000", 2, limit_price=7.50, replace_existing=True)
        self.assertIsNone(result, "Should abort replacement order when cancel cannot be confirmed")
        ex.trading_client.submit_order.assert_not_called()

    def test_replace_existing_returns_old_order_if_filled_during_cancel(self):
        """Verify close_position detects if old order filled during race and does not double-submit."""
        from unittest.mock import MagicMock
        from alpaca.trading.enums import OrderSide
        ex = Executor()
        ex.trading_client = MagicMock()

        old_order = MagicMock()
        old_order.id = "old-order-123"
        old_order.symbol = "AAPL260918C00230000"
        old_order.side = OrderSide.SELL
        ex.trading_client.get_orders.return_value = [old_order]

        # Order actually filled at broker
        filled_order = MagicMock()
        filled_order.id = "old-order-123"
        filled_order.status = "filled"
        ex.trading_client.get_order_by_id.return_value = filled_order

        result = ex.close_position("AAPL260918C00230000", 2, limit_price=7.50, replace_existing=True)
        self.assertIsNotNone(result)
        self.assertEqual(result.id, "old-order-123")
        ex.trading_client.submit_order.assert_not_called()

    def test_replacement_exit_uses_remaining_broker_quantity(self):
        """Verify a replacement exit cannot submit more contracts than remain after partial fills."""
        from types import SimpleNamespace
        from unittest.mock import MagicMock, patch
        from alpaca.trading.enums import OrderSide

        ex = Executor()
        ex.trading_client = MagicMock()
        old_order = MagicMock()
        old_order.id = "old-order-partial"
        old_order.symbol = "AAPL260918C00230000"
        old_order.side = OrderSide.SELL
        ex.trading_client.get_orders.return_value = [old_order]
        canceled = MagicMock()
        canceled.status = "canceled"
        ex.trading_client.get_order_by_id.return_value = canceled
        ex.trading_client.get_all_positions.return_value = [
            SimpleNamespace(symbol="AAPL260918C00230000", qty="1")
        ]

        with patch('time.sleep'):
            ex.close_position("AAPL260918C00230000", 3, limit_price=7.5, replace_existing=True)

        request = ex.trading_client.submit_order.call_args.kwargs['order_data']
        self.assertEqual(request.qty, 1)

    def test_exit_slippage_logging_and_persistence(self):
        """Verify TradeLogger records exit_slippage and exit_slippage_pct in SQLite."""
        from logger import TradeLogger
        import sqlite3
        import tempfile
        import os
        fd, test_db = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        tl = None
        try:
            tl = TradeLogger(db_file=test_db)
            tl.log_trade_submitted("order-slip-1", "AAPL", "AAPL260918C00230000", 10.0, 50.0, 0.5, -0.05)
            tl.log_trade_filled("order-slip-1", 10.0, "2026-09-01 10:00:00", 0.5, -0.05, 120)

            # Expected exit at $12.00, filled at $11.80 -> slippage = -$0.20, slippage_pct = -1.67%
            tl.log_trade_closed(
                option_symbol="AAPL260918C00230000",
                exit_order_id="exit-order-slip",
                exit_price=11.80,
                exit_timestamp="2026-09-02 11:00:00",
                exit_reason="Stop loss",
                realized_pnl=180.0,
                realized_pnl_pct=18.0,
                exit_slippage=-0.20,
                exit_slippage_pct=-1.67
            )

            conn = sqlite3.connect(test_db)
            try:
                cursor = conn.cursor()
                cursor.execute("SELECT exit_price, exit_slippage, exit_slippage_pct FROM trades WHERE order_id = 'order-slip-1'")
                row = cursor.fetchone()
                self.assertIsNotNone(row)
                self.assertEqual(row[0], 11.80)
                self.assertAlmostEqual(row[1], -0.20)
                self.assertAlmostEqual(row[2], -1.67, places=2)
            finally:
                conn.close()
        finally:
            import gc
            if tl is not None:
                del tl
            gc.collect()
            if os.path.exists(test_db):
                os.remove(test_db)

    def test_monitor_exit_telemetry_escalates_and_monitors_replacement(self):
        """Verify monitor_exit_telemetry on timeout submits replacement and starts telemetry for replacement order."""
        import asyncio
        from unittest.mock import MagicMock, patch
        from main import TradingBot

        bot = TradingBot()
        bot.executor.trading_client = MagicMock()

        # First order never fills (status is 'new')
        stale_order = MagicMock()
        stale_order.status = "new"
        bot.executor.trading_client.get_order_by_id.return_value = stale_order

        # close_position returns a new replacement order
        replacement_order = MagicMock()
        replacement_order.id = "escalated-order-456"
        replacement_order.status = "filled"
        replacement_order.filled_avg_price = "9.50"
        replacement_order.filled_at = None
        bot.executor.close_position = MagicMock(return_value=replacement_order)

        with patch('asyncio.sleep', return_value=None), \
             patch('main.push_webhook') as mock_webhook:

            # Run telemetry for order-123 with STOP_LOSS (urgent)
            asyncio.run(bot.monitor_exit_telemetry(
                order_id="order-123",
                symbol="AAPL260918C00230000",
                qty=1,
                ticker="AAPL",
                entry_price=10.0,
                reason="Stop loss hit",
                exit_type="STOP_LOSS",
                submitted_limit_price=9.60,
                current_bid=9.50,
                expected_exit_price=9.60
            ))

            # close_position should have been called with replace_existing=True
            bot.executor.close_position.assert_called_once_with(
                "AAPL260918C00230000", 1, limit_price=9.50, replace_existing=True
            )

            # Verify EXIT_ESCALATION webhook was sent
            webhook_event_types = [call.args[0] for call in mock_webhook.call_args_list]
            self.assertIn("EXIT_ESCALATION", webhook_event_types)

    def test_exit_telemetry_aggregates_replaced_partial_fill(self):
        """Verify final exit price and realized P&L include fills from a replaced order."""
        import asyncio
        from unittest.mock import MagicMock, patch
        from main import TradingBot

        bot = TradingBot()
        bot.executor.trading_client = MagicMock()
        bot.logger.log_trade_closed = MagicMock()
        filled_order = MagicMock()
        filled_order.status = "filled"
        filled_order.filled_qty = 2
        filled_order.filled_avg_price = 12.0
        filled_order.filled_at = None
        bot.executor.trading_client.get_order_by_id.return_value = filled_order

        with patch('asyncio.sleep', return_value=None), patch('main.push_webhook'):
            asyncio.run(bot.monitor_exit_telemetry(
                order_id="replacement-exit", symbol="AAPL260918C00230000", qty=2,
                ticker="AAPL", entry_price=10.0, reason="Stop loss", exit_type="STOP_LOSS",
                submitted_limit_price=12.0, current_bid=12.0, prior_exit_qty=1,
                prior_exit_proceeds=10.0
            ))

        logged = bot.logger.log_trade_closed.call_args.args
        self.assertAlmostEqual(logged[2], 34.0 / 3.0)
        self.assertAlmostEqual(logged[5], 400.0)

    def test_client_order_ids_are_unique_unless_explicitly_reused(self):
        """Verify distinct order intents get unique IDs and explicit IDs can identify retries."""
        ex = Executor()
        order1 = ex.execute_trade("AAPL", "AAPL260918C00230000", 1, side='buy', delta=0.5)
        order2 = ex.execute_trade("AAPL", "AAPL260918C00230000", 1, side='buy', delta=0.5)
        self.assertNotEqual(order1.client_order_id, order2.client_order_id)
        self.assertTrue(order1.client_order_id.startswith("bot_"))

        order3 = ex.execute_trade(
            "AAPL", "AAPL260918C00230000", 1, side='buy', delta=0.5,
            client_order_id="retry_intent_001"
        )
        self.assertEqual(order3.client_order_id, "retry_intent_001")

    def test_non_finite_quote_and_limit_prices_are_rejected(self):
        """Verify NaN quotes cannot trigger exits or turn into malformed orders."""
        from exit_manager import ExitManager

        em = ExitManager()
        decision = em.evaluate_exit(
            symbol="AAPL260918C00230000", entry_price=10.0, entry_delta=0.5,
            entry_theta=-0.05, current_mid=float('nan'), current_bid=float('nan'),
            current_ask=float('nan'), current_delta=0.5, current_theta=-0.05,
            days_to_expiry=0, vix=20.0, macro_ok=True, rsi=50.0, macd_hist=0.0
        )
        self.assertIsNone(decision)

        decision_with_nan_bid = em.evaluate_exit(
            symbol="AAPL260918C00230000", entry_price=10.0, entry_delta=0.5,
            entry_theta=-0.05, current_mid=8.0, current_bid=float('nan'),
            current_ask=None, current_delta=0.5, current_theta=-0.05,
            days_to_expiry=0, vix=20.0, macro_ok=True, rsi=50.0, macd_hist=0.0
        )
        self.assertIsNone(decision_with_nan_bid)

        ex = Executor()
        self.assertIsNone(ex.close_position("AAPL260918C00230000", 1, limit_price=float('nan')))
        self.assertIsNone(ex.execute_trade(
            "AAPL", "AAPL260918C00230000", 1, side='buy', delta=0.5,
            limit_price=float('inf')
        ))

    def test_network_classifier_excludes_client_errors(self):
        """Verify client HTTP errors are not treated as transient submission failures."""
        from types import SimpleNamespace
        from requests.exceptions import HTTPError
        from execution import is_network_or_server_error

        self.assertFalse(is_network_or_server_error(HTTPError(response=SimpleNamespace(status_code=400))))
        self.assertTrue(is_network_or_server_error(HTTPError(response=SimpleNamespace(status_code=503))))
        self.assertTrue(is_network_or_server_error(HTTPError(response=SimpleNamespace(status_code=429))))

    def test_submit_recovery_network_vs_client_error(self):
        """Verify get_order_by_client_id is queried only on network/transport drops, not client validation errors."""
        from unittest.mock import MagicMock
        ex = Executor()
        ex.trading_client = MagicMock()

        # Case A: 400 Bad Request / Validation error
        ex.trading_client.submit_order.side_effect = Exception("400 Client Error: Insufficient buying power")
        res_client_err = ex.execute_trade("AAPL", "AAPL260918C00230000", 1, side='buy', delta=0.5)
        self.assertIsNone(res_client_err)
        ex.trading_client.get_order_by_client_id.assert_not_called()

        # Case B: Network drop (Connection reset)
        ex.trading_client.submit_order.side_effect = ConnectionResetError("Connection reset by peer")
        mock_recovered = MagicMock()
        mock_recovered.id = "order-net-recovered"
        ex.trading_client.get_order_by_client_id.return_value = mock_recovered
        res_net_err = ex.execute_trade("AAPL", "AAPL260918C00230000", 1, side='buy', delta=0.5)
        self.assertIsNotNone(res_net_err)
        self.assertEqual(res_net_err.id, "order-net-recovered")
        ex.trading_client.get_order_by_client_id.assert_called_once()

    def test_reconcile_broker_state_stale_order_sweep_and_position_sync(self):
        """Verify startup reconciliation sweeps >60s open orders and syncs broker vs DB positions."""
        import asyncio, datetime, sqlite3
        from unittest.mock import MagicMock
        from main import TradingBot
        from alpaca.trading.enums import OrderSide

        bot = TradingBot()
        bot.executor.trading_client = MagicMock()
        test_db = "test_reconcile_sweep.db"
        bot.logger.db_file = test_db

        try:
            bot.logger._init_db()
            # 1. Stale open buy order from 10 minutes ago
            stale_order = MagicMock()
            stale_order.id = "stale-buy-order-99"
            stale_order.symbol = "AAPL260918C00230000"
            stale_order.side = OrderSide.BUY
            stale_order.client_order_id = "bot_buy_stale_order_99"
            stale_order.submitted_at = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=10)
            unrelated_order = MagicMock()
            unrelated_order.id = "manual-buy-order-100"
            unrelated_order.symbol = "MSFT260918C00400000"
            unrelated_order.side = OrderSide.BUY
            unrelated_order.client_order_id = "manual_order_100"
            unrelated_order.submitted_at = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=10)
            bot.executor.trading_client.get_orders.return_value = [stale_order, unrelated_order]

            # Mock cancel response & status check
            bot.executor.cancel_order = MagicMock(return_value=True)
            canceled_order_check = MagicMock()
            canceled_order_check.status.value = "canceled"
            bot.executor.trading_client.get_order_by_id.return_value = canceled_order_check

            # 2. Broker has position for MSFT, but DB has active trade for AAPL (ghost position)
            broker_pos = MagicMock()
            broker_pos.symbol = "MSFT260918C00400000"
            broker_pos.qty = 2
            broker_pos.avg_entry_price = 15.0
            bot.executor.trading_client.get_all_positions.return_value = [broker_pos]

            # Record ghost trade in DB for AAPL
            bot.logger.log_trade_submitted("ghost-aapl", "AAPL", "AAPL260918C00230000", 10.0, 50.0, 0.5, -0.05)
            bot.logger.log_trade_filled("ghost-aapl", 10.0, "2026-09-01 10:00:00", 0.5, -0.05, 100)

            asyncio.run(bot.reconcile_broker_state())

            # Verify stale order was swept
            bot.executor.cancel_order.assert_called_once_with("stale-buy-order-99")

            with sqlite3.connect(test_db) as conn:
                cursor = conn.cursor()
                # AAPL ghost trade should be reconciled to CLOSED
                cursor.execute("SELECT status, exit_reason FROM trades WHERE order_id = 'ghost-aapl'")
                row = cursor.fetchone()
                self.assertEqual(row[0], "CLOSED")
                self.assertIn("closed outside bot", row[1])

                # MSFT should have baseline record registered
                cursor.execute("SELECT status, fill_price FROM trades WHERE option_symbol = 'MSFT260918C00400000'")
                msft_row = cursor.fetchone()
                self.assertIsNotNone(msft_row)
                self.assertEqual(msft_row[0], "FILLED")
                self.assertEqual(msft_row[1], 15.0)
        finally:
            import os, gc
            gc.collect()
            try:
                if os.path.exists(test_db):
                    os.remove(test_db)
            except Exception:
                pass

    def test_poll_telemetry_terminal_verification_and_unconfirmed(self):
        """Verify poll_order_telemetry distinguishes confirmed cancel, fill at boundary, partial fill, and unconfirmed timeout."""
        import asyncio, datetime, sqlite3
        from unittest.mock import MagicMock, patch
        from main import TradingBot

        bot = TradingBot()
        bot.executor.trading_client = MagicMock()
        test_db = "test_telemetry_verif.db"
        bot.logger.db_file = test_db

        try:
            bot.logger._init_db()

            # Case A: Order fills right at timeout boundary
            bot.logger.log_trade_submitted("timeout-fill", "AAPL", "AAPL260918C00230000", 10.0, 50.0, 0.5, -0.05)
            filled_order = MagicMock()
            filled_order.status.value = "filled"
            filled_order.filled_avg_price = 10.10
            filled_order.filled_qty = 1
            filled_order.filled_at = None
            bot.executor.trading_client.get_order_by_id.return_value = filled_order

            with patch('asyncio.sleep', return_value=None), patch('main.push_webhook'):
                asyncio.run(bot.poll_order_telemetry("timeout-fill", "AAPL", "AAPL260918C00230000", 230.0, 10.0, 50.0, 0.5, -0.05, datetime.datetime.now(datetime.timezone.utc)))

            with sqlite3.connect(test_db) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT status, fill_price FROM trades WHERE order_id = 'timeout-fill'")
                self.assertEqual(cursor.fetchone(), ("FILLED", 10.10))

            # Case B: Final lookup fails -> marked UNCONFIRMED_TIMEOUT (never falsely CANCELED)
            bot.logger.log_trade_submitted("timeout-unconfirmed", "AAPL", "AAPL260918C00230000", 10.0, 50.0, 0.5, -0.05)
            bot.executor.trading_client.get_order_by_id.side_effect = Exception("Alpaca 500 Server Error")
            bot.executor.cancel_order = MagicMock(return_value=True)

            with patch('asyncio.sleep', return_value=None), patch('main.push_webhook'):
                asyncio.run(bot.poll_order_telemetry("timeout-unconfirmed", "AAPL", "AAPL260918C00230000", 230.0, 10.0, 50.0, 0.5, -0.05, datetime.datetime.now(datetime.timezone.utc)))

            with sqlite3.connect(test_db) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT status FROM trades WHERE order_id = 'timeout-unconfirmed'")
                self.assertEqual(cursor.fetchone()[0], "UNCONFIRMED_TIMEOUT")

            # Case C: Partial fill when cancel completes
            bot.logger.log_trade_submitted("timeout-partial", "AAPL", "AAPL260918C00230000", 10.0, 50.0, 0.5, -0.05)
            partial_order = MagicMock()
            partial_order.status.value = "canceled"
            partial_order.filled_qty = 2
            partial_order.filled_avg_price = 10.15
            partial_order.filled_at = None
            partial_order.updated_at = None
            bot.executor.trading_client.get_order_by_id.side_effect = None
            bot.executor.trading_client.get_order_by_id.return_value = partial_order
            bot.executor.cancel_order = MagicMock(return_value=True)

            with patch('asyncio.sleep', return_value=None), patch('main.push_webhook'):
                asyncio.run(bot.poll_order_telemetry("timeout-partial", "AAPL", "AAPL260918C00230000", 230.0, 10.0, 50.0, 0.5, -0.05, datetime.datetime.now(datetime.timezone.utc)))

            with sqlite3.connect(test_db) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT status, fill_price FROM trades WHERE order_id = 'timeout-partial'")
                self.assertEqual(cursor.fetchone(), ("PARTIALLY_FILLED", 10.15))
        finally:
            import os, gc
            gc.collect()
            try:
                if os.path.exists(test_db):
                    os.remove(test_db)
            except Exception:
                pass

    def test_schwab_exponential_backoff_and_auth_retry(self):
        """Verify Schwab fetch retries with exponential backoff on 429 and re-authenticates on auth failures."""
        from unittest.mock import MagicMock, patch
        from data_fetcher import DataFetcher

        df = DataFetcher()
        df.schwab_client = MagicMock()

        # Case A: 429 rate limit triggers exponential backoff (1s, 2s) then succeeds on 3rd retry
        resp_429 = MagicMock()
        resp_429.status_code = 429
        resp_429.headers = {}

        resp_200 = MagicMock()
        resp_200.status_code = 200
        resp_200.json.return_value = {
            'status': 'SUCCESS',
            'callExpDateMap': {'2026-10-16:15': {}},
            'putExpDateMap': {'2026-10-16:15': {}}
        }

        df.schwab_client.get_option_chain.side_effect = [resp_429, resp_429, resp_200]

        sleep_durations = []
        with patch('time.sleep', side_effect=lambda s: sleep_durations.append(s)):
            res = df._fetch_options_from_schwab("AAPL")
            self.assertIsNotNone(res)
            # Verify exponential backoff delays: 1.0s, 2.0s
            self.assertEqual(sleep_durations, [1.0, 2.0])
            self.assertEqual(df.schwab_client.get_option_chain.call_count, 3)

        # Case B: Non-auth exception does NOT trigger login_schwab
        df.schwab_client.get_option_chain.reset_mock()
        df.schwab_client.get_option_chain.side_effect = ValueError("DNS Resolution Failed")
        df.login_schwab = MagicMock()

        with self.assertRaises(ValueError):
            df._fetch_options_from_schwab("AAPL")
        df.login_schwab.assert_not_called()

    def test_schwab_retries_server_and_network_failures(self):
        """Verify Schwab retries bounded transient HTTP and transport failures."""
        from unittest.mock import MagicMock, patch
        from requests.exceptions import HTTPError, Timeout
        from data_fetcher import DataFetcher

        success = MagicMock()
        success.status_code = 200
        success.json.return_value = {
            'status': 'SUCCESS',
            'callExpDateMap': {'2026-10-16:15': {}},
            'putExpDateMap': {'2026-10-16:15': {}}
        }

        for first_failure in (MagicMock(status_code=503), Timeout("read timed out")):
            if getattr(first_failure, 'status_code', None) == 503:
                first_failure.headers = {}
            df = DataFetcher()
            df.schwab_client = MagicMock()
            df.schwab_client.get_option_chain.side_effect = [first_failure, success]
            with patch('time.sleep') as sleep_mock:
                self.assertIsNotNone(df._fetch_options_from_schwab("AAPL"))
            sleep_mock.assert_called_once_with(1.0)
            self.assertEqual(df.schwab_client.get_option_chain.call_count, 2)

        df = DataFetcher()
        df.schwab_client = MagicMock()
        df.schwab_client.get_option_chain.side_effect = HTTPError(
            response=type('Response', (), {'status_code': 400})()
        )
        with patch('time.sleep') as sleep_mock, self.assertRaises(HTTPError):
            df._fetch_options_from_schwab("AAPL")
        sleep_mock.assert_not_called()
        self.assertEqual(df.schwab_client.get_option_chain.call_count, 1)

    def test_verify_bot_security_and_config(self):
        """Verify verify_bot parameter validation, directory checks, and load_env precedence."""
        import io
        import os
        from unittest.mock import patch
        import verify_bot

        # 1. Missing VM_IP independently
        stdout_capture = io.StringIO()
        with patch('sys.stdout', stdout_capture), patch('verify_bot.load_env', return_value={"VM_KEY_PATH": "dummy.key"}), self.assertRaises(SystemExit) as cm1:
            verify_bot.main()
        self.assertEqual(cm1.exception.code, 1)
        out1 = stdout_capture.getvalue()
        self.assertIn("VM_IP is not set", out1)
        self.assertNotIn("VM_KEY_PATH is not set", out1)
        self.assertIn("Required configuration in .env:", out1)
        self.assertIn("VM_IP=<your_oracle_cloud_ip>", out1)

        # 2. Missing VM_KEY_PATH independently
        stdout_capture = io.StringIO()
        with patch('sys.stdout', stdout_capture), patch('verify_bot.load_env', return_value={"VM_IP": "10.0.0.1"}), self.assertRaises(SystemExit) as cm2:
            verify_bot.main()
        self.assertEqual(cm2.exception.code, 1)
        out2 = stdout_capture.getvalue()
        self.assertIn("VM_KEY_PATH is not set", out2)
        self.assertNotIn("VM_IP is not set", out2)
        self.assertIn("Required configuration in .env:", out2)
        self.assertIn("VM_KEY_PATH=<path_to_ssh_private_key>", out2)

        # 3. Nonexistent key file
        stdout_capture = io.StringIO()
        with patch('sys.stdout', stdout_capture), patch('verify_bot.load_env', return_value={"VM_IP": "10.0.0.1", "VM_KEY_PATH": "non_existent_key_file.key"}), self.assertRaises(SystemExit) as cm3:
            verify_bot.main()
        self.assertEqual(cm3.exception.code, 1)
        out3 = stdout_capture.getvalue()
        self.assertIn("SSH private key file not found at path", out3)

        # 4. Key path is a directory, not a file
        stdout_capture = io.StringIO()
        current_dir = os.path.dirname(os.path.abspath(__file__))
        with patch('sys.stdout', stdout_capture), patch('verify_bot.load_env', return_value={"VM_IP": "10.0.0.1", "VM_KEY_PATH": current_dir}), self.assertRaises(SystemExit) as cm4:
            verify_bot.main()
        self.assertEqual(cm4.exception.code, 1)
        out4 = stdout_capture.getvalue()
        self.assertIn("is a directory, not a valid file", out4)

        # 5. Verify os.environ overrides .env in load_env()
        with patch.dict(os.environ, {"VM_IP": "192.168.1.100", "VM_USER": "test_override"}):
            loaded = verify_bot.load_env()
            self.assertEqual(loaded.get("VM_IP"), "192.168.1.100")
            self.assertEqual(loaded.get("VM_USER"), "test_override")

        from credential_paths import resolve_schwab_token_path
        if os.name == "nt":
            local_config = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "AIInvestment", "schwab_token.json")
        else:
            local_config = os.path.join(os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config"), "AIInvestment", "schwab_token.json")
        isolated_workspace = os.path.join(os.path.dirname(os.path.abspath(__file__)), "__token_path_test_workspace__")
        self.assertEqual(resolve_schwab_token_path(workspace_dir=isolated_workspace), local_config)
        self.assertEqual(
            resolve_schwab_token_path("custom_token.json", os.path.dirname(os.path.abspath(__file__))),
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "custom_token.json")
        )

        import tempfile
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = os.path.join(temp_dir, "workspace")
            local_app_data = os.path.join(temp_dir, "local")
            os.makedirs(workspace)
            legacy_token = os.path.join(workspace, "schwab_token.json")
            with open(legacy_token, "w", encoding="utf-8") as token_file:
                token_file.write("test token")
            env_override = {"LOCALAPPDATA": local_app_data} if os.name == "nt" else {"XDG_CONFIG_HOME": local_app_data}
            with patch.dict(os.environ, env_override):
                migrated_path = resolve_schwab_token_path(workspace_dir=workspace)
            self.assertTrue(os.path.isfile(migrated_path))
            self.assertFalse(os.path.exists(legacy_token))

        from types import SimpleNamespace
        with patch('verify_bot.subprocess.run', return_value=SimpleNamespace(returncode=0, stdout="", stderr="")) as ssh_run:
            verify_bot.run_ssh_command("192.0.2.1", "ubuntu", "identity.key", "true")
        self.assertIn("StrictHostKeyChecking=accept-new", ssh_run.call_args.args[0])

    def test_reconciliation_failure_aborts_startup(self):
        """Verify broker reconciliation failures propagate and stop startup."""
        import asyncio
        from unittest.mock import MagicMock
        from main import TradingBot

        bot = TradingBot()
        bot.executor.trading_client = MagicMock()
        bot.executor.trading_client.get_orders.side_effect = RuntimeError("broker unavailable")
        with self.assertRaisesRegex(RuntimeError, "broker unavailable"):
            asyncio.run(bot.reconcile_broker_state())

    def test_position_exit_poller_skips_active_monitored_symbol(self):
        """Verify position exit poller skips symbols already registered in active_exit_symbols."""
        import asyncio
        from unittest.mock import MagicMock, patch
        from main import TradingBot

        bot = TradingBot()
        bot.executor.trading_client = MagicMock()
        mock_pos = MagicMock()
        mock_pos.symbol = "AAPL260918C00230000"
        mock_pos.qty = 1
        bot.executor.trading_client.get_all_positions.return_value = [mock_pos]

        # Register symbol as actively monitored
        bot.active_exit_symbols.add("AAPL260918C00230000")
        bot.executor.close_position = MagicMock()
        bot.data_fetcher.check_vix = MagicMock(return_value=False)
        bot.data_fetcher.check_macro_weather = MagicMock(return_value=True)

        # Run poller for 1 cycle using an awaitable sleep that terminates the loop
        bot.is_running = True
        async def fake_sleep(d=0):
            bot.is_running = False

        with patch('asyncio.sleep', side_effect=fake_sleep):
            asyncio.run(bot.position_exit_poller())

        # close_position must NOT have been called because symbol was in active_exit_symbols
        bot.executor.close_position.assert_not_called()

    def test_merton_jump_diffusion_accuracy_and_parity(self):
        """Verify Merton Jump-Diffusion analytical benchmark, put-call parity, and convergence across low and high intensities."""
        import numpy as np
        from pricing_models import PricingModels

        S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2
        pm = PricingModels(S=S, K=K, T=T, r=r, sigma=sigma)

        # 1. Low-intensity benchmark (m=0, v=0.3, lam=0.5):
        # Correct lambda' formula yields ~13.3154, whereas the old buggy formula yielded ~13.1480
        call_mjd = pm.merton_jump_diffusion('call', m=0.0, v=0.3, lam=0.5)
        put_mjd = pm.merton_jump_diffusion('put', m=0.0, v=0.3, lam=0.5)
        self.assertAlmostEqual(call_mjd, 13.315432, places=4)
        self.assertAlmostEqual(put_mjd, 8.438375, places=4)
        parity_err = abs((call_mjd - put_mjd) - (S - K * np.exp(-r * T)))
        self.assertLess(parity_err, 1e-12, f"MJD Put-Call parity violation: {parity_err}")

        # 2. High-intensity benchmarks (lam=50 and lam=100) ensuring no premature truncation:
        call_50 = pm.merton_jump_diffusion('call', m=0.0, v=0.3, lam=50.0)
        put_50 = pm.merton_jump_diffusion('put', m=0.0, v=0.3, lam=50.0)
        self.assertAlmostEqual(call_50, 72.8388, places=3)
        self.assertAlmostEqual(put_50, 67.9618, places=3)
        parity_err_50 = abs((call_50 - put_50) - (S - K * np.exp(-r * T)))
        self.assertLess(parity_err_50, 1e-11, f"High-intensity lam=50 parity violation: {parity_err_50}")

        call_100 = pm.merton_jump_diffusion('call', m=0.0, v=0.3, lam=100.0)
        put_100 = pm.merton_jump_diffusion('put', m=0.0, v=0.3, lam=100.0)
        self.assertAlmostEqual(call_100, 87.7384, places=3)
        self.assertAlmostEqual(put_100, 82.8614, places=3)
        parity_err_100 = abs((call_100 - put_100) - (S - K * np.exp(-r * T)))
        self.assertLess(parity_err_100, 1e-11, f"High-intensity lam=100 parity violation: {parity_err_100}")

        with self.assertRaisesRegex(ValueError, "expected jump count"):
            pm.merton_jump_diffusion('call', lam=10000.0)

        with self.assertRaises(ValueError):
            pm.merton_jump_diffusion('call', v=-0.1)

        # 3. Asymmetric jump parameter test (m = -0.1 negative mean crash jumps)
        call_asym = pm.merton_jump_diffusion('call', m=-0.1, v=0.2, lam=1.0)
        put_asym = pm.merton_jump_diffusion('put', m=-0.1, v=0.2, lam=1.0)
        parity_err_asym = abs((call_asym - put_asym) - (S - K * np.exp(-r * T)))
        self.assertLess(parity_err_asym, 1e-12, f"Asymmetric MJD Put-Call parity violation: {parity_err_asym}")

        # 4. Zero-jump limit (lam = 0) must exactly equal standard Black-Scholes
        call_no_jump = pm.merton_jump_diffusion('call', m=0.0, v=0.3, lam=0.0)
        bs_call = pm._black_scholes_core(S, K, T, r, sigma, 'call')
        self.assertAlmostEqual(call_no_jump, bs_call, places=10)

        # 5. Expiry boundary (T <= 0)
        pm_expired = PricingModels(S=105.0, K=100.0, T=0.0, r=r, sigma=sigma)
        self.assertEqual(pm_expired.merton_jump_diffusion('call'), 5.0)
        self.assertEqual(pm_expired.merton_jump_diffusion('put'), 0.0)

    def test_binomial_tree_robustness_and_parity(self):
        """Verify Binomial Tree CRR robustness: case-insensitivity, validation, European Put-Call parity, dividend early-exercise, and no-arbitrage bounds."""
        import numpy as np
        from pricing_models import PricingModels

        S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20
        pm = PricingModels(S=S, K=K, T=T, r=r, sigma=sigma)

        # 1. Case-insensitivity check: 'CALL', 'Call' must match 'call'; 'PUT', 'Put' must match 'put'
        c_lower = pm.binomial_tree('call', steps=200)
        c_upper = pm.binomial_tree('CALL', steps=200)
        c_mixed = pm.binomial_tree('Call', steps=200)
        self.assertEqual(c_lower, c_upper)
        self.assertEqual(c_lower, c_mixed)

        p_lower = pm.binomial_tree('put', steps=200)
        p_upper = pm.binomial_tree('PUT', steps=200)
        p_mixed = pm.binomial_tree('Put', steps=200)
        self.assertEqual(p_lower, p_upper)
        self.assertEqual(p_lower, p_mixed)
        self.assertNotEqual(c_lower, p_lower)

        # 2. Input validation: invalid option type or exercise style raises ValueError
        with self.assertRaises(ValueError):
            pm.binomial_tree('invalid_type')
        with self.assertRaises(ValueError):
            pm.binomial_tree('call', exercise_style='bermudan')
        with self.assertRaises(ValueError):
            pm.binomial_tree('call', steps=0)

        # 3. European Binomial Tree Put-Call Parity:
        # C_euro - P_euro == S * exp(-q * T) - K * exp(-r * T) to precision < 1e-11
        q = 0.03
        c_eu = pm.binomial_tree('call', steps=250, q=q, exercise_style='european')
        p_eu = pm.binomial_tree('put', steps=250, q=q, exercise_style='european')
        expected_parity = S * np.exp(-q * T) - K * np.exp(-r * T)
        parity_err = abs((c_eu - p_eu) - expected_parity)
        self.assertLess(parity_err, 1e-11, f"Binomial European Put-Call parity violation: {parity_err}")

        # 4. American early-exercise premium on dividend-paying call (q > 0)
        # Deep ITM call with high dividend yield must early-exercise: American Call > European Call
        pm_div = PricingModels(S=100.0, K=80.0, T=1.0, r=0.05, sigma=0.20, q=0.10)
        am_call = pm_div.binomial_tree('call', steps=300, exercise_style='american')
        eu_call = pm_div.binomial_tree('call', steps=300, exercise_style='european')
        self.assertGreater(am_call, eu_call)
        self.assertAlmostEqual(am_call, 20.0, places=3)  # Immediate exercise: S - K = 20.0

        # 5. American Put early-exercise premium (r > 0, q = 0)
        am_put = pm.binomial_tree('put', steps=300, exercise_style='american')
        eu_put = pm.binomial_tree('put', steps=300, exercise_style='european')
        self.assertGreater(am_put, eu_put)

        # 6. Extreme parameter no-arbitrage protection:
        # Small steps with large drift |r - q| automatically adapts steps so p in (0, 1)
        pm_extreme = PricingModels(S=100.0, K=100.0, T=1.0, r=0.50, sigma=0.05)
        # Without adaptation, 10 steps would yield p = 2.12 (violating no-arbitrage)
        price_extreme = pm_extreme.binomial_tree('call', steps=10)
        self.assertGreater(price_extreme, 0.0)
        self.assertLess(price_extreme, 100.0)

        # 7. Expiry boundary (T <= 0)
        pm_exp = PricingModels(S=105.0, K=100.0, T=0.0, r=r, sigma=sigma)
        self.assertEqual(pm_exp.binomial_tree('CALL'), 5.0)
        self.assertEqual(pm_exp.binomial_tree('PUT'), 0.0)

    def test_pricing_dividend_propagation_and_tree_limits(self):
        """Verify dividend yield propagation and bounded, strictly valid CRR inputs."""
        import numpy as np
        from pricing_models import PricingModels

        S, K, T, r, sigma, q = 100.0, 100.0, 1.0, 0.05, 0.20, 0.03
        pm = PricingModels(S=S, K=K, T=T, r=r, sigma=sigma, q=q)
        bs_call = pm._black_scholes_core(S, K, T, r, sigma, 'call', q=q)
        self.assertAlmostEqual(pm.merton_jump_diffusion('call', lam=0), bs_call, places=12)

        mjd_call = pm.merton_jump_diffusion('call', lam=0.5)
        mjd_put = pm.merton_jump_diffusion('put', lam=0.5)
        expected_parity = S * np.exp(-q * T) - K * np.exp(-r * T)
        self.assertAlmostEqual(mjd_call - mjd_put, expected_parity, places=11)

        edge = PricingModels.calculate_volatility_edge(
            S=S, K=K, T=T, r=r, market_price=bs_call, market_iv=sigma,
            realized_vol=sigma, option_type='call', q=q
        )
        expected_edge_value = PricingModels(S=S, K=K, T=T, r=r, sigma=sigma, q=q).ensemble_fair_value('call')
        self.assertAlmostEqual(edge['fair_value_rv'], expected_edge_value, places=12)

        for invalid_steps in (1.9, True):
            with self.assertRaises(ValueError):
                pm.binomial_tree('call', steps=invalid_steps)

        for rate in (0.5, -0.5):
            extreme = PricingModels(S=100, K=100, T=1, r=rate, sigma=0.05)
            call = extreme.binomial_tree('call', steps=10, exercise_style='european')
            put = extreme.binomial_tree('put', steps=10, exercise_style='european')
            expected = 100 - 100 * np.exp(-rate)
            self.assertAlmostEqual(call - put, expected, places=10)

        too_extreme = PricingModels(S=100, K=100, T=1, r=0.5, sigma=0.001)
        with self.assertRaisesRegex(ValueError, 'No-arbitrage requires more than'):
            too_extreme.binomial_tree('call', steps=10)

        with self.assertRaisesRegex(ValueError, 'cannot exceed'):
            pm.binomial_tree('call', steps=5001)

    def test_options_cache_tenor_indexing_and_lookup(self):
        """Verify DataFetcher caches chains by (ticker, expiration_date) and retrieves exact tenors."""
        import pandas as pd
        from data_fetcher import DataFetcher

        df = DataFetcher()
        df.robinhood_logged_in = False
        df.schwab_logged_in = False

        # Mock calls & puts dataframes for two different tenors
        calls_45 = pd.DataFrame([{'strike': 100.0, 'lastPrice': 5.0, 'bid': 4.9, 'ask': 5.1, 'impliedVolatility': 0.25, 'contractSymbol': 'SPY260619C00100000'}])
        puts_45 = pd.DataFrame([{'strike': 100.0, 'lastPrice': 4.0, 'bid': 3.9, 'ask': 4.1, 'impliedVolatility': 0.25, 'contractSymbol': 'SPY260619P00100000'}])

        calls_14 = pd.DataFrame([{'strike': 100.0, 'lastPrice': 2.0, 'bid': 1.9, 'ask': 2.1, 'impliedVolatility': 0.22, 'contractSymbol': 'SPY260515C00100000'}])
        puts_14 = pd.DataFrame([{'strike': 100.0, 'lastPrice': 1.5, 'bid': 1.4, 'ask': 1.6, 'impliedVolatility': 0.22, 'contractSymbol': 'SPY260515P00100000'}])

        # Pre-seed cache as update_options_cache would
        with df._cache_lock:
            # 45-day default chain
            payload_45 = {'calls': calls_45, 'puts': puts_45, 'timestamp': 1000.0, 'expiration_date': '2026-06-19'}
            df.options_cache['SPY'] = payload_45
            df.options_cache[('SPY', '2026-06-19')] = payload_45

            # 14-day chain
            payload_14 = {'calls': calls_14, 'puts': puts_14, 'timestamp': 1005.0, 'expiration_date': '2026-05-15'}
            df.options_cache[('SPY', '2026-05-15')] = payload_14

        # 1. Default lookup returns latest/default chain
        c, p, ts, exp = df.get_cached_options_chain('SPY')
        self.assertEqual(exp, '2026-06-19')
        self.assertEqual(c.iloc[0]['contractSymbol'], 'SPY260619C00100000')

        # 2. Specific tenor lookup returns matching chain
        c14, p14, ts14, exp14 = df.get_cached_options_chain('SPY', expiration_date='2026-05-15')
        self.assertEqual(exp14, '2026-05-15')
        self.assertEqual(c14.iloc[0]['contractSymbol'], 'SPY260515C00100000')

        # 3. Nonexistent tenor lookup returns None
        c_none, _, _, _ = df.get_cached_options_chain('SPY', expiration_date='2026-12-31')
        self.assertIsNone(c_none)

    def test_position_exit_poller_stale_tenor_and_fail_closed(self):
        """Verify position_exit_poller fetches missing tenor on-demand and fails closed instead of inventing fake quotes."""
        import asyncio
        import pandas as pd
        import tempfile
        import os
        from unittest.mock import MagicMock, patch
        from main import TradingBot

        bot = TradingBot()
        bot.executor.trading_client = MagicMock()
        mock_pos = MagicMock()
        # Symbol with expiration date 260515 (2026-05-15)
        mock_pos.symbol = "AAPL260515C00230000"
        mock_pos.qty = 1
        mock_pos.avg_entry_price = 5.0
        mock_pos.current_price = 5.50
        bot.executor.trading_client.get_all_positions.return_value = [mock_pos]

        fd, test_db = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        bot.logger.db_file = test_db
        try:
            bot.logger._init_db()

            # Scenario A: Symbol NOT in cache even after on-demand fetch
            # The poller must NOT fabricate bid=ask=5.50 and must NOT trigger an exit order
            bot.data_fetcher.check_vix = MagicMock(return_value=False)
            bot.data_fetcher.check_macro_weather = MagicMock(return_value=True)
            bot.data_fetcher.get_cached_options_chain = MagicMock(return_value=(None, None, 0.0, None))
            bot.data_fetcher.update_options_cache = MagicMock(return_value=True)
            bot.executor.close_position = MagicMock()

            bot.is_running = True
            async def fake_sleep_a(d=0):
                bot.is_running = False

            with patch('asyncio.sleep', side_effect=fake_sleep_a), patch('main.ExitManager.evaluate_exit') as mock_eval:
                asyncio.run(bot.position_exit_poller())

            # On-demand fetch must have been attempted for AAPL with expiration 2026-05-15
            bot.data_fetcher.update_options_cache.assert_called_with('AAPL', '2026-05-15')
            # Exit evaluation must NOT have been called with fake quotes
            mock_eval.assert_not_called()
            bot.executor.close_position.assert_not_called()

            # Scenario B: On-demand fetch populates chain with valid quotes -> exit evaluates properly
            valid_calls = pd.DataFrame([{
                'contractSymbol': 'AAPL260515C00230000',
                'bid': 5.40,
                'ask': 5.60,
                'impliedVolatility': 0.28,
                'strike': 230.0
            }])
            # Fresh fetch timestamp: the exit poller refuses to act on chains older than MAX_EXIT_QUOTE_AGE_SECONDS
            bot.data_fetcher.get_cached_options_chain = MagicMock(return_value=(valid_calls, pd.DataFrame(), time.time(), '2026-05-15'))
            bot.data_fetcher.fetch_stock_price = MagicMock(return_value=235.0)
            bot.data_fetcher.get_cached_technicals = MagicMock(return_value=(50.0, 0.5, 0.2, 0.0))

            bot.is_running = True
            async def fake_sleep_b(d=0):
                bot.is_running = False

            with patch('asyncio.sleep', side_effect=fake_sleep_b), patch('main.ExitManager.evaluate_exit', return_value={'action': 'HOLD'}) as mock_eval:
                asyncio.run(bot.position_exit_poller())

            mock_eval.assert_called_once()
            call_kwargs = mock_eval.call_args.kwargs
            self.assertEqual(call_kwargs['current_bid'], 5.40)
            self.assertEqual(call_kwargs['current_ask'], 5.60)
            self.assertAlmostEqual(call_kwargs['current_mid'], 5.50)
        finally:
            import gc
            del bot
            gc.collect()
            if os.path.exists(test_db):
                os.remove(test_db)

    def test_macro_weather_and_vix_caching(self):
        """Verify check_macro_weather and check_vix/get_vix_value use in-memory caching and avoid blocking calls."""
        from unittest.mock import MagicMock, patch
        import pandas as pd
        from data_fetcher import DataFetcher

        df = DataFetcher()

        # Mock yfinance Ticker history
        mock_hist_macro = pd.DataFrame({'Close': [100.0, 101.0]})
        mock_hist_vix = pd.DataFrame({'Close': [18.5]})

        with patch('yfinance.Ticker') as mock_yf:
            mock_inst = MagicMock()
            mock_inst.history.side_effect = [mock_hist_macro, mock_hist_macro, mock_hist_vix]
            mock_yf.return_value = mock_inst

            # 1. First call populates cache
            macro_ok = df.check_macro_weather()
            self.assertTrue(macro_ok)
            # 2 calls to history (^N225, ^FTSE)
            self.assertEqual(mock_inst.history.call_count, 2)

            # Subsequent call within 15m returns cached value immediately with ZERO yfinance calls
            macro_cached = df.check_macro_weather()
            self.assertTrue(macro_cached)
            self.assertEqual(mock_inst.history.call_count, 2)

            # VIX check populates cache
            vix_panic = df.check_vix()
            self.assertFalse(vix_panic)
            self.assertEqual(mock_inst.history.call_count, 3)

            # get_vix_value uses cached value without new network call
            vix_val = df.get_vix_value()
            self.assertAlmostEqual(vix_val, 18.5)
            self.assertEqual(mock_inst.history.call_count, 3)

            # 2. Test graceful fallback on exception during refresh (doesn't falsely panic)
            mock_inst.history.side_effect = Exception("Yahoo Finance Timeout")
            # Force refresh triggers network attempt, catches exception, and returns last known value (True)
            macro_fallback = df.check_macro_weather(force_refresh=True)
            self.assertTrue(macro_fallback)

    def test_quiver_congress_caching(self):
        """Verify get_quiver_congress_data caches results per ticker."""
        from unittest.mock import MagicMock
        import pandas as pd
        from data_fetcher import DataFetcher

        df = DataFetcher()
        mock_quiver = MagicMock()
        mock_df = pd.DataFrame({
            'TransactionDate': [pd.Timestamp.now().strftime("%Y-%m-%d")],
            'Transaction': ['Purchase']
        })
        mock_quiver.congress_trading.return_value = mock_df
        df.quiver = mock_quiver

        # 1. First call queries API
        res1 = df.get_quiver_congress_data('AAPL')
        self.assertEqual(res1['signal'], 'Bullish')
        self.assertEqual(mock_quiver.congress_trading.call_count, 1)

        # 2. Second call returns cached result immediately without querying API
        res2 = df.get_quiver_congress_data('AAPL')
        self.assertEqual(res2['signal'], 'Bullish')
        self.assertEqual(mock_quiver.congress_trading.call_count, 1)

        # 3. Different ticker queries API
        res3 = df.get_quiver_congress_data('MSFT')
        self.assertEqual(res3['signal'], 'Bullish')
        self.assertEqual(mock_quiver.congress_trading.call_count, 2)

    def test_anti_laddering_per_ticker_position_limit(self):
        """Verify execute_trade enforces MAX_POSITIONS_PER_TICKER to prevent strike laddering."""
        from unittest.mock import MagicMock
        from execution import Executor

        executor = Executor(api_key="mock_key", api_secret="mock_secret", paper=True)
        executor.trading_client = MagicMock()
        executor.max_positions = 5
        executor.max_positions_per_ticker = 1

        existing_pos = MagicMock()
        existing_pos.symbol = "INTC261016C00122000"
        existing_pos.market_value = 200.0
        executor.trading_client.get_all_positions.return_value = [existing_pos]
        executor.trading_client.get_orders.return_value = []

        mock_account = MagicMock()
        mock_account.equity = 100000.0
        mock_account.last_equity = 100000.0
        mock_account.portfolio_value = 100000.0
        mock_account.daytrade_count = 0
        mock_account.options_buying_power = 100000.0
        executor.trading_client.get_account.return_value = mock_account

        # 1. Attempt to buy a second contract on INTC (different strike: 124C) -> VETOED by anti-laddering guard
        res = executor.execute_trade(
            ticker="INTC",
            symbol="INTC261016C00124000",
            quantity=1,
            side="buy",
            delta=0.5,
            price=2.0,
            limit_price=2.0
        )
        self.assertIsNone(res)
        executor.trading_client.submit_order.assert_not_called()

        # 2. Attempt to buy a contract on different ticker (AAPL) -> passes per-ticker limit
        executor.trading_client.submit_order.return_value = MagicMock(id="order-aapl-ok")
        res_aapl = executor.execute_trade(
            ticker="AAPL",
            symbol="AAPL260918C00230000",
            quantity=1,
            side="buy",
            delta=0.5,
            price=10.0,
            limit_price=10.0
        )
        self.assertIsNotNone(res_aapl)
        executor.trading_client.submit_order.assert_called_once()

    def test_calculate_position_size_constrained_by_options_buying_power(self):
        """Verify calculate_position_size scales allocation against options buying power, not raw equity."""
        from unittest.mock import MagicMock
        from execution import Executor

        import os
        from unittest.mock import patch as env_patch
        env = env_patch.dict(os.environ, {"SIZING_MODE": "kelly"})  # legacy Kelly path (risk mode is tested in test_audit_v2)
        env.start()
        self.addCleanup(env.stop)
        executor = Executor(api_key="mock_key", api_secret="mock_secret", paper=True)
        executor.trading_client = MagicMock()

        mock_account = MagicMock()
        mock_account.portfolio_value = 100000.0  # $100k equity
        mock_account.options_buying_power = 290.0  # Only $290 options BP
        executor.trading_client.get_account.return_value = mock_account

        # 1. Option price = $2.00 (contract cost = $200)
        # Sizing capital is $290 (not $100k).
        # Max alloc = $290 * 0.03 = $8.70 < $200 contract cost -> 0 contracts (prevents 40310000 rejection)
        qty_small_bp = executor.calculate_position_size(option_price=2.0)
        self.assertEqual(qty_small_bp, 0)

        # 2. Options buying power = $20,000
        mock_account.options_buying_power = 20000.0
        # Sizing capital = $20,000, 3% cap = $600.
        # Contract cost = $200. $600 // $200 = 3 contracts
        qty_normal_bp = executor.calculate_position_size(option_price=2.0)
        self.assertEqual(qty_normal_bp, 3)

        # 3. Negative / zero buying power returns 0
        mock_account.options_buying_power = 0.0
        self.assertEqual(executor.calculate_position_size(option_price=2.0), 0)

    def test_execute_trade_vetoes_when_order_cost_exceeds_options_buying_power(self):
        """Verify execute_trade vetoes orders if total required capital exceeds options buying power."""
        from unittest.mock import MagicMock
        from execution import Executor

        executor = Executor(api_key="mock_key", api_secret="mock_secret", paper=True)
        executor.trading_client = MagicMock()
        executor.max_positions = 5
        executor.max_positions_per_ticker = 2

        executor.trading_client.get_all_positions.return_value = []
        executor.trading_client.get_orders.return_value = []

        mock_account = MagicMock()
        mock_account.equity = 100000.0
        mock_account.last_equity = 100000.0
        mock_account.portfolio_value = 100000.0
        mock_account.daytrade_count = 0
        mock_account.options_buying_power = 500.0  # $500 available
        executor.trading_client.get_account.return_value = mock_account

        # Attempt to buy 1 contract of AAPL at $10.00 (order cost = 1 * $10.00 * 100 = $1,000 > $500 BP)
        res = executor.execute_trade(
            ticker="AAPL",
            symbol="AAPL260918C00230000",
            quantity=1,
            side="buy",
            delta=0.5,
            price=10.0,
            limit_price=10.0
        )
        self.assertIsNone(res)
        executor.trading_client.submit_order.assert_not_called()

    def test_executor_replace_order_limit_price(self):
        """Verify Executor.replace_order_limit_price constructs ReplaceOrderRequest and calls Alpaca."""
        from unittest.mock import MagicMock
        from execution import Executor
        from alpaca.trading.requests import ReplaceOrderRequest

        # Dry run returns True
        ex_dry = Executor()
        self.assertTrue(ex_dry.replace_order_limit_price("ord-dry", 5.25))

        # Live/mock mode
        ex_live = Executor(api_key="fake", api_secret="fake")
        ex_live.trading_client = MagicMock()
        mock_resp = MagicMock()
        mock_resp.id = "ord-replaced-123"
        ex_live.trading_client.replace_order_by_id.return_value = mock_resp

        res = ex_live.replace_order_limit_price("ord-old-1", 5.50)
        self.assertEqual(res, mock_resp)
        ex_live.trading_client.replace_order_by_id.assert_called_once()
        args, _ = ex_live.trading_client.replace_order_by_id.call_args
        self.assertEqual(args[0], "ord-old-1")
        self.assertIsInstance(args[1], ReplaceOrderRequest)
        self.assertEqual(args[1].limit_price, 5.50)

    def test_dynamic_order_walking_telemetry(self):
        """Verify poll_order_telemetry steps limit price towards ceiling and tracks replaced order ID."""
        import asyncio
        import datetime
        import tempfile
        import sqlite3
        from unittest.mock import MagicMock, patch
        from main import TradingBot
        from logger import TradeLogger

        test_db = tempfile.mktemp(suffix=".db")
        try:
            bot = TradingBot()
            bot.logger = TradeLogger(db_file=test_db)
            bot.executor.trading_client = MagicMock()

            # Mock order behavior:
            # - First 4 checks: status='accepted'
            # - 5th check (attempt index 4, (4+1)%5==0): triggers order walking!
            # - Subsequent check: status='filled'
            order_accepted = MagicMock()
            order_accepted.status.value = "accepted"
            order_accepted.filled_qty = 0

            order_filled = MagicMock()
            order_filled.status.value = "filled"
            order_filled.filled_qty = 1
            order_filled.filled_avg_price = 5.07
            order_filled.filled_at = None
            order_filled.updated_at = None

            bot.data_fetcher.fetch_stock_price = MagicMock(return_value=230.0)
            bot.data_fetcher.get_cached_options_chain = MagicMock(return_value=(None, None, 0, 0))

            bot.executor.trading_client.get_order_by_id.side_effect = [
                order_accepted,  # attempt 0
                order_accepted,  # attempt 1
                order_accepted,  # attempt 2
                order_accepted,  # attempt 3
                order_accepted,  # attempt 4 -> triggers walk!
                order_filled,    # attempt 5 -> filled!
            ]

            # Replaced order returned by replace_order_limit_price
            replaced_order = MagicMock()
            replaced_order.id = "order-walked-456"
            bot.executor.replace_order_limit_price = MagicMock(return_value=replaced_order)

            # Record submission in DB
            bot.logger.log_trade_submitted("orig-order-123", "AAPL", "AAPL260918C00230000", 5.00, 50.0, 0.5, -0.05)

            async def fast_sleep(d=0):
                pass

            with patch('asyncio.sleep', side_effect=fast_sleep), patch('main.push_webhook'):
                asyncio.run(bot.poll_order_telemetry(
                    order_id="orig-order-123",
                    ticker="AAPL",
                    symbol="AAPL260918C00230000",
                    strike=230.0,
                    signal_price=5.00,
                    signal_ivr=50.0,
                    signal_delta=0.5,
                    signal_theta=-0.05,
                    submitted_at=datetime.datetime.now(datetime.timezone.utc),
                    limit_price=5.00,
                    max_walk_price=5.20
                ))

            # Verify replace_order_limit_price was called with walked limit
            bot.executor.replace_order_limit_price.assert_called_once()
            called_order_id, called_new_limit = bot.executor.replace_order_limit_price.call_args[0]
            self.assertEqual(called_order_id, "orig-order-123")
            self.assertGreater(called_new_limit, 5.00)
            self.assertLessEqual(called_new_limit, 5.20)

            # Verify that the trade filled and was logged in sqlite against orig-order-123
            with sqlite3.connect(test_db) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT status, fill_price FROM trades WHERE order_id = 'orig-order-123'")
                row = cursor.fetchone()
                self.assertEqual(row, ("FILLED", 5.07))
        finally:
            import os, gc
            gc.collect()
            try:
                if os.path.exists(test_db):
                    os.remove(test_db)
            except Exception:
                pass

    def test_trade_logger_qty_column_and_migration(self):
        """Verify trades table creates qty column on fresh DB and migrates existing tables without qty."""
        import tempfile
        import sqlite3
        import os
        from logger import TradeLogger

        test_db = tempfile.mktemp(suffix=".db")
        try:
            # 1. Fresh DB test: verifies qty exists in new table
            tl = TradeLogger(db_file=test_db)
            with sqlite3.connect(test_db) as conn:
                cols = [c[1] for c in conn.cursor().execute("PRAGMA table_info(trades)").fetchall()]
                self.assertIn("qty", cols)

            # Test insertion with custom quantity
            tl.log_trade_submitted("ord-qty-3", "AAPL", "AAPL260918C00230000", 10.0, 50.0, 0.5, -0.05, qty=3)
            with sqlite3.connect(test_db) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT qty FROM trades WHERE order_id = 'ord-qty-3'")
                self.assertEqual(cursor.fetchone()[0], 3)

            # Test default quantity fallback (when qty not passed)
            tl.log_trade_submitted("ord-qty-def", "AAPL", "AAPL260918C00230000", 10.0, 50.0, 0.5, -0.05)
            with sqlite3.connect(test_db) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT qty FROM trades WHERE order_id = 'ord-qty-def'")
                self.assertEqual(cursor.fetchone()[0], 1)
        finally:
            if os.path.exists(test_db):
                try:
                    os.remove(test_db)
                except Exception:
                    pass

        # 2. Migration test: existing DB table without qty column gets migrated seamlessly
        legacy_db = tempfile.mktemp(suffix=".db")
        try:
            with sqlite3.connect(legacy_db) as conn:
                conn.cursor().execute('''
                    CREATE TABLE trades (
                        order_id TEXT PRIMARY KEY,
                        ticker TEXT,
                        option_symbol TEXT,
                        status TEXT,
                        signal_timestamp TEXT,
                        fill_timestamp TEXT,
                        signal_price REAL,
                        fill_price REAL,
                        signal_ivr REAL,
                        signal_delta REAL,
                        fill_delta REAL,
                        signal_theta REAL,
                        fill_theta REAL,
                        latency_ms INTEGER
                    )
                ''')
                conn.commit()

            # TradeLogger init must run migration to add qty column
            tl_legacy = TradeLogger(db_file=legacy_db)
            with sqlite3.connect(legacy_db) as conn:
                cols = [c[1] for c in conn.cursor().execute("PRAGMA table_info(trades)").fetchall()]
                self.assertIn("qty", cols)

            # Can insert with qty on migrated legacy table
            tl_legacy.log_trade_submitted("ord-migrated", "SPY", "SPY260918C00550000", 5.0, 45.0, 0.5, -0.02, qty=7)
            with sqlite3.connect(legacy_db) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT qty FROM trades WHERE order_id = 'ord-migrated'")
                self.assertEqual(cursor.fetchone()[0], 7)
        finally:
            if os.path.exists(legacy_db):
                try:
                    os.remove(legacy_db)
                except Exception:
                    pass

    def test_expiration_day_intraday_fractional_t(self):
        """Verify 0-DTE options on expiration morning receive T > 0 and are not falsely vetoed as expired."""
        from unittest.mock import MagicMock, patch
        import pandas as pd
        from strategy import TradingStrategy
        from data_fetcher import DataFetcher

        df = DataFetcher()
        df.check_macro_weather = MagicMock(return_value=True)
        df.check_vix = MagicMock(return_value=False)
        df.fetch_stock_price = MagicMock(return_value=230.0)
        df.get_quiver_congress_data = MagicMock(return_value={'signal': 'Neutral'})
        df.get_cached_technicals = MagicMock(return_value=(50.0, 0.5, 0.15, 0.45))
        df.get_cached_sma_200 = MagicMock(return_value=200.0)
        df.get_cached_realized_vol = MagicMock(return_value=0.25)

        strat = TradingStrategy(df)

        today_str = pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d")

        # Case A: Intraday morning on expiration day (10:00 AM ET) -> T > 0, NOT vetoed as expired
        mock_morning = pd.Timestamp(f"{today_str} 10:00:00", tz="America/New_York")
        with patch('pandas.Timestamp.now', return_value=mock_morning):
            res_morning = strat.evaluate_option(
                ticker="AAPL",
                option_symbol=f"AAPL_{today_str}_C_230",
                strike=230.0,
                expiration=today_str,
                market_price=1.00,
                bid=0.98,
                ask=1.02,
                options_age_seconds=10.0,
                risk_free_rate=0.04,
                implied_vol=0.25
            )
            self.assertNotEqual(res_morning.get('reason'), "Option already expired")

        # Case B: Post-close on expiration day (4:05 PM ET) -> T <= 0, vetoed as expired
        mock_post_close = pd.Timestamp(f"{today_str} 16:05:00", tz="America/New_York")
        with patch('pandas.Timestamp.now', return_value=mock_post_close):
            res_closed = strat.evaluate_option(
                ticker="AAPL",
                option_symbol=f"AAPL_{today_str}_C_230",
                strike=230.0,
                expiration=today_str,
                market_price=1.00,
                bid=0.98,
                ask=1.02,
                options_age_seconds=10.0,
                risk_free_rate=0.04,
                implied_vol=0.25
            )
            self.assertEqual(res_closed.get('action'), "VETO")
            self.assertEqual(res_closed.get('reason'), "Option already expired")

    def test_websocket_stream_resilience_and_shutdown(self):
        """Verify websocket stream cleans up resources, floors backoff at 35s on 410 limit, and stops on shutdown."""
        import asyncio
        from unittest.mock import MagicMock, patch
        from main import TradingBot

        bot = TradingBot()
        bot.is_running = True

        mock_stream = MagicMock()
        mock_stream.run.side_effect = Exception("410 Client Error: Connection limit exceeded for paper account")

        with patch('main.ALPACA_API_KEY', 'TEST_KEY'), \
             patch('main.ALPACA_SECRET_KEY', 'TEST_SECRET'), \
             patch('main.StockDataStream', return_value=mock_stream), \
             patch('main.push_webhook'):

            # Run 1 iteration of stream task by stopping after first backoff sleep check
            async def run_one_cycle():
                task = asyncio.create_task(bot.websocket_stream_task())
                # Let it encounter the 410 exception and start backoff
                await asyncio.sleep(0.05)
                # Verify stream.stop() or stream.close() was called in finally
                self.assertTrue(mock_stream.stop.called or mock_stream.close.called)
                # Signal shutdown to exit loop
                bot.signal_shutdown()
                await task

            asyncio.run(run_one_cycle())
            self.assertFalse(bot.is_running)


class TestRefinedAuditRemediations(unittest.TestCase):
    """Verifies the refined audit remediations requested in deep source code audit."""

    def test_entry_edge_measures_against_executable_ask_not_last_price(self):
        """Verify fair-value discount edge is tested against the executable ask price, not stale lastPrice."""
        from signal_generator import SignalGenerator
        sg = SignalGenerator()

        # Scenario: S=100, strike K=100, T=0.1, r=0.04, sigma=0.20, realized_vol=0.30
        # FV at RV is ~$4.00.
        # Suppose lastPrice was $2.00 (looks like huge edge vs $4.00),
        # but the current executable ask is $4.50 (overpriced vs $4.00).
        # Measuring against ask must VETO.
        res = sg.generate_signal(
            ticker="AAPL",
            option_symbol="AAPL_TEST_CALL",
            S=100.0,
            K=100.0,
            T=0.1,
            market_price=2.00, # stale last trade
            bid=4.30,
            ask=4.50, # current executable ask > FV
            r=0.04,
            sigma=0.20,
            realized_vol=0.30,
            options_age_seconds=5.0
        )
        self.assertEqual(res["action"], "VETO")
        self.assertIn("Not undervalued vs Realized Vol", res["reason"])
        self.assertIn("Executable Ask: $4.50", res["reason"])

    def test_walk_ceiling_strictly_enforces_fair_value_limit_and_midpoint_veto(self):
        """Verify on_quote aborts trade if midpoint exceeds fair_value*0.98 ceiling, and max_walk never exceeds ceiling."""
        import asyncio
        import time
        from unittest.mock import MagicMock, patch
        from main import TradingBot

        bot = TradingBot()
        bot.logger = MagicMock()
        bot.executor = MagicMock()
        bot.executor.calculate_position_size.return_value = 2

        # Fair value is $3.00 -> walk ceiling = $3.00 * 0.98 = $2.94
        # Case A: bid=3.00, ask=3.20 -> midpoint = $3.10 > $2.94 ceiling -> VETO entry!
        mock_signal = {
            'action': 'BUY',
            'fair_value': 3.00,
            'delta': 0.50,
            'theta': -0.05,
            'size_modifier': 1.0
        }
        bot.strategy.evaluate_option = MagicMock(return_value=mock_signal)

        # Mock options chain
        import pandas as pd
        calls_df = pd.DataFrame([{
            'strike': 100.0,
            'lastPrice': 2.50,
            'bid': 3.00,
            'ask': 3.20,
            'contractSymbol': 'AAPL260527C00100000',
            'impliedVolatility': 0.25
        }])
        bot.data_fetcher.get_cached_options_chain = MagicMock(return_value=(calls_df, None, time.time(), '2026-05-27'))
        bot.data_fetcher.update_realtime_price = MagicMock()

        mock_data = MagicMock()
        mock_data.symbol = 'NVDA'
        mock_data.ask_price = 100.0

        async def run_test():
            await bot.on_quote(mock_data)
            # execute_trade should NOT have been called because midpoint $3.10 > ceiling $2.94
            bot.executor.execute_trade.assert_not_called()

        asyncio.run(run_test())

    def test_cold_start_macro_and_vix_failure_fails_closed(self):
        """Verify cold start network/provider failure with uninitialized cache fails closed (macro=False, vix_panic=True)."""
        from data_fetcher import DataFetcher
        from unittest.mock import patch, MagicMock

        df = DataFetcher()
        self.assertFalse(df._macro_weather_cache.get('initialized'))
        self.assertFalse(df._vix_cache.get('initialized'))

        # Mock yfinance to raise exception simulating cold-start network outage
        with patch('yfinance.Ticker') as mock_yf:
            mock_inst = MagicMock()
            mock_inst.history.side_effect = Exception("Cold-start network down")
            mock_yf.return_value = mock_inst

            # check_macro_weather must fail closed (False = not favorable)
            macro_ok = df.check_macro_weather(force_refresh=True)
            self.assertFalse(macro_ok)

            # check_vix must fail closed (True = panic mode)
            vix_panic = df.check_vix(force_refresh=True)
            self.assertTrue(vix_panic)

    def test_options_quote_age_30s_threshold(self):
        """Verify quotes older than 30 seconds are vetoed as stale."""
        from signal_generator import SignalGenerator
        sg = SignalGenerator()

        res_fresh = sg.generate_signal(
            ticker="AAPL", option_symbol="AAPL_FRESH", S=100.0, K=100.0, T=0.1,
            market_price=3.0, bid=2.9, ask=3.1, r=0.04, sigma=0.20, options_age_seconds=25.0
        )
        self.assertNotEqual(res_fresh.get("reason"), "Stale option data (25.0s > 30.0s limit)")

        res_stale = sg.generate_signal(
            ticker="AAPL", option_symbol="AAPL_STALE", S=100.0, K=100.0, T=0.1,
            market_price=3.0, bid=2.9, ask=3.1, r=0.04, sigma=0.20, options_age_seconds=35.0
        )
        self.assertEqual(res_stale.get("action"), "VETO")
        self.assertIn("Stale option data", res_stale.get("reason"))

    def test_expiration_caching_does_not_alias_unmatched_dates(self):
        """Verify fetching options chain does not alias a requested date to a different returned tenor."""
        from data_fetcher import DataFetcher
        from unittest.mock import patch, MagicMock
        import pandas as pd

        df = DataFetcher()
        # Mock yfinance returning date '2027-06-19' when '2027-05-15' was requested
        with patch('yfinance.Ticker') as mock_yf:
            mock_inst = MagicMock()
            mock_inst.options = ['2027-06-19', '2027-07-17']
            chain_mock = MagicMock()
            chain_mock.calls = pd.DataFrame([{'strike': 100.0, 'lastPrice': 2.0, 'impliedVolatility': 0.2}])
            chain_mock.puts = pd.DataFrame()
            mock_inst.option_chain.return_value = chain_mock
            mock_yf.return_value = mock_inst

            success = df.update_options_cache('AAPL', expiration_date='2027-05-15')
            self.assertTrue(success)

            # Actual expiration returned is '2027-06-19'
            calls_actual, _, _, exp_actual = df.get_cached_options_chain('AAPL', expiration_date='2027-06-19')
            self.assertIsNotNone(calls_actual)
            self.assertEqual(exp_actual, '2027-06-19')

            # Look up with the unfulfilled requested date '2027-05-15' must NOT return the '2027-06-19' chain
            calls_wrong, _, _, exp_wrong = df.get_cached_options_chain('AAPL', expiration_date='2027-05-15')
            self.assertIsNone(calls_wrong)

    def test_buying_power_does_not_fallback_to_portfolio_value_on_live_client(self):
        """Verify get_options_buying_power returns 0.0 when connected to broker but buying power fields are unavailable."""
        from execution import Executor
        from unittest.mock import MagicMock

        ex = Executor()
        ex.trading_client = MagicMock()

        # Account has equity, but buying power and cash fields are None
        mock_acc = MagicMock()
        mock_acc.portfolio_value = "100000.00"
        mock_acc.options_buying_power = None
        mock_acc.buying_power = None
        mock_acc.non_marginable_buying_power = None
        mock_acc.cash = None
        ex.trading_client.get_account.return_value = mock_acc

        bp = ex.get_options_buying_power()
        self.assertEqual(bp, 0.0)

    def test_log_trade_filled_records_filled_quantity_in_ledger(self):
        """Verify log_trade_filled accurately updates the qty column for partial or adjusted fills."""
        import tempfile
        import os
        import sqlite3
        from logger import TradeLogger

        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            temp_db = f.name

        try:
            logger = TradeLogger(db_file=temp_db)
            # Submit order with qty=10
            logger.log_trade_submitted('order_partial_test', 'AAPL', 'AAPL_CALL', 5.0, 50.0, 0.5, -0.05, qty=10)

            with sqlite3.connect(temp_db) as conn:
                row = conn.cursor().execute("SELECT qty, status FROM trades WHERE order_id = 'order_partial_test'").fetchone()
                self.assertEqual(row[0], 10)
                self.assertEqual(row[1], 'SENT')

            # Fill partially with 4 contracts
            logger.log_trade_filled('order_partial_test', 5.05, '2026-10-09 10:00:00', 0.52, -0.05, 120, filled_qty=4)

            with sqlite3.connect(temp_db) as conn:
                row_filled = conn.cursor().execute("SELECT qty, status, fill_price FROM trades WHERE order_id = 'order_partial_test'").fetchone()
                self.assertEqual(row_filled[0], 4)
                self.assertEqual(row_filled[1], 'FILLED')
                self.assertEqual(row_filled[2], 5.05)
        finally:
            if os.path.exists(temp_db):
                try:
                    os.remove(temp_db)
                except Exception:
                    pass

    def test_invalid_zero_ask_and_crossed_quotes_vetoed(self):
        """Verify missing/invalid ask quotes and crossed quotes produce a VETO, never a BUY signal."""
        from signal_generator import SignalGenerator

        sg = SignalGenerator()

        # Reproduction case: bid=1.00, ask=0.00, market_price=1.00 (with conditions favorable for BUY)
        # Even if fair value is high and IV is low, ask=0.00 must veto and never fall back to market_price.
        res_zero_ask = sg.generate_signal(
            ticker="AAPL",
            option_symbol="AAPL260918C00230000",
            S=230.0,
            K=230.0,
            T=0.2,
            market_price=1.00,
            bid=1.00,
            ask=0.00,
            r=0.04,
            sigma=0.20,
            realized_vol=0.25,
            options_age_seconds=5.0
        )
        self.assertEqual(res_zero_ask["action"], "VETO")
        self.assertIn("Invalid non-positive ask price", res_zero_ask["reason"])

        # Crossed quotes: bid=2.00, ask=1.50
        res_crossed = sg.generate_signal(
            ticker="AAPL",
            option_symbol="AAPL260918C00230000",
            S=230.0,
            K=230.0,
            T=0.2,
            market_price=1.75,
            bid=2.00,
            ask=1.50,
            r=0.04,
            sigma=0.20,
            realized_vol=0.25,
            options_age_seconds=5.0
        )
        self.assertEqual(res_crossed["action"], "VETO")
        self.assertIn("Crossed market quotes", res_crossed["reason"])

        # Non-finite quotes: NaN or Inf
        res_nan = sg.generate_signal(
            ticker="AAPL",
            option_symbol="AAPL260918C00230000",
            S=230.0,
            K=230.0,
            T=0.2,
            market_price=1.50,
            bid=float("nan"),
            ask=2.00,
            r=0.04,
            sigma=0.20,
            realized_vol=0.25,
            options_age_seconds=5.0
        )
        self.assertEqual(res_nan["action"], "VETO")
        self.assertIn("Non-finite", res_nan["reason"])

        res_inf = sg.generate_signal(
            ticker="AAPL",
            option_symbol="AAPL260918C00230000",
            S=230.0,
            K=230.0,
            T=0.2,
            market_price=1.50,
            bid=1.00,
            ask=float("inf"),
            r=0.04,
            sigma=0.20,
            realized_vol=0.25,
            options_age_seconds=5.0
        )
        self.assertEqual(res_inf["action"], "VETO")
        self.assertIn("Non-finite", res_inf["reason"])

    def test_order_walk_ceiling_strictly_preserves_required_edge(self):
        """Verify order-walk ceiling is derived from the signal's required edge rather than a loose 2% discount."""
        import asyncio
        import time
        from unittest.mock import MagicMock, AsyncMock
        import pandas as pd
        from main import TradingBot

        bot = TradingBot()
        bot.logger = MagicMock()
        bot.executor = MagicMock()
        bot.executor.calculate_position_size.return_value = 2

        # Fair value is $10.00. The signal requires a 6% discount (required_edge_pct = 0.06).
        # Therefore, the walk ceiling MUST be $10.00 * (1 - 0.06) = $9.40.
        # Under the old 2% discount rule, ceiling was $10.00 * 0.98 = $9.80.
        # If midpoint is $9.50 (a 5% discount):
        # - Under old 2% rule, $9.50 <= $9.80 would have entered and walked up to $9.80, surrendering the qualified edge!
        # - Under new required-edge rule, $9.50 > $9.40 is vetoed before entry!
        mock_signal = {
            'action': 'BUY',
            'fair_value': 10.00,
            'delta': 0.50,
            'gamma': 0.02,
            'theta': -0.05,
            'size_modifier': 1.0,
            'required_edge_pct': 0.06,
            'max_entry_price': 9.40
        }
        bot.strategy.evaluate_option = MagicMock(return_value=mock_signal)

        calls_df = pd.DataFrame([{
            'strike': 100.0,
            'lastPrice': 9.20,
            'bid': 9.40,
            'ask': 9.60,
            'contractSymbol': 'AAPL260527C00100000',
            'impliedVolatility': 0.20
        }])
        bot.data_fetcher.get_cached_options_chain = MagicMock(return_value=(calls_df, None, time.time(), '2026-05-27'))
        bot.data_fetcher.update_realtime_price = MagicMock()

        mock_data = MagicMock()
        mock_data.symbol = 'NVDA'
        mock_data.ask_price = 100.0

        async def run_veto_test():
            await bot.on_quote(mock_data)
            # Midpoint is $9.50 > ceiling $9.40 -> execute_trade must NOT be called
            bot.executor.execute_trade.assert_not_called()

        asyncio.run(run_veto_test())

        # Clear debounce cooldown tracker to allow immediate evaluation of next quote
        bot.last_evaluated.clear()

        # Now test an acceptable midpoint: bid=9.20, ask=9.40 -> midpoint=9.30 <= ceiling $9.40
        calls_df_pass = pd.DataFrame([{
            'strike': 100.0,
            'lastPrice': 9.20,
            'bid': 9.20,
            'ask': 9.40,
            'contractSymbol': 'AAPL260527C00100000',
            'impliedVolatility': 0.20
        }])
        bot.data_fetcher.get_cached_options_chain = MagicMock(return_value=(calls_df_pass, None, time.time(), '2026-05-27'))

        async def run_pass_test():
            bot.executor.execute_trade.return_value = MagicMock(id='test_order_pass')
            bot.poll_order_telemetry = AsyncMock()
            await bot.on_quote(mock_data)
            bot.executor.execute_trade.assert_called_once()
            call_kwargs = bot.executor.execute_trade.call_args[1]
            self.assertEqual(call_kwargs['limit_price'], 9.30)
            self.assertEqual(call_kwargs['price'], 9.40)

        asyncio.run(run_pass_test())

    def test_macro_weather_insufficient_or_invalid_data_fails_closed(self):
        """Verify check_macro_weather fails closed on cold-start when data is empty or has < 2 rows."""
        from data_fetcher import DataFetcher
        from unittest.mock import patch, MagicMock
        import pandas as pd

        # Case 1: Empty DataFrame returns False and does NOT initialize cache
        df_empty = DataFetcher()
        self.assertFalse(df_empty._macro_weather_cache.get('initialized'))
        with patch('yfinance.Ticker') as mock_yf:
            mock_inst = MagicMock()
            mock_inst.history.return_value = pd.DataFrame()
            mock_yf.return_value = mock_inst

            macro_ok = df_empty.check_macro_weather(force_refresh=True)
            self.assertFalse(macro_ok)
            self.assertFalse(df_empty._macro_weather_cache.get('initialized'))

        # Case 2: 1-row DataFrame returns False and does NOT initialize cache
        df_onerow = DataFetcher()
        self.assertFalse(df_onerow._macro_weather_cache.get('initialized'))
        with patch('yfinance.Ticker') as mock_yf:
            mock_inst = MagicMock()
            mock_inst.history.return_value = pd.DataFrame({'Close': [100.0]})
            mock_yf.return_value = mock_inst

            macro_ok = df_onerow.check_macro_weather(force_refresh=True)
            self.assertFalse(macro_ok)
            self.assertFalse(df_onerow._macro_weather_cache.get('initialized'))

        # Case 3: NaN Close price returns False and does NOT initialize cache
        df_nan = DataFetcher()
        with patch('yfinance.Ticker') as mock_yf:
            mock_inst = MagicMock()
            mock_inst.history.return_value = pd.DataFrame({'Close': [float('nan'), 100.0]})
            mock_yf.return_value = mock_inst

            macro_ok = df_nan.check_macro_weather(force_refresh=True)
            self.assertFalse(macro_ok)
            self.assertFalse(df_nan._macro_weather_cache.get('initialized'))
    def test_pending_orders_check_fails_closed(self):
        """Verify that when querying pending orders from Alpaca raises an error, executor fails closed and rejects the trade."""
        from unittest.mock import MagicMock
        executor = Executor(api_key="mock_key", api_secret="mock_secret", paper=True)
        executor.trading_client = MagicMock()
        executor.trading_client.get_all_positions.return_value = []
        executor.trading_client.get_orders.side_effect = Exception("Alpaca 500 Internal Server Error")

        result = executor.execute_trade(
            ticker="AAPL",
            symbol="AAPL260918C00230000",
            quantity=1,
            side="buy",
            price=5.00,
            limit_price=5.00
        )
        self.assertIsNone(result, "Executor MUST fail closed (return None) when pending orders check throws an exception")

    def test_exit_manager_evaluates_stop_loss_on_liquidation_bid(self):
        """Verify that stop loss triggers when executable bid is below threshold even if midpoint is above it."""
        em = ExitManager()
        # Entry: 10.00. 25% stop-loss threshold is 7.50.
        # If bid is 7.40 and ask is 8.00, mid is 7.70 (above 7.50).
        # Evaluating on bid correctly recognizes the liquidation value is <= 7.50.
        decision = em.evaluate_exit(
            symbol="AAPL260918C00230000",
            entry_price=10.00,
            entry_delta=0.50,
            entry_theta=-0.05,
            current_mid=7.70,
            current_bid=7.40,
            current_ask=8.00,
            current_delta=0.50,
            current_theta=-0.05,
            days_to_expiry=35,
            vix=20.0,
            macro_ok=True,
            rsi=50.0,
            macd_hist=0.0
        )
        self.assertIsNotNone(decision)
        self.assertEqual(decision.get("exit_type"), "STOP_LOSS")

    def test_exit_manager_trailing_stop_uses_bid_and_locks_profit(self):
        em = ExitManager()
        args = {
            "entry_price": 10.0,
            "entry_delta": 0.5,
            "entry_theta": -0.05,
            "current_mid": 11.7,
            "current_bid": 11.6,
            "current_ask": 11.8,
            "current_delta": 0.5,
            "current_theta": -0.05,
            "days_to_expiry": 35,
            "vix": 20.0,
            "macro_ok": True,
            "rsi": 50.0,
            "macd_hist": 0.0
        }
        self.assertIsNone(em.evaluate_exit(symbol="BREAKEVEN", **args))
        args.update(current_mid=10.0, current_bid=10.0, current_ask=10.1)
        breakeven = em.evaluate_exit(symbol="BREAKEVEN", **args)
        self.assertEqual(breakeven["exit_type"], "TRAILING_STOP")

        em = ExitManager()
        args.update(current_mid=13.1, current_bid=13.0, current_ask=13.2)
        self.assertIsNone(em.evaluate_exit(symbol="TRAIL", **args))
        args.update(current_mid=11.7, current_bid=11.6, current_ask=11.8)
        trailing = em.evaluate_exit(symbol="TRAIL", **args)
        self.assertEqual(trailing["exit_type"], "TRAILING_STOP")

    def test_exit_manager_profit_target_requires_executable_bid(self):
        em = ExitManager()
        decision = em.evaluate_exit(
            symbol="WIDE_SPREAD",
            entry_price=10.0,
            entry_delta=0.5,
            entry_theta=-0.05,
            current_mid=15.0,
            current_bid=13.5,
            current_ask=16.5,
            current_delta=0.5,
            current_theta=-0.05,
            days_to_expiry=35,
            vix=20.0,
            macro_ok=True,
            rsi=50.0,
            macd_hist=0.0
        )
        self.assertIsNone(decision)

    def test_exit_manager_does_not_skip_zero_bid_stop(self):
        decision = ExitManager().evaluate_exit(
            symbol="ZERO_BID",
            entry_price=10.0,
            entry_delta=0.5,
            entry_theta=-0.05,
            current_mid=1.0,
            current_bid=0.0,
            current_ask=2.0,
            current_delta=0.1,
            current_theta=-0.05,
            days_to_expiry=35,
            vix=20.0,
            macro_ok=True,
            rsi=50.0,
            macd_hist=0.0
        )
        self.assertEqual(decision["exit_type"], "STOP_LOSS")

    def test_momentum_reversal_in_urgent_exits(self):
        """Verify MOMENTUM_REVERSAL is treated as an urgent exit in main.py."""
        from main import TradingBot
        self.assertIn("MOMENTUM_REVERSAL", TradingBot.URGENT_EXIT_TYPES)
        self.assertIn("TRAILING_STOP", TradingBot.URGENT_EXIT_TYPES)

    def test_pdt_rule_safety_blocks_entry_under_25k(self):
        """Verify that OptionsExecutor blocks new buy orders when account equity is under $25k and daytrade_count >= 3."""
        from unittest.mock import MagicMock
        executor = Executor(api_key="mock_key", api_secret="mock_secret", paper=True)
        executor.trading_client = MagicMock()

        # Scenario 1: Equity < 25k and daytrade_count = 3 -> Should block
        mock_acc = MagicMock()
        mock_acc.equity = 23988.98
        mock_acc.portfolio_value = 23988.98
        mock_acc.last_equity = 23988.98
        mock_acc.daytrade_count = 3
        executor.trading_client.get_account.return_value = mock_acc
        executor.trading_client.get_all_positions.return_value = []
        executor.trading_client.get_orders.return_value = []

        is_safe, reason = executor.check_pdt_rule_safety()
        self.assertFalse(is_safe)
        self.assertIn("daytrade_count is 3", reason)

        result = executor.execute_trade(
            ticker="AAPL",
            symbol="AAPL260918C00230000",
            quantity=1,
            side="buy",
            price=5.00,
            limit_price=5.00
        )
        self.assertIsNone(result, "Executor MUST reject new buy orders when PDT threshold is reached on sub-$25k accounts")

        # Scenario 2: Equity >= 25k and daytrade_count = 3 -> Should allow
        mock_acc.equity = 26500.00
        is_safe, _ = executor.check_pdt_rule_safety()
        self.assertTrue(is_safe)

        # Scenario 3: Equity < 25k but daytrade_count = 1 -> Should allow
        mock_acc.equity = 23988.98
        mock_acc.daytrade_count = 1
        is_safe, _ = executor.check_pdt_rule_safety()
        self.assertTrue(is_safe)

    def test_pdt_rule_check_fails_closed_when_account_lookup_fails(self):
        from unittest.mock import MagicMock
        executor = Executor(api_key="mock_key", api_secret="mock_secret", paper=True)
        executor.trading_client = MagicMock()
        executor.trading_client.get_account.side_effect = RuntimeError("broker unavailable")
        is_safe, reason = executor.check_pdt_rule_safety()
        self.assertFalse(is_safe)
        self.assertIn("Unable to verify", reason)

    def test_health_snapshot_does_not_mask_stale_symbols(self):
        from main import TradingBot, TICKERS_TO_WATCH
        bot = TradingBot.__new__(TradingBot)
        bot.last_successful_options_refresh = {"NVDA": 995.0}
        bot.last_quote_time_by_ticker = {"NVDA": 995.0}
        bot.evaluations_count = 15
        bot.last_evaluation_time = 995.0
        bot.last_health_metrics_time = 990.0
        bot.last_health_metrics_count = 5

        snapshot = bot._health_snapshot(1000.0)
        self.assertEqual(snapshot["refresh_ages"]["NVDA"], 5.0)
        self.assertTrue(any(ticker != "NVDA" for ticker in snapshot["stale_options"]))
        self.assertTrue(any(ticker != "NVDA" for ticker in snapshot["stale_quotes"]))
        self.assertEqual(snapshot["evaluation_rate"], 1.0)

    def test_db_indexing_and_pruning(self):
        """Verify that TradeLogger creates performance indexes and prunes old evaluation snapshots."""
        import tempfile
        import sqlite3
        import datetime
        from logger import TradeLogger

        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
            temp_db = tf.name

        try:
            logger = TradeLogger(db_file=temp_db)

            # Verify indexes exist in sqlite_master
            with sqlite3.connect(temp_db) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT name FROM sqlite_master WHERE type='index'")
                indexes = [r[0] for r in cursor.fetchall()]
                self.assertIn("idx_evaluations_ticker", indexes)
                self.assertIn("idx_evaluations_timestamp_ticker", indexes)
                self.assertIn("idx_trades_status_symbol", indexes)
                self.assertNotIn("idx_evaluations_timestamp", indexes)
                self.assertNotIn("idx_trades_status", indexes)

                # Insert 1 old evaluation (15 days ago) and 1 recent evaluation (1 day ago)
                old_ts = (datetime.datetime.now() - datetime.timedelta(days=15)).strftime("%Y-%m-%d %H:%M:%S")
                recent_ts = (datetime.datetime.now() - datetime.timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")
                cursor.execute(
                    "INSERT INTO evaluations (timestamp, ticker, option_symbol, market_price, fair_value, signal_result) VALUES (?, ?, ?, ?, ?, ?)",
                    (old_ts, "AAPL", "AAPL_OLD", 5.0, 6.0, "BUY")
                )
                cursor.execute(
                    "INSERT INTO evaluations (timestamp, ticker, option_symbol, market_price, fair_value, signal_result) VALUES (?, ?, ?, ?, ?, ?)",
                    (recent_ts, "AAPL", "AAPL_NEW", 5.0, 6.0, "BUY")
                )
                conn.commit()

            # Prune evaluations older than 7 days
            deleted = logger.prune_evaluations(days_to_keep=7, vacuum=False)
            self.assertEqual(deleted, 1)

            # Confirm only recent evaluation remains
            with sqlite3.connect(temp_db) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT option_symbol FROM evaluations")
                remaining = [r[0] for r in cursor.fetchall()]
                self.assertEqual(remaining, ["AAPL_NEW"])

            logger.save_exit_peak_bid("AAPL260918C00230000", 12.5)
            logger.save_exit_peak_bid("AAPL260918C00230000", 11.0)
            self.assertEqual(logger.get_exit_peak_bid("AAPL260918C00230000"), 12.5)
            logger.delete_exit_peak_bid("AAPL260918C00230000")
            self.assertIsNone(logger.get_exit_peak_bid("AAPL260918C00230000"))
        finally:
            if os.path.exists(temp_db):
                try:
                    os.remove(temp_db)
                except Exception:
                    pass

    def test_backtester_slippage_and_empirical_metrics(self):
        """Verify that Backtester calculates slippage, ExitManager triggers, and returns empirical metrics."""
        from backtester import Backtester
        import pandas as pd
        import numpy as np

        bt = Backtester(tickers=["AAPL"])
        # Mock price series for AAPL
        dates = pd.date_range("2024-06-01", periods=100, freq="B")
        prices = [100.0 + i * 0.5 for i in range(100)] # steady uptrend
        df = pd.DataFrame({
            "Close": prices,
            "RollingVol": [0.25] * 100,
            "VolMin": [0.20] * 100,
            "VolMax": [0.35] * 100,
            "RSI_14": [55.0] * 100,
            "MACD_Hist": [0.05] * 100
        }, index=dates)
        bt.data_cache["AAPL"] = df

        res = bt.run_backtest(
            edge_pct=0.0,
            size_mult=1.0,
            rsi_max=100,
            macd_min=-1.0,
            duration_days=30,
            slippage_pct=0.0,
            use_exit_manager=True
        )
        self.assertIn("profit_factor", res)
        self.assertIn("win_loss_ratio", res)
        self.assertIn("expectancy_dollars", res)
        self.assertIn("exit_breakdown", res)
        self.assertIn("win_rate", res)
        self.assertGreater(res["trades_count"], 0)
        self.assertEqual(sum(res["exit_breakdown"].values()), res["trades_count"])
        trades = res["completed_trades"]
        wins = [trade["profit"] for trade in trades if trade["profit"] > 0]
        losses = [trade["profit"] for trade in trades if trade["profit"] <= 0]
        expected_profit_factor = sum(wins) / abs(sum(losses)) if losses else (float("inf") if wins else 0.0)
        self.assertAlmostEqual(res["profit_factor"], expected_profit_factor)
        expected_win_rate = len(wins) / len(trades)
        self.assertAlmostEqual(res["win_rate"], expected_win_rate)
        avg_win_pct = np.mean([trade["pnl_pct"] for trade in trades if trade["profit"] > 0]) if wins else 0.0
        avg_loss_pct = abs(np.mean([trade["pnl_pct"] for trade in trades if trade["profit"] <= 0])) if losses else 0.0
        expected_win_loss = avg_win_pct / avg_loss_pct if avg_loss_pct else 0.0
        self.assertAlmostEqual(res["win_loss_ratio"], expected_win_loss)
        avg_win_dollars = np.mean(wins) if wins else 0.0
        avg_loss_dollars = abs(np.mean(losses)) if losses else 0.0
        expected_expectancy = expected_win_rate * avg_win_dollars - (1.0 - expected_win_rate) * avg_loss_dollars
        self.assertAlmostEqual(res["expectancy_dollars"], expected_expectancy)
        self.assertEqual(res["execution_model"], "synthetic_percentage_spread")

        empty_backtest = Backtester(tickers=["AAPL"]).run_backtest()
        self.assertIn("profit_factor", empty_backtest)
        self.assertEqual(empty_backtest["completed_trades"], [])
        self.assertEqual(empty_backtest["execution_model"], "synthetic_percentage_spread")

    def test_multi_strike_scanner_in_on_quote(self):
        """Verify on_quote continues scanning candidate strikes when ATM strike is vetoed."""
        import asyncio
        from unittest.mock import MagicMock, AsyncMock, patch
        import pandas as pd
        from main import TradingBot

        with patch.object(TradingBot, 'reconcile_broker_state', new_callable=AsyncMock):
            bot = TradingBot()
            bot.is_running = True
            bot.last_evaluated = {}
            bot.exit_cooldowns = {}

            # Create mock quote data
            quote_data = MagicMock()
            quote_data.symbol = "NVDA"
            quote_data.ask_price = 100.0

            # Mock cached option chain with 2 strikes in the target delta range.
            calls_df = pd.DataFrame([
                {"strike": 100.0, "contractSymbol": "AAPL_100C", "lastPrice": 5.0, "bid": 4.90, "ask": 5.10, "impliedVolatility": 0.25, "volume": 500, "openInterest": 500},
                {"strike": 101.0, "contractSymbol": "AAPL_101C", "lastPrice": 3.0, "bid": 2.90, "ask": 3.10, "impliedVolatility": 0.25, "volume": 200, "openInterest": 300}
            ])
            bot.data_fetcher.get_cached_options_chain = MagicMock(return_value=(calls_df, pd.DataFrame(), time.time(), _TEST_EXPIRATION))
            bot.data_fetcher.update_realtime_price = MagicMock()

            # Strategy returns VETO for AAPL_100C and BUY for AAPL_101C
            def mock_eval(ticker, option_symbol, strike, **kwargs):
                if option_symbol == "AAPL_100C":
                    return {"action": "VETO", "reason": "Spread too wide"}
                return {
                    "action": "BUY",
                    "fair_value": 4.50,
                    "required_edge_pct": 0.05,
                    "delta": 0.55,
                    "gamma": 0.02,
                    "theta": -0.04,
                    "size_modifier": 1.0
                }
            bot.strategy.evaluate_option = MagicMock(side_effect=mock_eval)

            # Mock executor to return a valid submitted order
            mock_order = MagicMock()
            mock_order.id = "mock-order-105c"
            bot.executor.execute_trade = MagicMock(return_value=mock_order)
            bot.executor.calculate_position_size = MagicMock(return_value=2)
            bot.logger.log_trade_submitted = MagicMock()

            # Run on_quote
            asyncio.run(bot.on_quote(quote_data))

            # Verify that the scanner continued after a veto and submitted the next liquid strike.
            evaluated_symbols = [call[1]['option_symbol'] for call in bot.strategy.evaluate_option.call_args_list]
            self.assertIn("AAPL_100C", evaluated_symbols)
            self.assertIn("AAPL_101C", evaluated_symbols)
            self.assertEqual(bot.executor.execute_trade.call_args[1]['symbol'], "AAPL_101C")
            bot.logger.log_trade_submitted.assert_called_once()

    def test_nan_volume_and_open_interest_do_not_corrupt_scanner_sort(self):
        """Verify NaN volume/openInterest in option rows are sanitized to 0.0 so liquid strikes sort first."""
        import asyncio
        import numpy as np
        import pandas as pd
        from unittest.mock import MagicMock, AsyncMock, patch
        from main import TradingBot

        with patch.object(TradingBot, 'reconcile_broker_state', new_callable=AsyncMock):
            bot = TradingBot()
            bot.is_running = True
            bot.last_evaluated = {}
            bot.exit_cooldowns = {}

            quote_data = MagicMock()
            quote_data.symbol = "NVDA"
            quote_data.ask_price = 100.0

            # First row has NaN volume/OI; second row has high liquidity (volume=1200, OI=3000)
            calls_df = pd.DataFrame([
                {"strike": 100.0, "contractSymbol": "AAPL_NAN", "lastPrice": 5.0, "bid": 4.90, "ask": 5.10, "impliedVolatility": 0.25, "volume": np.nan, "openInterest": np.nan},
                {"strike": 101.0, "contractSymbol": "AAPL_LIQUID", "lastPrice": 4.5, "bid": 4.40, "ask": 4.60, "impliedVolatility": 0.25, "volume": 1200.0, "openInterest": 3000.0}
            ])
            bot.data_fetcher.get_cached_options_chain = MagicMock(return_value=(calls_df, pd.DataFrame(), time.time(), _TEST_EXPIRATION))
            bot.data_fetcher.update_realtime_price = MagicMock()

            evaluated_order = []
            def mock_eval(ticker, option_symbol, strike, **kwargs):
                evaluated_order.append(option_symbol)
                return {"action": "VETO", "reason": "Test order check"}

            bot.strategy.evaluate_option = MagicMock(side_effect=mock_eval)
            asyncio.run(bot.on_quote(quote_data))

            self.assertEqual(evaluated_order, ["AAPL_LIQUID", "AAPL_NAN"])

    def test_scanner_continues_on_contract_veto_and_breaks_on_portfolio_veto(self):
        """Verify on_quote continues to next strike on contract-specific execution veto, but breaks on portfolio veto."""
        import asyncio
        import pandas as pd
        from unittest.mock import MagicMock, AsyncMock, patch
        from main import TradingBot

        with patch.object(TradingBot, 'reconcile_broker_state', new_callable=AsyncMock):
            bot = TradingBot()
            bot.is_running = True
            bot.last_evaluated = {}
            bot.exit_cooldowns = {}

            quote_data = MagicMock()
            quote_data.symbol = "NVDA"
            quote_data.ask_price = 100.0

            calls_df = pd.DataFrame([
                {"strike": 100.0, "contractSymbol": "AAPL_100C", "lastPrice": 5.0, "bid": 4.90, "ask": 5.10, "impliedVolatility": 0.25, "volume": 500, "openInterest": 500},
                {"strike": 101.0, "contractSymbol": "AAPL_101C", "lastPrice": 3.0, "bid": 2.90, "ask": 3.10, "impliedVolatility": 0.25, "volume": 200, "openInterest": 300}
            ])
            bot.data_fetcher.get_cached_options_chain = MagicMock(return_value=(calls_df, pd.DataFrame(), time.time(), _TEST_EXPIRATION))
            bot.data_fetcher.update_realtime_price = MagicMock()
            bot.strategy.evaluate_option = MagicMock(return_value={
                "action": "BUY",
                "fair_value": 6.50,
                "required_edge_pct": 0.05,
                "delta": 0.55,
                "gamma": 0.02,
                "theta": -0.04,
                "size_modifier": 1.0
            })
            bot.executor.calculate_position_size = MagicMock(return_value=1)
            bot.logger.log_trade_submitted = MagicMock()
            bot.poll_order_telemetry = AsyncMock()

            # Case 1: Contract-level veto on AAPL_100C -> should continue and submit AAPL_101C
            mock_order = MagicMock(id="order-101c")
            def exec_side_effect_contract(**kwargs):
                if kwargs["symbol"] == "AAPL_100C":
                    bot.executor.last_veto_scope = "contract"
                    return None
                bot.executor.last_veto_scope = None
                return mock_order

            bot.executor.execute_trade = MagicMock(side_effect=exec_side_effect_contract)
            asyncio.run(bot.on_quote(quote_data))
            self.assertEqual(bot.executor.execute_trade.call_count, 2)
            self.assertEqual(bot.executor.execute_trade.call_args_list[1][1]["symbol"], "AAPL_101C")

            # Case 2: Portfolio-level veto on AAPL_100C -> should break immediately
            bot.last_evaluated.clear()
            def exec_side_effect_portfolio(**kwargs):
                bot.executor.last_veto_scope = "portfolio"
                return None

            bot.executor.execute_trade = MagicMock(side_effect=exec_side_effect_portfolio)
            asyncio.run(bot.on_quote(quote_data))
            self.assertEqual(bot.executor.execute_trade.call_count, 1)

    def test_urgent_exit_escalation_when_already_at_bid_submits_market_or_fresher_bid(self):
        """Verify urgent exit timeout escalates to market order when already resting at bid, or walks to a fresher lower bid."""
        import asyncio
        import pandas as pd
        from unittest.mock import MagicMock, AsyncMock, patch
        from main import TradingBot

        bot = TradingBot()
        bot.executor.trading_client = MagicMock()

        unfilled_order = MagicMock()
        unfilled_order.status.value = "new"
        bot.executor.trading_client.get_order_by_id.return_value = unfilled_order
        bot.executor.close_position = MagicMock(return_value=None)

        # Case A: Submitted at bid $9.50 and latest bid is still $9.50 -> escalates to market (limit_price=None)
        bot.data_fetcher.get_cached_options_chain = MagicMock(return_value=(pd.DataFrame(), pd.DataFrame(), time.time(), "2026-09-18"))
        with patch("main.asyncio.sleep", new_callable=AsyncMock):
            asyncio.run(bot.monitor_exit_telemetry(
                order_id="exit-order-at-bid",
                symbol="AAPL260918C00230000",
                qty=1,
                ticker="AAPL",
                entry_price=12.00,
                reason="Hard Stop Loss",
                exit_type="STOP_LOSS",
                submitted_limit_price=9.50,
                current_bid=9.50
            ))
        bot.executor.close_position.assert_called_once_with(
            "AAPL260918C00230000", 1, limit_price=None, replace_existing=True
        )

        # Case B: Submitted at $9.50, but live cached bid dropped to $9.10 -> walks down to $9.10 limit first
        bot.executor.close_position.reset_mock()
        fresh_calls = pd.DataFrame([{"contractSymbol": "AAPL260918C00230000", "bid": 9.10, "ask": 9.40}])
        bot.data_fetcher.get_cached_options_chain = MagicMock(return_value=(fresh_calls, pd.DataFrame(), time.time(), "2026-09-18"))
        with patch("main.asyncio.sleep", new_callable=AsyncMock):
            asyncio.run(bot.monitor_exit_telemetry(
                order_id="exit-order-stale-bid",
                symbol="AAPL260918C00230000",
                qty=1,
                ticker="AAPL",
                entry_price=12.00,
                reason="Hard Stop Loss",
                exit_type="STOP_LOSS",
                submitted_limit_price=9.50,
                current_bid=9.50
            ))
        bot.executor.close_position.assert_called_once_with(
            "AAPL260918C00230000", 1, limit_price=9.10, replace_existing=True
        )

    def test_signal_generator_blocks_delayed_yfinance_and_intraday_downtrends(self):
        """Verify SignalGenerator vetoes delayed yfinance option chains, short-term/intraday downtrends, and negative MACD."""
        from signal_generator import SignalGenerator
        sg = SignalGenerator()

        base_kwargs = dict(
            ticker="AAPL",
            option_symbol="AAPL261120C00100000",
            S=105.0,
            K=105.0,
            T=30 / 365.0,
            market_price=2.20,
            bid=2.15,
            ask=2.25,
            r=0.04,
            sigma=0.20,
            realized_vol=0.35,
            vol_min=0.15,
            vol_max=0.45,
            macro_ok=True,
            vix_ok=True,
            quiver_signal="Neutral",
            rsi=55.0,
            macd_hist=0.05,
            options_age_seconds=5.0,
            sma_200=95.0,
            sma_20=102.0,
            today_open=104.0,
            options_source="schwab"
        )

        # 1. Valid Schwab quote in uptrend -> BUY
        res_ok = sg.generate_signal(**base_kwargs)
        self.assertEqual(res_ok["action"], "BUY")

        # 2. Delayed yfinance fallback source -> VETO
        res_yf = sg.generate_signal(**{**base_kwargs, "options_source": "yfinance"})
        self.assertEqual(res_yf["action"], "VETO")
        self.assertIn("Delayed option chain source", res_yf["reason"])

        # 3. Stock below 20-day SMA -> VETO
        res_sma20 = sg.generate_signal(**{**base_kwargs, "sma_20": 106.5})
        self.assertEqual(res_sma20["action"], "VETO")
        self.assertIn("Short-Term Downtrend", res_sma20["reason"])

        # 4. Stock below session Open (intraday sell-off) -> VETO
        res_intraday = sg.generate_signal(**{**base_kwargs, "today_open": 106.0})
        self.assertEqual(res_intraday["action"], "VETO")
        self.assertIn("Intraday Downtrend", res_intraday["reason"])

        # 5. Negative MACD histogram (-0.02) -> VETO
        res_macd = sg.generate_signal(**{**base_kwargs, "macd_hist": -0.02})
        self.assertEqual(res_macd["action"], "VETO")
        self.assertIn("Negative MACD momentum", res_macd["reason"])

        # 6. Weak RSI (< 45) -> VETO
        res_rsi = sg.generate_signal(**{**base_kwargs, "rsi": 42.0})
        self.assertEqual(res_rsi["action"], "VETO")
        self.assertIn("Weak RSI momentum", res_rsi["reason"])

    def test_tightened_spread_limits_and_liquid_watchlist(self):
        """Verify spread limits are capped at <= 12% and illiquid or oversized contracts are excluded from TICKERS_TO_WATCH."""
        from main import TICKERS_TO_WATCH
        from signal_generator import SignalGenerator

        expected_watchlist = ["IWM", "SLV", "GDX", "TLT", "IBIT", "INTC", "NVDA", "ORCL", "XOM", "OXY", "UBER", "SOFI"]
        self.assertEqual(TICKERS_TO_WATCH, expected_watchlist)
        for excluded in ("UMAC", "QBTS", "ONDS", "OKLO", "MU", "META", "AMD"):
            self.assertNotIn(excluded, TICKERS_TO_WATCH)

        for ticker in TICKERS_TO_WATCH:
            self.assertIn(ticker, SignalGenerator.TICKER_SPREAD_LIMITS)

        for ticker, max_spread in SignalGenerator.TICKER_SPREAD_LIMITS.items():
            self.assertLessEqual(max_spread, 0.12, f"Spread limit for {ticker} ({max_spread}) exceeds 12% safety cap")

    def test_winsorized_realized_vol_prevents_single_day_outlier_inflation(self):
        """Verify a single-day outlier jump 15 days ago followed by calm 10-day trading does not inflate realized_vol."""
        import numpy as np
        import pandas as pd
        from unittest.mock import MagicMock, patch
        from data_fetcher import DataFetcher

        fetcher = DataFetcher()
        dates = pd.date_range(end=pd.Timestamp.today(), periods=100, freq="B")
        closes = [100.0]
        for i in range(1, 100):
            if i == 82:
                # Single-day +35% outlier jump 17 bars ago
                closes.append(closes[-1] * 1.35)
            else:
                # Normal low-vol drift (~0.5% daily alternating)
                closes.append(closes[-1] * (1.005 if i % 2 == 0 else 0.995))

        hist_df = pd.DataFrame({
            "Open": closes,
            "High": [c * 1.005 for c in closes],
            "Low": [c * 0.995 for c in closes],
            "Close": closes,
            "Volume": [1000000] * 100
        }, index=dates)

        raw_returns = np.log(hist_df["Close"] / hist_df["Close"].shift(1))
        raw_20d_vol = float(raw_returns.rolling(window=20).std().iloc[-1] * np.sqrt(252))

        mock_ticker = MagicMock()
        mock_ticker.history.return_value = hist_df
        with patch("yfinance.Ticker", return_value=mock_ticker):
            ok = fetcher.update_technicals_cache("AAPL")
            self.assertTrue(ok)

        cached_rv = fetcher.get_cached_realized_vol("AAPL")
        # Winsorized min(10d, 20d) RV must be substantially lower than the outlier-inflated raw 20d RV
        self.assertLess(cached_rv, raw_20d_vol * 0.5)
        self.assertIsNotNone(fetcher.get_cached_sma_20("AAPL"))
        self.assertIsNotNone(fetcher.get_cached_today_open("AAPL"))

    def test_alpaca_options_fallback_behind_schwab_and_ahead_of_yfinance(self):
        """Verify Alpaca OptionHistoricalDataClient acts as automatic fallback behind Schwab and ahead of yfinance."""
        import os
        from unittest.mock import MagicMock, patch
        from data_fetcher import DataFetcher
        from signal_generator import SignalGenerator

        fetcher = DataFetcher()

        # 1. Verify login_alpaca rejects missing/placeholder keys and accepts valid keys
        with patch.dict(os.environ, {"ALPACA_API_KEY": "", "ALPACA_SECRET_KEY": ""}, clear=False):
            self.assertFalse(fetcher.login_alpaca())
        with patch.dict(os.environ, {"ALPACA_API_KEY": "YOUR_KEY", "ALPACA_SECRET_KEY": "YOUR_SECRET"}, clear=False):
            self.assertFalse(fetcher.login_alpaca())
        with patch.dict(os.environ, {"ALPACA_API_KEY": "PKTEST123", "ALPACA_SECRET_KEY": "SKTEST456"}, clear=False):
            with patch("alpaca.data.historical.option.OptionHistoricalDataClient") as mock_cls:
                mock_client = MagicMock()
                mock_cls.return_value = mock_client
                self.assertTrue(fetcher.login_alpaca())
                self.assertTrue(fetcher.alpaca_logged_in)
                self.assertIs(fetcher.alpaca_options_client, mock_client)

        # 2. Simulate Schwab failing (e.g. expired 7-day OAuth token) while Alpaca succeeds
        fetcher.schwab_logged_in = True
        fetcher._fetch_options_from_schwab = MagicMock(side_effect=ValueError("400 Bad Request: Refresh token expired"))
        fetcher.alpaca_logged_in = True
        fetcher.alpaca_options_client = MagicMock()
        fetcher.update_realtime_price("AAPL", 150.0)

        call_snap_1 = MagicMock()
        call_snap_1.symbol = "AAPL270521C00150000"
        call_snap_1.latest_quote = MagicMock(bid_price=4.90, ask_price=5.10)
        call_snap_1.latest_trade = MagicMock(price=5.00, size=25.0)
        call_snap_1.daily_bar = MagicMock(volume=340.0)
        call_snap_1.open_interest = 1200.0
        call_snap_1.implied_volatility = 24.0  # percentage format -> should normalize to 0.24

        call_snap_2 = MagicMock()
        call_snap_2.symbol = "AAPL270521C00155000"
        call_snap_2.latest_quote = MagicMock(bid_price=2.90, ask_price=3.10)
        call_snap_2.latest_trade = MagicMock(price=3.00, size=10.0)
        call_snap_2.daily_bar = None
        call_snap_2.open_interest = 800.0
        call_snap_2.implied_volatility = None  # missing IV -> should solve via Bjerksund-Stensland bisection

        put_snap_1 = MagicMock()
        put_snap_1.symbol = "AAPL270521P00150000"
        put_snap_1.latest_quote = MagicMock(bid_price=4.40, ask_price=4.60)
        put_snap_1.latest_trade = MagicMock(price=4.50, size=15.0)
        put_snap_1.daily_bar = MagicMock(volume=150.0)
        put_snap_1.open_interest = 600.0
        put_snap_1.implied_volatility = 0.26

        fetcher.alpaca_options_client.get_option_chain.return_value = {
            "AAPL270521C00155000": call_snap_2,
            "AAPL270521C00150000": call_snap_1,
            "AAPL270521P00150000": put_snap_1,
        }

        with patch("yfinance.Ticker") as mock_yf, patch.dict(os.environ, {"ALPACA_OPTIONS_FEED": "indicative"}, clear=False):
            calls, puts, ts, exp = fetcher.get_options_chain("AAPL", expiration_date="2027-05-21")
            # yfinance must NOT be called because Alpaca succeeded
            mock_yf.assert_not_called()

        self.assertEqual(exp, "2027-05-21")
        # Free Alpaca keys serve the indicative feed; the cache source records it so entries can be blocked.
        # An explicit-expiration fetch is cached under (ticker, expiration) only; it must not replace the
        # scanner's default chain for the ticker.
        self.assertIsNone(fetcher.get_cached_options_source("AAPL"))
        self.assertEqual(fetcher.get_cached_options_source("AAPL", "2027-05-21"), "alpaca_indicative")
        for call in fetcher.alpaca_options_client.get_option_chain.call_args_list:
            self.assertNotIn("feed", call[0][0].model_dump(exclude_none=True))
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(puts), 1)
        # Verify sorted by strike and IV normalized
        self.assertEqual(list(calls["strike"]), [150.0, 155.0])
        self.assertAlmostEqual(float(calls.iloc[0]["impliedVolatility"]), 0.24, places=4)
        self.assertTrue(0.01 <= float(calls.iloc[1]["impliedVolatility"]) <= 1.5)
        self.assertEqual(float(calls.iloc[0]["volume"]), 340.0)
        self.assertEqual(float(calls.iloc[0]["openInterest"]), 1200.0)

        # Verify SignalGenerator allows BUY signals when options_source == 'alpaca'
        sg = SignalGenerator()
        res_alpaca = sg.generate_signal(
            ticker="AAPL",
            option_symbol="AAPL270521C00150000",
            S=105.0,
            K=100.0,
            T=0.1,
            market_price=5.0,
            bid=4.90,
            ask=5.10,
            r=0.04,
            sigma=0.22,
            realized_vol=0.35,
            vol_min=0.1,
            vol_max=0.9,
            macro_ok=True,
            vix_ok=True,
            quiver_signal="Neutral",
            rsi=55.0,
            macd_hist=0.10,
            options_age_seconds=5.0,
            sma_200=95.0,
            sma_20=100.0,
            today_open=103.0,
            options_source="alpaca",
        )
        self.assertEqual(res_alpaca["action"], "BUY")

    def test_schwab_invalid_grant_short_circuits_and_hot_reloads_on_mtime_change(self):
        """Verify Schwab invalid_grant immediately pauses Schwab without retries until schwab_token.json is updated on disk."""
        import tempfile
        from unittest.mock import MagicMock, patch
        from data_fetcher import DataFetcher

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
            token_file = tf.name
            tf.write(b'{"refresh_token": "expired_token"}')

        try:
            fetcher = DataFetcher()
            fetcher.schwab_logged_in = True
            fetcher.schwab_client = MagicMock()
            fetcher._schwab_token_mtime = os.path.getmtime(token_file)

            # Simulate Schwab raising invalid_grant on first attempt
            fetcher.schwab_client.get_option_chain.side_effect = RuntimeError(
                'invalid_grant: Refresh token is invalid, expired or revoked'
            )

            with patch.dict(os.environ, {"SCHWAB_TOKEN_PATH": token_file}, clear=False):
                with self.assertRaises(RuntimeError):
                    fetcher._fetch_options_from_schwab("AAPL")

                # Must NOT retry 3 times (called exactly once) and must mark schwab_logged_in = False
                self.assertEqual(fetcher.schwab_client.get_option_chain.call_count, 1)
                self.assertFalse(fetcher.schwab_logged_in)
                self.assertEqual(fetcher._schwab_disabled_token_mtime, os.path.getmtime(token_file))

                # Subsequent update_options_cache calls must NOT call login_schwab while token mtime is unchanged
                fetcher.login_schwab = MagicMock(return_value=False)
                with patch("yfinance.Ticker") as mock_yf:
                    mock_yf.return_value.options = []
                    fetcher.update_options_cache("AAPL")
                    fetcher.login_schwab.assert_not_called()

                    # Now simulate user refreshing schwab_token.json on disk (new mtime)
                    new_mtime = fetcher._schwab_disabled_token_mtime + 10.0
                    os.utime(token_file, (new_mtime, new_mtime))
                    fetcher.update_options_cache("AAPL")
                    fetcher.login_schwab.assert_called_once()
        finally:
            if os.path.exists(token_file):
                try:
                    os.remove(token_file)
                except Exception:
                    pass

    def test_relaxed_rv_vs_iv_valuation_gate_allows_normal_vrp(self):
        """Verify SignalGenerator accepts options with modest Volatility Risk Premium (IV <= 1.15 * RV) when edge is met."""
        from signal_generator import SignalGenerator
        sg = SignalGenerator()

        # Option where IV (0.28) is 7.7% above RV (0.26) -> IV/RV = 1.077 <= 1.15, and ask ($3.80) is below FV(RV)
        res = sg.generate_signal(
            ticker="MSFT",
            option_symbol="MSFT261120C00420000",
            S=425.0,
            K=420.0,
            T=30 / 365.0,
            market_price=11.00,
            bid=10.90,
            ask=11.10,
            r=0.04,
            sigma=0.28,
            realized_vol=0.26,
            vol_min=0.15,
            vol_max=0.45,
            macro_ok=True,
            vix_ok=True,
            quiver_signal="Neutral",
            rsi=58.0,
            macd_hist=0.12,
            options_age_seconds=4.0,
            sma_200=400.0,
            sma_20=418.0,
            today_open=422.0,
            options_source="alpaca",
        )
        self.assertEqual(res["action"], "BUY")

    def test_put_buying_and_exit_in_downtrends(self):
        """Verify end-to-end Put option scanning, signal generation, execution delta check, and exit management in downtrends."""
        import asyncio
        import pandas as pd
        from unittest.mock import MagicMock, AsyncMock, patch
        from signal_generator import SignalGenerator
        from exit_manager import ExitManager
        from main import TradingBot

        sg = SignalGenerator()
        put_kwargs = dict(
            ticker="NVDA",
            option_symbol="NVDA261120P00130000",
            S=125.0,
            K=130.0,
            T=30 / 365.0,
            market_price=6.20,
            bid=6.10,
            ask=6.30,
            r=0.04,
            sigma=0.35,
            realized_vol=0.45,
            vol_min=0.25,
            vol_max=0.65,
            macro_ok=True,
            vix_ok=True,
            quiver_signal="Neutral",
            rsi=42.0,
            macd_hist=-0.15,
            options_age_seconds=5.0,
            sma_200=135.0,
            sma_20=132.0,
            today_open=127.0,
            options_source="alpaca",
            option_type="put",
        )

        # 1. Valid Put setup in downtrend (S < 20d SMA, S < today_open, RSI=42, MACD=-0.15) -> BUY
        res_put = sg.generate_signal(**put_kwargs)
        self.assertEqual(res_put["action"], "BUY")
        self.assertLess(res_put["delta"], -0.25)

        # 2. Put vetoed when stock is in Short-Term Uptrend (S > 20d SMA)
        res_uptrend = sg.generate_signal(**{**put_kwargs, "sma_20": 120.0})
        self.assertEqual(res_uptrend["action"], "VETO")
        self.assertIn("Bullish Short-Term Trend for Put", res_uptrend["reason"])

        # 3. Put vetoed when RSI is oversold (< 30) or MACD is positive (> 0)
        res_oversold = sg.generate_signal(**{**put_kwargs, "rsi": 25.0})
        self.assertEqual(res_oversold["action"], "VETO")
        self.assertIn("Oversold for Put", res_oversold["reason"])

        res_pos_macd = sg.generate_signal(**{**put_kwargs, "macd_hist": 0.05})
        self.assertEqual(res_pos_macd["action"], "VETO")
        self.assertIn("Positive MACD", res_pos_macd["reason"])

        # 4. Executor delta circuit breaker accepts negative delta (-0.52) for Put symbol and rejects positive/tiny delta
        executor = Executor(api_key="mock_key", api_secret="mock_secret", paper=True)
        executor.trading_client = MagicMock()
        mock_acc = MagicMock(equity=30000.0, portfolio_value=30000.0, last_equity=30000.0, daytrade_count=0, options_buying_power=30000.0, cash=30000.0)
        executor.trading_client.get_account.return_value = mock_acc
        executor.trading_client.get_all_positions.return_value = []
        executor.trading_client.get_orders.return_value = []
        executor.trading_client.submit_order.return_value = MagicMock(id="put-order-1")

        order_ok = executor.execute_trade(
            ticker="NVDA",
            symbol="NVDA261120P00130000",
            quantity=1,
            side="buy",
            price=6.20,
            limit_price=6.20,
            delta=-0.52,
            gamma=0.03
        )
        self.assertIsNotNone(order_ok)

        order_bad_delta = executor.execute_trade(
            ticker="NVDA",
            symbol="NVDA261120P00130000",
            quantity=1,
            side="buy",
            price=6.20,
            limit_price=6.20,
            delta=-0.05,
            gamma=0.03
        )
        self.assertIsNone(order_bad_delta)

        # 5. ExitManager handles Put delta drift, oversold profit-taking, and positive MACD momentum reversal
        em = ExitManager()
        drift_exit = em.evaluate_exit(
            symbol="NVDA261120P00130000",
            entry_price=6.00,
            entry_delta=-0.55,
            entry_theta=-0.05,
            current_mid=5.20,
            current_bid=5.10,
            current_ask=5.30,
            current_delta=-0.20,
            current_theta=-0.05,
            days_to_expiry=25,
            vix=18.0,
            macro_ok=True,
            rsi=45.0,
            macd_hist=-0.05
        )
        self.assertIsNotNone(drift_exit)
        self.assertEqual(drift_exit["exit_type"], "DELTA_DRIFT")

        oversold_tp = em.evaluate_exit(
            symbol="NVDA261120P00130000",
            entry_price=6.00,
            entry_delta=-0.55,
            entry_theta=-0.05,
            current_mid=7.10,
            current_bid=7.00,
            current_ask=7.20,
            current_delta=-0.75,
            current_theta=-0.05,
            days_to_expiry=25,
            vix=18.0,
            macro_ok=True,
            rsi=24.0,
            macd_hist=-0.20
        )
        self.assertIsNotNone(oversold_tp)
        self.assertEqual(oversold_tp["exit_type"], "TECHNICAL_OVERBOUGHT")

        macd_rev = ExitManager().evaluate_exit(
            symbol="NVDA261120P00130000",
            entry_price=6.00,
            entry_delta=-0.55,
            entry_theta=-0.05,
            current_mid=5.30,
            current_bid=5.20,
            current_ask=5.40,
            current_delta=-0.45,
            current_theta=-0.05,
            days_to_expiry=25,
            vix=18.0,
            macro_ok=True,
            rsi=52.0,
            macd_hist=0.15
        )
        self.assertIsNotNone(macd_rev)
        self.assertEqual(macd_rev["exit_type"], "MOMENTUM_REVERSAL")

        # 6. TradingBot.on_quote scans Puts when stock_price < sma_20
        with patch.object(TradingBot, 'reconcile_broker_state', new_callable=AsyncMock):
            bot = TradingBot()
            bot.is_running = True
            bot.last_evaluated = {}
            bot.exit_cooldowns = {}

            quote_data = MagicMock(symbol="NVDA", ask_price=100.0)
            calls_df = pd.DataFrame([
                {"strike": 100.0, "contractSymbol": "NVDA261120C00100000", "lastPrice": 5.0, "bid": 4.90, "ask": 5.10, "impliedVolatility": 0.30, "volume": 500, "openInterest": 1000}
            ])
            puts_df = pd.DataFrame([
                {"strike": 102.0, "contractSymbol": "NVDA261120P00102000", "lastPrice": 5.2, "bid": 5.10, "ask": 5.30, "impliedVolatility": 0.30, "volume": 800, "openInterest": 1500}
            ])
            bot.data_fetcher.get_cached_options_chain = MagicMock(return_value=(calls_df, puts_df, time.time(), _TEST_EXPIRATION))
            bot.data_fetcher.get_cached_sma_20 = MagicMock(return_value=105.0)  # stock_price (100) < sma_20 (105) -> downtrend
            bot.data_fetcher.update_realtime_price = MagicMock()
            bot.strategy.evaluate_option = MagicMock(return_value={
                "action": "BUY",
                "fair_value": 6.80,
                "required_edge_pct": 0.04,
                "delta": -0.52,
                "gamma": 0.03,
                "theta": -0.05,
                "size_modifier": 1.0
            })
            bot.executor.calculate_position_size = MagicMock(return_value=1)
            bot.executor.execute_trade = MagicMock(return_value=MagicMock(id="put-order-nvda"))
            bot.logger.log_trade_submitted = MagicMock()
            bot.poll_order_telemetry = AsyncMock()

            asyncio.run(bot.on_quote(quote_data))
            bot.strategy.evaluate_option.assert_called_once()
            eval_call_kwargs = bot.strategy.evaluate_option.call_args[1]
            self.assertEqual(eval_call_kwargs["option_symbol"], "NVDA261120P00102000")
            self.assertEqual(eval_call_kwargs["option_type"], "put")


class TestTradingHaltRemediations(unittest.TestCase):
    """Oct 2026 trading-halt audit fixes: PDT null daytrade_count, session gate, indicative feed block, watchdog."""

    NY = "America/New_York"

    def _ny(self, *args):
        import datetime
        import zoneinfo
        return datetime.datetime(*args, tzinfo=zoneinfo.ZoneInfo(self.NY))

    def _executor(self, equity=23988.98, daytrade_count=None):
        from unittest.mock import MagicMock
        executor = Executor(api_key="mock_key", api_secret="mock_secret", paper=True)
        executor.trading_client = MagicMock()
        account = MagicMock()
        account.equity = equity
        account.portfolio_value = equity
        account.last_equity = equity
        account.daytrade_count = daytrade_count
        executor.trading_client.get_account.return_value = account
        executor.trading_client.get_all_positions.return_value = []
        executor.trading_client.get_orders.return_value = []
        return executor

    def _today_fill(self, hour, minute, symbol, side, qty=1, order_id=None):
        import datetime
        import zoneinfo
        today = datetime.datetime.now(zoneinfo.ZoneInfo(self.NY)).date()
        ts = datetime.datetime.combine(today, datetime.time(hour, minute), tzinfo=zoneinfo.ZoneInfo(self.NY))
        return {
            "transaction_time": ts.astimezone(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
            "symbol": symbol, "side": side, "qty": str(qty), "order_id": order_id or f"{symbol}-{side}-{hour}{minute}",
        }

    # --- Fix 1: PDT check with daytrade_count = null ---

    def test_pdt_null_daytrade_count_no_longer_crashes_and_uses_fill_activities(self):
        """Alpaca returns daytrade_count: null; the check must count day trades from FILL activities instead of int(None)."""
        executor = self._executor(daytrade_count=None)
        executor.trading_client.get.return_value = [
            self._today_fill(10, 0, "SPY261120C00700000", "buy"),
            self._today_fill(10, 5, "SPY261120C00700000", "sell"),
        ]
        is_safe, reason = executor.check_pdt_rule_safety()
        self.assertTrue(is_safe, reason)
        path, params = executor.trading_client.get.call_args[0]
        self.assertEqual(path, "/account/activities/FILL")
        self.assertIn("after", params)

        # Three same-day round trips -> blocked, reason names the derived source
        executor._pdt_activity_cache = None
        executor.trading_client.get.return_value = [
            self._today_fill(10, 0, "A261120C00010000", "buy"), self._today_fill(10, 1, "A261120C00010000", "sell"),
            self._today_fill(11, 0, "B261120C00010000", "buy"), self._today_fill(11, 1, "B261120C00010000", "sell"),
            self._today_fill(12, 0, "C261120C00010000", "buy"), self._today_fill(12, 1, "C261120C00010000", "sell"),
        ]
        is_safe, reason = executor.check_pdt_rule_safety()
        self.assertFalse(is_safe)
        self.assertIn("daytrade_count is 3", reason)
        self.assertIn("fill activities", reason)

        # execute_trade must reject the BUY with a portfolio-scope veto
        result = executor.execute_trade(ticker="SPY", symbol="SPY261120C00700000", quantity=1, side="buy", delta=0.55, gamma=0.02, price=5.0, limit_price=5.0)
        self.assertIsNone(result)
        self.assertEqual(executor.last_veto_scope, "portfolio")
        executor.trading_client.submit_order.assert_not_called()

    def test_pdt_null_daytrade_count_allows_entry_and_submits_order(self):
        """Regression for the Oct 19+ outage: null daytrade_count with no recent day trades must let the order through."""
        from unittest.mock import MagicMock
        executor = self._executor(daytrade_count=None)
        executor.trading_client.get.return_value = []
        executor.trading_client.submit_order.return_value = MagicMock(id="order-1")
        executor.get_options_buying_power = MagicMock(return_value=23988.98)
        result = executor.execute_trade(ticker="SPY", symbol="SPY261120C00700000", quantity=1, side="buy", delta=0.55, gamma=0.02, price=5.0, limit_price=5.0)
        self.assertIsNotNone(result)
        executor.trading_client.submit_order.assert_called_once()

    def test_pdt_null_count_fails_closed_when_activities_unavailable(self):
        executor = self._executor(daytrade_count=None)
        executor.trading_client.get.side_effect = RuntimeError("activities endpoint down")
        is_safe, reason = executor.check_pdt_rule_safety()
        self.assertFalse(is_safe)
        self.assertIn("Unable to verify", reason)

    def test_pdt_skips_day_trade_lookup_at_or_above_25k(self):
        executor = self._executor(equity=30000.0, daytrade_count=None)
        is_safe, _ = executor.check_pdt_rule_safety()
        self.assertTrue(is_safe)
        executor.trading_client.get.assert_not_called()

    def test_pdt_activity_count_is_cached(self):
        executor = self._executor(daytrade_count=None)
        executor.trading_client.get.return_value = []
        executor.check_pdt_rule_safety()
        executor.check_pdt_rule_safety()
        self.assertEqual(executor.trading_client.get.call_count, 1)

    def test_pdt_activity_pagination(self):
        executor = self._executor(daytrade_count=None)
        page1 = [dict(self._today_fill(9, 45, f"X{i}", "buy"), id=f"act{i}") for i in range(100)]
        page2 = [self._today_fill(15, 0, "X0", "sell")]
        executor.trading_client.get.side_effect = [page1, page2]
        self.assertEqual(executor.count_recent_day_trades(), 1)
        self.assertEqual(executor.trading_client.get.call_args_list[1][0][1]["page_token"], "act99")

    def test_count_day_trades_from_fills_rules(self):
        fills = [
            # Partial fills of one buy order and one sell order -> a single day trade
            {"transaction_time": "2026-10-27T14:00:00Z", "symbol": "AAA", "side": "buy", "qty": "1", "order_id": "b1"},
            {"transaction_time": "2026-10-27T14:00:01Z", "symbol": "AAA", "side": "buy", "qty": "1", "order_id": "b1"},
            {"transaction_time": "2026-10-27T15:00:00Z", "symbol": "AAA", "side": "sell", "qty": "1", "order_id": "s1"},
            {"transaction_time": "2026-10-27T15:00:02Z", "symbol": "AAA", "side": "sell", "qty": "1", "order_id": "s1"},
            # Overnight hold (bought Oct 26, sold Oct 27) -> not a day trade
            {"transaction_time": "2026-10-26T15:00:00Z", "symbol": "BBB", "side": "buy", "qty": "1", "order_id": "b2"},
            {"transaction_time": "2026-10-27T15:00:00Z", "symbol": "BBB", "side": "sell", "qty": "1", "order_id": "s2"},
            # Sell before buy on the same day -> closing an older position, not a day trade
            {"transaction_time": "2026-10-27T14:00:00Z", "symbol": "CCC", "side": "sell", "qty": "1", "order_id": "s3"},
            {"transaction_time": "2026-10-27T16:00:00Z", "symbol": "CCC", "side": "buy", "qty": "1", "order_id": "b3"},
            # Same UTC date but different ET dates (21:00 ET Oct 26 vs 10:00 ET Oct 27) -> not a day trade
            {"transaction_time": "2026-10-27T01:00:00Z", "symbol": "DDD", "side": "buy", "qty": "1", "order_id": "b4"},
            {"transaction_time": "2026-10-27T14:00:00Z", "symbol": "DDD", "side": "sell", "qty": "1", "order_id": "s4"},
        ]
        self.assertEqual(Executor.count_day_trades_from_fills(fills), 1)

    def test_pdt_window_covers_five_business_days_plus_holiday_buffer(self):
        import datetime
        self.assertEqual(Executor._pdt_window_start(datetime.date(2026, 10, 28)), datetime.date(2026, 10, 22))  # Wed -> prior Thu (5 NYSE sessions)
        self.assertEqual(Executor._pdt_window_start(datetime.date(2026, 10, 26)), datetime.date(2026, 10, 20))  # Mon -> prior Tue (5 NYSE sessions)
        self.assertEqual(Executor._pdt_window_start(datetime.date(2026, 10, 25)), datetime.date(2026, 10, 19))  # Sun -> prior Mon (5 NYSE sessions)
        self.assertEqual(Executor._pdt_window_start(datetime.date(2026, 11, 27)), datetime.date(2026, 11, 20))  # Spans Thanksgiving (Nov 26 closed)

    # --- Fix 2: regular-session gate and zero-ask quotes ---

    def test_is_regular_session_window_and_broker_clock(self):
        from main import TradingBot
        bot = TradingBot.__new__(TradingBot)
        is_open = lambda dt: _ORIGINAL_IS_REGULAR_SESSION(bot, dt)

        self.assertFalse(is_open(self._ny(2026, 10, 31, 11, 0)))       # Saturday
        self.assertFalse(is_open(self._ny(2026, 10, 27, 8, 31)))       # pre-market (Oct 6 failure mode)
        self.assertFalse(is_open(self._ny(2026, 10, 27, 9, 29, 59)))
        self.assertTrue(is_open(self._ny(2026, 10, 27, 9, 30)))
        self.assertTrue(is_open(self._ny(2026, 10, 27, 15, 59)))
        self.assertFalse(is_open(self._ny(2026, 10, 27, 16, 0)))       # after-hours

        # Fresh broker clock reporting closed (holiday / early close) overrides the local window
        bot.market_clock_open = False
        bot.market_clock_checked_at = time.time()
        self.assertFalse(is_open(self._ny(2026, 11, 26, 11, 0)))
        # Stale clock reading falls back to the NYSE holiday/early-close calendar
        bot.market_clock_checked_at = time.time() - 3600
        self.assertFalse(is_open(self._ny(2026, 11, 26, 11, 0)))        # Thanksgiving Day closed
        self.assertTrue(is_open(self._ny(2026, 11, 24, 11, 0)))         # Normal Tuesday open

    def test_refresh_market_clock_caches_broker_state(self):
        import asyncio
        from unittest.mock import MagicMock
        from main import TradingBot
        bot = TradingBot.__new__(TradingBot)
        bot.executor = MagicMock()
        bot.executor.trading_client.get_clock.return_value = MagicMock(is_open=False)
        asyncio.run(bot.refresh_market_clock())
        self.assertIs(bot.market_clock_open, False)
        self.assertGreater(bot.market_clock_checked_at, 0)

    def _quote_bot(self):
        import pandas as pd
        from unittest.mock import MagicMock
        from main import TradingBot
        bot = TradingBot()
        bot.is_running = True
        bot.get_ny_now = MagicMock(return_value=self._ny(2026, 10, 27, 11, 0))
        bot.data_fetcher.update_realtime_price = MagicMock()
        calls_df = pd.DataFrame([
            {"strike": 100.0, "contractSymbol": "NVDA261120C00100000", "lastPrice": 5.0, "bid": 4.90, "ask": 5.10,
             "impliedVolatility": 0.25, "volume": 500, "openInterest": 500},
        ])
        bot.data_fetcher.get_cached_options_chain = MagicMock(return_value=(calls_df, pd.DataFrame(), time.time(), _TEST_EXPIRATION))
        bot.data_fetcher.get_cached_sma_20 = MagicMock(return_value=None)
        bot.strategy.evaluate_option = MagicMock(return_value={"action": "VETO", "reason": "test"})
        quote = MagicMock()
        quote.symbol = "NVDA"
        quote.ask_price = 100.0
        return bot, quote

    def test_on_quote_skips_outside_regular_session(self):
        import asyncio
        from unittest.mock import patch
        from main import TradingBot
        bot, quote = self._quote_bot()
        with patch.object(TradingBot, "_is_regular_session", return_value=False):
            asyncio.run(bot.on_quote(quote))
        bot.data_fetcher.update_realtime_price.assert_not_called()
        bot.strategy.evaluate_option.assert_not_called()
        # Quote freshness is still tracked for the watchdog
        self.assertGreater(bot.last_quote_time_by_ticker.get("NVDA", 0), 0)

    def test_on_quote_skips_zero_or_missing_ask(self):
        import asyncio
        bot, quote = self._quote_bot()
        for bad_ask in (0.0, None, float("nan")):
            bot.last_evaluated.clear()
            quote.ask_price = bad_ask
            asyncio.run(bot.on_quote(quote))  # must not raise math domain error
        bot.data_fetcher.update_realtime_price.assert_not_called()
        bot.strategy.evaluate_option.assert_not_called()

    def test_on_quote_tracks_signal_to_order_conversion(self):
        import asyncio
        from unittest.mock import MagicMock
        bot, quote = self._quote_bot()
        bot.strategy.evaluate_option = MagicMock(return_value={
            "action": "BUY", "fair_value": 6.50, "required_edge_pct": 0.05,
            "delta": 0.55, "gamma": 0.02, "theta": -0.04, "size_modifier": 1.0,
        })
        bot.executor.calculate_position_size = MagicMock(return_value=1)

        def portfolio_veto(**kwargs):
            bot.executor.last_veto_scope = "portfolio"
            return None
        bot.executor.execute_trade = MagicMock(side_effect=portfolio_veto)
        asyncio.run(bot.on_quote(quote))
        self.assertEqual(bot.session_buy_signals, 1)
        self.assertEqual(bot.session_orders_submitted, 0)
        self.assertEqual(bot.session_execution_vetoes, 1)

    # --- Fix 3: block entries on Alpaca indicative chains ---

    def test_signal_generator_blocks_alpaca_indicative_source(self):
        import os
        from unittest.mock import patch
        sg = SignalGenerator()
        base_kwargs = dict(
            ticker="AAPL", option_symbol="AAPL261120C00100000", S=105.0, K=105.0, T=30 / 365.0,
            market_price=2.20, bid=2.15, ask=2.25, r=0.04, sigma=0.20, realized_vol=0.35,
            vol_min=0.15, vol_max=0.45, macro_ok=True, vix_ok=True, quiver_signal="Neutral",
            rsi=55.0, macd_hist=0.05, options_age_seconds=5.0, sma_200=95.0, sma_20=102.0, today_open=104.0,
        )
        with patch.dict(os.environ, {"BLOCK_INDICATIVE_OPTIONS_ENTRIES": "True"}, clear=False):
            res = sg.generate_signal(**base_kwargs, options_source="alpaca_indicative")
            self.assertEqual(res["action"], "VETO")
            self.assertIn("Indicative option chain source", res["reason"])
            self.assertEqual(sg.generate_signal(**base_kwargs, options_source="alpaca_opra")["action"], "BUY")
            self.assertEqual(sg.generate_signal(**base_kwargs, options_source="schwab")["action"], "BUY")
        with patch.dict(os.environ, {"BLOCK_INDICATIVE_OPTIONS_ENTRIES": "False"}, clear=False):
            self.assertEqual(sg.generate_signal(**base_kwargs, options_source="alpaca_indicative")["action"], "BUY")

    def test_alpaca_opra_feed_is_requested_and_tagged(self):
        import os
        from unittest.mock import MagicMock, patch
        from alpaca.data.enums import OptionsFeed
        from data_fetcher import DataFetcher

        fetcher = DataFetcher()
        fetcher.robinhood_logged_in = False
        fetcher.schwab_logged_in = False
        fetcher._schwab_disabled_token_mtime = None
        fetcher.alpaca_logged_in = True
        fetcher.alpaca_options_client = MagicMock()
        fetcher.update_realtime_price("AAPL", 150.0)
        snap = MagicMock()
        snap.symbol = "AAPL270521C00150000"
        snap.latest_quote = MagicMock(bid_price=4.90, ask_price=5.10)
        snap.latest_trade = MagicMock(price=5.0, size=10.0)
        snap.daily_bar = MagicMock(volume=340.0)
        snap.open_interest = 1200.0
        snap.implied_volatility = 0.24
        fetcher.alpaca_options_client.get_option_chain.return_value = {"AAPL270521C00150000": snap}

        with patch.dict(os.environ, {"ALPACA_OPTIONS_FEED": "opra"}, clear=False):
            self.assertTrue(fetcher.update_options_cache("AAPL", "2027-05-21"))
        self.assertEqual(fetcher.get_cached_options_source("AAPL", "2027-05-21"), "alpaca_opra")
        request = fetcher.alpaca_options_client.get_option_chain.call_args[0][0]
        self.assertEqual(request.feed, OptionsFeed.OPRA)

    # --- Fix 4: watchdog signal->order conversion and non-real-time source alerts ---

    def test_watchdog_flags_buy_signals_without_orders_and_indicative_sources(self):
        import os
        from unittest.mock import MagicMock, patch
        from main import TradingBot, TICKERS_TO_WATCH
        bot = TradingBot.__new__(TradingBot)
        bot.data_fetcher = MagicMock()
        bot.data_fetcher.get_cached_options_source.return_value = "alpaca_indicative"
        now_ny = self._ny(2026, 10, 27, 11, 0)
        bot.session_date = now_ny.date()
        bot.session_buy_signals = 5496
        bot.session_orders_submitted = 0
        bot.session_execution_vetoes = 5496

        with patch.dict(os.environ, {"WATCHDOG_MIN_BUY_SIGNALS_NO_ORDERS": "20"}, clear=False):
            issues = bot._conversion_and_source_issues(now_ny)
            self.assertEqual(len(issues), 2)
            self.assertIn("5496 BUY signals this session but 0 orders submitted", issues[0])
            self.assertIn("alpaca_indicative", issues[1])
            self.assertIn(TICKERS_TO_WATCH[0], issues[1])

            # Healthy: orders flowing and real-time Schwab chains
            bot.session_orders_submitted = 3
            bot.data_fetcher.get_cached_options_source.return_value = "schwab"
            self.assertEqual(bot._conversion_and_source_issues(now_ny), [])

            # Below the signal threshold -> no conversion alert
            bot.session_orders_submitted = 0
            bot.session_buy_signals = 5
            self.assertEqual(bot._conversion_and_source_issues(now_ny), [])

    def test_watchdog_session_stats_reset_on_new_day(self):
        from unittest.mock import MagicMock
        from main import TradingBot
        bot = TradingBot.__new__(TradingBot)
        bot.data_fetcher = MagicMock()
        bot.data_fetcher.get_cached_options_source.return_value = "schwab"
        bot.session_date = self._ny(2026, 10, 26, 11, 0).date()
        bot.session_buy_signals = 500
        bot.session_orders_submitted = 0
        bot.session_execution_vetoes = 500
        self.assertEqual(bot._conversion_and_source_issues(self._ny(2026, 10, 27, 9, 50)), [])
        self.assertEqual(bot.session_buy_signals, 0)


if __name__ == "__main__":
    unittest.main()
