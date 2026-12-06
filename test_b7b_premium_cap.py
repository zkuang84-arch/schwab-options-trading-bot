"""
Unit tests for Bug B7b:
  MAX_TOTAL_PREMIUM_PCT and MAX_TICKER_EXPOSURE_PCT must measure entry cost_basis (capital at risk)
  rather than unrealized market_value so a profitable open position (e.g. INTC261120P00095000 with
  $785 cost basis and $3,870 market value) does not deadlock new entries across the portfolio.
"""
import os
import sys
import unittest
import uuid
from unittest.mock import MagicMock, patch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from alpaca.trading.enums import AssetClass, AssetExchange, PositionSide
from alpaca.trading.models import Position
from execution import Executor

RISK_ENV_KEYS = (
    "SIZING_MODE",
    "STRESS_LOSS_PCT",
    "MAX_RISK_PER_TRADE_PCT",
    "MAX_NOTIONAL_PER_TRADE_PCT",
    "MIN_ONE_CONTRACT_MAX_RISK_MULT",
    "MAX_TOTAL_PREMIUM_PCT",
    "MAX_DAILY_COMMITTED_RISK_PCT",
)


def _clean_risk_env():
    env = {k: v for k, v in os.environ.items() if k not in RISK_ENV_KEYS}
    return patch.dict(os.environ, env, clear=True)


def _real_position(symbol="INTC261120P00095000", qty="1", avg_entry="7.85", cost_basis="785", market_value="3870"):
    return Position(
        asset_id=uuid.uuid4(),
        symbol=symbol,
        exchange=AssetExchange.EMPTY,
        asset_class=AssetClass.US_OPTION,
        avg_entry_price=str(avg_entry),
        qty=str(qty),
        side=PositionSide.LONG,
        market_value=str(market_value),
        cost_basis=str(cost_basis),
        unrealized_pl=str(float(market_value) - float(cost_basis)),
        unrealized_plpc="3.9299",
        current_price=str(float(market_value) / (float(qty) * 100.0)),
    )


def _executor_with_positions(positions, equity=26143.09, last_equity=25808.09, bp=22273.09):
    ex = Executor()
    client = MagicMock()
    client.get_all_positions.return_value = positions
    client.get_orders.return_value = []
    acct = MagicMock()
    acct.equity = str(equity)
    acct.last_equity = str(last_equity)
    acct.portfolio_value = str(equity)
    acct.options_buying_power = str(bp)
    acct.daytrade_count = None
    client.get_account.return_value = acct
    client.submit_order.return_value = MagicMock(id="order-b7b-1")
    ex.trading_client = client
    ex.get_options_buying_power = lambda: bp
    return ex


class TestB7bCostBasisCaps(unittest.TestCase):
    def test_position_cost_basis_fallback_hierarchy(self):
        # 1. Real Alpaca Position uses cost_basis ($785), NOT unrealized market_value ($3,870)
        p_real = _real_position(cost_basis="785", market_value="3870")
        self.assertAlmostEqual(Executor._position_cost_basis(p_real), 785.0)

        # 2. Missing/blank cost_basis falls back to |qty| * avg_entry_price * 100
        p_qty_avg = MagicMock()
        p_qty_avg.cost_basis = ""
        p_qty_avg.qty = "2"
        p_qty_avg.avg_entry_price = "3.50"
        p_qty_avg.market_value = "2500.00"
        self.assertAlmostEqual(Executor._position_cost_basis(p_qty_avg), 700.0)

        # 3. Legacy MagicMock with only market_value set falls back cleanly to market_value
        p_legacy = MagicMock()
        p_legacy.market_value = 14000.0
        self.assertAlmostEqual(Executor._position_cost_basis(p_legacy), 14000.0)

        # 4. Completely unconfigured MagicMock returns 0.0 (not float(MagicMock()) == 1.0)
        self.assertAlmostEqual(Executor._position_cost_basis(MagicMock()), 0.0)

    def test_nov16_intc_unrealized_winner_does_not_block_sofi_entry(self):
        """Reproduces 2026-11-16 deadlock: INTC 95P ($785 cost, $3,870 mark) must allow SOFI $340 entry."""
        with _clean_risk_env():
            intc_pos = _real_position()
            ex = _executor_with_positions([intc_pos])
            order = ex.execute_trade(
                ticker="SOFI",
                symbol="SOFI261204C00018000",
                quantity=2,
                side="buy",
                delta=0.55,
                gamma=0.04,
                theta=-0.03,
                price=1.70,
                limit_price=1.65,
            )
            self.assertIsNotNone(order)
            ex.trading_client.submit_order.assert_called_once()

    def test_cost_basis_breach_veto_and_scope(self):
        """Partial headroom -> 'contract' scope; zero headroom -> 'portfolio' scope."""
        with _clean_risk_env():
            # Equity $26,143.09 -> 15% cap = $3,921.46
            # Case A: Open cost $3,600 (< $3,921.46), new order $500 -> rejected with 'contract' scope
            pos_partial = _real_position(symbol="NVDA261218C00140000", cost_basis="3600", market_value="3600")
            ex_partial = _executor_with_positions([pos_partial])
            res_big = ex_partial.execute_trade(
                ticker="SOFI", symbol="SOFI261204C00018000", quantity=1, side="buy",
                delta=0.50, gamma=0.02, theta=-0.03, price=5.00, limit_price=4.90,
            )
            self.assertIsNone(res_big)
            self.assertEqual(ex_partial.last_veto_scope, "contract")

            # Cheaper candidate ($200 -> total $3,800 <= $3,921.46) succeeds
            res_small = ex_partial.execute_trade(
                ticker="SOFI", symbol="SOFI261204C00020000", quantity=1, side="buy",
                delta=0.40, gamma=0.02, theta=-0.03, price=2.00, limit_price=1.95,
            )
            self.assertIsNotNone(res_small)

            # Case B: Open cost $4,000 (>= $3,921.46) -> rejected with 'portfolio' scope (stops 5-strike retry storm)
            pos_full = _real_position(symbol="NVDA261218C00140000", cost_basis="4000", market_value="4000")
            ex_full = _executor_with_positions([pos_full])
            res_none = ex_full.execute_trade(
                ticker="SOFI", symbol="SOFI261204C00020000", quantity=1, side="buy",
                delta=0.40, gamma=0.02, theta=-0.03, price=1.00, limit_price=0.95,
            )
            self.assertIsNone(res_none)
            self.assertEqual(ex_full.last_veto_scope, "portfolio")

    def test_ticker_exposure_check_uses_cost_basis(self):
        with _clean_risk_env():
            intc_pos = _real_position(cost_basis="785", market_value="3870")
            ex = _executor_with_positions([intc_pos])
            ex.max_positions_per_ticker = 2
            ex.max_ticker_exposure_pct = 0.15  # $3,921.46 cap

            # $785 cost + $500 new = $1,285 <= $3,921.46 -> permitted even though market_value is $3,870
            ok_order = ex.execute_trade(
                ticker="INTC", symbol="INTC261218P00055000", quantity=1, side="buy",
                delta=-0.45, gamma=0.03, theta=-0.04, price=5.00, limit_price=4.90,
            )
            self.assertIsNotNone(ok_order)

            # $3,800 cost + $500 new = $4,300 > $3,921.46 -> blocked
            intc_heavy = _real_position(cost_basis="3800", market_value="3800")
            ex2 = _executor_with_positions([intc_heavy])
            ex2.max_positions_per_ticker = 2
            ex2.max_ticker_exposure_pct = 0.15
            blocked = ex2.execute_trade(
                ticker="INTC", symbol="INTC261218P00055000", quantity=1, side="buy",
                delta=-0.45, gamma=0.03, theta=-0.04, price=5.00, limit_price=4.90,
            )
            self.assertIsNone(blocked)
            self.assertEqual(ex2.last_veto_scope, "contract")


if __name__ == "__main__":
    unittest.main()
