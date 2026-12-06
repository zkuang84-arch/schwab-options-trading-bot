import math
import os
from logger import get_logger

logger = get_logger("ExitManager")

class ExitManager:
    def __init__(self):
        # Load exit thresholds from env
        try:
            self.take_profit_pct = float(os.getenv("TAKE_PROFIT_PCT", "0.40"))
            self.stop_loss_pct = abs(float(os.getenv("STOP_LOSS_PCT", "-0.25"))) # force positive loss threshold
            self.min_days_to_expiry = int(os.getenv("MIN_DAYS_TO_EXPIRY", "15"))
            self.max_adverse_delta_drift = float(os.getenv("MAX_ADVERSE_DELTA_DRIFT", "0.20"))
            self.portfolio_panic_vix = float(os.getenv("PORTFOLIO_PANIC_VIX", "30.0"))
            self.trailing_breakeven_trigger_pct = float(os.getenv("TRAILING_BREAKEVEN_TRIGGER_PCT", "0.15"))
            self.trailing_activation_pct = float(os.getenv("TRAILING_ACTIVATION_PCT", "0.25"))
            self.trailing_stop_pct = float(os.getenv("TRAILING_STOP_PCT", "0.10"))
            if not 0.0 <= self.trailing_breakeven_trigger_pct < self.trailing_activation_pct < 1.0:
                raise ValueError("Trailing stop thresholds must satisfy 0 <= breakeven < activation < 1")
            if not 0.0 < self.trailing_stop_pct < 1.0:
                raise ValueError("Trailing stop distance must be between 0 and 1")
        except ValueError:
            logger.warning("Invalid Exit thresholds in .env. Using defaults.")
            self.take_profit_pct = 0.40
            self.stop_loss_pct = 0.25
            self.min_days_to_expiry = 15
            self.max_adverse_delta_drift = 0.20
            self.portfolio_panic_vix = 30.0
            self.trailing_breakeven_trigger_pct = 0.15
            self.trailing_activation_pct = 0.25
            self.trailing_stop_pct = 0.10
        self.peak_bid_by_symbol = {}

    def forget_position(self, symbol):
        self.peak_bid_by_symbol.pop(symbol, None)

    def evaluate_exit(self, symbol, entry_price, entry_delta, entry_theta, current_mid, current_bid, current_ask, current_delta, current_theta, days_to_expiry, vix, macro_ok, rsi, macd_hist, plan=None, atr=None):
        """
        Evaluates dynamic exit triggers with robust noise buffering.
        `plan` (optional) is the per-trade exit plan frozen at entry (see TradeLogger.get_trade_plan); its values
        override the current .env thresholds so configuration changes never silently alter open trades.
        Returns a dictionary: {"action": "SELL", "reason": "...", "exit_type": "..."} or None.
        """
        # Guard against missing or non-positive entry/mid prices to prevent false stops on data drops
        if entry_price is None or not math.isfinite(float(entry_price)) or entry_price <= 0.0:
            logger.warning(f"[{symbol}] Invalid entry_price: {entry_price}. Skipping exit evaluation.")
            return None
        if current_mid is None or not math.isfinite(float(current_mid)) or current_mid <= 0.0:
            logger.warning(f"[{symbol}] Invalid or missing current_mid: {current_mid}. Skipping exit evaluation.")
            return None
        if any(quote is not None and not math.isfinite(float(quote)) for quote in (current_bid, current_ask)):
            logger.warning(f"[{symbol}] Non-finite bid/ask ({current_bid}/{current_ask}). Skipping exit evaluation.")
            return None
        if current_bid is not None and current_ask is not None:
            if current_bid < 0 or current_ask < 0:
                logger.warning(f"[{symbol}] Negative bid/ask ({current_bid}/{current_ask}). Skipping exit evaluation.")
                return None
            if current_ask > 0 and current_bid > current_ask:
                logger.warning(f"[{symbol}] Crossed market (bid {current_bid} > ask {current_ask}). Skipping exit evaluation.")
                return None

        tp_target = self.take_profit_pct
        sl_target = self.stop_loss_pct
        breakeven_trigger = self.trailing_breakeven_trigger_pct
        trailing_activation = self.trailing_activation_pct
        trailing_stop_pct = self.trailing_stop_pct
        min_days_to_expiry = self.min_days_to_expiry
        if isinstance(plan, dict):
            def _plan_value(key, current, cast=float):
                value = plan.get(key)
                try:
                    value = cast(value)
                except (TypeError, ValueError):
                    return current
                return value if math.isfinite(float(value)) and float(value) >= 0 else current
            tp_target = _plan_value("take_profit_pct", tp_target)
            sl_target = abs(_plan_value("stop_loss_pct", sl_target))
            breakeven_trigger = _plan_value("trailing_breakeven_trigger_pct", breakeven_trigger)
            trailing_activation = _plan_value("trailing_activation_pct", trailing_activation)
            trailing_stop_pct = _plan_value("trailing_stop_pct", trailing_stop_pct)
            min_days_to_expiry = _plan_value("min_days_to_expiry", min_days_to_expiry, int)

        is_put = isinstance(symbol, str) and len(symbol) >= 9 and symbol[-9].upper() == 'P'
        put_panic_on_bad_macro = os.getenv("PUT_PANIC_ON_BAD_MACRO", "True").lower() in ("true", "1", "yes")

        is_panic = False
        panic_reason = ""
        if vix is not None and vix >= self.portfolio_panic_vix:
            is_panic = True
            panic_reason = f"VIX panic ({vix:.2f} >= {self.portfolio_panic_vix})"
        if not macro_ok and (not is_put or put_panic_on_bad_macro):
            is_panic = True
            panic_reason = "Macro weather is bad"

        if is_panic:
            # Under high market stress, take profits earlier while keeping the stop unchanged, but never below
            # MIN_REWARD_RISK x the stop distance (a 20% target against a 25% stop would be a 0.8R trade).
            try:
                min_reward_risk = max(0.0, float(os.getenv("MIN_REWARD_RISK", "1.0")))
            except ValueError:
                min_reward_risk = 1.0
            tp_target = min(tp_target, max(0.20, sl_target * min_reward_risk))
            logger.info(f"[{symbol}] Portfolio Panic active ({panic_reason}). Adjusting TP target to {tp_target*100:.0f}%.")

        # Selling executes at the bid; never use midpoint to claim an executable exit.
        liquidation_price = float(current_bid) if current_bid is not None and float(current_bid) >= 0.0 else None

        if liquidation_price is not None:
            peak_bid = max(self.peak_bid_by_symbol.get(symbol, liquidation_price), liquidation_price)
            self.peak_bid_by_symbol[symbol] = peak_bid

            if peak_bid >= entry_price * (1 + trailing_activation):
                trailing_stop = max(
                    entry_price,
                    peak_bid * (1 - trailing_stop_pct)
                )
                if liquidation_price <= trailing_stop:
                    reason = (
                        f"Trailing stop reached (Bid: ${liquidation_price:.2f} <= "
                        f"Stop: ${trailing_stop:.2f}; peak bid ${peak_bid:.2f})"
                    )
                    return {"action": "SELL", "reason": reason, "exit_type": "TRAILING_STOP"}
            elif peak_bid >= entry_price * (1 + breakeven_trigger) and liquidation_price <= entry_price:
                reason = f"Breakeven stop reached (Bid: ${liquidation_price:.2f} <= Entry: ${entry_price:.2f})"
                return {"action": "SELL", "reason": reason, "exit_type": "TRAILING_STOP"}

        # 1. Profit Target Check against executable liquidation value
        if liquidation_price is not None and liquidation_price >= entry_price * (1 + tp_target):
            reason = f"Profit target reached (Bid: ${liquidation_price:.2f} >= Entry: ${entry_price:.2f} * {1 + tp_target:.2f})"
            if days_to_expiry <= min_days_to_expiry:
                # Inside the time-exit window the position must close: report it as the urgent TIME_DECAY exit so
                # it escalates, instead of a non-urgent profit target that is cancelled and retried forever.
                return {"action": "SELL", "reason": f"Time decay threshold reached with profit (Days left: {days_to_expiry} <= Limit: {min_days_to_expiry}; {reason})", "exit_type": "TIME_DECAY"}
            return {"action": "SELL", "reason": reason, "exit_type": "PROFIT_TARGET"}

        # 2. Stop Loss Check (Evaluated against actual executable bid to prevent overshooting max drawdown)
        if liquidation_price is not None and liquidation_price <= entry_price * (1 - sl_target):
            reason = f"Stop loss reached (Liquidation Price: ${liquidation_price:.2f} <= Entry: ${entry_price:.2f} * {1 - sl_target:.2f})"
            return {"action": "SELL", "reason": reason, "exit_type": "STOP_LOSS"}

        # 3. Time Decay Cliff Check (Exit before rapid terminal theta acceleration at < 15 DTE)
        if days_to_expiry <= min_days_to_expiry:
            reason = f"Time decay threshold reached (Days left: {days_to_expiry} <= Limit: {min_days_to_expiry})"
            return {"action": "SELL", "reason": reason, "exit_type": "TIME_DECAY"}

        # 4. Adverse Greek Drift Check (severe |delta| collapse indicates directional thesis invalidated)
        if entry_delta is not None and current_delta is not None:
            delta_drift = (abs(entry_delta) - abs(current_delta)) if is_put else (entry_delta - current_delta)
            if delta_drift >= self.max_adverse_delta_drift and liquidation_price is not None and liquidation_price < entry_price:
                reason = f"Adverse Delta drift (Entry Delta: {entry_delta:.4f} -> Current Delta: {current_delta:.4f}, Drift: {delta_drift:.4f} >= {self.max_adverse_delta_drift})"
                return {"action": "SELL", "reason": reason, "exit_type": "DELTA_DRIFT"}

        # 5. Technical Overbought/Oversold Profit-Taking Check
        if is_put:
            if rsi is not None and rsi < 28.0 and current_delta is not None and abs(current_delta) >= 0.70 and liquidation_price is not None and liquidation_price > entry_price:
                reason = f"Technical oversold profit taking (RSI: {rsi:.2f} < 28 and |Delta|: {abs(current_delta):.2f} >= 0.70)"
                return {"action": "SELL", "reason": reason, "exit_type": "TECHNICAL_OVERBOUGHT"}
        else:
            if rsi is not None and rsi > 72.0 and current_delta is not None and current_delta >= 0.70 and liquidation_price is not None and liquidation_price > entry_price:
                reason = f"Technical overbought profit taking (RSI: {rsi:.2f} > 72 and Delta: {current_delta:.2f} >= 0.70)"
                return {"action": "SELL", "reason": reason, "exit_type": "TECHNICAL_OVERBOUGHT"}

        # 6. Technical Momentum Reversal Check
        macd_atr_norm = os.getenv("MACD_EXIT_ATR_NORM", "False").lower() in ("true", "1", "yes")
        if (macd_atr_norm and isinstance(atr, (int, float)) and not isinstance(atr, bool)
                and math.isfinite(float(atr)) and float(atr) > 0.0):
            try:
                atr_mult = max(0.0, float(os.getenv("MACD_EXIT_ATR_THRESHOLD", "0.05")))
            except ValueError:
                atr_mult = 0.05
            macd_limit = atr_mult * float(atr)
        else:
            macd_limit = 0.10

        if is_put:
            if macd_hist is not None and macd_hist > macd_limit and liquidation_price is not None and liquidation_price <= (entry_price * 0.90):
                reason = f"Technical momentum reversal exit (MACD Hist: {macd_hist:.4f} and position down >= 10% [Price: ${liquidation_price:.2f}])"
                return {"action": "SELL", "reason": reason, "exit_type": "MOMENTUM_REVERSAL"}
        else:
            if macd_hist is not None and macd_hist < -macd_limit and liquidation_price is not None and liquidation_price <= (entry_price * 0.90):
                reason = f"Technical momentum reversal exit (MACD Hist: {macd_hist:.4f} and position down >= 10% [Price: ${liquidation_price:.2f}])"
                return {"action": "SELL", "reason": reason, "exit_type": "MOMENTUM_REVERSAL"}

        return None
