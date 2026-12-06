import math
import os
from pricing_models import PricingModels
from logger import get_logger

logger = get_logger("SignalGenerator")

class SignalGenerator:
    TICKER_SPREAD_LIMITS = {
        # Tier 1 (Liquid Index/Macro ETFs & Active Large-Caps): Max 8% - 10% spread
        "IWM": 0.08, "TLT": 0.08, "SLV": 0.10, "GDX": 0.10, "IBIT": 0.10,
        "INTC": 0.10, "NVDA": 0.10, "ORCL": 0.10, "XOM": 0.10, "OXY": 0.10, "UBER": 0.10, "SOFI": 0.10,
        # Legacy / Benchmark Mega-Caps
        "SPY": 0.08, "QQQ": 0.08, "AAPL": 0.10, "MSFT": 0.10, "AMZN": 0.10, "META": 0.10,
        # Tier 2 (High-Beta Liquid Large-Caps): Max 10% - 12% spread
        "TSLA": 0.12, "AMD": 0.12, "MU": 0.12, "SMCI": 0.12,
        # Legacy / Small-Cap fallback cap (never exceed 12% when stop-loss is 25%)
        "OKLO": 0.12, "QBTS": 0.12, "ONDS": 0.12, "UMAC": 0.12
    }

    def __init__(self, logger=None):
        self.logger = logger
        try:
            self.rsi_max = float(os.getenv("RSI_MAX_VETO", "70.0"))
        except ValueError:
            self.rsi_max = 70.0

        try:
            self.rsi_min = float(os.getenv("RSI_MIN_VETO", "45.0"))
        except ValueError:
            self.rsi_min = 45.0
            
        try:
            self.macd_min = float(os.getenv("MACD_MIN_VETO", "0.0"))
        except ValueError:
            self.macd_min = 0.0

    def generate_signal(self, ticker, option_symbol, S, K, T, market_price, bid, ask, r, sigma, vol_min=0.1, vol_max=0.5, macro_ok=True, vix_ok=True, quiver_signal='Neutral', rsi=50.0, macd_hist=0.0, options_age_seconds=0.0, sma_200=None, realized_vol=None, sma_20=None, today_open=None, options_source=None, option_type='call', days_to_earnings=None, earnings_known=True, planned_hold_days=None, days_to_macro_event=None, macro_event_label=None, atr=None, q=0.0, rsi_2=None):
        """
        Receives normalized data inputs, processes pricing, checks liquidity, 
        evaluates Vega/IV Rank limits, and computes entry signals using statistical RV-vs-IV edge.
        Supports both bullish ('call') and bearish ('put') options.
        """
        opt_type = str(option_type).lower() if option_type else "call"
        if opt_type not in ("call", "put"):
            opt_type = "call"

        def veto(reason, fv=None, d=None, t=None):
            logger.info(f"[{option_symbol}] VETO: {reason}")
            if self.logger:
                self.logger.log_evaluation(ticker, option_symbol, market_price, fv, d, t, "VETO", reason)
            return {
                "action": "VETO",
                "reason": reason,
                "fair_value": fv,
                "delta": d,
                "gamma": None,
                "theta": t,
                "size_modifier": 0.0
            }

        if not macro_ok and opt_type == "call":
            return veto("Bad Macro Weather (Global Sell-off detected)")
        if not vix_ok:
            return veto("VIX Panic Alert (VIX > 30)")
        if T <= 0:
            return veto("Option already expired")
        if not S or S <= 0:
            return veto("Invalid underlying stock price")
        if not market_price or market_price <= 0:
            return veto("Invalid or zero option market price")
        block_yf = os.getenv("BLOCK_DELAYED_YFINANCE_ENTRIES", "True").lower() == "true"
        if block_yf and options_source == "yfinance":
            return veto("Delayed option chain source (yfinance fallback is 15m delayed; live/paper BUY blocked)")
        block_indicative = os.getenv("BLOCK_INDICATIVE_OPTIONS_ENTRIES", "True").lower() == "true"
        if block_indicative and options_source == "alpaca_indicative":
            return veto("Indicative option chain source (Alpaca indicative feed is derived, not NBBO; live/paper BUY blocked)")
        max_options_age = float(os.getenv("MAX_OPTIONS_AGE_SECONDS", "30.0"))
        if options_age_seconds > max_options_age:
            return veto(f"Stale option data ({options_age_seconds:.1f}s > {max_options_age:.1f}s limit)")

        # Event gate: no earnings between entry and the planned exit (expiry - MIN_DAYS_TO_EXPIRY), and no new
        # entries right before scheduled macro events for macro-sensitive tickers.
        if os.getenv("EARNINGS_GATE_ENABLED", "True").lower() == "true":
            try:
                earnings_buffer = int(os.getenv("EARNINGS_BUFFER_DAYS", "2"))
            except ValueError:
                earnings_buffer = 2
            hold_days = planned_hold_days if planned_hold_days is not None else max(0, int(T * 365.0))
            if days_to_earnings is not None and 0 <= days_to_earnings <= hold_days + earnings_buffer:
                return veto(f"Earnings inside holding window (earnings in {days_to_earnings}d, planned hold {hold_days}d + {earnings_buffer}d buffer)")
            if not earnings_known and os.getenv("EARNINGS_UNKNOWN_POLICY", "allow").lower() == "block":
                return veto("Earnings date unknown (EARNINGS_UNKNOWN_POLICY=block)")
        try:
            macro_blackout = int(os.getenv("MACRO_EVENT_BLACKOUT_DAYS", "1"))
        except ValueError:
            macro_blackout = 1
        if days_to_macro_event is not None and 0 <= days_to_macro_event <= macro_blackout:
            return veto(f"Macro event blackout ({macro_event_label or 'event'} in {days_to_macro_event}d)")

        # 1. Dynamic Liquidity & Quote Integrity Check
        try:
            bid_val = float(bid) if bid is not None else float('nan')
            ask_val = float(ask) if ask is not None else float('nan')
        except (ValueError, TypeError):
            return veto(f"Non-numeric bid/ask quotes (Bid: {bid}, Ask: {ask})")

        if not (math.isfinite(bid_val) and math.isfinite(ask_val)):
            return veto(f"Non-finite bid/ask quotes (Bid: {bid}, Ask: {ask})")

        if bid_val < 0.02:
            return veto(f"Bid price too low (Bid: {bid_val:.2f}, Min: 0.02)")

        if ask_val <= 0.0:
            return veto(f"Invalid non-positive ask price (Ask: {ask_val:.2f})")

        if bid_val > ask_val:
            return veto(f"Crossed market quotes (Bid: {bid_val:.2f} > Ask: {ask_val:.2f})")

        mid_price = (ask_val + bid_val) / 2.0
        spread_pct = (ask_val - bid_val) / mid_price

        # Look up ticker limit (default to 10%)
        max_allowed_spread = self.TICKER_SPREAD_LIMITS.get(ticker, 0.10)
        if spread_pct > max_allowed_spread:
            return veto(f"Illiquid option spread (Spread: {spread_pct*100:.1f}%, Limit: {max_allowed_spread*100:.1f}%)")

        # 2. Volatility Check (Proxy IV Rank)
        if vol_max > vol_min:
            iv_rank = (sigma - vol_min) / (vol_max - vol_min) * 100.0
        else:
            iv_rank = 50.0
        iv_rank = max(0.0, min(100.0, iv_rank))

        # Vega / IV Rank check: Avoid buying when IV is extremely inflated (risk of Vol crush)
        if iv_rank > 75.0:
            return veto(f"IV Rank too high (IV Rank: {iv_rank:.1f}%)")

        # 3. Directional SMA & Intraday Trend Vetoes
        entry_mode = os.getenv("ENTRY_SIGNAL_MODE", "momentum").strip().lower() or "momentum"
        sma_veto_enabled = os.getenv("BEARISH_SMA_VETO_ENABLED", "True").lower() == "true"
        intraday_veto_enabled = os.getenv("INTRADAY_TREND_VETO_ENABLED", "True").lower() == "true"

        if entry_mode == "rsi2_pullback":
            try:
                hysteresis_pct = float(os.getenv("BEARISH_SMA_HYSTERESIS_PCT", "0.01"))
            except ValueError:
                hysteresis_pct = 0.01
            sma200_valid = (
                isinstance(sma_200, (int, float)) and not isinstance(sma_200, bool)
                and math.isfinite(sma_200) and sma_200 > 0 and S is not None
            )
            rsi2_valid = (
                isinstance(rsi_2, (int, float)) and not isinstance(rsi_2, bool)
                and math.isfinite(rsi_2)
            )
            if not sma200_valid:
                return veto("RSI(2) pullback requires valid 200-day SMA")
            if not rsi2_valid:
                return veto("RSI(2) pullback requires finite RSI(2)")
            rsi2_val = float(rsi_2)
            if opt_type == "call":
                sma_floor = sma_200 * (1.0 - hysteresis_pct)
                if S < sma_floor:
                    return veto(f"Bearish Regime for RSI(2) Call (Stock {S:.2f} < 200-SMA floor {sma_floor:.2f})")
                if rsi2_val >= 10.0:
                    return veto(f"RSI(2) pullback not oversold (RSI2: {rsi2_val:.2f}, Req: < 10.0)")
            else:
                sma_ceiling = sma_200 * (1.0 + hysteresis_pct)
                if S > sma_ceiling:
                    return veto(f"Bullish Regime for RSI(2) Put (Stock {S:.2f} > 200-SMA ceiling {sma_ceiling:.2f})")
                if rsi2_val <= 90.0:
                    return veto(f"RSI(2) rally not overbought for Put (RSI2: {rsi2_val:.2f}, Req: > 90.0)")
        elif opt_type == "call":
            if sma_veto_enabled and isinstance(sma_200, (int, float)) and not isinstance(sma_200, bool) and math.isfinite(sma_200) and sma_200 > 0 and S is not None:
                try:
                    hysteresis_pct = float(os.getenv("BEARISH_SMA_HYSTERESIS_PCT", "0.01"))
                except ValueError:
                    hysteresis_pct = 0.01
                sma_veto_threshold = sma_200 * (1.0 - hysteresis_pct)
                if S < sma_veto_threshold:
                    return veto(f"Bearish Regime (Stock price {S:.2f} is below 200-day SMA {sma_200:.2f} minus {hysteresis_pct*100:.1f}% buffer [{sma_veto_threshold:.2f}])")

            if sma_veto_enabled and isinstance(sma_20, (int, float)) and not isinstance(sma_20, bool) and math.isfinite(sma_20) and sma_20 > 0 and S is not None:
                if S < sma_20:
                    return veto(f"Short-Term Downtrend (Stock price {S:.2f} is below 20-day SMA {sma_20:.2f})")

            if intraday_veto_enabled and isinstance(today_open, (int, float)) and not isinstance(today_open, bool) and math.isfinite(today_open) and today_open > 0 and S is not None:
                if S < today_open * 0.998:
                    return veto(f"Intraday Downtrend (Stock price {S:.2f} is below session open {today_open:.2f})")
        else:
            # Bearish Put trend requirements: stock must be in a short-term downtrend (< 20-day SMA) and not rallying intraday
            put_sma200_filter = os.getenv("PUT_SMA200_REGIME_FILTER", "False").lower() in ("true", "1", "yes")
            if (put_sma200_filter and sma_veto_enabled and isinstance(sma_200, (int, float))
                    and not isinstance(sma_200, bool) and math.isfinite(sma_200) and sma_200 > 0 and S is not None):
                try:
                    hysteresis_pct = float(os.getenv("BEARISH_SMA_HYSTERESIS_PCT", "0.01"))
                except ValueError:
                    hysteresis_pct = 0.01
                put_sma_ceiling = sma_200 * (1.0 + hysteresis_pct)
                if S > put_sma_ceiling:
                    return veto(
                        f"Bullish Regime for Put (Stock price {S:.2f} is above 200-day SMA {sma_200:.2f} "
                        f"plus {hysteresis_pct*100:.1f}% buffer [{put_sma_ceiling:.2f}])"
                    )

            if sma_veto_enabled and isinstance(sma_20, (int, float)) and not isinstance(sma_20, bool) and math.isfinite(sma_20) and sma_20 > 0 and S is not None:
                if S > sma_20:
                    return veto(f"Bullish Short-Term Trend for Put (Stock price {S:.2f} is above 20-day SMA {sma_20:.2f})")

            if intraday_veto_enabled and isinstance(today_open, (int, float)) and not isinstance(today_open, bool) and math.isfinite(today_open) and today_open > 0 and S is not None:
                if S > today_open * 1.002:
                    return veto(f"Intraday Uptrend for Put (Stock price {S:.2f} is above session open {today_open:.2f})")

        # 3b. Chase guard (trader-entry style): skip entries when the underlying has already run more than
        #     CHASE_ATR_MULT x ATR(14) from today's open in the trade direction.
        try:
            chase_mult = float(os.getenv("CHASE_ATR_MULT", "0.75"))
        except ValueError:
            chase_mult = 0.75
        if (chase_mult > 0 and isinstance(atr, (int, float)) and not isinstance(atr, bool) and math.isfinite(atr) and atr > 0
                and isinstance(today_open, (int, float)) and not isinstance(today_open, bool)
                and math.isfinite(today_open) and today_open > 0 and S is not None):
            move = (S - today_open) if opt_type == "call" else (today_open - S)
            if move > chase_mult * atr:
                return veto(f"Chased entry (underlying moved {move / atr:.2f} ATR from open in trade direction, limit {chase_mult:.2f})")

        # 4. Mathematical Pricing & Greeks
        rv = realized_vol if realized_vol is not None and realized_vol > 0.01 else sigma
        try:
            base_edge = float(os.getenv("BASE_REQUIRED_EDGE_PCT", "0.02"))
        except ValueError:
            base_edge = 0.02
        try:
            iv_rv_max_ratio = float(os.getenv("IV_RV_MAX_RATIO", "1.15"))
        except ValueError:
            iv_rv_max_ratio = 1.15

        q_val = (
            float(q)
            if (isinstance(q, (int, float)) and not isinstance(q, bool) and math.isfinite(float(q)) and float(q) >= 0.0)
            else 0.0
        )
        include_jump = os.getenv("INCLUDE_MERTON_JUMP", "True").lower() in ("true", "1", "yes")

        models_mkt = PricingModels(S=S, K=K, T=T, r=r, sigma=sigma, q=q_val)
        delta, gamma, theta = models_mkt.calculate_greeks(option_type=opt_type, include_jump=include_jump)

        # Continuous Realized Volatility benchmark valuation (eliminates the discontinuous jump at sigma == rv;
        # the VRP ceiling up to rv * iv_rv_max_ratio is enforced separately by `iv_acceptable` below).
        benchmark_vol = rv
        models_rv = PricingModels(S=S, K=K, T=T, r=r, sigma=benchmark_vol, q=q_val)
        fair_value_rv = models_rv.ensemble_fair_value(option_type=opt_type, include_jump=include_jump)

        # 4. Guardrail: Greeks check (Require solid directional delta magnitude, avoiding far OTM lottery options)
        abs_delta = abs(delta)
        if abs_delta < 0.25:
            return veto(f"Delta too low ({abs_delta:.2f} < 0.25)", fair_value_rv, delta, theta)
        if abs_delta > 0.85:
            return veto(f"Delta too high ({abs_delta:.2f} > 0.85, deep ITM)", fair_value_rv, delta, theta)

        # Cliff-edge mitigation on Delta boundary
        size_modifier = 1.0
        if abs_delta < 0.35:
            size_modifier = 0.6 + 0.4 * ((abs_delta - 0.25) / 0.10)
            size_modifier = max(0.5, min(1.0, size_modifier))

        # 5. Statistical Edge Check: Compare executable ask price vs Realized Volatility fair value
        # Base edge (default 2%) + 25% of bid-ask spread, with VRP tolerance up to 1.15x RV
        required_edge_pct = base_edge + (spread_pct * 0.25)
        executable_entry_price = ask_val
        price_discount = executable_entry_price < (fair_value_rv * (1.0 - required_edge_pct))
        iv_acceptable = sigma <= (rv * iv_rv_max_ratio)
        is_undervalued = price_discount and iv_acceptable

        if not is_undervalued:
            return veto(
                f"Not undervalued vs Realized Vol (Executable Ask: ${executable_entry_price:.2f}, FV(RV): ${fair_value_rv:.2f}, "
                f"IV: {sigma*100:.1f}%, RV: {rv*100:.1f}%, Required Edge: {required_edge_pct*100:.1f}%)", 
                fair_value_rv, delta, theta
            )

        # 6. Alternative Data (Quiver Congressional Trades)
        days_to_expiry = T * 365.0
        if days_to_expiry >= 10.0:
            if opt_type == "call":
                if quiver_signal == 'Bearish':
                    return veto("Quiver Congressional data is Bearish", fair_value_rv, delta, theta)
                elif quiver_signal == 'Bullish':
                    size_modifier *= 1.15
            else:
                if quiver_signal == 'Bullish':
                    return veto("Quiver Congressional data is Bullish for Put", fair_value_rv, delta, theta)
                elif quiver_signal == 'Bearish':
                    size_modifier *= 1.15

        # 7. Technical Indicators (Directional confirmation — bypassed for mean-reversion pullback modes)
        if entry_mode != "rsi2_pullback":
            if opt_type == "call":
                if rsi is not None and rsi > self.rsi_max:
                    return veto(f"Overbought (RSI: {rsi:.2f}, Limit: {self.rsi_max:.1f})", fair_value_rv, delta, theta)
                if rsi is not None and rsi < self.rsi_min:
                    return veto(f"Weak RSI momentum (RSI: {rsi:.2f}, Min: {self.rsi_min:.1f})", fair_value_rv, delta, theta)
                if macd_hist is not None and macd_hist < self.macd_min:
                    return veto(f"Negative MACD momentum (Hist: {macd_hist:.4f}, Limit: {self.macd_min:.2f})", fair_value_rv, delta, theta)
            else:
                try:
                    put_rsi_min = float(os.getenv("PUT_RSI_MIN_VETO", "30.0"))
                except ValueError:
                    put_rsi_min = 30.0
                try:
                    put_rsi_max = float(os.getenv("PUT_RSI_MAX_VETO", "55.0"))
                except ValueError:
                    put_rsi_max = 55.0
                try:
                    put_macd_max = float(os.getenv("PUT_MACD_MAX_VETO", "0.0"))
                except ValueError:
                    put_macd_max = 0.0

                if rsi is not None and rsi < put_rsi_min:
                    return veto(f"Oversold for Put (RSI: {rsi:.2f}, Min: {put_rsi_min:.1f})", fair_value_rv, delta, theta)
                if rsi is not None and rsi > put_rsi_max:
                    return veto(f"Bullish RSI momentum for Put (RSI: {rsi:.2f}, Limit: {put_rsi_max:.1f})", fair_value_rv, delta, theta)
                if macd_hist is not None and macd_hist > put_macd_max:
                    return veto(f"Positive MACD momentum for Put (Hist: {macd_hist:.4f}, Limit: {put_macd_max:.2f})", fair_value_rv, delta, theta)

        logger.info(f"*** STRONG BUY SIGNAL GENERATED FOR {option_symbol} [{opt_type.upper()}] (IV: {sigma*100:.1f}% vs RV: {rv*100:.1f}%) ***")
        if self.logger:
            self.logger.log_evaluation(ticker, option_symbol, market_price, fair_value_rv, delta, theta, "BUY", "")
            
        return {
            "action": "BUY",
            "option_type": opt_type,
            "fair_value": fair_value_rv,
            "delta": delta,
            "gamma": gamma,
            "theta": theta,
            "size_modifier": size_modifier,
            "iv_rank": iv_rank,
            "required_edge_pct": required_edge_pct,
            "max_entry_price": fair_value_rv * (1.0 - required_edge_pct)
        }
