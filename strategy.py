try:
    import pandas_ta as ta
except ImportError:
    import pandas_ta_classic as ta
import pandas as pd
import yfinance as yf
import os
from signal_generator import SignalGenerator
from logger import get_logger

logger = get_logger("TradingStrategy")

class TradingStrategy:
    def __init__(self, data_fetcher, logger=None):
        self.data_fetcher = data_fetcher
        self.signal_generator = SignalGenerator(logger=logger)

    def calculate_technicals(self, ticker):
        """Retrieves cached RSI, MACD, and 52-week realized volatility range."""
        rsi, macd_hist, vol_min, vol_max = self.data_fetcher.get_cached_technicals(ticker)[:4]
        return rsi, macd_hist, vol_min, vol_max

    def evaluate_option(self, ticker, option_symbol, strike, expiration, market_price, bid, ask, options_age_seconds, risk_free_rate=None, implied_vol=0.3, option_type='call', now_et=None):
        """
        Fetches macro, technical, and alternative data, and routes it to the Signal Layer.
        Returns the signal dictionary: {"action": "BUY"|"VETO", "fair_value": ..., ...}
        """
        # 1. Fetch State
        macro_ok = self.data_fetcher.check_macro_weather()
        vix_ok = not self.data_fetcher.check_vix()  # check_vix returns True if > 30
        S = self.data_fetcher.fetch_stock_price(ticker)
        
        quiver_data = self.data_fetcher.get_quiver_congress_data(ticker)
        quiver_signal = 'Neutral'
        if quiver_data and isinstance(quiver_data, dict):
            quiver_signal = quiver_data.get('signal', 'Neutral')
            
        rsi, macd_hist, vol_min, vol_max = self.calculate_technicals(ticker)
        sma_200 = self.data_fetcher.get_cached_sma_200(ticker)
        sma_20 = self.data_fetcher.get_cached_sma_20(ticker) if hasattr(self.data_fetcher, 'get_cached_sma_20') else None
        today_open = self.data_fetcher.get_cached_today_open(ticker) if hasattr(self.data_fetcher, 'get_cached_today_open') else None
        options_source = self.data_fetcher.get_cached_options_source(ticker, expiration) if hasattr(self.data_fetcher, 'get_cached_options_source') else None
        
        # 2. Normalize Expiration (with intraday fractional time on expiration day)
        # Options expire at market close (4:00 PM Eastern = 16:00 ET)
        # now_et is only passed by the backtester (simulated clock); live trading uses the wall clock
        now_et = pd.Timestamp(now_et).tz_convert("America/New_York") if now_et is not None else pd.Timestamp.now(tz="America/New_York")
        exp_dt = pd.to_datetime(expiration)
        if exp_dt.tzinfo is None:
            exp_close = exp_dt.tz_localize("America/New_York").replace(hour=16, minute=0, second=0, microsecond=0)
        else:
            exp_close = exp_dt.tz_convert("America/New_York").replace(hour=16, minute=0, second=0, microsecond=0)

        remaining_seconds = (exp_close - now_et).total_seconds()
        if remaining_seconds <= 0:
            T = 0.0
        else:
            T = max(0.0001, remaining_seconds / (365.0 * 86400.0))
        
        r_rate = risk_free_rate if risk_free_rate is not None else float(os.getenv("RISK_FREE_RATE", "0.04"))
        
        realized_vol = self.data_fetcher.get_cached_realized_vol(ticker)

        # Event context: earnings inside the planned holding window, upcoming macro events, and ATR
        try:
            min_dte = int(os.getenv("MIN_DAYS_TO_EXPIRY", "15"))
        except ValueError:
            min_dte = 15
        days_to_expiry = (exp_close.date() - now_et.date()).days
        planned_hold_days = max(0, days_to_expiry - min_dte)
        days_to_earnings, earnings_known = None, True
        if hasattr(self.data_fetcher, "get_next_earnings_date"):
            try:
                earnings_date, earnings_known = self.data_fetcher.get_next_earnings_date(ticker)
                if earnings_date is not None:
                    days_to_earnings = (earnings_date - now_et.date()).days
            except Exception as e:
                logger.warning(f"[EARNINGS] Lookup failed for {ticker}: {e}")
                earnings_known = False
        days_to_macro_event, macro_event_label = None, None
        if hasattr(self.data_fetcher, "get_next_macro_event"):
            try:
                days_to_macro_event, macro_event_label = self.data_fetcher.get_next_macro_event(ticker, now_et.date())
            except Exception as e:
                logger.warning(f"[EVENTS] Macro calendar lookup failed for {ticker}: {e}")
        atr = self.data_fetcher.get_cached_atr(ticker) if hasattr(self.data_fetcher, "get_cached_atr") else None
        raw_q = self.data_fetcher.get_cached_dividend_yield(ticker) if hasattr(self.data_fetcher, "get_cached_dividend_yield") else 0.0
        div_q = float(raw_q) if isinstance(raw_q, (int, float)) and not isinstance(raw_q, bool) else 0.0
        entry_mode = os.getenv("ENTRY_SIGNAL_MODE", "momentum").strip().lower() or "momentum"

        # 3. Route to Signal Layer
        sig_kwargs = dict(
            ticker=ticker,
            option_symbol=option_symbol,
            S=S,
            K=strike,
            T=T,
            market_price=market_price,
            bid=bid,
            ask=ask,
            r=r_rate,
            sigma=implied_vol,
            realized_vol=realized_vol,
            vol_min=vol_min,
            vol_max=vol_max,
            macro_ok=macro_ok,
            vix_ok=vix_ok,
            quiver_signal=quiver_signal,
            rsi=rsi,
            macd_hist=macd_hist,
            options_age_seconds=options_age_seconds,
            sma_200=sma_200,
            sma_20=sma_20,
            today_open=today_open,
            options_source=options_source,
            option_type=option_type,
            days_to_earnings=days_to_earnings,
            earnings_known=earnings_known,
            planned_hold_days=planned_hold_days,
            days_to_macro_event=days_to_macro_event,
            macro_event_label=macro_event_label,
            atr=atr,
            q=div_q
        )
        if entry_mode != "momentum":
            sig_kwargs["rsi_2"] = (
                self.data_fetcher.get_cached_rsi_2(ticker)
                if hasattr(self.data_fetcher, "get_cached_rsi_2") else None
            )
        signal = self.signal_generator.generate_signal(**sig_kwargs)
        
        return signal
