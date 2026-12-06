#!/usr/bin/env python
"""
options_backtester.py - replays the LIVE AI Investment options strategy on real historical option prices.

What is shared with the live bot (no re-implementation of rules):
  * scanner_rules.choose_option_side / rank_option_candidates  (strike selection, as in main.on_quote)
  * TradingStrategy.evaluate_option -> SignalGenerator          (every entry veto, pricing and edge check)
  * DataFetcher.update_technicals_cache                         (RSI/MACD/SMA/RV/ATR on completed daily bars)
  * DataFetcher.get_next_macro_event / event_calendar.json      (macro blackout)
  * Executor.calculate_position_size / execute_trade            (risk sizing and every portfolio cap, against a
                                                                 simulated broker)
  * ExitManager.evaluate_exit                                   (all exit rules)

Data (cached under backtest_cache/):
  * Option contracts (incl. expired) and HOURLY option trade bars from Alpaca (available since Feb 2024).
  * Underlying hourly bars (raw, Alpaca) for the price at each decision; daily bars, splits, VIX, N225/FTSE and
    earnings dates from yfinance (same source the live technicals use).

Known approximations (reported in every run):
  * Alpaca has no historical option QUOTES, so bid/ask = hourly trade price x (1 -/+ half_spread).
  * Implied vol is solved with European Black-Scholes from the hourly close (live uses provider IV / BS2002).
  * Decisions happen at hourly bar closes (10:00-15:00 ET); live evaluates every few seconds.
  * Exits are checked per hourly bar, stop-first: bar low (stops), then bar high (targets), then close.
    Fills: entries at the modeled ask (or mid), exits at the modeled bid. Entry fills are assumed (live
    per-contract-day fill rate was ~75%; see --fill-prob).
  * VIX uses the prior close; macro weather uses the N225 same-day and FTSE prior-day change (no look-ahead).

Usage:
    python options_backtester.py --download-only                 # fetch + cache data
    python options_backtester.py                                 # full run with backtest_profile.env
    python options_backtester.py --half-spread 0.02 --tickers NVDA,IWM --start 2025-01-01
    python options_backtester.py --sensitivity                   # half-spread 1% / 3% / 5%
"""
import argparse
import datetime as dt
import json
import logging
import math
import os
import pickle
import random
import sys
import time
import types
import uuid
import zoneinfo
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

NY = zoneinfo.ZoneInfo("America/New_York")
CACHE_DIR = os.path.join(HERE, "backtest_cache")
RESULTS_DIR = os.path.join(HERE, "backtest_results")
DEFAULT_TICKERS = ["IWM", "SLV", "GDX", "TLT", "IBIT", "INTC", "NVDA", "ORCL", "XOM", "OXY", "UBER", "SOFI"]
SESSION_BAR_STARTS = (9, 10, 11, 12, 13, 14, 15)   # ET start hour of hourly bars that contain regular-session trades
DECISION_BAR_STARTS = (9, 10, 11, 12, 13, 14)     # entries evaluated at the close of these bars (10:00 ... 15:00 ET)
DEFENSIVE_EXITS = {"STOP_LOSS", "MOMENTUM_REVERSAL", "DELTA_DRIFT"}
# Settings read only by the portfolio phase (exits, sizing, caps); changing them reuses the cached signal scan
PORTFOLIO_ONLY_KEYS = frozenset({
    "TAKE_PROFIT_PCT", "STOP_LOSS_PCT", "TRAILING_BREAKEVEN_TRIGGER_PCT", "TRAILING_ACTIVATION_PCT", "TRAILING_STOP_PCT",
    "MAX_ADVERSE_DELTA_DRIFT", "PORTFOLIO_PANIC_VIX", "MIN_REWARD_RISK", "SIZING_MODE", "STRESS_LOSS_PCT",
    "MAX_RISK_PER_TRADE_PCT", "MAX_NOTIONAL_PER_TRADE_PCT", "MIN_ONE_CONTRACT_MAX_RISK_MULT", "MAX_TOTAL_PREMIUM_PCT",
    "MAX_DAILY_COMMITTED_RISK_PCT", "KELLY_WIN_RATE", "KELLY_AVG_WIN", "KELLY_AVG_LOSS", "KELLY_MAX_CAP",
    "MAX_OPEN_POSITIONS", "MAX_POSITIONS_PER_TICKER", "MAX_DAILY_LOSS_PCT", "MAX_TICKER_EXPOSURE_PCT",
    "STOP_LOSS_COOLDOWN_SECONDS", "MAX_ENTRY_ORDERS_PER_TICKER_PER_DAY",
    "PUT_PANIC_ON_BAD_MACRO", "MACD_EXIT_ATR_NORM", "MACD_EXIT_ATR_THRESHOLD",
})

SCAN_CODE_FILES = (
    "data_fetcher.py",
    "pricing_models.py",
    "signal_generator.py",
    "scanner_rules.py",
    "strategy.py",
)


def compute_scan_code_fingerprint():
    import hashlib
    h = hashlib.sha1()
    for fname in SCAN_CODE_FILES:
        fpath = os.path.join(HERE, fname)
        h.update(fname.encode("utf-8"))
        if os.path.exists(fpath):
            with open(fpath, "rb") as fh:
                h.update(fh.read())
    return h.hexdigest()[:12]


# ----------------------------------------------------------------------------------------------------------------
# Setup helpers
# ----------------------------------------------------------------------------------------------------------------
def configure_quiet_logging(level=logging.WARNING):
    """Console-only logging; prevents logger.setup_logging() from attaching the bot's trading_bot.log file."""
    root = logging.getLogger()
    if not root.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("[%(levelname)s] [%(name)s] %(message)s"))
        root.addHandler(handler)
    root.setLevel(level)
    for name in ("SignalGenerator", "TradingStrategy", "DataFetcher", "Executor", "ExitManager", "yfinance", "urllib3"):
        logging.getLogger(name).setLevel(logging.ERROR)


def load_env_file(path, override=True):
    """Minimal KEY=VALUE loader (comments and blank lines ignored)."""
    loaded = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key, value = key.strip(), value.strip()
            if override or key not in os.environ:
                os.environ[key] = value
            loaded[key] = value
    return loaded


# ----------------------------------------------------------------------------------------------------------------
# Fast Black-Scholes helpers (used for chain IV / candidate delta and exit-time delta)
# ----------------------------------------------------------------------------------------------------------------
def _norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_price(S, K, T, r, sigma, is_call):
    if T <= 0 or sigma <= 0:
        return max(0.0, S - K) if is_call else max(0.0, K - S)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if is_call:
        return S * _norm_cdf(d1) - K * math.exp(-r * T) * _norm_cdf(d2)
    return K * math.exp(-r * T) * _norm_cdf(-d2) - S * _norm_cdf(-d1)


def bs_delta(S, K, T, r, sigma, is_call):
    if T <= 0 or sigma <= 0:
        return (1.0 if S > K else 0.0) if is_call else (-1.0 if S < K else 0.0)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    return _norm_cdf(d1) if is_call else _norm_cdf(d1) - 1.0


def implied_vol(price, S, K, T, r, is_call, lo=0.01, hi=4.0):
    """Bisection on Black-Scholes; None if the price is outside the no-arbitrage range."""
    if price is None or not math.isfinite(price) or price <= 0 or S <= 0 or K <= 0 or T <= 0:
        return None
    if price <= bs_price(S, K, T, r, lo, is_call) or price >= bs_price(S, K, T, r, hi, is_call):
        return None
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if bs_price(S, K, T, r, mid, is_call) < price:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-5:
            break
    return 0.5 * (lo + hi)


def model_quote(price, half_spread):
    """Modeled bid/ask around an hourly trade price (Alpaca has no historical option quotes)."""
    bid = max(0.01, round(price * (1.0 - half_spread), 2))
    ask = max(bid + 0.01, round(price * (1.0 + half_spread), 2))
    return bid, ask


def standard_expirations(expirations):
    """
    Friday expirations (Thursday when the Friday is a holiday). Daily Mon/Wed expiries are listed only ~2 weeks
    ahead, so treating them as available 20+ days earlier would be look-ahead; Friday weeklies/monthlies are
    listed well beyond the target horizon.
    """
    exps = sorted(set(expirations))
    fridays = {e for e in exps if e.weekday() == 4}
    out = set(fridays)
    for e in exps:
        if e.weekday() == 3 and (e + dt.timedelta(days=1)) not in fridays:
            out.add(e)
    return sorted(out)


def target_expiration(day, expirations, target_days):
    """Same rule as DataFetcher._find_target_expiration: future expiry closest to day + OPTION_TARGET_DAYS."""
    future = sorted(e for e in expirations if e > day)
    if not future:
        return None
    target = day + dt.timedelta(days=target_days)
    return min(future, key=lambda e: abs((e - target).days))


def split_factor(day, splits):
    """Multiplier from split-adjusted prices to the raw prices traded on `day` (product of later splits)."""
    factor = 1.0
    for split_day, ratio in splits:
        if split_day > day and ratio and ratio > 0:
            factor *= ratio
    return factor


def occ_symbol(ticker, expiration, option_type, strike):
    return f"{ticker}{expiration.strftime('%y%m%d')}{'C' if option_type == 'call' else 'P'}{int(round(strike * 1000)):08d}"


# ----------------------------------------------------------------------------------------------------------------
# Data store (network + disk cache)
# ----------------------------------------------------------------------------------------------------------------
class DataStore:
    def __init__(self, start, end, cache_dir=CACHE_DIR, refresh=False):
        self.start = start
        self.end = end
        self.cache_dir = cache_dir
        self.refresh = refresh
        os.makedirs(cache_dir, exist_ok=True)
        self._trading_client = None
        self._option_client = None
        self._stock_client = None

    # -- cache plumbing --
    @property
    def range_tag(self):
        """Range-dependent cache files carry the date range so a short run never satisfies a longer one."""
        return f"{self.start.isoformat()}_{self.end.isoformat()}"

    def _path(self, *parts):
        path = os.path.join(self.cache_dir, *parts)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        return path

    def _cached(self, path, builder):
        if not self.refresh and os.path.exists(path):
            with open(path, "rb") as fh:
                return pickle.load(fh)
        value = builder()
        with open(path, "wb") as fh:
            pickle.dump(value, fh)
        return value

    # -- clients --
    def _alpaca_keys(self):
        key, secret = os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY")
        if not key or not secret or "your_" in key.lower():
            raise RuntimeError("ALPACA_API_KEY / ALPACA_SECRET_KEY are required to download data (not needed for cached runs).")
        return key, secret

    def trading_client(self):
        if self._trading_client is None:
            from alpaca.trading.client import TradingClient
            self._trading_client = TradingClient(*self._alpaca_keys(), paper=True)
        return self._trading_client

    def option_client(self):
        if self._option_client is None:
            from alpaca.data.historical.option import OptionHistoricalDataClient
            self._option_client = OptionHistoricalDataClient(*self._alpaca_keys())
        return self._option_client

    def stock_client(self):
        if self._stock_client is None:
            from alpaca.data.historical.stock import StockHistoricalDataClient
            self._stock_client = StockHistoricalDataClient(*self._alpaca_keys())
        return self._stock_client

    # -- yfinance daily data --
    def daily(self, ticker):
        def build():
            import yfinance as yf
            hist = yf.Ticker(ticker).history(start=(self.start - dt.timedelta(days=450)).isoformat(),
                                             end=(self.end + dt.timedelta(days=3)).isoformat(), auto_adjust=True)
            hist.index = pd.to_datetime([pd.Timestamp(ts).date() for ts in hist.index])
            return hist[["Open", "High", "Low", "Close", "Volume"]].astype(float)
        return self._cached(self._path(ticker, f"daily_{self.range_tag}.pkl"), build)

    def splits(self, ticker):
        def build():
            import yfinance as yf
            s = yf.Ticker(ticker).splits
            return [(pd.Timestamp(idx).date(), float(v)) for idx, v in s.items()] if s is not None else []
        return self._cached(self._path(ticker, "splits.pkl"), build)

    def index_close(self, symbol):
        def build():
            import yfinance as yf
            hist = yf.Ticker(symbol).history(start=(self.start - dt.timedelta(days=20)).isoformat(),
                                             end=(self.end + dt.timedelta(days=3)).isoformat(), auto_adjust=True)
            return {pd.Timestamp(ts).date(): float(c) for ts, c in hist["Close"].items()}
        safe = symbol.replace("^", "IDX_")
        return self._cached(self._path("_index", f"{safe}_{self.range_tag}.pkl"), build)

    def earnings(self, ticker):
        """Past + scheduled earnings dates (yfinance). Returns None if unavailable."""
        def build():
            import yfinance as yf
            try:
                ed = yf.Ticker(ticker).get_earnings_dates(limit=24)
                if ed is None or ed.empty:
                    return None
                return sorted({pd.Timestamp(ts).date() for ts in ed.index})
            except Exception as e:
                print(f"  [warn] earnings dates unavailable for {ticker}: {e}")
                return None
        return self._cached(self._path(ticker, "earnings.pkl"), build)

    # -- Alpaca underlying hourly (raw prices, comparable with option strikes) --
    def underlying_hourly(self, ticker):
        def build():
            from alpaca.data.requests import StockBarsRequest
            from alpaca.data.timeframe import TimeFrame
            from alpaca.data.enums import Adjustment, DataFeed
            frames = []
            for feed in (DataFeed.SIP, DataFeed.IEX):
                try:
                    req = StockBarsRequest(symbol_or_symbols=ticker, timeframe=TimeFrame.Hour,
                                           start=dt.datetime.combine(self.start - dt.timedelta(days=5), dt.time()),
                                           end=min(dt.datetime.combine(self.end + dt.timedelta(days=1), dt.time()),
                                                   dt.datetime.now(dt.timezone.utc).replace(tzinfo=None) - dt.timedelta(minutes=20)),
                                           adjustment=Adjustment.RAW, feed=feed)
                    df = self.stock_client().get_stock_bars(req).df
                    if df is not None and not df.empty:
                        frames.append(df)
                        break
                except Exception as e:
                    print(f"  [warn] {ticker} hourly bars via {feed}: {str(e)[:120]}")
            if not frames:
                raise RuntimeError(f"No hourly bars for {ticker}")
            df = frames[0].reset_index()
            df["ts"] = pd.to_datetime(df["timestamp"]).dt.tz_convert(NY)
            df = df.set_index("ts")[["open", "high", "low", "close", "volume"]].astype(float)
            return df
        return self._cached(self._path(ticker, f"underlying_hourly_{self.range_tag}.pkl"), build)

    # -- Alpaca option contracts (active + expired) --
    def contracts(self, ticker, exp_to):
        def build():
            from alpaca.trading.requests import GetOptionContractsRequest
            from alpaca.trading.enums import AssetStatus
            rows = {}
            for status in (AssetStatus.INACTIVE, AssetStatus.ACTIVE):
                token = None
                while True:
                    req = GetOptionContractsRequest(underlying_symbols=[ticker], status=status,
                                                    expiration_date_gte=self.start, expiration_date_lte=exp_to,
                                                    limit=10000, page_token=token)
                    resp = self._retry(lambda: self.trading_client().get_option_contracts(req))
                    for c in resp.option_contracts or []:
                        ctype = str(getattr(c.type, "value", c.type)).lower()
                        rows[c.symbol] = {"symbol": c.symbol, "expiration": pd.Timestamp(c.expiration_date).date(),
                                          "strike": float(c.strike_price), "type": "call" if ctype.startswith("c") else "put"}
                    token = resp.next_page_token
                    if not token:
                        break
            return sorted(rows.values(), key=lambda r: (r["expiration"], r["type"], r["strike"]))
        contracts = self._cached(self._path(ticker, f"contracts_{self.range_tag}_{exp_to.isoformat()}.pkl"), build)
        # Keep standard OCC symbols for this root only; adjusted contracts after corporate actions (e.g. "1XOM...")
        # have non-standard deliverables and are rejected by the bars endpoint.
        import re
        pattern = re.compile(rf"^{re.escape(ticker)}\d{{6}}[CP]\d{{8}}$")
        return [c for c in contracts if pattern.match(c["symbol"])]

    # -- Alpaca hourly option bars for one (ticker, expiration) group --
    def option_bars(self, ticker, expiration, symbols, start_day, end_day):
        """Hourly bars {symbol: DataFrame}. Cache entries record their coverage and are rebuilt if insufficient."""
        path = self._path(ticker, "options", f"{expiration.isoformat()}.pkl")
        wanted = set(symbols)
        # Never request into the future / the last 15 minutes: that is real-time OPRA data (needs a signed agreement)
        effective_end = min(end_day, self.end)
        if not self.refresh and os.path.exists(path):
            with open(path, "rb") as fh:
                cached = pickle.load(fh)
            if (isinstance(cached, dict) and "bars" in cached and cached["start_day"] <= start_day
                    and wanted <= cached["symbols"] and cached.get("end_day", expiration) >= effective_end):
                return cached["bars"]
            if isinstance(cached, dict) and "bars" in cached:
                # Rebuild as a superset so runs with different horizons never evict each other's data
                wanted |= set(cached["symbols"])
                start_day = min(start_day, cached["start_day"])
        from alpaca.data.requests import OptionBarsRequest
        from alpaca.data.timeframe import TimeFrame
        request_end = min(dt.datetime.combine(effective_end + dt.timedelta(days=1), dt.time(4, 0)),
                          dt.datetime.now(dt.timezone.utc).replace(tzinfo=None) - dt.timedelta(minutes=20))
        out = {}
        symbols_sorted = sorted(wanted)
        for i in range(0, len(symbols_sorted), 50):
            chunk = symbols_sorted[i:i + 50]
            req = OptionBarsRequest(symbol_or_symbols=chunk, timeframe=TimeFrame.Hour,
                                    start=dt.datetime.combine(start_day, dt.time(4, 0)),
                                    end=request_end)
            bars = self._retry(lambda: self.option_client().get_option_bars(req))
            for sym, rows in (bars.data or {}).items():
                if not rows:
                    continue
                df = pd.DataFrame([{"ts": b.timestamp, "open": b.open, "high": b.high, "low": b.low,
                                    "close": b.close, "volume": b.volume, "vwap": b.vwap} for b in rows])
                df["ts"] = pd.to_datetime(df["ts"]).dt.tz_convert(NY)
                out[sym] = df.set_index("ts").sort_index()
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "wb") as fh:
            pickle.dump({"bars": out, "symbols": wanted, "start_day": start_day, "end_day": effective_end}, fh)
        os.replace(tmp, path)  # atomic: concurrent readers see the old or the new file, never a partial one
        return out

    def load_option_group(self, ticker, expiration):
        """Cached bars for a group (used by the portfolio phase)."""
        path = self._path(ticker, "options", f"{expiration}.pkl")
        with open(path, "rb") as fh:
            cached = pickle.load(fh)
        return cached["bars"] if isinstance(cached, dict) and "bars" in cached else cached

    @staticmethod
    def _retry(fn, attempts=6):
        delay = 2.0
        for i in range(attempts):
            try:
                return fn()
            except Exception as e:
                msg = str(e)
                if i == attempts - 1:
                    raise
                if "429" in msg or "rate" in msg.lower() or "timed out" in msg.lower() or "connection" in msg.lower():
                    time.sleep(delay)
                    delay = min(60.0, delay * 2)
                else:
                    raise


# ----------------------------------------------------------------------------------------------------------------
# Per-ticker preparation: which expirations / strikes are needed, then download
# ----------------------------------------------------------------------------------------------------------------
def trading_days_from_hourly(hourly, start, end):
    days = sorted({ts.date() for ts in hourly.index if ts.hour in SESSION_BAR_STARTS})
    return [d for d in days if start <= d <= end]


def plan_option_groups(ticker, days, contracts, daily, splits, target_days, band=0.12):
    """{expiration: (first_day, symbols)} - target expirations and the strikes within +/-band of spot."""
    expirations = standard_expirations({c["expiration"] for c in contracts})
    by_exp_days = {}
    for d in days:
        exp = target_expiration(d, expirations, target_days)
        if exp is not None:
            by_exp_days.setdefault(exp, []).append(d)
    groups = {}
    closes = daily["Close"]
    for exp, exp_days in by_exp_days.items():
        spots = []
        for d in exp_days:
            prior = closes[closes.index < pd.Timestamp(d)]
            if len(prior):
                spots.append(float(prior.iloc[-1]) * split_factor(d, splits))
        if not spots:
            continue
        lo, hi = min(spots) * (1 - band), max(spots) * (1 + band)
        symbols = [c["symbol"] for c in contracts if c["expiration"] == exp and lo <= c["strike"] <= hi]
        if symbols:
            groups[exp] = (min(exp_days), symbols)
    return groups


def prepare_ticker(store, ticker, target_days, verbose=True):
    daily = store.daily(ticker)
    splits = store.splits(ticker)
    hourly = store.underlying_hourly(ticker)
    days = trading_days_from_hourly(hourly, store.start, store.end)
    contracts = store.contracts(ticker, store.end + dt.timedelta(days=target_days + 21))
    groups = plan_option_groups(ticker, days, contracts, daily, splits, target_days)
    n_symbols = sum(len(s) for _, s in groups.values())
    if verbose:
        print(f"  {ticker}: {len(days)} days, {len(contracts)} contracts listed, {len(groups)} target expirations, {n_symbols} contracts to load")
    for i, (exp, (first_day, symbols)) in enumerate(sorted(groups.items())):
        store.option_bars(ticker, exp, symbols, first_day, exp)
        if verbose and (i + 1) % 20 == 0:
            print(f"    {ticker}: {i + 1}/{len(groups)} expirations cached")
    store.earnings(ticker)
    return groups


# ----------------------------------------------------------------------------------------------------------------
# Simulated DataFetcher: live interfaces, historical values
# ----------------------------------------------------------------------------------------------------------------
def make_sim_fetcher(ticker, daily, splits, earnings):
    import data_fetcher as data_fetcher_module
    from data_fetcher import DataFetcher

    class _FakeYfTicker:
        def __init__(self, hist_3mo, hist_1y):
            self._h = {"3mo": hist_3mo, "1y": hist_1y}

        def history(self, period="3mo", **kwargs):
            return self._h.get(period, self._h["3mo"]).copy()

    class SimDataFetcher(DataFetcher):
        def __init__(self):
            super().__init__()
            self.sim_ticker = ticker
            self.sim_day = None
            self.sim_price = None
            self.sim_vix = 20.0
            self.sim_macro_ok = True

        def refresh_technicals(self, day):
            """Runs the live update_technicals_cache on history as of the prior close (raw-price units)."""
            factor = split_factor(day, splits)
            ts_day = pd.Timestamp(day)
            hist_1y = daily[(daily.index < ts_day) & (daily.index > ts_day - pd.DateOffset(years=1))].copy()
            hist_3mo = daily[(daily.index < ts_day) & (daily.index > ts_day - pd.DateOffset(months=3))].copy()
            for frame in (hist_1y, hist_3mo):
                frame[["Open", "High", "Low", "Close"]] *= factor
            fake = _FakeYfTicker(hist_3mo, hist_1y)
            original = data_fetcher_module.yf.Ticker
            data_fetcher_module.yf.Ticker = lambda *_a, **_k: fake
            try:
                ok = self.update_technicals_cache(ticker)
            finally:
                data_fetcher_module.yf.Ticker = original
            if not ok:
                return False
            today = daily[daily.index == ts_day]
            with self._cache_lock:
                self.technicals_cache[ticker]["today_open"] = float(today["Open"].iloc[0]) * factor if len(today) else None
            self.sim_day = day
            return True

        # live network methods -> historical values
        def check_macro_weather(self, force_refresh=False):
            return self.sim_macro_ok

        def check_vix(self, force_refresh=False):
            return self.sim_vix > 30.0

        def get_vix_value(self, force_refresh=False):
            return self.sim_vix

        def fetch_stock_price(self, t):
            return self.sim_price

        def get_quiver_congress_data(self, t, force_refresh=False):
            return {"signal": "Neutral", "recent_buys": 0, "recent_sells": 0}

        def get_cached_options_source(self, t, expiration_date=None):
            return "schwab"

        def get_next_earnings_date(self, t, force_refresh=False):
            if self.is_etf(t):
                return None, True
            if earnings is None:
                return None, False
            upcoming = [d for d in earnings if d >= self.sim_day]
            return (upcoming[0], True) if upcoming else (None, True)

    return SimDataFetcher()


def market_context(store, days):
    """Per-day VIX (prior close) and macro weather (N225 same day, FTSE prior day; -2% sell-off rule as live)."""
    vix = store.index_close("^VIX")
    n225 = store.index_close("^N225")
    ftse = store.index_close("^FTSE")

    def change_on(series, day, lag):
        keys = sorted(k for k in series if k <= day)
        if lag:
            keys = [k for k in keys if k < day]
        if len(keys) < 2:
            return None
        prev, cur = series[keys[-2]], series[keys[-1]]
        return (cur - prev) / prev if prev else None

    ctx = {}
    for d in days:
        prior_vix = [vix[k] for k in sorted(vix) if k < d]
        n_chg = change_on(n225, d, lag=False)
        f_chg = change_on(ftse, d, lag=True)
        macro_ok = not any(c is not None and c <= -0.02 for c in (n_chg, f_chg))
        ctx[d] = {"vix": prior_vix[-1] if prior_vix else 20.0, "macro_ok": macro_ok}
    return ctx


# ----------------------------------------------------------------------------------------------------------------
# Phase A: replay the live signal path for one ticker (runs in a worker process)
# ----------------------------------------------------------------------------------------------------------------
def scan_ticker(job):
    configure_quiet_logging()
    dotenv_path = os.path.join(HERE, ".env")
    if os.path.exists(dotenv_path):
        load_env_file(dotenv_path, override=False)
    for k, v in job["env"].items():
        os.environ[k] = v
    from scanner_rules import choose_option_side, parse_delta_band, rank_option_candidates
    from strategy import TradingStrategy

    ticker, half_spread = job["ticker"], job["half_spread"]
    store = DataStore(job["start"], job["end"], job["cache_dir"])
    daily, splits = store.daily(ticker), store.splits(ticker)
    hourly = store.underlying_hourly(ticker)
    earnings = store.earnings(ticker)
    target_days = int(os.getenv("OPTION_TARGET_DAYS", "45"))
    eval_start = job.get("eval_start", store.start)
    eval_end = job.get("eval_end", store.end)
    days = [d for d in trading_days_from_hourly(hourly, store.start, store.end) if eval_start <= d <= eval_end]
    contracts = store.contracts(ticker, store.end + dt.timedelta(days=target_days + 21))
    groups = plan_option_groups(ticker, days, contracts, daily, splits, target_days)
    ctx = job["market_ctx"]
    r = float(os.getenv("RISK_FREE_RATE", "0.04"))
    enable_puts = os.getenv("ENABLE_PUT_TRADING", "True").lower() in ("true", "1", "yes")
    put_sma200_filter = os.getenv("PUT_SMA200_REGIME_FILTER", "False").lower() in ("true", "1", "yes")
    entry_mode = os.getenv("ENTRY_SIGNAL_MODE", "momentum").strip().lower() or "momentum"
    delta_band = parse_delta_band()
    try:
        sma_hysteresis_pct = float(os.getenv("BEARISH_SMA_HYSTERESIS_PCT", "0.01"))
    except ValueError:
        sma_hysteresis_pct = 0.01
    meta = {c["symbol"]: c for c in contracts}

    fetcher = make_sim_fetcher(ticker, daily, splits, earnings)
    strategy = TradingStrategy(fetcher, logger=None)
    expirations = sorted(groups)
    bars_cache = {}
    decisions, daily_technicals, veto_counts = [], {}, {}
    hourly_by_start = {ts: row for ts, row in hourly.iterrows()}
    all_expirations = standard_expirations({c["expiration"] for c in contracts})
    t0 = time.time()

    for day in days:
        exp = target_expiration(day, all_expirations, target_days)
        if exp is None or exp not in groups:
            continue
        if not fetcher.refresh_technicals(day):
            continue
        tech = fetcher.technicals_cache.get(ticker, {})
        daily_technicals[day.isoformat()] = {
            "rsi": tech.get("rsi"),
            "rsi_2": tech.get("rsi_2"),
            "macd_hist": tech.get("macd_hist"),
            "atr_14": tech.get("atr_14"),
            "dividend_yield": tech.get("dividend_yield", 0.0),
        }
        fetcher.sim_vix = ctx[day]["vix"]
        fetcher.sim_macro_ok = ctx[day]["macro_ok"]
        if exp not in bars_cache:
            first_day, symbols = groups[exp]
            bars_cache = {exp: store.option_bars(ticker, exp, symbols, first_day, exp)}  # keep one group in memory
        group_bars = bars_cache[exp]
        day_cum_volume = {}

        for start_hour in DECISION_BAR_STARTS:
            bar_ts = pd.Timestamp(dt.datetime.combine(day, dt.time(start_hour)), tz=NY)
            # accumulate option volume through this bar (liquidity ranking uses volume + OI; OI is unknown -> 0)
            rows = {"call": [], "put": []}
            for sym, df in group_bars.items():
                if sym not in meta:  # adjusted/non-standard contracts cached before filtering
                    continue
                if bar_ts in df.index:
                    bar = df.loc[bar_ts]
                    day_cum_volume[sym] = day_cum_volume.get(sym, 0.0) + float(bar["volume"])
                    rows[meta[sym]["type"]].append((sym, bar))
            under = hourly_by_start.get(bar_ts)
            if under is None:
                continue
            S = float(under["close"])
            fetcher.sim_price = S
            decision_time = bar_ts + pd.Timedelta(hours=1)
            dte = max(1, (exp - day).days)
            T = dte / 365.0
            chains = {}
            for side, items in rows.items():
                recs = []
                for sym, bar in items:
                    price = float(bar["close"])
                    K = meta[sym]["strike"]
                    bid, ask = model_quote(price, half_spread)
                    iv = implied_vol((bid + ask) / 2.0, S, K, T, r, side == "call")
                    recs.append({"contractSymbol": sym, "strike": K, "lastPrice": price, "bid": bid, "ask": ask,
                                 "impliedVolatility": iv if iv is not None else float("nan"),
                                 "volume": day_cum_volume.get(sym, 0.0), "openInterest": 0.0})
                chains[side] = pd.DataFrame(recs)
            side = choose_option_side(
                S, tech.get("sma_20"), tech.get("today_open"),
                puts_available=not chains["put"].empty,
                enable_puts=enable_puts,
                sma_200=tech.get("sma_200"),
                put_sma200_filter=put_sma200_filter,
                sma_hysteresis_pct=sma_hysteresis_pct,
                entry_mode=entry_mode,
                rsi_2=tech.get("rsi_2"),
            )
            chain_df = chains[side]
            if chain_df.empty:
                veto_counts["[stage] no option trades in target expiry at decision bar"] = veto_counts.get("[stage] no option trades in target expiry at decision bar", 0) + 1
                continue
            ranked = rank_option_candidates(
                chain_df, S, dte, side, r, fetcher.get_cached_realized_vol(ticker),
                delta_band=delta_band,
                dividend_yield=fetcher.get_cached_dividend_yield(ticker),
            )
            if not ranked:
                band_key = f"[stage] no traded strike in the {delta_band[0]:.2f}-{delta_band[1]:.2f} delta band"
                veto_counts[band_key] = veto_counts.get(band_key, 0) + 1
            qualified = []
            for cand in ranked:
                row = cand["row"]
                iv = row["impliedVolatility"]
                if iv is None or pd.isna(iv) or iv <= 0:
                    iv = fetcher.get_cached_realized_vol(ticker)
                signal = strategy.evaluate_option(
                    ticker=ticker, option_symbol=row["contractSymbol"], strike=float(row["strike"]),
                    expiration=exp.isoformat(), market_price=float(row["lastPrice"]), bid=float(row["bid"]),
                    ask=float(row["ask"]), options_age_seconds=5.0, risk_free_rate=r, implied_vol=float(iv),
                    option_type=side, now_et=decision_time)
                if signal.get("action") != "BUY":
                    key = str(signal.get("reason", "?")).split("(")[0].strip()
                    veto_counts[key] = veto_counts.get(key, 0) + 1
                    continue
                mid = round((float(row["bid"]) + float(row["ask"])) / 2.0, 2)
                fv, edge = signal.get("fair_value"), signal.get("required_edge_pct")
                ceiling = round(fv * (1.0 - edge), 2) if fv and edge is not None else None
                if ceiling is None or mid > ceiling:  # live ENTRY VETO: midpoint above the required-edge ceiling
                    veto_counts["ENTRY VETO midpoint above edge ceiling"] = veto_counts.get("ENTRY VETO midpoint above edge ceiling", 0) + 1
                    continue
                qualified.append({
                    "symbol": row["contractSymbol"], "side": side, "strike": float(row["strike"]),
                    "expiration": exp.isoformat(), "bid": float(row["bid"]), "ask": float(row["ask"]), "mid": mid,
                    "iv": float(iv), "delta": signal.get("delta"), "gamma": signal.get("gamma"),
                    "theta": signal.get("theta"), "fair_value": fv, "required_edge_pct": edge,
                    "size_modifier": signal.get("size_modifier", 1.0), "S": S,
                })
            if qualified:
                decisions.append({"t": decision_time.isoformat(), "ticker": ticker, "candidates": qualified})
    return {"ticker": ticker, "decisions": decisions, "daily_technicals": daily_technicals,
            "veto_counts": veto_counts, "seconds": round(time.time() - t0, 1), "days": len(days)}


# ----------------------------------------------------------------------------------------------------------------
# Phase B: portfolio simulation with the live Executor (sizing + caps) and ExitManager
# ----------------------------------------------------------------------------------------------------------------
class SimPortfolio:
    def __init__(self, capital, fee_per_contract):
        self.cash = float(capital)
        self.fee = float(fee_per_contract)
        self.positions = {}       # symbol -> dict
        self.last_equity = float(capital)
        self.committed_today = 0.0
        self.trades = []

    def equity(self):
        return self.cash + sum(p["qty"] * 100.0 * p["mark"] for p in self.positions.values())


class SimTradingClient:
    """The subset of alpaca TradingClient used by Executor.execute_trade / calculate_position_size."""

    def __init__(self, portfolio):
        self.pf = portfolio
        self.submitted = []

    def get_all_positions(self):
        return [types.SimpleNamespace(symbol=s, qty=str(p["qty"]), market_value=p["qty"] * 100.0 * p["mark"],
                                      avg_entry_price=p["entry"]) for s, p in self.pf.positions.items()]

    def get_orders(self, filter=None):
        return []

    def get_account(self):
        eq = self.pf.equity()
        return types.SimpleNamespace(equity=eq, last_equity=self.pf.last_equity, portfolio_value=eq,
                                     options_buying_power=self.pf.cash, buying_power=self.pf.cash,
                                     cash=self.pf.cash, daytrade_count=0)

    def submit_order(self, order_data):
        order = types.SimpleNamespace(id=str(uuid.uuid4()), symbol=order_data.symbol, qty=order_data.qty,
                                      limit_price=getattr(order_data, "limit_price", None))
        self.submitted.append(order)
        return order


def simulate_portfolio(scan_results, store, days, market_ctx, args, env):
    for k, v in env.items():
        os.environ[k] = v
    from execution import Executor
    from exit_manager import ExitManager

    rng = random.Random(args.seed)
    pf = SimPortfolio(args.capital, args.fee_per_contract)
    executor = Executor()
    executor.trading_client = SimTradingClient(pf)
    executor.committed_risk_provider = lambda: pf.committed_today
    exit_mgr = ExitManager()
    r = float(os.getenv("RISK_FREE_RATE", "0.04"))
    stop_cooldown = float(os.getenv("STOP_LOSS_COOLDOWN_SECONDS", "21600"))
    max_orders = int(os.getenv("MAX_ENTRY_ORDERS_PER_TICKER_PER_DAY", "4"))
    hs = args.half_spread

    decisions_at = {}
    technicals = {}
    for res in scan_results:
        technicals[res["ticker"]] = res["daily_technicals"]
        for dcs in res["decisions"]:
            decisions_at.setdefault(pd.Timestamp(dcs["t"]), []).append(dcs)
    hourly = {res["ticker"]: store.underlying_hourly(res["ticker"]) for res in scan_results}
    bar_groups = {}

    def option_df(ticker, symbol, expiration):
        key = (ticker, expiration)
        if key not in bar_groups:
            bar_groups[key] = store.load_option_group(ticker, expiration)
        return bar_groups[key].get(symbol)

    cooldown_until = {}
    equity_curve = []

    def close_position(symbol, price, when, reason, exit_type):
        p = pf.positions.pop(symbol)
        fill = max(0.01, round(price, 2))
        pf.cash += p["qty"] * 100.0 * fill - p["qty"] * pf.fee
        pnl = (fill - p["entry"]) * p["qty"] * 100.0 - 2 * p["qty"] * pf.fee
        exit_mgr.forget_position(symbol)
        cool = stop_cooldown if exit_type in DEFENSIVE_EXITS else 2700.0
        cooldown_until[p["ticker"]] = when + pd.Timedelta(seconds=cool)
        pf.trades.append({**{k: p[k] for k in ("ticker", "symbol", "side", "qty", "entry", "entry_time", "expiration", "entry_delta")},
                          "exit": fill, "exit_time": when.isoformat(), "exit_reason": reason, "exit_type": exit_type,
                          "pnl": round(pnl, 2), "pnl_pct": round((fill / p["entry"] - 1.0) * 100.0, 2),
                          "days_held": (when.date() - pd.Timestamp(p["entry_time"]).date()).days,
                          "same_bar_target_touched": p.get("same_bar_target_touched", False)})

    for day in days:
        pf.last_equity = pf.equity()
        pf.committed_today = 0.0
        orders_today = {}
        ctx = market_ctx[day]
        for start_hour in SESSION_BAR_STARTS:
            bar_ts = pd.Timestamp(dt.datetime.combine(day, dt.time(start_hour)), tz=NY)
            bar_end = bar_ts + pd.Timedelta(hours=1)
            # 1. exits (stop-first within the bar)
            for symbol in list(pf.positions):
                p = pf.positions[symbol]
                exp = dt.date.fromisoformat(p["expiration"])
                df = option_df(p["ticker"], symbol, p["expiration"])
                bar = df.loc[bar_ts] if df is not None and bar_ts in df.index else None
                if bar is None:
                    continue
                dte = (exp - day).days
                under = hourly[p["ticker"]]
                S = float(under.loc[bar_ts]["close"]) if bar_ts in under.index else p["S"]
                T = max(dte, 0.5) / 365.0
                close_px = float(bar["close"])
                iv = implied_vol(close_px, S, p["strike"], T, r, p["side"] == "call") or p["iv"]
                cur_delta = bs_delta(S, p["strike"], T, r, iv, p["side"] == "call")
                tech = technicals[p["ticker"]].get(day.isoformat(), {})
                decision, fill_price = None, None
                low_px, high_px = float(bar["low"]), float(bar["high"])
                tp_level = p["entry"] * (1.0 + exit_mgr.take_profit_pct)
                order = (low_px, high_px, close_px) if args.intrabar_order == "stop-first" else (high_px, low_px, close_px)
                for px in order:
                    if args.bar_extremes == "touch" and px == low_px:
                        bid, ask = model_quote(px * (1.0 + hs), hs)        # low printed at the bid -> bid = low
                    elif args.bar_extremes == "touch" and px == high_px:
                        bid, ask = model_quote(px / (1.0 + hs), hs)        # high printed at the ask
                    else:
                        bid, ask = model_quote(px, hs)
                    decision = exit_mgr.evaluate_exit(
                        symbol=symbol, entry_price=p["entry"], entry_delta=p["entry_delta"], entry_theta=p["entry_theta"],
                        current_mid=px, current_bid=bid, current_ask=ask, current_delta=cur_delta, current_theta=None,
                        days_to_expiry=dte, vix=ctx["vix"], macro_ok=ctx["macro_ok"],
                        rsi=tech.get("rsi"), macd_hist=tech.get("macd_hist"), atr=tech.get("atr_14"))
                    if decision and decision.get("action") == "SELL":
                        fill_price = bid
                        break
                p["mark"] = close_px
                if fill_price is not None:
                    high_bid = model_quote(high_px / (1.0 + hs) if args.bar_extremes == "touch" else high_px, hs)[0]
                    p["same_bar_target_touched"] = bool(high_bid >= tp_level)
                    close_position(symbol, fill_price, bar_end, decision.get("reason", ""), decision.get("exit_type", ""))
            # 2. expiry safety: positions still open on expiration day close at the 15:00 bar or intrinsic
            if start_hour == 15:
                for symbol in list(pf.positions):
                    p = pf.positions[symbol]
                    if dt.date.fromisoformat(p["expiration"]) <= day:
                        under = hourly[p["ticker"]]
                        S = float(under.loc[bar_ts]["close"]) if bar_ts in under.index else p["S"]
                        intrinsic = max(0.0, S - p["strike"]) if p["side"] == "call" else max(0.0, p["strike"] - S)
                        close_position(symbol, max(0.01, intrinsic * (1 - hs)), bar_end, "Expiry guard (no bar exit)", "0_DTE_GUARD")
            # 3. entries at decision times
            if start_hour not in DECISION_BAR_STARTS:
                continue
            for dcs in decisions_at.get(bar_end, []):
                ticker = dcs["ticker"]
                lock = cooldown_until.get(ticker)
                if lock is not None and bar_end < lock:
                    continue
                if orders_today.get(ticker, 0) >= max_orders:
                    continue
                for cand in dcs["candidates"]:
                    entry_px = cand["ask"] if args.entry_price == "ask" else cand["mid"]
                    qty = executor.calculate_position_size(option_price=cand["ask"], size_modifier=cand["size_modifier"])
                    if qty <= 0:
                        continue
                    order = executor.execute_trade(ticker=ticker, symbol=cand["symbol"], quantity=qty, side="buy",
                                                   delta=cand["delta"], gamma=cand["gamma"], theta=cand["theta"],
                                                   price=cand["ask"], limit_price=cand["mid"])
                    if order is None:
                        if executor.last_veto_scope == "contract":
                            continue
                        break
                    orders_today[ticker] = orders_today.get(ticker, 0) + 1
                    if args.fill_prob < 1.0 and rng.random() > args.fill_prob:
                        break  # unfilled entry (order cancelled); live retries later
                    pf.cash -= qty * 100.0 * entry_px + qty * pf.fee
                    pf.committed_today += executor.stressed_loss_dollars(cand["ask"], qty)
                    pf.positions[cand["symbol"]] = {
                        "ticker": ticker, "symbol": cand["symbol"], "side": cand["side"], "strike": cand["strike"],
                        "expiration": cand["expiration"], "qty": qty, "entry": entry_px, "mark": cand["mid"],
                        "entry_time": bar_end.isoformat(), "entry_delta": cand["delta"], "entry_theta": cand["theta"],
                        "iv": cand["iv"], "S": cand["S"]}
                    break
        equity_curve.append({"date": day.isoformat(), "equity": round(pf.equity(), 2), "cash": round(pf.cash, 2),
                             "open_positions": len(pf.positions)})
    # close anything still open at the end of the test at the last mark (bid)
    for symbol in list(pf.positions):
        p = pf.positions[symbol]
        close_position(symbol, p["mark"] * (1 - hs), pd.Timestamp(dt.datetime.combine(days[-1], dt.time(16)), tz=NY),
                       "End of backtest (marked at bid)", "END")
    return pf.trades, equity_curve


# ----------------------------------------------------------------------------------------------------------------
# Statistics and reporting
# ----------------------------------------------------------------------------------------------------------------
def max_drawdown(values):
    peak, mdd = -float("inf"), 0.0
    for v in values:
        peak = max(peak, v)
        if peak > 0:
            mdd = min(mdd, v / peak - 1.0)
    return mdd


def trade_stats(trades):
    if not trades:
        return {"n": 0}
    pcts = [t["pnl_pct"] for t in trades]
    wins = [x for x in pcts if x > 0]
    losses = [-x for x in pcts if x <= 0]
    avg_win = float(np.mean(wins)) if wins else 0.0
    avg_loss = float(np.mean(losses)) if losses else 0.0
    gross_win = sum(t["pnl"] for t in trades if t["pnl"] > 0)
    gross_loss = -sum(t["pnl"] for t in trades if t["pnl"] <= 0)
    return {
        "n": len(trades), "win_rate": len(wins) / len(trades), "avg_win_pct": avg_win, "avg_loss_pct": avg_loss,
        "break_even_win_rate": (avg_loss / (avg_win + avg_loss)) if wins and losses else None,
        "expectancy_pct": float(np.mean(pcts)), "total_pnl": round(sum(t["pnl"] for t in trades), 2),
        "profit_factor": (gross_win / gross_loss) if gross_loss > 0 else None,
        "avg_days_held": float(np.mean([t["days_held"] for t in trades])),
    }


def bootstrap_mean(values, n=10000, seed=7):
    if len(values) < 2:
        return None
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    means = rng.choice(arr, size=(n, len(arr)), replace=True).mean(axis=1)
    return {"mean": float(arr.mean()), "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
            "finite_resample_prop_gt_0": float((means > 0).mean()),
            "p_mean_gt_0": float((means > 0).mean())}


def block_bootstrap_daily(daily_returns, block_size=10, n=10000, seed=7):
    """
    Circular moving-block bootstrap over daily portfolio return series `daily_returns`
    (preserves multi-day holding overlap and cross-ticker same-day portfolio dependence).
    Uncertainty reflects sampling variability WITHIN the chosen simulation assumptions only.
    """
    arr = np.asarray(daily_returns, dtype=float)
    arr = arr[np.isfinite(arr)]
    t_len = int(len(arr))
    if t_len < 5:
        return None
    b = max(1, min(int(block_size), t_len))
    n_blocks = int(math.ceil(t_len / b))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, t_len, size=(n, n_blocks))
    offsets = np.arange(b)[None, None, :]
    idx = ((starts[:, :, None] + offsets) % t_len).reshape(n, n_blocks * b)[:, :t_len]
    samples = arr[idx]
    ann_means = samples.mean(axis=1) * 252.0 * 100.0
    comp_totals = (np.prod(1.0 + samples, axis=1) - 1.0) * 100.0
    return {
        "n_days": t_len,
        "block_size": b,
        "n_resamples": int(n),
        "annualized_mean_pct": float(arr.mean() * 252.0 * 100.0),
        "ci95_annualized_pct": [float(np.percentile(ann_means, 2.5)), float(np.percentile(ann_means, 97.5))],
        "ci95_total_return_pct": [float(np.percentile(comp_totals, 2.5)), float(np.percentile(comp_totals, 97.5))],
        "finite_resample_prop_gt_0": float((ann_means > 0.0).mean()),
        "note": "Moving-block bootstrap uncertainty under the chosen simulation assumptions (not proof of live expectancy).",
    }


def summarize(trades, equity_curve, capital, store, args, window=None, scan_path=None, code_fingerprint=None):
    eq = [e["equity"] for e in equity_curve]
    years = max(1e-9, len(eq) / 252.0)
    final = eq[-1] if eq else capital
    rets = np.diff(eq) / np.asarray(eq[:-1]) if len(eq) > 1 else np.array([])
    w_start, w_end = window or (store.start, store.end)
    spy = store.daily("SPY")
    spy_window = spy[(spy.index >= pd.Timestamp(w_start)) & (spy.index <= pd.Timestamp(w_end))]["Close"]
    spy_ret = float(spy_window.iloc[-1] / spy_window.iloc[0] - 1.0) if len(spy_window) > 1 else None
    by = lambda key: {k: trade_stats([t for t in trades if t[key] == k]) for k in sorted({t[key] for t in trades})}
    return {
        "period": [w_start.isoformat(), w_end.isoformat()], "capital": capital,
        "final_equity": round(final, 2), "total_return": final / capital - 1.0,
        "cagr": (final / capital) ** (1.0 / years) - 1.0 if final > 0 else -1.0,
        "max_drawdown": max_drawdown(eq),
        "sharpe_daily": float(rets.mean() / rets.std() * math.sqrt(252)) if len(rets) > 2 and rets.std() > 0 else None,
        "spy_buy_hold_return": spy_ret,
        "scan_path": scan_path,
        "code_fingerprint": code_fingerprint,
        "trades": trade_stats(trades),
        "stop_exits_with_target_touched_same_bar": sum(1 for t in trades if t["exit_type"] in ("STOP_LOSS", "TRAILING_STOP") and t.get("same_bar_target_touched")),
        "bootstrap_trade_return_pct": bootstrap_mean([t["pnl_pct"] for t in trades]),
        "bootstrap_daily_return_block10": block_bootstrap_daily(rets, block_size=10),
        "by_exit_type": by("exit_type"), "by_ticker": by("ticker"), "by_side": by("side"),
        "assumptions": {
            "half_spread": args.half_spread, "entry_price": args.entry_price, "fill_prob": args.fill_prob,
            "intrabar_order": args.intrabar_order, "bar_extremes": args.bar_extremes,
            "fee_per_contract": args.fee_per_contract,
            "notes": [
                "bid/ask modeled synthetically from hourly trade prices (no historical NBBO option quotes)",
                "hourly decisions and stop-first hourly exit checks",
                "--fill-prob applies per order attempt (1.0 is an idealized ceiling; live VM per-order fill rate was 74/773 = 9.6%)",
                "cached daily bars are auto-adjusted OHLCV (q=0.0 in offline replay; live DataFetcher caches trailing 1y Dividends/Close)",
                "bootstrap intervals quantify uncertainty within these simulation assumptions only, not proof of live expectancy",
                "ticker list chosen in 2026 (selection/hindsight bias)",
            ],
        },
    }


def _pct(x):
    return "n/a" if x is None else f"{x * 100:.1f}%"


def write_report(out_dir, summary, veto_totals, scan_meta):
    t = summary["trades"]
    lines = [
        f"# Options backtest ({summary['period'][0]} to {summary['period'][1]})", "",
        f"Capital \\${summary['capital']:,.0f} -> \\${summary['final_equity']:,.0f} "
        f"(**{_pct(summary['total_return'])}**, CAGR {_pct(summary['cagr'])}, max DD {_pct(summary['max_drawdown'])}, "
        f"Sharpe {summary['sharpe_daily'] if summary['sharpe_daily'] is None else round(summary['sharpe_daily'], 2)}). "
        f"SPY buy & hold: {_pct(summary['spy_buy_hold_return'])}.", "",
    ]
    if t.get("n"):
        b = summary["bootstrap_trade_return_pct"] or {}
        bb = summary.get("bootstrap_daily_return_block10") or {}
        lines += [
            f"Trades: **{t['n']}**, win rate **{_pct(t['win_rate'])}** vs break-even {_pct(t['break_even_win_rate'])}, "
            f"avg win {t['avg_win_pct']:.1f}% / avg loss {t['avg_loss_pct']:.1f}%, expectancy {t['expectancy_pct']:.2f}%/trade, "
            f"profit factor {t['profit_factor'] if t['profit_factor'] is None else round(t['profit_factor'], 2)}, "
            f"avg hold {t['avg_days_held']:.1f} days.",
            f"10-day moving-block bootstrap (daily portfolio returns, simulation uncertainty only): annualized mean "
            f"{bb.get('annualized_mean_pct', 0):.2f}% (95% CI {bb.get('ci95_annualized_pct', [0, 0])[0]:.2f}% to "
            f"{bb.get('ci95_annualized_pct', [0, 0])[1]:.2f}%), total-return 95% CI "
            f"{bb.get('ci95_total_return_pct', [0, 0])[0]:.2f}% to {bb.get('ci95_total_return_pct', [0, 0])[1]:.2f}%, "
            f"finite-resample share > 0 = {bb.get('finite_resample_prop_gt_0', 0):.3f}.",
            f"Naive i.i.d. trade bootstrap (ignores overlapping holds): mean {b.get('mean', 0):.2f}% "
            f"(95% CI {b.get('ci95', [0, 0])[0]:.2f}% to {b.get('ci95', [0, 0])[1]:.2f}%), "
            f"finite-resample share > 0 = {b.get('finite_resample_prop_gt_0', 0):.3f}.",
            f"Stop/trailing exits whose bar also touched the profit target: {summary.get('stop_exits_with_target_touched_same_bar', 0)} "
            f"(resolved stop-first unless --intrabar-order target-first).", "",
        ]
    for title, key in (("By exit type", "by_exit_type"), ("By ticker", "by_ticker"), ("By side", "by_side")):
        lines += [f"## {title}", "", "| | n | win | expectancy | P&L |", "|---|---:|---:|---:|---:|"]
        for k, s in summary[key].items():
            lines.append(f"| {k} | {s['n']} | {_pct(s['win_rate'])} | {s['expectancy_pct']:.1f}% | \\${s['total_pnl']:,.0f} |")
        lines.append("")
    lines += ["## Top entry vetoes (signal path)", "", "| reason | count |", "|---|---:|"]
    for reason, n in sorted(veto_totals.items(), key=lambda kv: -kv[1])[:15]:
        lines.append(f"| {reason} | {n:,} |")
    lines += ["", "## Assumptions", ""] + [f"* {n}" for n in summary["assumptions"]["notes"]]
    lines += [f"* intrabar order {summary['assumptions']['intrabar_order']}, bar extremes modeled as {summary['assumptions']['bar_extremes']}"]
    lines += [f"* half-spread {summary['assumptions']['half_spread']*100:.1f}%, entries at {summary['assumptions']['entry_price']}, "
              f"fill probability {summary['assumptions']['fill_prob']}, fee \\${summary['assumptions']['fee_per_contract']}/contract/side"]
    lines += ["", "## Signal scan", ""] + [f"* {m['ticker']}: {m['days']} days, {m['n_decisions']} decision points with a BUY, {m['seconds']}s" for m in scan_meta]
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------------------------
def run(args, half_spread, env, store, days_by_ticker, market_ctx, out_dir):
    args.half_spread = half_spread
    eval_start, eval_end = args.eval_window
    jobs = [{"ticker": t, "half_spread": half_spread, "start": store.start, "end": store.end,
             "eval_start": eval_start, "eval_end": eval_end, "cache_dir": store.cache_dir,
             "env": env, "market_ctx": market_ctx} for t in args.tickers]
    import hashlib
    scan_env = {k: v for k, v in env.items() if k not in PORTFOLIO_ONLY_KEYS}
    code_sha1 = compute_scan_code_fingerprint()
    window_tag = f"{eval_start.isoformat()}_{eval_end.isoformat()}"
    hash_payload = {"env": scan_env, "code_sha1": code_sha1, "eval_window": window_tag}
    profile_hash = hashlib.sha1(json.dumps(hash_payload, sort_keys=True).encode()).hexdigest()[:10]
    scan_path = os.path.join(store.cache_dir, "_scans", f"scan_{window_tag}_hs{int(half_spread * 1000):03d}_{profile_hash}.pkl")
    cached_scans = {}
    if not args.rescan and os.path.exists(scan_path):
        with open(scan_path, "rb") as fh:
            cached_scans = pickle.load(fh)
    todo = [j for j in jobs if j["ticker"] not in cached_scans]
    print(f"\nPhase A: replaying the live signal path (half-spread {half_spread*100:.1f}%, code={code_sha1}): "
          f"{len(jobs) - len(todo)} cached, {len(todo)} to scan with {args.workers} workers...")
    t0 = time.time()
    if todo:
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                fresh = list(pool.map(scan_ticker, todo))
        else:
            fresh = [scan_ticker(j) for j in todo]
        for res in fresh:
            cached_scans[res["ticker"]] = res
        os.makedirs(os.path.dirname(scan_path), exist_ok=True)
        with open(scan_path, "wb") as fh:
            pickle.dump(cached_scans, fh)
    results = [cached_scans[t] for t in args.tickers]
    print(f"  done in {time.time() - t0:.0f}s (scan={os.path.basename(scan_path)}): " + ", ".join(f"{r['ticker']}={len(r['decisions'])}" for r in results))
    all_days = sorted({d for ds in days_by_ticker.values() for d in ds if eval_start <= d <= eval_end})
    print(f"Phase B: portfolio simulation {eval_start} -> {eval_end} with live Executor + ExitManager...")
    trades, equity_curve = simulate_portfolio(results, store, all_days, market_ctx, args, env)
    summary = summarize(
        trades, equity_curve, args.capital, store, args,
        window=(eval_start, eval_end), scan_path=os.path.abspath(scan_path), code_fingerprint=code_sha1,
    )
    veto_totals = {}
    for res in results:
        for k, v in res["veto_counts"].items():
            veto_totals[k] = veto_totals.get(k, 0) + v
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(trades).to_csv(os.path.join(out_dir, "trades.csv"), index=False)
    pd.DataFrame(equity_curve).to_csv(os.path.join(out_dir, "equity.csv"), index=False)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump({**summary, "veto_totals": veto_totals}, fh, indent=2, default=str)
    write_report(out_dir, summary, veto_totals,
                 [{"ticker": r["ticker"], "days": r["days"], "n_decisions": len(r["decisions"]), "seconds": r["seconds"]} for r in results])
    t = summary["trades"]
    print(f"  {t.get('n', 0)} trades | return {_pct(summary['total_return'])} | max DD {_pct(summary['max_drawdown'])} | "
          f"win {_pct(t.get('win_rate'))} vs BE {_pct(t.get('break_even_win_rate'))} | SPY {_pct(summary['spy_buy_hold_return'])}")
    print(f"  results: {out_dir}")
    return summary


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", default="2024-03-01")
    p.add_argument("--end", default=None, help="default: last completed trading day")
    p.add_argument("--tickers", default=",".join(DEFAULT_TICKERS))
    p.add_argument("--capital", type=float, default=25000.0)
    p.add_argument("--half-spread", type=float, default=0.03, help="modeled half bid-ask spread as a fraction of price")
    p.add_argument("--entry-price", choices=("ask", "mid"), default="ask")
    p.add_argument("--fill-prob", type=float, default=1.0)
    p.add_argument("--fee-per-contract", type=float, default=0.05)
    p.add_argument("--intrabar-order", choices=("stop-first", "target-first"), default="stop-first",
                   help="which extreme of an hourly bar is assumed to trade first when both stop and target are touched")
    p.add_argument("--bar-extremes", choices=("mid", "touch"), default="mid",
                   help="mid: bar low/high treated as mid prices; touch: low printed at the bid, high at the ask")
    p.add_argument("--rescan", action="store_true", help="ignore cached Phase A (signal scan) results")
    p.add_argument("--eval-start", default=None, help="evaluate only from this date (data still cached for --start..--end)")
    p.add_argument("--eval-end", default=None)
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a strategy setting from the env file (repeatable)")
    p.add_argument("--env-file", default=os.path.join(HERE, "backtest_profile.env"))
    p.add_argument("--workers", type=int, default=max(1, min(5, (os.cpu_count() or 2) - 1)))
    p.add_argument("--seed", type=int, default=19)
    p.add_argument("--download-only", action="store_true")
    p.add_argument("--refresh-cache", action="store_true")
    p.add_argument("--sensitivity", action="store_true", help="run half-spread 1%%, 3%% and 5%%")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    args.tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
    return args


def main(argv=None):
    configure_quiet_logging()
    args = parse_args(argv)
    if os.path.exists(os.path.join(HERE, ".env")):
        load_env_file(os.path.join(HERE, ".env"), override=False)   # secrets only matter for downloads
    env = load_env_file(args.env_file, override=True)
    for item in args.set:
        key, value = item.split("=", 1)
        env[key.strip()] = value.strip()
        os.environ[key.strip()] = value.strip()
    start = dt.date.fromisoformat(args.start)
    end = dt.date.fromisoformat(args.end) if args.end else (dt.date.today() - dt.timedelta(days=1))
    args.eval_window = (dt.date.fromisoformat(args.eval_start) if args.eval_start else start,
                        dt.date.fromisoformat(args.eval_end) if args.eval_end else end)
    store = DataStore(start, end, refresh=args.refresh_cache)
    target_days = int(os.getenv("OPTION_TARGET_DAYS", "45"))

    print(f"Preparing data {start} -> {end} for {', '.join(args.tickers)} (cache: {store.cache_dir})")
    days_by_ticker = {}
    for ticker in args.tickers:
        prepare_ticker(store, ticker, target_days)
        days_by_ticker[ticker] = trading_days_from_hourly(store.underlying_hourly(ticker), start, end)
    store.daily("SPY")
    all_days = sorted({d for ds in days_by_ticker.values() for d in ds})
    market_ctx = market_context(store, all_days)
    if args.download_only:
        print("Download complete.")
        return 0

    run_id = args.out or dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    spreads = (0.01, 0.03, 0.05) if args.sensitivity else (args.half_spread,)
    summaries = {}
    for hs in spreads:
        out_dir = os.path.join(RESULTS_DIR, run_id if len(spreads) == 1 else f"{run_id}_hs{int(hs * 1000):03d}")
        summaries[hs] = run(args, hs, env, store, days_by_ticker, market_ctx, out_dir)
    if len(spreads) > 1:
        print("\nHalf-spread sensitivity:")
        for hs, s in summaries.items():
            t = s["trades"]
            print(f"  {hs*100:.0f}%: {t.get('n', 0)} trades, return {_pct(s['total_return'])}, expectancy "
                  f"{t.get('expectancy_pct', 0):.2f}%/trade, max DD {_pct(s['max_drawdown'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
