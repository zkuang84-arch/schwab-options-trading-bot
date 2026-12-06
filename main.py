import asyncio
import datetime
import math
import time
import os
import pandas as pd
from dotenv import load_dotenv
load_dotenv()

from data_fetcher import DataFetcher
from strategy import TradingStrategy
from execution import Executor, extract_ticker_from_occ
from exit_manager import ExitManager
from logger import TradeLogger, get_logger, push_webhook
from market_calendar import is_nyse_regular_session, is_nyse_trading_day, nyse_session_close_time
from scanner_rules import choose_option_side, parse_delta_band, rank_option_candidates
from alpaca.data.live import StockDataStream

logger = get_logger("TradingBot")

# --- Configuration ---
TICKERS_TO_WATCH = ["IWM", "SLV", "GDX", "TLT", "IBIT", "INTC", "NVDA", "ORCL", "XOM", "OXY", "UBER", "SOFI"]
ALPACA_API_KEY = os.getenv("ALPACA_API_KEY", "YOUR_KEY")
ALPACA_SECRET_KEY = os.getenv("ALPACA_SECRET_KEY", "YOUR_SECRET")
QUIVER_TOKEN = os.getenv("QUIVER_TOKEN")

class TradingBot:
    URGENT_EXIT_TYPES = frozenset({
        "STOP_LOSS", "0_DTE_GUARD", "TIME_DECAY", "DELTA_DRIFT", "MOMENTUM_REVERSAL", "TRAILING_STOP"
    })

    def __init__(self):
        self.logger = TradeLogger()
        self.data_fetcher = DataFetcher(quiver_token=QUIVER_TOKEN)
        self.strategy = TradingStrategy(self.data_fetcher, logger=self.logger)
        self.executor = Executor(api_key=ALPACA_API_KEY, api_secret=ALPACA_SECRET_KEY)
        self.is_running = False

        # Debounce/Cooldown Tracker to prevent evaluation backlog
        self.last_evaluated = {}

        # Post-Exit Cooldown Tracker (45m lockout after closing a position)
        self.exit_cooldowns = {}

        # Async tasks list
        self.tasks = []

        # Veto counts for periodic reporting
        self.veto_counts = {}

        # Active Exit Monitors: set of OCC symbols currently undergoing exit monitoring
        self.active_exit_symbols = set()

        # Health & Telemetry Watchdog tracking
        self.last_successful_options_refresh = {}
        self.last_quote_time = 0.0
        self.last_quote_time_by_ticker = {}
        self.evaluations_count = 0
        self.last_evaluation_time = 0.0
        self.last_health_metrics_time = time.time()
        self.last_health_metrics_count = 0
        self.last_health_alert_time = 0.0

        # Broker market clock cache (refreshed by heartbeat; handles holidays and early closes)
        self.market_clock_open = None
        self.market_clock_checked_at = 0.0
        self.market_next_close = None
        self.market_clock_failed = False

        # Entry resubmission throttle: per-contract retry cooldown after an unfilled entry, and a cap on
        # entry orders per ticker per ET day (the bot used to resubmit the same contract up to 113x/day).
        self.entry_retry_until = {}
        self.entry_attempts = {}

        # Schwab refresh-token age alerting (7-day lifetime)
        self.last_token_alert_time = 0.0

        # Daily committed-risk budget: executor asks the trade ledger how much stressed risk was placed today
        self.executor.committed_risk_provider = self._committed_risk_today

        # Per-session signal -> order conversion telemetry (reset each ET trading day)
        self._reset_session_conversion_stats(None)

    def get_ny_now(self):
        import zoneinfo
        tz_ny = zoneinfo.ZoneInfo("America/New_York")
        return datetime.datetime.now(tz_ny)

    # Max age of the cached broker clock before falling back to the NYSE calendar
    MARKET_CLOCK_MAX_AGE_SECONDS = 180.0

    def _is_regular_session(self, now_ny):
        """
        True only during regular US equity/options hours. Uses a fresh broker clock when available,
        otherwise falls back to the deterministic NYSE holiday/early-close calendar (failing closed
        if both are unavailable).
        """
        if now_ny.weekday() >= 5:
            return False
        if not (datetime.time(9, 30) <= now_ny.time() < datetime.time(16, 0)):
            return False
        clock_open = getattr(self, "market_clock_open", None)
        clock_age = time.time() - getattr(self, "market_clock_checked_at", 0.0)
        if clock_open is not None and clock_age <= self.MARKET_CLOCK_MAX_AGE_SECONDS:
            return bool(clock_open)
        try:
            return bool(is_nyse_regular_session(now_ny))
        except Exception as e:
            logger.error(f"[MARKET CLOCK] Fallback NYSE calendar failed; failing closed: {e}")
            return False

    async def refresh_market_clock(self):
        """Fetches Alpaca's market clock (is_open) off the event loop and caches it."""
        client = getattr(self.executor, "trading_client", None)
        if not client:
            return
        try:
            clock = await asyncio.to_thread(client.get_clock)
            self.market_clock_open = bool(getattr(clock, "is_open"))
            next_close = getattr(clock, "next_close", None)
            self.market_next_close = next_close if isinstance(next_close, datetime.datetime) else None
            self.market_clock_checked_at = time.time()
            self.market_clock_failed = False
        except Exception as e:
            self.market_clock_failed = True
            logger.warning(f"[MARKET CLOCK] Failed to refresh broker clock; using NYSE calendar fallback: {e}")

    def _is_entry_clock_healthy(self):
        """
        Conservative entry gate: when a live/paper broker client is configured and a broker clock
        refresh failed without a recent valid reading (or the cached clock has been stale beyond
        MAX_STALE_CLOCK_ENTRY_SECONDS), block new entries while keeping exit monitoring active.
        """
        if not getattr(self.executor, "trading_client", None):
            return True
        try:
            max_stale = float(os.getenv("MAX_STALE_CLOCK_ENTRY_SECONDS", "900"))
        except ValueError:
            max_stale = 900.0
        checked_at = getattr(self, "market_clock_checked_at", 0.0) or 0.0
        failed = bool(getattr(self, "market_clock_failed", False))
        if failed and (checked_at <= 0.0 or (time.time() - checked_at) > self.MARKET_CLOCK_MAX_AGE_SECONDS):
            return False
        if checked_at > 0.0 and max_stale > 0.0 and (time.time() - checked_at) > max_stale:
            return False
        return True

    def _in_open_cooldown(self, now_ny):
        if now_ny.weekday() >= 5:
            return False
        try:
            cooldown_mins = int(os.getenv("MARKET_OPEN_COOLDOWN_MINUTES", "15"))
        except ValueError:
            cooldown_mins = 15
        if cooldown_mins <= 0:
            return False
        market_open = datetime.datetime.combine(now_ny.date(), datetime.time(9, 30), tzinfo=now_ny.tzinfo)
        cooldown_end = market_open + datetime.timedelta(minutes=cooldown_mins)
        return market_open <= now_ny < cooldown_end

    def _entry_cutoff_time(self, now_ny):
        """
        Latest ET time for new entries (trader-risk style 'no_entries_after'). Default 15:30, or 30 minutes
        before a fresh broker-reported close or scheduled NYSE early close (12:30 ET on 13:00 ET sessions).
        """
        try:
            hh, mm = os.getenv("ENTRY_CUTOFF_ET", "15:30").split(":")
            cutoff = datetime.time(int(hh), int(mm))
        except (ValueError, AttributeError):
            cutoff = datetime.time(15, 30)
        next_close = getattr(self, "market_next_close", None)
        clock_age = time.time() - getattr(self, "market_clock_checked_at", 0.0)
        used_broker_close = False
        if isinstance(next_close, datetime.datetime) and clock_age <= self.MARKET_CLOCK_MAX_AGE_SECONDS:
            try:
                close_ny = next_close.astimezone(now_ny.tzinfo) if next_close.tzinfo else next_close.replace(tzinfo=now_ny.tzinfo)
                if close_ny.date() == now_ny.date():
                    early = (close_ny - datetime.timedelta(minutes=30)).time()
                    cutoff = min(cutoff, early)
                    used_broker_close = True
            except Exception:
                pass
        if not used_broker_close:
            try:
                cal_close = nyse_session_close_time(now_ny.date())
                if cal_close is not None:
                    close_dt = datetime.datetime.combine(now_ny.date(), cal_close)
                    early = (close_dt - datetime.timedelta(minutes=30)).time()
                    cutoff = min(cutoff, early)
            except Exception:
                pass
        return cutoff

    def _past_entry_cutoff(self, now_ny):
        return now_ny.time() >= self._entry_cutoff_time(now_ny)

    def _entry_throttle_reason(self, ticker, option_symbol=None, now_ny=None):
        """Returns a reason string if a new entry order for this ticker/contract should be skipped, else None."""
        now_ny = now_ny or self.get_ny_now()
        try:
            max_orders = int(os.getenv("MAX_ENTRY_ORDERS_PER_TICKER_PER_DAY", "4"))
        except ValueError:
            max_orders = 4
        attempts = self.__dict__.setdefault("entry_attempts", {}).get((now_ny.date(), ticker), 0)
        if max_orders > 0 and attempts >= max_orders:
            return f"{attempts} entry orders already sent for {ticker} today (limit {max_orders})"
        if option_symbol is not None and time.time() < self.__dict__.setdefault("entry_retry_until", {}).get(option_symbol, 0.0):
            return f"retry cooldown active for {option_symbol} after an unfilled entry"
        return None

    def _record_entry_attempt(self, ticker, now_ny=None):
        now_ny = now_ny or self.get_ny_now()
        key = (now_ny.date(), ticker)
        attempts_map = self.__dict__.setdefault("entry_attempts", {})
        attempts_map[key] = attempts_map.get(key, 0) + 1
        # Drop counters from previous days
        for stale in [k for k in attempts_map if k[0] != now_ny.date()]:
            attempts_map.pop(stale, None)

    def _safe_update_trade(self, order_id, **fields):
        updater = getattr(self.logger, "update_trade_fields", None)
        if callable(updater):
            try:
                updater(order_id, **fields)
            except Exception as e:
                logger.warning(f"[TELEMETRY] Could not record {list(fields)} for {order_id}: {e}")

    def _register_unfilled_entry(self, option_symbol):
        try:
            cooldown = float(os.getenv("ENTRY_RETRY_COOLDOWN_SECONDS", "900"))
        except ValueError:
            cooldown = 900.0
        if cooldown > 0:
            self.__dict__.setdefault("entry_retry_until", {})[option_symbol] = time.time() + cooldown
            logger.info(f"[ENTRY THROTTLE] {option_symbol} unfilled; no re-entry for {cooldown/60:.0f}m.")

    def _entry_record_fields(self, ticker, option_type, bid, ask, limit_price, max_walk_price, quantity, expiration=None):
        """Entry execution context, the exit plan frozen at entry, and the planned (stressed) risk for the ledger."""
        fields = {
            "entry_bid": bid,
            "entry_ask": ask,
            "limit_price": limit_price,
            "max_walk_price": max_walk_price,
            "final_limit_price": limit_price,
            "option_type": option_type,
        }
        try:
            get_source = getattr(self.data_fetcher, "get_cached_options_source", None)
            if callable(get_source):
                source = get_source(ticker, expiration)
                if isinstance(source, str):
                    fields["options_source"] = source
        except Exception:
            pass
        try:
            plan = ExitManager()
            fields.update({
                "plan_take_profit_pct": plan.take_profit_pct,
                "plan_stop_loss_pct": plan.stop_loss_pct,
                "plan_breakeven_trigger_pct": plan.trailing_breakeven_trigger_pct,
                "plan_trailing_activation_pct": plan.trailing_activation_pct,
                "plan_trailing_stop_pct": plan.trailing_stop_pct,
                "plan_min_days_to_expiry": plan.min_days_to_expiry,
            })
        except Exception as e:
            logger.warning(f"[EXIT PLAN] Could not freeze exit plan: {e}")
        stressed = getattr(self.executor, "stressed_loss_dollars", None)
        if callable(stressed):
            try:
                risk = stressed(ask, quantity)
                if isinstance(risk, (int, float)):
                    fields["planned_risk_dollars"] = float(risk)
            except Exception:
                pass
        return fields

    def _committed_risk_today(self):
        """Stressed risk of all entries placed since 00:00 ET today (ledger timestamps are local naive)."""
        now_ny = self.get_ny_now()
        start_ny = datetime.datetime.combine(now_ny.date(), datetime.time(0, 0), tzinfo=now_ny.tzinfo)
        since_local = start_ny.astimezone().replace(tzinfo=None).strftime("%Y-%m-%d %H:%M:%S")
        return self.logger.get_committed_risk_since(since_local)

    def _schwab_token_age_days(self):
        """Age in days of the Schwab login (refresh token lives 7 days), from the token file's creation_timestamp."""
        path = getattr(self.data_fetcher, "schwab_token_path", None)
        if path is not None:
            try:
                path = os.fspath(path)
            except TypeError:
                return None
            if not isinstance(path, (str, bytes)):
                return None
        if not path:
            try:
                from credential_paths import resolve_schwab_token_path
                path = resolve_schwab_token_path(os.getenv("SCHWAB_TOKEN_PATH"), os.path.dirname(os.path.abspath(__file__)))
            except Exception:
                path = None
        if not isinstance(path, (str, bytes)) or not path or not os.path.exists(path):
            return None
        try:
            import json
            with open(path, encoding="utf-8") as fh:
                created = json.load(fh).get("creation_timestamp")
            return None if created is None else (time.time() - float(created)) / 86400.0
        except Exception:
            return None

    def _check_schwab_token_age(self, now_ts=None):
        """Warns from SCHWAB_TOKEN_WARN_DAYS (default 5) and errors at 7 days; alerts at most every 6 hours."""
        now_ts = now_ts if now_ts is not None else time.time()
        age = self._schwab_token_age_days()
        if age is None:
            return None
        try:
            warn_days = float(os.getenv("SCHWAB_TOKEN_WARN_DAYS", "5"))
        except ValueError:
            warn_days = 5.0
        if age < warn_days:
            return None
        expired = age >= 7.0
        message = (
            f"Schwab login is {age:.1f} days old - refresh token "
            + ("has EXPIRED; option chains have fallen back to non-real-time data and entries are blocked. "
               if expired else f"expires in {max(0.0, 7.0 - age):.1f} days. ")
            + "Run login_schwab.py / complete_schwab_login.py and copy schwab_token.json to the VM."
        )
        if now_ts - getattr(self, "last_token_alert_time", 0.0) >= 6 * 3600:
            self.last_token_alert_time = now_ts
            logger.warning(f"[SCHWAB TOKEN] {message}")
            push_webhook("SCHWAB_TOKEN", message, status="ERROR" if expired else "WARNING")
        return message

    def _reset_session_conversion_stats(self, session_date):
        self.session_date = session_date
        self.session_buy_signals = 0
        self.session_orders_submitted = 0
        self.session_execution_vetoes = 0
        self.consecutive_execution_vetoes = 0

    def _roll_session_stats(self, now_ny):
        if getattr(self, "session_date", None) != now_ny.date():
            self._reset_session_conversion_stats(now_ny.date())

    def _health_snapshot(self, now_ts):
        refresh_ages = {
            ticker: now_ts - self.last_successful_options_refresh.get(ticker, 0.0)
            for ticker in TICKERS_TO_WATCH
        }
        quote_ages = {
            ticker: now_ts - self.last_quote_time_by_ticker.get(ticker, 0.0)
            for ticker in TICKERS_TO_WATCH
        }
        elapsed = max(1.0, now_ts - self.last_health_metrics_time)
        evaluation_rate = (self.evaluations_count - self.last_health_metrics_count) / elapsed
        self.last_health_metrics_time = now_ts
        self.last_health_metrics_count = self.evaluations_count
        return {
            "refresh_ages": refresh_ages,
            "quote_ages": quote_ages,
            "stale_options": {ticker: age for ticker, age in refresh_ages.items() if age > 180.0},
            "stale_quotes": {ticker: age for ticker, age in quote_ages.items() if age > 120.0},
            "evaluation_age": now_ts - self.last_evaluation_time if self.last_evaluation_time else 999.0,
            "evaluation_rate": evaluation_rate
        }

    # Option chain sources that carry real-time executable quotes
    REALTIME_OPTION_SOURCES = frozenset({"schwab", "robinhood", "alpaca_opra"})

    def _non_realtime_source_issue(self):
        get_source = getattr(self.data_fetcher, "get_cached_options_source", None)
        if not callable(get_source):
            return None
        non_realtime = {}
        for ticker in TICKERS_TO_WATCH:
            try:
                source = get_source(ticker)
            except Exception:
                source = None
            if source and source not in self.REALTIME_OPTION_SOURCES:
                non_realtime[ticker] = source
        if not non_realtime:
            return None
        by_source = {}
        for ticker, source in non_realtime.items():
            by_source.setdefault(source, []).append(ticker)
        detail = "; ".join(f"{src}: {', '.join(tks)}" for src, tks in sorted(by_source.items()))
        return (
            f"Option chains on non-real-time source ({detail}) - entries blocked; "
            f"renew Schwab token (login_schwab.py) or enable Alpaca OPRA"
        )

    def _conversion_and_source_issues(self, now_ny):
        """
        Watchdog checks beyond feed freshness:
        1. Many BUY signals this session with zero orders submitted, or a sustained streak of
           consecutive portfolio/execution vetoes after an earlier morning order.
        2. Option chains served from a non-real-time source (delayed yfinance / Alpaca indicative),
           which silently blocks all entries (usually an expired Schwab token).
        """
        issues = []
        self._roll_session_stats(now_ny)
        try:
            min_signals = int(os.getenv("WATCHDOG_MIN_BUY_SIGNALS_NO_ORDERS", "20"))
        except ValueError:
            min_signals = 20
        buy_signals = getattr(self, "session_buy_signals", 0)
        orders = getattr(self, "session_orders_submitted", 0)
        consec_vetoes = getattr(self, "consecutive_execution_vetoes", 0)
        if buy_signals >= min_signals and orders == 0:
            issues.append(
                f"{buy_signals} BUY signals this session but 0 orders submitted "
                f"({getattr(self, 'session_execution_vetoes', 0)} execution vetoes) - check PDT/risk vetoes in logs"
            )
        elif orders > 0 and consec_vetoes >= min_signals:
            issues.append(
                f"{consec_vetoes} consecutive BUY signals blocked by execution/risk vetoes after {orders} earlier order(s) "
                f"- check PDT/risk/broker vetoes in logs"
            )

        src_issue = self._non_realtime_source_issue()
        if src_issue:
            issues.append(src_issue)
        return issues

    async def heartbeat(self):
        """Active Health & Telemetry Watchdog monitoring data feed freshness, websocket ticks, and evaluation health."""
        while self.is_running:
            await asyncio.sleep(60)
            await self.refresh_market_clock()
            now_ny = self.get_ny_now()
            is_market_hours = self._is_regular_session(now_ny)
            is_preopen_check = (
                not is_market_hours
                and is_nyse_trading_day(now_ny.date())
                and datetime.time(9, 0) <= now_ny.time() < datetime.time(9, 30)
            )
            self._check_schwab_token_age()

            now_ts = time.time()
            last_quote_age = now_ts - self.last_quote_time if self.last_quote_time > 0 else 999.0
            snapshot = self._health_snapshot(now_ts)
            refresh_ages = snapshot["refresh_ages"]
            quote_ages = snapshot["quote_ages"]
            stale_options = snapshot["stale_options"]
            stale_quotes = snapshot["stale_quotes"]
            evaluation_age = snapshot["evaluation_age"]
            evaluation_rate = snapshot["evaluation_rate"]

            is_healthy = True
            degraded_reasons = []

            if is_market_hours:
                if stale_quotes:
                    is_healthy = False
                    stale_symbols = ", ".join(
                        f"{ticker} ({age:.0f}s)" for ticker, age in stale_quotes.items()
                    )
                    degraded_reasons.append(f"Websocket quotes stale: {stale_symbols}")

                if stale_options:
                    is_healthy = False
                    stale_symbols = ", ".join(
                        f"{ticker} ({age:.0f}s)" for ticker, age in stale_options.items()
                    )
                    degraded_reasons.append(f"Options refresh stale: {stale_symbols}")

                entries_open_window = (
                    not self._in_open_cooldown(now_ny)
                    and not self._past_entry_cutoff(now_ny)
                )
                if entries_open_window and evaluation_age > 180.0:
                    is_healthy = False
                    degraded_reasons.append(f"No option evaluations for {evaluation_age:.0f}s")

                degraded_reasons.extend(self._conversion_and_source_issues(now_ny))
                if degraded_reasons:
                    is_healthy = False
            elif is_preopen_check:
                src_issue = self._non_realtime_source_issue()
                if src_issue:
                    is_healthy = False
                    degraded_reasons.append(f"[Pre-open 09:00-09:30 ET] {src_issue}")

            if not is_healthy:
                logger.critical(f"[HEALTH WATCHDOG] System degraded: {'; '.join(degraded_reasons)}")
                if now_ts - self.last_health_alert_time > 900.0:
                    self.last_health_alert_time = now_ts
                    push_webhook(
                        "HEALTH_DEGRADED",
                        f"**[HEALTH ALERT] Bot Data Feeds Degraded**\n"
                        f"• Issues: {'; '.join(degraded_reasons)}\n"
                        f"• Last Websocket Quote: {last_quote_age:.1f}s ago\n"
                        f"• Max Options Refresh Age: {max(refresh_ages.values()):.1f}s\n"
                        f"• Evaluations/second: {evaluation_rate:.2f}",
                        status="ERROR"
                    )
            else:
                logger.info(
                    f"[HEALTH WATCHDOG] Healthy: True | "
                    f"Max Option Refresh Age: {max(refresh_ages.values()):.1f}s | "
                    f"Max Websocket Quote Age: {max(quote_ages.values()):.1f}s | "
                    f"Evaluations/second: {evaluation_rate:.2f}"
                )

    def _get_latest_option_bid(self, ticker, symbol, fallback_bid):
        """Fetches the latest cached or direct bid for an option contract, falling back to fallback_bid if unavailable."""
        try:
            date_str = symbol[len(ticker):len(ticker)+6]
            exp_str = datetime.datetime.strptime(date_str, "%y%m%d").strftime("%Y-%m-%d")
        except Exception:
            exp_str = None
        try:
            calls, puts, _, _ = self.data_fetcher.get_cached_options_chain(ticker, expiration_date=exp_str)
            for df in (calls, puts):
                if df is not None and not df.empty and 'contractSymbol' in df.columns:
                    matched = df[df['contractSymbol'] == symbol]
                    if not matched.empty:
                        bid_val = matched.iloc[0].get('bid')
                        if bid_val is not None and not pd.isna(bid_val):
                            bid_f = float(bid_val)
                            if math.isfinite(bid_f) and bid_f >= 0.0:
                                return bid_f
        except Exception:
            pass
        try:
            direct_quote_fn = getattr(self.data_fetcher, "get_option_contract_quote", None)
            if callable(direct_quote_fn):
                direct_quote = direct_quote_fn(symbol)
                if isinstance(direct_quote, dict):
                    bid_val = direct_quote.get("bid")
                    if bid_val is not None and not pd.isna(bid_val):
                        bid_f = float(bid_val)
                        if math.isfinite(bid_f) and bid_f >= 0.0:
                            return bid_f
        except Exception:
            pass
        return fallback_bid

    async def _monitor_exit_telemetry_impl(self, order_id, symbol, qty, ticker, entry_price, reason, exit_type, submitted_limit_price, current_bid, expected_exit_price=None, escalation_level=0, prior_exit_qty=0, prior_exit_proceeds=0.0):
        """
        Asynchronously monitors an exit order's execution.
        1. In dry-run: logs fill to SQLite immediately with realized PnL and exit slippage, sends POSITION_CLOSED.
        2. In live/paper: polls Alpaca for up to 30 seconds.
           - On fill: logs exit to SQLite with fill price, realized PnL, and exit slippage, sends POSITION_CLOSED.
           - On timeout:
             - If urgent (STOP_LOSS, TIME_DECAY, 0_DTE_GUARD, DELTA_DRIFT): cancels stale order
               and aggressively replaces with bid/market order, and launches telemetry on the replacement.
             - If non-urgent (PROFIT_TARGET): cancels cleanly to allow re-evaluation next cycle.
        """
        logger.info(f"[EXIT TELEMETRY] Starting exit telemetry monitoring for order {order_id} ({symbol}, escalation_level={escalation_level})...")
        ref_price = expected_exit_price if expected_exit_price is not None else submitted_limit_price

        if not self.executor.trading_client:
            fill_price = submitted_limit_price if submitted_limit_price is not None else 0.0
            pnl_pct = ((fill_price - entry_price) / entry_price) * 100.0 if entry_price > 0 else 0.0
            pnl_dollars = (fill_price - entry_price) * qty * 100.0
            if ref_price and ref_price > 0:
                exit_slippage = fill_price - ref_price
                exit_slippage_pct = (exit_slippage / ref_price) * 100.0
            else:
                exit_slippage = 0.0
                exit_slippage_pct = 0.0

            now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self.logger.log_trade_closed(symbol, order_id, fill_price, now_str, reason, pnl_dollars, pnl_pct, exit_slippage, exit_slippage_pct)
            logger.info(f"[EXIT TELEMETRY] [DRY RUN] Exit logged for {symbol}: Realized PnL: {pnl_pct:.2f}% (${pnl_dollars:.2f}), Slippage: ${exit_slippage:.2f} ({exit_slippage_pct:.2f}%).")
            push_webhook(
                "POSITION_CLOSED",
                f"**[POSITION CLOSED]**\n"
                f"• Option: `{symbol}` ({ticker})\n"
                f"• Fill Price: **${fill_price:.2f}** (Entry: ${entry_price:.2f})\n"
                f"• Realized PnL: **{pnl_pct:+.2f}%** (${pnl_dollars:+.2f})\n"
                f"• Exit Slippage: **${exit_slippage:+.2f}** ({exit_slippage_pct:+.2f}%)\n"
                f"• Reason: {reason}",
                status="SUCCESS"
            )
            return

        # Live/Paper mode polling
        max_attempts = 30
        for attempt in range(max_attempts):
            await asyncio.sleep(1.0)
            try:
                order = await asyncio.to_thread(self.executor.trading_client.get_order_by_id, order_id)
                status = order.status.value.lower() if hasattr(order.status, 'value') else str(order.status).lower()

                if status == 'filled':
                    fill_price = float(order.filled_avg_price) if getattr(order, 'filled_avg_price', None) is not None else (submitted_limit_price or current_bid)
                    raw_filled_qty = int(float(getattr(order, 'filled_qty', 0) or 0))
                    filled_qty = raw_filled_qty if raw_filled_qty > 0 else qty
                    total_exit_qty = prior_exit_qty + filled_qty
                    total_exit_proceeds = prior_exit_proceeds + fill_price * filled_qty
                    average_exit_price = total_exit_proceeds / total_exit_qty if total_exit_qty else fill_price
                    pnl_pct = ((average_exit_price - entry_price) / entry_price) * 100.0 if entry_price > 0 else 0.0
                    pnl_dollars = (average_exit_price - entry_price) * total_exit_qty * 100.0
                    if ref_price and ref_price > 0:
                        exit_slippage = average_exit_price - ref_price
                        exit_slippage_pct = (exit_slippage / ref_price) * 100.0
                    else:
                        exit_slippage = 0.0
                        exit_slippage_pct = 0.0

                    fill_time = getattr(order, 'filled_at', None) or datetime.datetime.now(datetime.timezone.utc)
                    time_str = fill_time.strftime("%Y-%m-%d %H:%M:%S") if hasattr(fill_time, 'strftime') else str(fill_time)

                    self.logger.log_trade_closed(symbol, order_id, average_exit_price, time_str, reason, pnl_dollars, pnl_pct, exit_slippage, exit_slippage_pct)
                    logger.info(f"[EXIT TELEMETRY] Order {order_id} FILLED: {symbol} at average ${average_exit_price:.2f}. Realized PnL: {pnl_pct:.2f}% (${pnl_dollars:.2f}), Slippage: ${exit_slippage:.2f} ({exit_slippage_pct:.2f}%).")

                    push_webhook(
                        "POSITION_CLOSED",
                        f"**[POSITION CLOSED]**\n"
                        f"• Option: `{symbol}` ({ticker})\n"
                        f"• Average Exit Price: **${average_exit_price:.2f}** (Entry: ${entry_price:.2f})\n"
                        f"• Realized PnL: **{pnl_pct:+.2f}%** (${pnl_dollars:+.2f})\n"
                        f"• Exit Slippage: **${exit_slippage:+.2f}** ({exit_slippage_pct:+.2f}%)\n"
                        f"• Reason: {reason}",
                        status="SUCCESS"
                    )
                    return
                elif status in ['canceled', 'expired', 'rejected']:
                    logger.warning(f"[EXIT TELEMETRY] Exit order {order_id} ended with status: {status.upper()}.")
                    return
            except Exception as e:
                logger.error(f"[EXIT TELEMETRY ERROR] Attempt {attempt+1} failed to poll exit order {order_id}: {e}")

        # Timeout: Limit order remained unfilled after 30 seconds
        logger.warning(f"[EXIT TIMEOUT] Limit exit order {order_id} for {symbol} not filled after {max_attempts}s.")

        base_exit_type = exit_type.replace("_ESCALATED", "")
        if base_exit_type in self.URGENT_EXIT_TYPES:
            if escalation_level == 0:
                logger.warning(f"[EXIT ESCALATION] Urgent exit ({exit_type}) for {symbol}. Canceling stale order and replacing with bid/market...")
                latest_bid = await asyncio.to_thread(self._get_latest_option_bid, ticker, symbol, current_bid)
                candidate_bid = round(max(latest_bid, 0.01), 2) if (latest_bid is not None and latest_bid >= 0.0) else None
                if candidate_bid is not None and submitted_limit_price is not None and candidate_bid >= round(float(submitted_limit_price), 2):
                    walked_price = None
                else:
                    walked_price = candidate_bid
                new_order = await asyncio.to_thread(
                    self.executor.close_position, symbol, qty, limit_price=walked_price, replace_existing=True
                )
                if new_order:
                    new_order_id = getattr(new_order, 'id', str(new_order))
                    accumulated_exit_qty = prior_exit_qty
                    accumulated_exit_proceeds = prior_exit_proceeds
                    if new_order_id != order_id:
                        try:
                            replaced_order = await asyncio.to_thread(self.executor.trading_client.get_order_by_id, order_id)
                            replaced_qty = int(float(getattr(replaced_order, 'filled_qty', 0) or 0))
                            replaced_price = float(getattr(replaced_order, 'filled_avg_price', 0.0) or 0.0)
                            accumulated_exit_qty += replaced_qty
                            accumulated_exit_proceeds += replaced_qty * replaced_price
                        except Exception as qe:
                            logger.critical(f"[EXIT ACCOUNTING ERROR] Could not retrieve partial fills for replaced order {order_id}: {qe}")
                    push_webhook(
                        "EXIT_ESCALATION",
                        f"[EXIT ESCALATION]: Stale limit order `{order_id}` for `{symbol}` canceled. Replacement order `{new_order_id}` submitted at **${walked_price if walked_price else 'MKT'}** to enforce {exit_type}.",
                        status="WARNING"
                    )
                    # Asynchronously monitor the replacement order to ensure fill and PnL are recorded
                    try:
                        replacement_qty = abs(int(float(getattr(new_order, 'qty', qty))))
                    except (TypeError, ValueError):
                        replacement_qty = qty
                    asyncio.create_task(self.monitor_exit_telemetry(
                        order_id=new_order_id,
                        symbol=symbol,
                        qty=replacement_qty,
                        ticker=ticker,
                        entry_price=entry_price,
                        reason=f"{reason} (Escalated)",
                        exit_type=f"{base_exit_type}_ESCALATED",
                        submitted_limit_price=walked_price,
                        current_bid=latest_bid,
                        expected_exit_price=ref_price,
                        escalation_level=escalation_level + 1,
                        prior_exit_qty=accumulated_exit_qty,
                        prior_exit_proceeds=accumulated_exit_proceeds
                    ))
                    return True
                else:
                    logger.error(f"[EXIT ESCALATION FAILED] Replacement order could not be placed for {symbol}.")
            else:
                logger.critical(f"[CRITICAL EXIT FAILURE] Escalated exit order {order_id} for {symbol} timed out after replacement! Canceling order.")
                await asyncio.to_thread(self.executor.cancel_order, order_id)
                push_webhook(
                    "CRITICAL_EXIT_FAILURE",
                    f"[CRITICAL EXIT FAILURE]: Escalated exit order `{order_id}` for `{symbol}` timed out and could not be filled. Position remains open and requires manual review!",
                    status="ERROR"
                )
        else:
            # Non-urgent profit target: cancel stale order cleanly to avoid locking position
            timeouts = self.__dict__.setdefault("profit_exit_timeouts", {})
            timeouts[symbol] = timeouts.get(symbol, 0) + 1
            logger.info(f"[EXIT TIMEOUT] Canceling stale take-profit limit order {order_id} for {symbol} so bot can re-evaluate fresh (timeout #{timeouts[symbol]}).")
            await asyncio.to_thread(self.executor.cancel_order, order_id)
        return False

    async def monitor_exit_telemetry(self, order_id, symbol, qty, ticker, entry_price, reason, exit_type, submitted_limit_price, current_bid, expected_exit_price=None, escalation_level=0, prior_exit_qty=0, prior_exit_proceeds=0.0):
        """Wrapper around _monitor_exit_telemetry_impl ensuring exact-once telemetry monitor ownership per symbol."""
        self.active_exit_symbols.add(symbol)
        is_escalated = False
        try:
            is_escalated = await self._monitor_exit_telemetry_impl(
                order_id=order_id,
                symbol=symbol,
                qty=qty,
                ticker=ticker,
                entry_price=entry_price,
                reason=reason,
                exit_type=exit_type,
                submitted_limit_price=submitted_limit_price,
                current_bid=current_bid,
                expected_exit_price=expected_exit_price,
                escalation_level=escalation_level,
                prior_exit_qty=prior_exit_qty,
                prior_exit_proceeds=prior_exit_proceeds
            )
        finally:
            if not is_escalated:
                self.active_exit_symbols.discard(symbol)

    async def position_exit_poller(self):
        """Background task that monitors open positions and dynamically closes them based on exit manager evaluation."""
        from exit_manager import ExitManager
        from pricing_models import PricingModels
        import sqlite3
        import numpy as np

        exit_mgr = ExitManager()
        logger.info("Background position exit poller started.")

        while self.is_running:
            try:
                # Run exit check every 15 seconds
                await asyncio.sleep(15)

                if not self.executor.trading_client:
                    # Dry-run mode
                    continue

                # Exits only run in the regular session: outside it option quotes are stale and orders cannot fill
                # (the bot previously re-sent exit orders every ~45s all weekend).
                if not self._is_regular_session(self.get_ny_now()):
                    continue

                positions = await asyncio.to_thread(self.executor.trading_client.get_all_positions)
                if not positions:
                    exit_mgr.peak_bid_by_symbol.clear()
                    self.__dict__.setdefault("profit_exit_timeouts", {}).clear()
                    await asyncio.to_thread(self.logger.clear_exit_peak_bids)
                    continue
                active_symbols = {position.symbol for position in positions}
                timeouts = self.__dict__.setdefault("profit_exit_timeouts", {})
                for closed_symbol in set(timeouts) - active_symbols:
                    timeouts.pop(closed_symbol, None)
                for stale_symbol in set(exit_mgr.peak_bid_by_symbol) - active_symbols:
                    exit_mgr.forget_position(stale_symbol)
                for stale_symbol in active_symbols:
                    if stale_symbol not in exit_mgr.peak_bid_by_symbol:
                        peak_bid = await asyncio.to_thread(self.logger.get_exit_peak_bid, stale_symbol)
                        if peak_bid is not None:
                            exit_mgr.peak_bid_by_symbol[stale_symbol] = peak_bid
                with sqlite3.connect(self.logger.db_file, timeout=15.0) as conn:
                    persisted_symbols = {
                        row[0] for row in conn.execute("SELECT option_symbol FROM position_exit_state")
                    }
                for stale_symbol in persisted_symbols - active_symbols:
                    await asyncio.to_thread(self.logger.delete_exit_peak_bid, stale_symbol)

                # Fetch VIX and Macro Weather
                vix = None
                if hasattr(self.data_fetcher, 'get_vix_value'):
                    vix = self.data_fetcher.get_vix_value()
                if vix is None:
                    # Fallback to direct check
                    vix_ok = not self.data_fetcher.check_vix()
                    vix = 35.0 if not vix_ok else 20.0
                macro_ok = self.data_fetcher.check_macro_weather()

                for p in positions:
                    symbol = p.symbol
                    if symbol in self.active_exit_symbols:
                        logger.debug(f"[MONITOR] [{symbol}] Skipping exit evaluation: Active exit order is already being monitored.")
                        continue
                    qty = int(p.qty)
                    ticker = extract_ticker_from_occ(symbol)

                    # Parse Expiration date from symbol
                    exp_date = None
                    try:
                        date_str = symbol[len(ticker):len(ticker)+6]
                        exp_date = datetime.datetime.strptime(date_str, "%y%m%d").date()
                    except Exception as e:
                        logger.error(f"[0 DTE GUARD ERROR] Failed to parse expiration for {symbol}: {e}")

                    # 0 DTE Pin Risk Emergency Guard
                    if exp_date is not None:
                        now_ny = self.get_ny_now()
                        if exp_date == now_ny.date() and now_ny.time() >= datetime.time(15, 30):
                            logger.warning(f"[0 DTE GUARD] Emergency liquidation triggered for expiring position {symbol}. Time: {now_ny}")
                            order = await asyncio.to_thread(self.executor.close_position, symbol, qty)
                            if order is not None:
                                push_webhook(
                                    "EXIT_ORDER_SUBMITTED",
                                    f"**[0 DTE EMERGENCY EXIT SUBMITTED]**\n"
                                    f"Submitted emergency exit order for **{qty}** contracts of `{symbol}` (underlying: `{ticker}`) expiring today to avoid auto-exercise/pin risk.",
                                    status="WARNING"
                                )
                                asyncio.create_task(self.monitor_exit_telemetry(
                                    order_id=getattr(order, 'id', str(order)),
                                    symbol=symbol,
                                    qty=qty,
                                    ticker=ticker,
                                    entry_price=float(getattr(p, 'avg_entry_price', 0.0)),
                                    reason="0 DTE Emergency Pin Risk Guard",
                                    exit_type="0_DTE_GUARD",
                                    submitted_limit_price=None,
                                    current_bid=0.0,
                                    expected_exit_price=float(getattr(p, 'current_price', 0.0) or 0.0)
                                ))
                            continue

                    # 1. Join with database entry metadata
                    with sqlite3.connect(self.logger.db_file, timeout=15.0) as conn:
                        cursor = conn.cursor()
                        cursor.execute(
                            "SELECT fill_price, fill_delta, fill_theta FROM trades WHERE option_symbol = ? AND status IN ('FILLED', 'PARTIALLY_FILLED') ORDER BY fill_timestamp DESC LIMIT 1",
                            (symbol,)
                        )
                        row = cursor.fetchone()

                    if row:
                        entry_price, entry_delta, entry_theta = row
                    else:
                        entry_price = float(p.avg_entry_price)
                        entry_delta, entry_theta = None, None

                    # 2. Query DataFetcher for current market data
                    ticker = extract_ticker_from_occ(symbol)
                    exp_str = exp_date.strftime("%Y-%m-%d") if exp_date is not None else None
                    calls, puts, chain_ts, _ = self.data_fetcher.get_cached_options_chain(ticker, expiration_date=exp_str)
                    try:
                        max_exit_quote_age = float(os.getenv("MAX_EXIT_QUOTE_AGE_SECONDS", "60"))
                    except ValueError:
                        max_exit_quote_age = 60.0
                    quote_age = (time.time() - chain_ts) if isinstance(chain_ts, (int, float)) and chain_ts > 0 else float("inf")

                    # The background poller only refreshes each ticker's default expiration, so a position in another
                    # expiration must be refreshed here whenever its cached chain is missing or stale.
                    is_in_calls = calls is not None and not calls.empty and (symbol in calls['contractSymbol'].values)
                    is_in_puts = puts is not None and not puts.empty and (symbol in puts['contractSymbol'].values)
                    if exp_str and (not (is_in_calls or is_in_puts) or quote_age > max_exit_quote_age):
                        why = "not found in cache" if not (is_in_calls or is_in_puts) else f"stale ({quote_age:.0f}s old)"
                        logger.info(f"[MONITOR] [{symbol}] Option chain for {ticker} ({exp_str}) {why}. Fetching on demand...")
                        refreshed = await asyncio.to_thread(self.data_fetcher.update_options_cache, ticker, exp_str)
                        if refreshed:
                            self.last_successful_options_refresh[ticker] = time.time()
                        calls, puts, chain_ts, _ = self.data_fetcher.get_cached_options_chain(ticker, expiration_date=exp_str)
                        quote_age = (time.time() - chain_ts) if isinstance(chain_ts, (int, float)) and chain_ts > 0 else float("inf")

                    # Find matching contract to get current bid/ask/mid and IV
                    current_bid = 0.0
                    current_ask = 0.0
                    current_iv = 0.30

                    matched_found = False
                    if quote_age <= max_exit_quote_age:
                        if calls is not None and not calls.empty:
                            matched = calls[calls['contractSymbol'] == symbol]
                            if not matched.empty:
                                current_bid = float(matched.iloc[0].get('bid', 0.0))
                                current_ask = float(matched.iloc[0].get('ask', 0.0))
                                current_iv = float(matched.iloc[0].get('impliedVolatility', 0.30))
                                matched_found = True

                        if not matched_found:
                            if puts is not None and not puts.empty:
                                matched = puts[puts['contractSymbol'] == symbol]
                                if not matched.empty:
                                    current_bid = float(matched.iloc[0].get('bid', 0.0))
                                    current_ask = float(matched.iloc[0].get('ask', 0.0))
                                    current_iv = float(matched.iloc[0].get('impliedVolatility', 0.30))
                                    matched_found = True

                    # Fallback for deep-ITM/OTM open positions omitted from near-ATM chain windows (B7a)
                    if not matched_found:
                        direct_quote_fn = getattr(self.data_fetcher, "get_option_contract_quote", None)
                        if callable(direct_quote_fn):
                            direct_quote = await asyncio.to_thread(direct_quote_fn, symbol)
                            if isinstance(direct_quote, dict):
                                dq_ts = direct_quote.get("timestamp", 0.0)
                                dq_age = (time.time() - dq_ts) if isinstance(dq_ts, (int, float)) and dq_ts > 0 else float("inf")
                                if dq_age <= max_exit_quote_age:
                                    current_bid = float(direct_quote.get("bid", 0.0))
                                    current_ask = float(direct_quote.get("ask", 0.0))
                                    current_iv = float(direct_quote.get("impliedVolatility", 0.30))
                                    matched_found = True
                                    self.last_successful_options_refresh[ticker] = time.time()
                                    logger.info(
                                        f"[MONITOR] [{symbol}] Resolved exit quote via direct contract lookup "
                                        f"(source={direct_quote.get('source')}, bid={current_bid:.2f}, ask={current_ask:.2f})."
                                    )

                    if not matched_found:
                        if quote_age > max_exit_quote_age:
                            logger.warning(
                                f"[MONITOR] [{symbol}] Option quote is {quote_age:.0f}s old (limit {max_exit_quote_age:.0f}s) after refresh attempt. "
                                f"Skipping exit evaluation rather than trading on a stale quote."
                            )
                        else:
                            logger.warning(
                                f"[MONITOR] [{symbol}] No executable bid/ask quote found in options chain or direct quote lookup for {symbol} "
                                f"(exp={exp_str}). Skipping exit evaluation to prevent trading on fabricated quotes."
                            )
                        continue

                    # Validate bid/ask quote integrity
                    if current_bid < 0.0 or current_ask <= 0.0 or current_bid > current_ask:
                        logger.warning(
                            f"[MONITOR] [{symbol}] Invalid or crossed quote (bid={current_bid}, ask={current_ask}). "
                            f"Skipping exit check."
                        )
                        continue

                    current_mid = (current_bid + current_ask) / 2.0

                    # Informational spread check: warn if spread is wide, but do not abort exit evaluation to preserve stop-loss protection
                    spread_pct = (current_ask - current_bid) / current_mid if current_mid > 0 else 0.0
                    max_allowed_spread = 0.15
                    if hasattr(self.data_fetcher, 'TICKER_SPREAD_LIMITS'):
                        max_allowed_spread = self.data_fetcher.TICKER_SPREAD_LIMITS.get(ticker, 0.15)
                    else:
                        try:
                            from signal_generator import SignalGenerator
                            max_allowed_spread = SignalGenerator.TICKER_SPREAD_LIMITS.get(ticker, 0.15)
                        except:
                            pass

                    if spread_pct > max_allowed_spread:
                        logger.warning(f"[MONITOR] [{symbol}] Wide spread detected ({spread_pct*100:.1f}% > {max_allowed_spread*100:.1f}%). Proceeding with exit evaluation to preserve stop-loss protection.")

                    # Calculate current Greeks
                    S = self.data_fetcher.fetch_stock_price(ticker)

                    # Calculate Days to Expiry and T (using ET date, not host UTC date)
                    if exp_date is not None:
                        days_to_expiry = (exp_date - self.get_ny_now().date()).days
                        T = max(0.001, days_to_expiry / 365.0)
                    else:
                        days_to_expiry = 14
                        T = 14 / 365.0

                    raw_q_exit = (
                        self.data_fetcher.get_cached_dividend_yield(ticker)
                        if hasattr(self.data_fetcher, "get_cached_dividend_yield")
                        else 0.0
                    )
                    div_q_exit = (
                        float(raw_q_exit)
                        if isinstance(raw_q_exit, (int, float)) and not isinstance(raw_q_exit, bool) and math.isfinite(float(raw_q_exit)) and float(raw_q_exit) >= 0.0
                        else 0.0
                    )
                    include_jump_exit = os.getenv("INCLUDE_MERTON_JUMP", "True").lower() in ("true", "1", "yes")
                    sigma = np.clip(current_iv, 0.01, 1.5)
                    pm = PricingModels(
                        S=S,
                        K=float(symbol[-8:])/1000.0 if symbol[-8:].isdigit() else S,
                        T=T,
                        r=float(os.getenv("RISK_FREE_RATE", "0.04")),
                        sigma=sigma,
                        q=div_q_exit
                    )
                    try:
                        opt_type_exit = 'put' if (isinstance(symbol, str) and len(symbol) >= 9 and symbol[-9].upper() == 'P') else 'call'
                        current_delta, _, current_theta = pm.calculate_greeks(opt_type_exit, include_jump=include_jump_exit)
                    except:
                        current_delta, current_theta = entry_delta, entry_theta

                    # Fetch technical indicators
                    rsi, macd_hist = self.data_fetcher.get_cached_technicals(ticker)[:2]
                    raw_atr_exit = self.data_fetcher.get_cached_atr(ticker) if hasattr(self.data_fetcher, "get_cached_atr") else None
                    atr_exit = (
                        float(raw_atr_exit)
                        if isinstance(raw_atr_exit, (int, float)) and not isinstance(raw_atr_exit, bool) and math.isfinite(float(raw_atr_exit))
                        else None
                    )

                    # 3. Evaluate Exit rules (with the exit plan frozen at entry, when recorded)
                    trade_plan = None
                    get_plan = getattr(self.logger, "get_trade_plan", None)
                    if callable(get_plan):
                        try:
                            trade_plan = await asyncio.to_thread(get_plan, symbol)
                        except Exception as e:
                            logger.warning(f"[EXIT PLAN] Could not load plan for {symbol}: {e}")
                    exit_kwargs = dict(
                        symbol=symbol,
                        entry_price=entry_price,
                        entry_delta=entry_delta,
                        entry_theta=entry_theta,
                        current_mid=current_mid,
                        current_bid=current_bid,
                        current_ask=current_ask,
                        current_delta=current_delta,
                        current_theta=current_theta,
                        days_to_expiry=days_to_expiry,
                        vix=vix,
                        macro_ok=macro_ok,
                        rsi=rsi,
                        macd_hist=macd_hist,
                        plan=trade_plan if isinstance(trade_plan, dict) else None,
                    )
                    if atr_exit is not None:
                        exit_kwargs["atr"] = atr_exit
                    decision = exit_mgr.evaluate_exit(**exit_kwargs)
                    peak_bid = exit_mgr.peak_bid_by_symbol.get(symbol)
                    if peak_bid is not None:
                        await asyncio.to_thread(self.logger.save_exit_peak_bid, symbol, peak_bid)

                    if decision and decision.get("action") == "SELL":
                        reason = decision.get("reason", "Unknown")
                        exit_type = decision.get("exit_type", "MANUAL")
                        logger.warning(f"[EXIT TRIGGERED] Closing position for {symbol}. Reason: {reason} (Type: {exit_type})")

                        # Urgent risk exits start at the executable bid; discretionary exits rest at midpoint until they
                        # have timed out PROFIT_EXIT_ESCALATE_AFTER times, then they are priced at the bid too.
                        try:
                            escalate_after = int(os.getenv("PROFIT_EXIT_ESCALATE_AFTER", "3"))
                        except ValueError:
                            escalate_after = 3
                        prior_timeouts = self.__dict__.setdefault("profit_exit_timeouts", {}).get(symbol, 0)
                        urgent_exit = exit_type in self.URGENT_EXIT_TYPES or (escalate_after > 0 and prior_timeouts >= escalate_after)
                        if urgent_exit and exit_type not in self.URGENT_EXIT_TYPES:
                            logger.warning(f"[EXIT ESCALATION] {symbol} {exit_type} exit timed out {prior_timeouts}x at midpoint; pricing at bid.")
                        exit_limit_price = (
                            round(max(current_bid, 0.01) if urgent_exit else current_mid, 2)
                            if (current_bid if urgent_exit else current_mid) > 0.0 else None
                        )
                        # No exit monitor owns this symbol (checked above), so any working sell order is an orphan
                        # (e.g. left over from before a restart) and is replaced instead of blocking the exit forever.
                        order = await asyncio.to_thread(
                            self.executor.close_position, symbol, qty, limit_price=exit_limit_price, replace_existing=True
                        )
                        if order is not None:
                            # Register 6-hour session lockout on defensive risk-off exits, or 45m on standard exits
                            is_defensive_stop = exit_type in ("STOP_LOSS", "MOMENTUM_REVERSAL", "DELTA_DRIFT")
                            default_cooldown = float(os.getenv("STOP_LOSS_COOLDOWN_SECONDS", "21600.0")) if is_defensive_stop else 2700.0
                            cooldown_end = time.time() + default_cooldown
                            cooldown_label = f"{int(default_cooldown // 60)}m"
                            self.exit_cooldowns[symbol] = cooldown_end
                            self.exit_cooldowns[ticker] = cooldown_end
                            logger.info(f"[LOCKOUT] Registered {cooldown_label} cooldown for {symbol} and ticker {ticker}")

                            limit_label = "bid limit" if urgent_exit else "mid limit"
                            price_str = f"${exit_limit_price:.2f}" if exit_limit_price is not None else "MKT"
                            est_exit_ref = exit_limit_price if exit_limit_price is not None else (current_bid if urgent_exit else current_mid)
                            est_pnl_pct = ((est_exit_ref - entry_price) / entry_price) * 100.0 if entry_price > 0 else 0.0
                            push_webhook(
                                "EXIT_ORDER_SUBMITTED",
                                f"Exit order submitted: **SELL {qty}** contracts of `{symbol}` (underlying: `{ticker}`) at {limit_label} **{price_str}**\n"
                                f"• Target Price: {price_str} (Est. PnL: {est_pnl_pct:.2f}%)\n"
                                f"• Reason: {reason} (Type: {exit_type})\n"
                                f"• Status: Submitted to broker (awaiting fill)\n"
                                f"• Lockout: {cooldown_label} re-entry cooldown activated.",
                                status="INFO"
                            )

                            # Spawn telemetry monitor to track the exit order fill & update SQLite
                            asyncio.create_task(self.monitor_exit_telemetry(
                                order_id=getattr(order, 'id', str(order)),
                                symbol=symbol,
                                qty=qty,
                                ticker=ticker,
                                entry_price=entry_price,
                                reason=reason,
                                exit_type=exit_type,
                                submitted_limit_price=exit_limit_price,
                                current_bid=current_bid,
                                expected_exit_price=exit_limit_price
                            ))
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"[MONITOR ERROR] Exception in position exit poller: {e}")

    async def options_poller(self):
        """Background task that independently polls options data in parallel on a rapid cadence (default 15s)."""
        options_interval = float(os.getenv("OPTIONS_REFRESH_INTERVAL_SECONDS", "15.0"))
        while self.is_running:
            tasks = []
            for ticker in TICKERS_TO_WATCH:
                tasks.append(asyncio.to_thread(self.data_fetcher.update_options_cache, ticker))

            results = await asyncio.gather(*tasks, return_exceptions=True)
            for ticker, res in zip(TICKERS_TO_WATCH, results):
                if isinstance(res, Exception):
                    logger.error(f"[POLLER ERROR] Failed to update options for {ticker}: {res}")
                elif res:
                    self.last_successful_options_refresh[ticker] = time.time()
                    logger.info(f"[POLLER] Refreshed options cache for {ticker}")

            await asyncio.sleep(options_interval)

    async def technicals_poller(self):
        """Background task that polls technicals, macro weather, and VIX every 15 minutes."""
        while self.is_running:
            tasks = []
            for ticker in TICKERS_TO_WATCH:
                tasks.append(asyncio.to_thread(self.data_fetcher.update_technicals_cache, ticker))

            # Pre-warm and refresh macro weather and VIX in the background
            tasks.append(asyncio.to_thread(self.data_fetcher.check_macro_weather, True))
            tasks.append(asyncio.to_thread(self.data_fetcher.check_vix, True))

            items = list(TICKERS_TO_WATCH) + ["MACRO_WEATHER", "VIX"]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for item, res in zip(items, results):
                if isinstance(res, Exception):
                    logger.error(f"[POLLER ERROR] Failed background refresh for {item}: {res}")
            # Periodic daily database maintenance (pruning evaluations older than 7 days)
            if time.time() - getattr(self, 'last_db_prune', 0.0) > 86400:
                try:
                    await asyncio.to_thread(self.logger.prune_evaluations, 7, True)
                    self.last_db_prune = time.time()
                except Exception as e:
                    logger.error(f"[DB MAINTENANCE] Daily evaluation pruning failed; will retry: {e}")

            await asyncio.sleep(900)

    async def on_quote(self, data):
        """Asynchronous callback triggered instantly by the Alpaca StockDataStream."""
        ticker = data.symbol
        if ticker not in TICKERS_TO_WATCH:
            return
        quote_time = time.time()
        self.last_quote_time = quote_time
        self.last_quote_time_by_ticker[ticker] = quote_time

        # Regular-session gate: the stock stream also delivers pre-market/after-hours quotes, but options
        # only trade 9:30-16:00 ET, so entry orders sent outside the session sit unfilled and get cancelled.
        now_ny = self.get_ny_now()
        if not self._is_regular_session(now_ny):
            return
        if not self._is_entry_clock_healthy():
            logger.warning(f"[MARKET CLOCK] Skipping new entry evaluation for {ticker}: broker clock failed or is excessively stale.")
            return
        self._roll_session_stats(now_ny)

        # Debounce logic: 5-second cooldown per ticker
        now = time.monotonic()
        if now - self.last_evaluated.get(ticker, 0) < 5.0:
            return
        self.last_evaluated[ticker] = now

        # Post-Exit Lockout check (prevents over-trading after position closes)
        ticker_lockout = self.exit_cooldowns.get(ticker, 0)
        if time.time() < ticker_lockout:
            mins_left = (ticker_lockout - time.time()) / 60.0
            logger.debug(f"[LOCKOUT] Skipping {ticker} evaluations ({mins_left:.1f}m remaining in post-exit cooldown).")
            return

        # Market-Open Cooldown check (Mon-Fri)
        if self._in_open_cooldown(now_ny):
            logger.debug(f"[COOLDOWN] Skipping options evaluation for {ticker} during market open cooldown (Time: {now_ny.strftime('%H:%M:%S')})")
            return

        # Late-session entry cutoff
        if self._past_entry_cutoff(now_ny):
            logger.debug(f"[CUTOFF] Skipping new entries for {ticker} after {self._entry_cutoff_time(now_ny).strftime('%H:%M')} ET")
            return

        # Per-ticker daily entry-order cap
        throttle = self._entry_throttle_reason(ticker, now_ny=now_ny)
        if throttle:
            logger.debug(f"[ENTRY THROTTLE] Skipping {ticker}: {throttle}")
            return

        raw_ask = getattr(data, "ask_price", None)
        try:
            ask_quote = float(raw_ask)
        except (TypeError, ValueError):
            ask_quote = float("nan")
        if not math.isfinite(ask_quote) or ask_quote <= 0.0:
            # Zero/missing ask quotes would corrupt the realtime price cache and break log(S/K) in the scanner
            logger.debug(f"[QUOTE] Skipping {ticker} quote with non-positive ask ({raw_ask!r}).")
            return

        raw_bid = getattr(data, "bid_price", None)
        if isinstance(raw_bid, (int, float)) and not isinstance(raw_bid, bool):
            bid_quote = float(raw_bid)
            if not math.isfinite(bid_quote) or bid_quote <= 0.0 or bid_quote > ask_quote:
                logger.debug(
                    f"[QUOTE] Skipping {ticker} quote with invalid/crossed stock bid/ask "
                    f"(bid={raw_bid!r}, ask={raw_ask!r})."
                )
                return
            stock_mid = (bid_quote + ask_quote) / 2.0
            try:
                max_stock_spread_bps = float(os.getenv("MAX_STOCK_SPREAD_BPS", "50.0"))
            except ValueError:
                max_stock_spread_bps = 50.0
            spread_bps = ((ask_quote - bid_quote) / stock_mid) * 10000.0 if stock_mid > 0.0 else 0.0
            if max_stock_spread_bps > 0.0 and spread_bps > max_stock_spread_bps:
                logger.debug(
                    f"[QUOTE] Skipping {ticker} quote with wide stock spread "
                    f"({spread_bps:.1f} bps > {max_stock_spread_bps:.1f} bps limit)."
                )
                return
            stock_price = stock_mid
        else:
            stock_price = ask_quote

        # 1. Update Data Layer instantly
        self.data_fetcher.update_realtime_price(ticker, stock_price)

        # 2. Retrieve background-polled option chain
        calls, puts, fetch_timestamp, expiration = self.data_fetcher.get_cached_options_chain(ticker)

        # Freshness guard: If cached chain is older than 20 seconds, trigger on-demand refresh
        # to ensure signal_generator's 30s freshness veto is never tripped by background poll jitter
        cache_age = time.time() - fetch_timestamp if fetch_timestamp else 999.0
        if cache_age > 20.0:
            logger.info(f"[FEED] Options cache for {ticker} is {cache_age:.1f}s old. Refreshing on demand before evaluation...")
            updated = await asyncio.to_thread(self.data_fetcher.update_options_cache, ticker)
            if updated:
                self.last_successful_options_refresh[ticker] = time.time()
                calls, puts, fetch_timestamp, expiration = self.data_fetcher.get_cached_options_chain(ticker)

        # Determine directional regime: scan Puts in short-term downtrends (S < 20-day SMA and not rallying intraday) when enabled, else Calls
        sma_20 = self.data_fetcher.get_cached_sma_20(ticker) if hasattr(self.data_fetcher, "get_cached_sma_20") else None
        sma_200 = self.data_fetcher.get_cached_sma_200(ticker) if hasattr(self.data_fetcher, "get_cached_sma_200") else None
        today_open = self.data_fetcher.get_cached_today_open(ticker) if hasattr(self.data_fetcher, "get_cached_today_open") else None
        enable_puts = os.getenv("ENABLE_PUT_TRADING", "True").lower() in ("true", "1", "yes")
        put_sma200_filter = os.getenv("PUT_SMA200_REGIME_FILTER", "False").lower() in ("true", "1", "yes")
        try:
            hyst_pct = float(os.getenv("BEARISH_SMA_HYSTERESIS_PCT", "0.01"))
        except ValueError:
            hyst_pct = 0.01
        entry_mode = os.getenv("ENTRY_SIGNAL_MODE", "momentum").strip().lower() or "momentum"
        side_kwargs = {}
        if entry_mode != "momentum":
            side_kwargs["entry_mode"] = entry_mode
            side_kwargs["rsi_2"] = (
                self.data_fetcher.get_cached_rsi_2(ticker)
                if hasattr(self.data_fetcher, "get_cached_rsi_2") else None
            )
        option_type = choose_option_side(
            stock_price, sma_20, today_open,
            puts_available=(puts is not None and not puts.empty),
            enable_puts=enable_puts,
            sma_200=sma_200,
            put_sma200_filter=put_sma200_filter,
            sma_hysteresis_pct=hyst_pct,
            **side_kwargs,
        )
        chain_df = puts if option_type == "put" else calls

        if chain_df is None or chain_df.empty or not expiration:
            return # Data not polled yet

        self.evaluations_count += 1
        self.last_evaluation_time = time.time()

        # Rank executable, liquid candidates in the target |delta| band instead of
        # relying on the single nearest-to-ATM strike.
        from pricing_models import PricingModels
        expiry_date = pd.to_datetime(expiration, errors="coerce")
        if pd.isna(expiry_date):
            logger.error(f"[SCANNER] Invalid expiration {expiration!r} for {ticker}; skipping scan.")
            return
        days_to_expiry = max(1, (expiry_date.date() - now_ny.date()).days)
        risk_free_rate = float(os.getenv("RISK_FREE_RATE", "0.04"))
        realized_vol = self.data_fetcher.get_cached_realized_vol(ticker)
        raw_q = self.data_fetcher.get_cached_dividend_yield(ticker) if hasattr(self.data_fetcher, "get_cached_dividend_yield") else 0.0
        div_q = float(raw_q) if isinstance(raw_q, (int, float)) and not isinstance(raw_q, bool) and math.isfinite(float(raw_q)) and float(raw_q) >= 0.0 else 0.0
        # Shared with options_backtester.py so live and backtest pick identical candidates
        rank_kwargs = {"max_candidates": 5, "logger": logger, "ticker": ticker, "dividend_yield": div_q}
        if os.getenv("SCANNER_DELTA_BAND", "").strip():
            rank_kwargs["delta_band"] = parse_delta_band()
        sorted_candidates = rank_option_candidates(
            chain_df, stock_price, days_to_expiry, option_type, risk_free_rate, realized_vol,
            **rank_kwargs
        )

        for candidate in sorted_candidates:
            candidate_call = candidate["row"]
            strike = candidate_call['strike']
            market_price = candidate_call['lastPrice']
            bid = candidate_call['bid']
            ask = candidate_call['ask']
            option_symbol = candidate_call['contractSymbol']

            # Check contract-level lockout
            contract_lockout = self.exit_cooldowns.get(option_symbol, 0)
            if time.time() < contract_lockout:
                continue
            if time.time() < getattr(self, "entry_retry_until", {}).get(option_symbol, 0.0):
                continue

            implied_vol = candidate_call.get('impliedVolatility')
            if implied_vol is None or pd.isna(implied_vol) or implied_vol <= 0.0:
                implied_vol = self.data_fetcher.get_cached_realized_vol(ticker)

            options_age_seconds = time.time() - fetch_timestamp

            # 3. Route to Strategy/Signal Layer
            eval_kwargs = dict(
                ticker=ticker,
                option_symbol=option_symbol,
                strike=strike,
                expiration=expiration,
                market_price=market_price,
                bid=bid,
                ask=ask,
                options_age_seconds=options_age_seconds,
                risk_free_rate=float(os.getenv("RISK_FREE_RATE", "0.04")),
                implied_vol=implied_vol
            )
            if option_type != "call":
                eval_kwargs["option_type"] = option_type
            signal = self.strategy.evaluate_option(**eval_kwargs)

            # Track veto decisions and check for high-priority veto alerts
            if signal.get('action') == 'VETO':
                reason = signal.get('reason', 'Unknown')
                group_reason = reason.split('(')[0].strip()
                self.veto_counts[group_reason] = self.veto_counts.get(group_reason, 0) + 1

                # High-priority Vetoes: Undervalued options vetoed by technicals or Quiver Congressional signals
                if any(x in reason for x in ["Overbought", "Oversold", "Negative MACD", "Positive MACD", "Quiver"]):
                    push_webhook(
                        "HIGH_PRIORITY_VETO",
                        f"Option `{option_symbol}` (underlying: `{ticker}`) was undervalued (Market: ${market_price:.2f}, "
                        f"FV: ${signal.get('fair_value', 0.0):.2f}) but was vetoed:\n"
                        f"• Reason: {reason}",
                        status="WARNING"
                    )
                # Continue scanning next adjacent strike
                continue

            # 4. Route to Execution Layer
            if signal.get('action') == 'BUY':
                self.session_buy_signals = getattr(self, "session_buy_signals", 0) + 1
                # Pre-flight quote verification: strictly require finite, positive, uncrossed bid/ask
                try:
                    bid_f = float(bid) if bid is not None else float('nan')
                    ask_f = float(ask) if ask is not None else float('nan')
                except (ValueError, TypeError):
                    logger.warning(f"[ORDER VETO] Non-numeric bid/ask quotes for {option_symbol} (bid={bid}, ask={ask}). Trying next strike.")
                    continue

                if not (math.isfinite(bid_f) and math.isfinite(ask_f) and bid_f >= 0.02 and ask_f > 0.0 and ask_f >= bid_f):
                    logger.warning(f"[ORDER VETO] Invalid or crossed quotes for {option_symbol} (bid={bid_f:.2f}, ask={ask_f:.2f}). Trying next strike.")
                    continue

                size_mod = signal.get('size_modifier', 1.0)
                # Size conservatively against executable ask quote, not stale lastPrice fallback
                quantity = self.executor.calculate_position_size(option_price=ask_f, size_modifier=size_mod)
                if quantity <= 0:
                    logger.warning(
                        f"[SIZING VETO] Sizing for {option_symbol} resulted in 0 contracts "
                        f"(Price: ${ask_f:.2f}, Portfolio: ${self.executor.get_portfolio_value():.2f}). Trying next strike."
                    )
                    continue

                # Calculate midpoint limit price strictly from confirmed bid/ask (no lastPrice fallback)
                midpoint_price = round((bid_f + ask_f) / 2.0, 2)

                # Determine dynamic walking ceiling:
                fair_val = signal.get('fair_value')
                required_edge = signal.get('required_edge_pct')
                if required_edge is None:
                    spread_pct = (ask_f - bid_f) / midpoint_price if midpoint_price > 0 else 0.0
                    required_edge = 0.04 + (spread_pct * 0.4)

                if fair_val and fair_val > 0:
                    walk_ceiling = round(fair_val * (1.0 - required_edge), 2)
                else:
                    logger.warning(f"[ENTRY VETO] Missing or non-positive fair value in BUY signal for {option_symbol}. Trying next strike.")
                    continue

                # Safety veto: If midpoint price exceeds the required-edge ceiling,
                # entering at midpoint or walking higher gives up the qualified statistical edge.
                if midpoint_price > walk_ceiling:
                    logger.warning(
                        f"[ENTRY VETO] Initial midpoint ${midpoint_price:.2f} exceeds required-edge ceiling ${walk_ceiling:.2f} "
                        f"(Required edge: {required_edge*100:.1f}%) for {option_symbol}. Trying next strike."
                    )
                    continue

                limit_price = midpoint_price
                max_walk_price = round(min(walk_ceiling, ask_f), 2)

                submitted_at = datetime.datetime.now(datetime.timezone.utc)
                order = self.executor.execute_trade(
                    ticker=ticker,
                    symbol=option_symbol,
                    quantity=quantity,
                    side='buy',
                    delta=signal.get('delta', 0),
                    gamma=signal.get('gamma', 0),
                    theta=signal.get('theta', 0),
                    price=ask_f,
                    limit_price=limit_price
                )
                if order is not None:
                    self.session_orders_submitted = getattr(self, "session_orders_submitted", 0) + 1
                    self.consecutive_execution_vetoes = 0
                    self._record_entry_attempt(ticker, now_ny)
                    self.logger.log_trade_submitted(
                        order_id=order.id,
                        ticker=ticker,
                        symbol=option_symbol,
                        signal_price=ask_f,
                        signal_ivr=signal.get('iv_rank', 50.0),
                        signal_delta=signal.get('delta', 0.0),
                        signal_theta=signal.get('theta', 0.0),
                        qty=quantity,
                        extra=self._entry_record_fields(ticker, option_type, bid_f, ask_f, limit_price, max_walk_price, quantity, expiration)
                    )

                    # Webhook Alert for Trade Submission
                    push_webhook(
                        "TRADE_SUBMITTED",
                        f"Order submitted: **BUY {quantity}** contracts of `{option_symbol}` (underlying: `{ticker}`) at Midpoint Limit **${limit_price:.2f}** (Ask: ${ask_f:.2f})\n"
                        f"• Option Greek Delta: {signal.get('delta', 0.0):.4f}\n"
                        f"• Option Greek Theta: {signal.get('theta', 0.0):.4f}",
                        status="INFO"
                    )

                    asyncio.create_task(self.poll_order_telemetry(
                        order_id=order.id,
                        ticker=ticker,
                        symbol=option_symbol,
                        strike=strike,
                        signal_price=ask_f,
                        signal_ivr=signal.get('iv_rank', 50.0),
                        signal_delta=signal.get('delta', 0.0),
                        signal_theta=signal.get('theta', 0.0),
                        submitted_at=submitted_at,
                        limit_price=limit_price,
                        max_walk_price=max_walk_price,
                        quantity=quantity
                    ))
                    # Successfully entered an option for this underlying; stop scanning remaining strikes
                    break
                else:
                    self.session_execution_vetoes = getattr(self, "session_execution_vetoes", 0) + 1
                    if getattr(self.executor, "last_veto_scope", "portfolio") == "contract":
                        logger.info(f"[SCANNER] Contract-specific execution veto for {option_symbol}. Trying next candidate strike.")
                        continue
                    self.consecutive_execution_vetoes = getattr(self, "consecutive_execution_vetoes", 0) + 1
                    # Order submission was aborted by portfolio/risk/PDT safety veto; stop scanning to respect risk controls
                    break

        eval_duration = (time.monotonic() - now) * 1000
        logger.debug(f"[EVALUATION] Processed {ticker} quote in {eval_duration:.2f}ms")

    async def poll_order_telemetry(self, order_id, ticker, symbol, strike, signal_price, signal_ivr, signal_delta, signal_theta, submitted_at, limit_price=None, max_walk_price=None, quantity=1):
        """Asynchronously polls Alpaca for order execution details, dynamically walks entry limits, and logs metrics."""
        import datetime
        from pricing_models import PricingModels
        import numpy as np

        logger.info(f"[TELEMETRY] Starting telemetry polling for order {order_id}...")

        # 1. Check if it's a dry-run / stub order (StubOrder class has custom attributes)
        if not self.executor.trading_client:
            await asyncio.sleep(0.5) # Mock a slight network delay
            fill_time = datetime.datetime.now(datetime.timezone.utc)
            latency_ms = int((fill_time - submitted_at).total_seconds() * 1000)

            # Mock no slippage in dry-run
            self.logger.log_trade_filled(
                order_id=order_id,
                fill_price=limit_price if limit_price is not None else signal_price,
                fill_timestamp=fill_time.strftime("%Y-%m-%d %H:%M:%S"),
                fill_delta=signal_delta,
                fill_theta=signal_theta,
                latency_ms=latency_ms,
                filled_qty=quantity
            )
            logger.info(f"[TELEMETRY] Dry-run order {order_id} filled. Latency: {latency_ms}ms. Greeks logged.")

            # Webhook Alert for dry-run fill
            push_webhook(
                "TRADE_FILLED",
                f"[DRY-RUN] Order `{order_id}` filled: **BUY {symbol}** at **${limit_price if limit_price is not None else signal_price:.2f}**\n"
                f"• Latency: {latency_ms}ms\n"
                f"• Greeks: Delta={signal_delta:.4f}, Theta={signal_theta:.4f}",
                status="SUCCESS"
            )
            return

        # 2. Live/Paper trading polling loop with dynamic order walking
        current_order_id = order_id
        current_limit = limit_price if limit_price is not None else signal_price
        max_attempts = 30
        for attempt in range(max_attempts):
            await asyncio.sleep(1.0)
            try:
                # Query order authoritatively from Alpaca
                order = await asyncio.to_thread(self.executor.trading_client.get_order_by_id, current_order_id)
                status = order.status.value.lower() if hasattr(order.status, 'value') else str(order.status).lower()
                filled_qty = int(getattr(order, 'filled_qty', 0) or 0)

                if status == 'partially_filled':
                    continue

                if status == 'filled' or (status in ['canceled', 'expired', 'rejected', 'partially_filled'] and filled_qty > 0):
                    fill_price = float(order.filled_avg_price) if getattr(order, 'filled_avg_price', None) is not None else signal_price
                    raw_time = getattr(order, 'filled_at', None) or getattr(order, 'updated_at', None)
                    if isinstance(raw_time, (datetime.datetime, datetime.date)):
                        fill_time = raw_time
                    else:
                        fill_time = datetime.datetime.now(datetime.timezone.utc)
                    latency_ms = int((fill_time - submitted_at).total_seconds() * 1000)

                    # Resolve Greeks on Fill
                    S = self.data_fetcher.fetch_stock_price(ticker)

                    # Calculate Days to Expiration and Expiration Date String
                    exp_str = None
                    try:
                        date_str = symbol[len(ticker):len(ticker)+6] # e.g. '260527'
                        exp_date = datetime.datetime.strptime(date_str, "%y%m%d").date()
                        exp_str = exp_date.strftime("%Y-%m-%d")
                        days = (exp_date - self.get_ny_now().date()).days
                        T = max(0.001, days / 365.0)
                    except:
                        T = 30 / 365.0 # fallback to 30 days

                    calls, puts, _, _ = self.data_fetcher.get_cached_options_chain(ticker, expiration_date=exp_str)

                    # Find contract to fetch raw IV
                    contract_iv = 0.25
                    if calls is not None and not calls.empty:
                        matched = calls[calls['contractSymbol'] == symbol]
                        if not matched.empty:
                            contract_iv = float(matched.iloc[0].get('impliedVolatility', 0.25))
                    if contract_iv == 0.25 and puts is not None and not puts.empty:
                        matched = puts[puts['contractSymbol'] == symbol]
                        if not matched.empty:
                            contract_iv = float(matched.iloc[0].get('impliedVolatility', 0.25))

                    raw_q_fill = (
                        self.data_fetcher.get_cached_dividend_yield(ticker)
                        if hasattr(self.data_fetcher, "get_cached_dividend_yield")
                        else 0.0
                    )
                    div_q_fill = (
                        float(raw_q_fill)
                        if isinstance(raw_q_fill, (int, float)) and not isinstance(raw_q_fill, bool) and math.isfinite(float(raw_q_fill)) and float(raw_q_fill) >= 0.0
                        else 0.0
                    )
                    include_jump_fill = os.getenv("INCLUDE_MERTON_JUMP", "True").lower() in ("true", "1", "yes")
                    sigma = np.clip(contract_iv, 0.01, 1.5)
                    pm = PricingModels(S=S, K=strike, T=T, r=float(os.getenv("RISK_FREE_RATE", "0.04")), sigma=sigma, q=div_q_fill)
                    fill_opt_type = 'put' if (isinstance(symbol, str) and len(symbol) >= 9 and symbol[-9].upper() == 'P') else 'call'
                    try:
                        fill_delta, _, fill_theta = pm.calculate_greeks(fill_opt_type, include_jump=include_jump_fill)
                    except:
                        fill_delta, fill_theta = signal_delta, signal_theta

                    # Log against original order_id in SQLite trades ledger
                    self.logger.log_trade_filled(
                        order_id=order_id,
                        fill_price=fill_price,
                        fill_timestamp=fill_time.strftime("%Y-%m-%d %H:%M:%S") if hasattr(fill_time, 'strftime') else str(fill_time),
                        fill_delta=fill_delta,
                        fill_theta=fill_theta,
                        latency_ms=latency_ms,
                        filled_qty=filled_qty if filled_qty > 0 else None
                    )
                    status_label = 'FILLED' if status == 'filled' else 'PARTIALLY_FILLED'
                    if status != 'filled':
                        self.logger.log_trade_status_update(order_id, 'PARTIALLY_FILLED')
                    self._safe_update_trade(order_id, final_limit_price=current_limit)

                    ref_price = current_limit
                    logger.info(f"[TELEMETRY] Order {current_order_id} (orig: {order_id}) {status_label}. Price slippage vs limit/signal: ${fill_price - ref_price:.2f}. Delta drift: {fill_delta - signal_delta:.4f}. Latency: {latency_ms}ms.")

                    # Webhook Alert for live/paper fill
                    event_name = "TRADE_FILLED" if status == 'filled' else "TRADE_PARTIALLY_FILLED"
                    push_webhook(
                        event_name,
                        f"Order `{current_order_id}` {status_label}: **BUY {symbol}** (underlying: `{ticker}`) at fill price **${fill_price:.2f}**\n"
                        f"• Slippage vs Final Limit: ${fill_price - ref_price:.2f}\n"
                        f"• Latency: {latency_ms}ms\n"
                        f"• Greeks: Delta={fill_delta:.4f}, Theta={fill_theta:.4f}",
                        status="SUCCESS" if status == 'filled' else "WARNING"
                    )
                    return

                elif status in ['canceled', 'expired', 'rejected']:
                    self.logger.log_trade_status_update(order_id, status.upper())
                    self._safe_update_trade(order_id, final_limit_price=current_limit)
                    self._register_unfilled_entry(symbol)
                    logger.info(f"[TELEMETRY] Order {current_order_id} stopped with status: {status.upper()}")

                    # Webhook Alert for live/paper order failed
                    push_webhook(
                        "TRADE_FAILED",
                        f"Order `{current_order_id}` failed for option `{symbol}`. Status: **{status.upper()}**",
                        status="ERROR"
                    )
                    return

                # Dynamic Order Walking: Step limit price up if order remains open and unfilled
                if (
                    attempt > 0
                    and (attempt + 1) % 5 == 0
                    and max_walk_price is not None
                    and current_limit < max_walk_price
                    and status in ['new', 'accepted', 'pending_new']
                ):
                    step = max(0.01, round((max_walk_price - current_limit) * 0.33, 2))
                    new_limit = min(max_walk_price, round(current_limit + step, 2))
                    if new_limit > current_limit:
                        logger.info(
                            f"[ORDER WALK] Walking limit price for {symbol} ({current_order_id}) "
                            f"from ${current_limit:.2f} to ${new_limit:.2f} (Cap: ${max_walk_price:.2f})"
                        )
                        replaced_order = await asyncio.to_thread(
                            self.executor.replace_order_limit_price, current_order_id, new_limit
                        )
                        if replaced_order:
                            new_id = getattr(replaced_order, 'id', None)
                            if new_id:
                                current_order_id = str(new_id)
                            current_limit = new_limit

            except Exception as e:
                logger.error(f"[TELEMETRY ERROR] Attempt {attempt+1} failed to poll order {current_order_id}: {e}")

        # Timeout case: check status before cancelling to catch race conditions where fill occurred at boundary
        logger.warning(f"[TELEMETRY] Limit order {current_order_id} for {symbol} reached timeout window. Initiating cancel request...")
        cancelled = await asyncio.to_thread(self.executor.cancel_order, current_order_id)
        self._safe_update_trade(order_id, final_limit_price=current_limit)

        # Authoritatively check order status after cancel request
        lookup_success = False
        for chk_attempt in range(3):
            await asyncio.sleep(0.5)
            try:
                order = await asyncio.to_thread(self.executor.trading_client.get_order_by_id, current_order_id)
                lookup_success = True
                status = order.status.value.lower() if hasattr(order.status, 'value') else str(order.status).lower()
                filled_qty = int(getattr(order, 'filled_qty', 0) or 0)

                if status == 'filled' or filled_qty > 0:
                    fill_price = float(order.filled_avg_price) if getattr(order, 'filled_avg_price', None) is not None else signal_price
                    fill_time = getattr(order, 'filled_at', None) or datetime.datetime.now(datetime.timezone.utc)
                    latency_ms = int((fill_time - submitted_at).total_seconds() * 1000)

                    self.logger.log_trade_filled(
                        order_id=order_id,
                        fill_price=fill_price,
                        fill_timestamp=fill_time.strftime("%Y-%m-%d %H:%M:%S") if hasattr(fill_time, 'strftime') else str(fill_time),
                        fill_delta=signal_delta,
                        fill_theta=signal_theta,
                        latency_ms=latency_ms,
                        filled_qty=filled_qty if filled_qty > 0 else None
                    )
                    status_label = 'FILLED' if status == 'filled' else 'PARTIALLY_FILLED'
                    self.logger.log_trade_status_update(order_id, status_label)
                    event_name = "TRADE_FILLED" if status == 'filled' else "TRADE_PARTIALLY_FILLED"
                    push_webhook(
                        event_name,
                        f"Order `{current_order_id}` resolved as **{status_label}**: **{filled_qty}** contracts of `{symbol}` filled at **${fill_price:.2f}**.",
                        status="SUCCESS" if status_label == 'FILLED' else "WARNING"
                    )
                    return
                elif status in ['canceled', 'expired', 'rejected']:
                    self.logger.log_trade_status_update(order_id, status.upper())
                    self._register_unfilled_entry(symbol)
                    push_webhook(
                        "TRADE_CANCELED",
                        f"Limit order `{current_order_id}` for `{symbol}` canceled due to fill timeout.",
                        status="WARNING"
                    )
                    return
                else:
                    logger.info(f"[TELEMETRY] Order {current_order_id} status after cancel attempt {chk_attempt+1}: {status.upper()} (awaiting terminal confirmation)...")
            except Exception as e:
                logger.error(f"[TELEMETRY] Error confirming final status of order {current_order_id} (attempt {chk_attempt+1}): {e}")

        # If lookup succeeded, cancel_order was acknowledged as True, and no contracts filled,
        # resolve as canceled (handles mocks or asynchronous broker cancel acknowledgment)
        if lookup_success and cancelled:
            self.logger.log_trade_status_update(order_id, 'CANCELED')
            self._register_unfilled_entry(symbol)
            push_webhook(
                "TRADE_CANCELED",
                f"Limit order `{current_order_id}` for `{symbol}` canceled due to fill timeout.",
                status="WARNING"
            )
            return

        # If terminal status could not be verified due to lookup failure or failed cancel, record as UNCONFIRMED_TIMEOUT
        self.logger.log_trade_status_update(order_id, 'UNCONFIRMED_TIMEOUT')
        push_webhook(
            "TRADE_TIMEOUT",
            f"Limit order `{current_order_id}` for `{symbol}` timed out and terminal status could not be verified with broker.",
            status="ERROR"
        )

    async def websocket_stream_task(self):
        """Manages the Alpaca Websocket Stream lifecycle with automatic restart on disconnect/error and exponential backoff."""
        backoff = 10
        while self.is_running:
            if ALPACA_API_KEY and ALPACA_API_KEY != "YOUR_KEY":
                stream = None
                try:
                    logger.info("Initializing Alpaca Websocket Stream...")
                    stream = StockDataStream(ALPACA_API_KEY, ALPACA_SECRET_KEY)
                    stream.subscribe_quotes(self.on_quote, *TICKERS_TO_WATCH)
                    self.stream = stream
                    logger.info("Connecting to Alpaca Websocket...")

                    push_webhook(
                        "CONNECTION",
                        "Alpaca Websocket Stream connection starting...",
                        status="INFO"
                    )

                    start_time = time.monotonic()
                    try:
                        await asyncio.to_thread(stream.run)
                    finally:
                        try:
                            await asyncio.to_thread(stream.stop)
                        except Exception:
                            pass
                        try:
                            await asyncio.to_thread(stream.close)
                        except Exception:
                            pass
                        self.stream = None

                    # Reset backoff if we stayed connected for more than 30s
                    if time.monotonic() - start_time > 30:
                        backoff = 10

                    logger.warning(f"[STREAM] Alpaca Websocket Stream connection closed. Reconnecting in {backoff}s...")
                    push_webhook(
                        "CONNECTION",
                        f"Alpaca Websocket Stream connection closed. Reconnecting in {backoff}s...",
                        status="WARNING"
                    )
                except Exception as e:
                    err_msg = str(e).lower()
                    if "connection limit" in err_msg or "410" in err_msg or "too many connections" in err_msg:
                        backoff = max(35, backoff)
                        logger.warning(f"[STREAM] Alpaca single-connection limit hit. Waiting {backoff}s for broker session cleanup...")
                    else:
                        backoff = min(300, backoff * 2)

                    logger.error(f"[STREAM ERROR] Alpaca Websocket Stream encountered an error: {e}. Reconnecting in {backoff}s...")
                    push_webhook(
                        "CONNECTION",
                        f"Alpaca Websocket Stream connection error: {e}. Reconnecting in {backoff}s...",
                        status="ERROR"
                    )
                finally:
                    if stream is not None:
                        try:
                            await asyncio.to_thread(stream.stop)
                        except Exception:
                            pass
                        try:
                            await asyncio.to_thread(stream.close)
                        except Exception:
                            pass
                        self.stream = None
            else:
                logger.info("[DRY RUN] Alpaca credentials not configured. Websocket stream task exiting.")
                break

            # Wait for backoff seconds, checking self.is_running
            for _ in range(backoff):
                if not self.is_running:
                    break
                await asyncio.sleep(1)

    def signal_shutdown(self):
        logger.info("Shutdown signal received via system handler. Canceling background tasks...")
        self.is_running = False
        if hasattr(self, 'stream') and self.stream:
            try:
                self.stream.stop()
            except Exception:
                pass
        for task in self.tasks:
            if not task.done():
                task.cancel()

    async def veto_summary_poller(self):
        """Background task that pushes a summary of all vetoed quotes every hour."""
        while self.is_running:
            try:
                await asyncio.sleep(3600)  # Pushes every 1 hour
                if self.veto_counts:
                    total_vetoes = sum(self.veto_counts.values())
                    summary_lines = []
                    for reason, count in sorted(self.veto_counts.items(), key=lambda x: x[1], reverse=True):
                        summary_lines.append(f"• **{reason}**: {count}")

                    message = (
                        f"In the last hour, the bot evaluated quotes and applied **{total_vetoes}** vetoes:\n" +
                        "\n".join(summary_lines)
                    )
                    push_webhook("VETO_SUMMARY", message, status="INFO")
                    self.veto_counts.clear()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"[VETO SUMMARY ERROR] Failed to send veto summary: {e}")

    async def reconcile_broker_state(self):
        """
        Reconciles in-flight orders and broker positions with the local SQLite state on bot startup.
        1. Checks database for pending 'SENT' trades and resolves their broker status.
        2. Cancels any stale open buy orders from previous sessions (> 60s old).
        3. Validates open broker positions against SQLite to ensure tracking consistency.
        """
        if not self.executor.trading_client:
            logger.info("[RECONCILIATION] Running in DRY-RUN mode. Skipping broker reconciliation.")
            return

        logger.info("[RECONCILIATION] Starting broker state reconciliation...")
        try:
            from alpaca.trading.requests import GetOrdersRequest
            from alpaca.trading.enums import QueryOrderStatus
            import sqlite3

            # 1. Fetch broker state
            open_orders = await asyncio.to_thread(
                self.executor.trading_client.get_orders,
                filter=GetOrdersRequest(status=QueryOrderStatus.OPEN)
            )
            positions = await asyncio.to_thread(self.executor.trading_client.get_all_positions)
            broker_pos_map = {p.symbol: p for p in (positions or [])}
            now_utc = datetime.datetime.now(datetime.timezone.utc)
            in_regular_session = self._is_regular_session(self.get_ny_now())
            stale_orders_swept = 0
            adopted_exit_orders = 0

            # 2. Reconcile open bot_ buy and sell orders on Alpaca
            if open_orders and isinstance(open_orders, list):
                for o in open_orders:
                    side = getattr(o, 'side', None)
                    side_str = side.value.lower() if hasattr(side, 'value') else str(side).lower()
                    client_order_id = getattr(o, 'client_order_id', None)
                    if not (isinstance(client_order_id, str) and client_order_id.startswith('bot_')):
                        continue

                    if side_str == 'buy':
                        sub_at = getattr(o, 'submitted_at', None) or getattr(o, 'created_at', None)
                        if sub_at is not None:
                            if sub_at.tzinfo is None:
                                sub_at = sub_at.replace(tzinfo=datetime.timezone.utc)
                            age_secs = (now_utc - sub_at).total_seconds()
                            if age_secs > 60:
                                logger.warning(f"[RECONCILIATION] Sweeping stale buy order {o.id} for {o.symbol} (age: {age_secs:.0f}s > 60s)...")
                                cancelled = await asyncio.to_thread(self.executor.cancel_order, o.id)
                                if not cancelled:
                                    raise RuntimeError(f"Could not request cancellation of stale buy order {o.id}")
                                try:
                                    chk = await asyncio.to_thread(self.executor.trading_client.get_order_by_id, o.id)
                                    chk_st = chk.status.value.lower() if hasattr(chk.status, 'value') else str(chk.status).lower()
                                    if chk_st not in ['canceled', 'expired', 'rejected']:
                                        raise RuntimeError(f"Stale buy order {o.id} remains unresolved ({chk_st})")
                                    filled_qty = int(getattr(chk, 'filled_qty', 0) or 0)
                                    if filled_qty > 0:
                                        fill_price = float(getattr(chk, 'filled_avg_price', 0.0) or 0.0)
                                        self.logger.log_trade_filled(o.id, fill_price, now_utc.strftime("%Y-%m-%d %H:%M:%S"), 0.0, 0.0, 0, filled_qty=filled_qty)
                                        self.logger.log_trade_status_update(o.id, 'PARTIALLY_FILLED')
                                    else:
                                        self.logger.log_trade_status_update(o.id, 'CANCELED_ON_RECONCILE')
                                    stale_orders_swept += 1
                                    logger.info(f"[RECONCILIATION] Confirmed stale buy order {o.id} CANCELED.")
                                except Exception as qe:
                                    logger.warning(f"[RECONCILIATION] Error verifying cancel of {o.id}: {qe}")
                                    raise
                    elif side_str == 'sell':
                        sym = getattr(o, 'symbol', None)
                        broker_pos = broker_pos_map.get(sym) if sym else None
                        pos_qty = abs(int(float(getattr(broker_pos, 'qty', 0) or 0))) if broker_pos is not None else 0
                        order_qty = abs(int(float(getattr(o, 'qty', 0) or 0)))
                        filled_qty_open = int(float(getattr(o, 'filled_qty', 0) or 0))
                        remaining_qty = max(0, order_qty - filled_qty_open)

                        # Adopt valid in-session protective exit orders; cancel orphaned, off-hours, or quantity-mismatched sell orders with confirmation
                        if (
                            broker_pos is not None
                            and 0 < remaining_qty <= pos_qty
                            and in_regular_session
                            and sym not in self.active_exit_symbols
                        ):
                            import contextlib
                            with contextlib.closing(sqlite3.connect(self.logger.db_file, timeout=15.0)) as conn:
                                row_ep = conn.execute(
                                    "SELECT fill_price FROM trades WHERE option_symbol = ? AND status IN ('FILLED', 'PARTIALLY_FILLED') ORDER BY fill_timestamp DESC LIMIT 1",
                                    (sym,),
                                ).fetchone()
                            entry_px = (
                                float(row_ep[0])
                                if (row_ep and row_ep[0] is not None)
                                else float(getattr(broker_pos, 'avg_entry_price', 0.0) or 0.0)
                            )
                            raw_lim = getattr(o, 'limit_price', None)
                            sub_lim = float(raw_lim) if raw_lim is not None and float(raw_lim) > 0 else None
                            prior_px = float(getattr(o, 'filled_avg_price', 0.0) or 0.0)
                            adopted_type = "STOP_LOSS" if sub_lim is None else "RECONCILED_EXIT"
                            logger.info(
                                f"[RECONCILIATION] Adopting active protective sell order {o.id} for {sym} "
                                f"(remaining_qty={remaining_qty}/{pos_qty}, limit={sub_lim})."
                            )
                            asyncio.create_task(
                                self.monitor_exit_telemetry(
                                    order_id=str(o.id),
                                    symbol=sym,
                                    qty=remaining_qty,
                                    ticker=extract_ticker_from_occ(sym),
                                    entry_price=entry_px,
                                    reason="Reconciled active protective exit on startup",
                                    exit_type=adopted_type,
                                    submitted_limit_price=sub_lim,
                                    current_bid=sub_lim if sub_lim is not None else entry_px,
                                    expected_exit_price=sub_lim,
                                    prior_exit_qty=filled_qty_open,
                                    prior_exit_proceeds=filled_qty_open * prior_px,
                                )
                            )
                            adopted_exit_orders += 1
                        else:
                            why = (
                                "outside regular session"
                                if not in_regular_session
                                else ("no open position" if broker_pos is None else f"qty mismatch ({remaining_qty} vs pos {pos_qty})")
                            )
                            logger.warning(f"[RECONCILIATION] Sweeping stale/orphaned sell order {o.id} for {sym} ({why})...")
                            cancelled = await asyncio.to_thread(self.executor.cancel_order, o.id)
                            if not cancelled:
                                raise RuntimeError(f"Could not request cancellation of stale sell order {o.id}")
                            chk = await asyncio.to_thread(self.executor.trading_client.get_order_by_id, o.id)
                            chk_st = chk.status.value.lower() if hasattr(chk.status, 'value') else str(chk.status).lower()
                            chk_filled = int(float(getattr(chk, 'filled_qty', 0) or 0))
                            if chk_st == 'filled':
                                fill_px = float(getattr(chk, 'filled_avg_price', 0.0) or 0.0)
                                entry_px = float(getattr(broker_pos, 'avg_entry_price', fill_px) or fill_px) if broker_pos is not None else fill_px
                                pnl_dlr = (fill_px - entry_px) * max(1, chk_filled or order_qty) * 100.0
                                pnl_pct = ((fill_px - entry_px) / entry_px * 100.0) if entry_px > 0 else 0.0
                                self.logger.log_trade_closed(
                                    option_symbol=sym,
                                    exit_order_id=str(o.id),
                                    exit_price=fill_px,
                                    exit_timestamp=now_utc.strftime("%Y-%m-%d %H:%M:%S"),
                                    exit_reason="Filled during startup sell-order reconciliation",
                                    realized_pnl=pnl_dlr,
                                    realized_pnl_pct=pnl_pct,
                                )
                                if broker_pos is not None and chk_filled >= pos_qty:
                                    broker_pos_map.pop(sym, None)
                            elif chk_st in ['canceled', 'expired', 'rejected']:
                                stale_orders_swept += 1
                                logger.info(f"[RECONCILIATION] Confirmed stale sell order {o.id} ({sym}) {chk_st.upper()}.")
                            else:
                                raise RuntimeError(f"Stale sell order {o.id} remains unresolved ({chk_st})")

            # 3. Reconcile 'SENT' trades in SQLite
            with sqlite3.connect(self.logger.db_file, timeout=15.0) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT order_id, ticker, option_symbol, signal_price, signal_delta, signal_theta FROM trades WHERE status = 'SENT'")
                pending_trades = cursor.fetchall()

            for order_id, ticker, option_symbol, sig_price, sig_delta, sig_theta in pending_trades:
                try:
                    order = await asyncio.to_thread(self.executor.trading_client.get_order_by_id, order_id)
                    st = order.status.value.lower() if hasattr(order.status, 'value') else str(order.status).lower()
                    filled_qty = int(getattr(order, 'filled_qty', 0) or 0)
                    if st == 'filled' or filled_qty > 0:
                        f_price = float(order.filled_avg_price) if getattr(order, 'filled_avg_price', None) is not None else (sig_price or 0.0)
                        f_time = getattr(order, 'filled_at', None) or datetime.datetime.now(datetime.timezone.utc)
                        time_str = f_time.strftime("%Y-%m-%d %H:%M:%S") if hasattr(f_time, 'strftime') else str(f_time)
                        self.logger.log_trade_filled(order_id, f_price, time_str, sig_delta or 0.0, sig_theta or 0.0, 0, filled_qty=filled_qty)
                        if st != 'filled':
                            self.logger.log_trade_status_update(order_id, 'PARTIALLY_FILLED')
                        logger.info(f"[RECONCILIATION] Recovered {st} trade {order_id} ({option_symbol}) at ${f_price:.2f}.")
                    elif st in ['canceled', 'expired', 'rejected']:
                        self.logger.log_trade_status_update(order_id, st.upper())
                        logger.info(f"[RECONCILIATION] Trade {order_id} ({option_symbol}) resolved as {st.upper()}.")
                    elif st in ['new', 'accepted', 'pending_new']:
                        logger.warning(f"[RECONCILIATION] Canceling stale pending buy order {order_id} for {option_symbol} from previous session.")
                        cancelled = await asyncio.to_thread(self.executor.cancel_order, order_id)
                        if not cancelled:
                            raise RuntimeError(f"Could not request cancellation of pending buy order {order_id}")
                        chk = await asyncio.to_thread(self.executor.trading_client.get_order_by_id, order_id)
                        chk_st = chk.status.value.lower() if hasattr(chk.status, 'value') else str(chk.status).lower()
                        if chk_st not in ['canceled', 'expired', 'rejected']:
                            raise RuntimeError(f"Pending buy order {order_id} remains unresolved ({chk_st})")
                        filled_qty = int(getattr(chk, 'filled_qty', 0) or 0)
                        if filled_qty > 0:
                            f_price = float(getattr(chk, 'filled_avg_price', 0.0) or 0.0)
                            self.logger.log_trade_filled(order_id, f_price, datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), sig_delta or 0.0, sig_theta or 0.0, 0, filled_qty=filled_qty)
                            self.logger.log_trade_status_update(order_id, 'PARTIALLY_FILLED')
                        else:
                            self.logger.log_trade_status_update(order_id, 'CANCELED_ON_RECONCILE')
                except Exception as oe:
                    logger.error(f"[RECONCILIATION ERROR] Failed to query order {order_id}: {oe}")
                    raise

            # 4. Bidirectional position reconciliation: broker positions vs SQLite trade records
            with sqlite3.connect(self.logger.db_file, timeout=15.0) as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT order_id, option_symbol, fill_price FROM trades WHERE status IN ('FILLED', 'PARTIALLY_FILLED')")
                active_db_trades = cursor.fetchall()

            active_db_symbols = {t[1] for t in active_db_trades}
            ghost_positions_closed = 0
            for order_id, opt_sym, f_price in active_db_trades:
                if opt_sym not in broker_pos_map:
                    logger.warning(f"[RECONCILIATION] Trade {order_id} ({opt_sym}) is marked FILLED in database but position no longer exists at broker. Reconciling to CLOSED.")
                    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    self.logger.log_trade_closed(
                        option_symbol=opt_sym,
                        exit_order_id="EXTERNAL_OR_EXPIRED",
                        exit_price=f_price or 0.0,
                        exit_timestamp=now_str,
                        exit_reason="Reconciled on startup (closed outside bot)",
                        realized_pnl=0.0,
                        realized_pnl_pct=0.0
                    )
                    ghost_positions_closed += 1

            untracked_positions_registered = 0
            for sym, p in broker_pos_map.items():
                if sym not in active_db_symbols:
                    logger.warning(f"[RECONCILIATION] Broker position {sym} ({p.qty} contracts) has no active 'FILLED' record in local database. Registering baseline record for exit monitoring.")
                    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    entry_price = float(getattr(p, 'avg_entry_price', 0.0) or 0.0)
                    synth_order_id = f"baseline_{sym}_{int(time.time())}"
                    pos_qty = int(getattr(p, 'qty', 1) or 1)
                    self.logger.log_trade_submitted(synth_order_id, extract_ticker_from_occ(sym), sym, entry_price, 50.0, 0.5, -0.05, qty=pos_qty)
                    self.logger.log_trade_filled(synth_order_id, entry_price, now_str, 0.5, -0.05, 0, filled_qty=pos_qty)
                    untracked_positions_registered += 1

            pos_count = len(positions) if positions else 0
            order_count = len(open_orders) if open_orders else 0
            logger.info(
                f"[RECONCILIATION COMPLETE] Broker state: {pos_count} active positions, {order_count} active orders. "
                f"Swept {stale_orders_swept} stale orders, adopted {adopted_exit_orders} exit orders, "
                f"closed {ghost_positions_closed} ghost positions, registered {untracked_positions_registered} untracked positions."
            )
            push_webhook(
                "RECONCILIATION",
                f"Broker state reconciled on startup:\n"
                f"• Active Positions: **{pos_count}** (Registered: {untracked_positions_registered})\n"
                f"• Open Orders: **{order_count}** (Swept Stale: {stale_orders_swept}, Adopted Exits: {adopted_exit_orders})\n"
                f"• Resolved Pending Trades: **{len(pending_trades)}**\n"
                f"• Reconciled Closed Trades: **{ghost_positions_closed}**",
                status="INFO"
            )
        except Exception as e:
            logger.critical(f"[RECONCILIATION ERROR] Broker reconciliation failed; refusing to start trading: {e}")
            raise

    async def run(self):
        self.is_running = True
        logger.info("--- Starting Websocket Trading Bot ---")
        logger.info(f"Current Portfolio Value: {self.executor.get_portfolio_value_str()}")

        # Register signal handlers for clean shutdown (Linux/Unix systems)
        import signal
        try:
            loop = asyncio.get_running_loop()
            for sig in (signal.SIGTERM, signal.SIGINT):
                loop.add_signal_handler(sig, self.signal_shutdown)
            logger.info("Signal handlers registered successfully.")
        except (NotImplementedError, ValueError):
            pass

        # Authenticate options data providers
        await asyncio.to_thread(self.data_fetcher.login_robinhood)
        await asyncio.to_thread(self.data_fetcher.login_schwab)
        await asyncio.to_thread(self.data_fetcher.login_alpaca)

        # Prime broker market clock before reconciliation and stream startup
        await self.refresh_market_clock()

        # Broker order & position reconciliation
        await self.reconcile_broker_state()

        # Database maintenance: prune old evaluations (>7 days) to manage disk usage
        logger.info("Performing startup database maintenance (pruning evaluations older than 7 days)...")
        try:
            await asyncio.to_thread(self.logger.prune_evaluations, 7, True)
            self.last_db_prune = time.time()
        except Exception as e:
            logger.error(f"Startup database maintenance failed (continuing startup): {e}")


        # Pre-warm the options and technicals cache before starting websocket
        for ticker in TICKERS_TO_WATCH:
            logger.info(f"Pre-warming options cache for {ticker}...")
            refreshed = await asyncio.to_thread(self.data_fetcher.update_options_cache, ticker)
            if refreshed:
                self.last_successful_options_refresh[ticker] = time.time()
            logger.info(f"Pre-warming technicals cache for {ticker}...")
            await asyncio.to_thread(self.data_fetcher.update_technicals_cache, ticker)

        # Start Background Tasks (Heartbeat + Options Poller + Technicals Poller + Veto Summary + Exit Poller)
        self.tasks = [
            asyncio.create_task(self.heartbeat()),
            asyncio.create_task(self.options_poller()),
            asyncio.create_task(self.technicals_poller()),
            asyncio.create_task(self.veto_summary_poller()),
            asyncio.create_task(self.position_exit_poller())
        ]

        # Start Alpaca Websocket Stream Task
        if ALPACA_API_KEY and ALPACA_API_KEY != "YOUR_KEY":
            self.tasks.append(asyncio.create_task(self.websocket_stream_task()))
        else:
            logger.info("[DRY RUN] No live keys. Websocket stream not connected. Pollers and Heartbeat running.")

        # Startup success alert
        push_webhook(
            "STARTUP",
            f"Websocket Trading Bot has started successfully.\n"
            f"• Portfolio Value: {self.executor.get_portfolio_value_str()}\n"
            f"• Monitoring Tickers: {', '.join(TICKERS_TO_WATCH)}",
            status="SUCCESS"
        )

        try:
            await asyncio.gather(*self.tasks)
        except (asyncio.CancelledError, KeyboardInterrupt):
            logger.info("Shutdown signal received.")
        finally:
            logger.info("Canceling background tasks...")
            self.is_running = False
            for task in self.tasks:
                if not task.done():
                    task.cancel()
            # Wait for all tasks to cancel
            await asyncio.gather(*self.tasks, return_exceptions=True)
            logger.info("Bot shutdown completed.")

if __name__ == "__main__":
    bot = TradingBot()
    try:
        asyncio.run(bot.run())
    except KeyboardInterrupt:
        logger.info("Bot shutdown gracefully.")
