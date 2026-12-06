import os
import re
import math
import uuid
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce
from logger import get_logger

logger = get_logger("Executor")

def extract_ticker_from_occ(symbol):
    if not isinstance(symbol, str):
        return ""
    match = re.match(r"^([A-Z]+)\d", symbol)
    return match.group(1) if match else symbol

def is_network_or_server_error(e: Exception) -> bool:
    """Determines if an exception is a transient network, connection drop, timeout, or 5xx server error."""
    import sys
    err_str = str(e).lower()
    response = getattr(e, 'response', None)
    status_code = getattr(e, 'status_code', None) or getattr(response, 'status_code', None)
    if status_code is not None:
        try:
            status_code = int(status_code)
            if 400 <= status_code < 500 and status_code != 429:
                return False
            if status_code == 429 or status_code >= 500:
                return True
        except (TypeError, ValueError):
            pass
    network_keywords = [
        "connection", "timeout", "timed out", "reset by peer", "broken pipe",
        "network", "socket", "502", "503", "504", "server disconnected",
        "remote end closed", "eof occurred", "temporary failure"
    ]
    if any(k in err_str for k in network_keywords):
        return True
    net_types = (ConnectionResetError, ConnectionRefusedError, ConnectionAbortedError, TimeoutError)
    if isinstance(e, net_types):
        return True
    for mod_name in ['requests.exceptions', 'httpx', 'httpcore']:
        if mod_name in sys.modules:
            mod = sys.modules[mod_name]
            if hasattr(mod, 'RequestException') and isinstance(e, getattr(mod, 'RequestException')):
                return True
            if hasattr(mod, 'NetworkError') and isinstance(e, getattr(mod, 'NetworkError')):
                return True
    return False

class Executor:
    def __init__(self, api_key=None, api_secret=None, paper=True):
        self.api_key = api_key
        if self.api_key and api_secret:
            try:
                base_url = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")
                self.trading_client = TradingClient(api_key, api_secret, paper=paper, url_override=base_url)
            except Exception as e:
                logger.error(f"Failed to connect to Alpaca: {e}")
                self.trading_client = None
        else:
            self.trading_client = None
            logger.info("No Alpaca credentials provided. Running in DRY-RUN mode.")

        # Kelly parameters from environment with safe fallbacks
        try:
            self.win_rate = float(os.getenv("KELLY_WIN_RATE", "0.55"))
            self.avg_win = float(os.getenv("KELLY_AVG_WIN", "1.2"))
            self.avg_loss = float(os.getenv("KELLY_AVG_LOSS", "1.0"))
            env_cap = float(os.getenv("KELLY_MAX_CAP", "0.04"))
            self.max_cap = min(env_cap, 0.05)  # Hard code-level upper bound of 5% for portfolio safety
        except ValueError:
            logger.warning("Invalid Kelly parameters in .env. Using defaults.")
            self.win_rate = 0.55
            self.avg_win = 1.2
            self.avg_loss = 1.0
            self.max_cap = 0.04

        # Portfolio-level open positions limit
        try:
            self.max_positions = int(os.getenv("MAX_OPEN_POSITIONS", "5"))
        except ValueError:
            logger.warning("Invalid MAX_OPEN_POSITIONS in .env. Defaulting to 5.")
            self.max_positions = 5

        # Portfolio-level daily loss limit (drawdown threshold)
        try:
            self.max_daily_loss_pct = float(os.getenv("MAX_DAILY_LOSS_PCT", "0.03"))
        except ValueError:
            logger.warning("Invalid MAX_DAILY_LOSS_PCT in .env. Defaulting to 0.03.")
            self.max_daily_loss_pct = 0.03

        # Ticker-level exposure limit
        try:
            self.max_ticker_exposure_pct = float(os.getenv("MAX_TICKER_EXPOSURE_PCT", "0.15"))
        except ValueError:
            logger.warning("Invalid MAX_TICKER_EXPOSURE_PCT in .env. Defaulting to 0.15.")
            self.max_ticker_exposure_pct = 0.15

        # Per-ticker position cap (prevent strike-laddering concentration)
        try:
            self.max_positions_per_ticker = int(os.getenv("MAX_POSITIONS_PER_TICKER", "1"))
        except ValueError:
            logger.warning("Invalid MAX_POSITIONS_PER_TICKER in .env. Defaulting to 1.")
            self.max_positions_per_ticker = 1
        self.last_veto_scope = None

    def get_portfolio_value(self):
        if not self.trading_client:
            return 100000.0  # Return a mock $100k balance for dry run
        try:
            account = self.trading_client.get_account()
            return float(account.portfolio_value)
        except Exception as e:
            logger.error(f"Error fetching portfolio: {e}")
            return 0.0

    def get_options_buying_power(self):
        """
        Retrieves confirmed options buying power from Alpaca, falling back to non_marginable_buying_power,
        buying_power, or cash. If none are confirmed, fails closed by returning 0.0 (no fallback to portfolio value).
        In dry-run mode, returns $100k.
        """
        if not self.trading_client:
            return 100000.0
        try:
            account = self.trading_client.get_account()
            for attr in ['options_buying_power', 'buying_power', 'non_marginable_buying_power', 'cash']:
                val = getattr(account, attr, None)
                if val is not None and isinstance(val, (int, float, str)):
                    try:
                        f_val = float(val)
                        if f_val >= 0:
                            return f_val
                    except (ValueError, TypeError):
                        pass
            # If none of the explicit buying power or cash fields are available from the broker,
            # do NOT fall back to total portfolio equity. That would treat unliquidated stock equity
            # or margin as available options buying power. Return 0.0 to fail closed.
            logger.warning("[BUYING POWER] Broker account did not provide confirmed options buying power or cash. Failing closed with $0.00.")
            return 0.0
        except Exception as e:
            logger.error(f"Error fetching options buying power: {e}")
            return 0.0

    # Cache TTL for day trades derived from broker FILL activities (avoids an API call per BUY signal)
    _PDT_ACTIVITY_CACHE_TTL_SECONDS = 60.0

    @staticmethod
    def _pdt_window_start(today):
        """
        Returns the first calendar date of the rolling 5-NYSE-session PDT window ending on `today`
        (inclusive when `today` is a trading day), accounting for all NYSE holidays.
        """
        from market_calendar import nyse_sessions_window_start
        return nyse_sessions_window_start(today, sessions=5)

    @staticmethod
    def count_day_trades_from_fills(fills, tz_name="America/New_York"):
        """
        Counts day trades from a list of broker FILL activity dicts.
        A day trade is either:
          - a sell order that closes contracts/shares bought earlier on the same (ET) trading day, or
          - a buy-to-cover order that closes a short position opened earlier on the same (ET) trading day.
        Partial fills are grouped by order_id so one closing order counts once.
        """
        import datetime
        import zoneinfo
        tz = zoneinfo.ZoneInfo(tz_name)

        def _get(item, key):
            if isinstance(item, dict):
                return item.get(key)
            return getattr(item, key, None)

        # 1. Aggregate partial fills into orders
        orders = {}
        for idx, fill in enumerate(fills or []):
            raw_time = _get(fill, "transaction_time")
            symbol = _get(fill, "symbol")
            side = str(_get(fill, "side") or "").lower()
            intent = str(_get(fill, "position_intent") or "").lower()
            if not raw_time or not symbol or side not in ("buy", "sell", "sell_short"):
                continue
            if isinstance(raw_time, datetime.datetime):
                ts = raw_time
            else:
                ts = datetime.datetime.fromisoformat(str(raw_time).replace("Z", "+00:00"))
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=datetime.timezone.utc)
            try:
                qty = abs(float(_get(fill, "qty") or 0.0))
            except (TypeError, ValueError):
                qty = 0.0
            order_key = _get(fill, "order_id") or f"fill_{idx}"
            entry = orders.setdefault(
                order_key,
                {"symbol": symbol, "side": side, "intent": intent, "qty": 0.0, "ts": ts},
            )
            entry["qty"] += qty
            entry["ts"] = min(entry["ts"], ts)
            if intent and not entry["intent"]:
                entry["intent"] = intent

        # 2. Walk orders chronologically per (ET date, symbol)
        day_trades = 0
        bought_today = {}
        shorted_today = {}
        for entry in sorted(orders.values(), key=lambda o: o["ts"]):
            key = (entry["ts"].astimezone(tz).date(), entry["symbol"])
            side = entry["side"]
            intent = entry["intent"]
            qty = entry["qty"]
            if qty <= 0.0:
                continue

            is_short_open = (side == "sell_short") or ("sell_to_open" in intent)
            is_short_close = (side == "buy") and ("buy_to_close" in intent or shorted_today.get(key, 0.0) > 0.0)

            if is_short_open:
                shorted_today[key] = shorted_today.get(key, 0.0) + qty
            elif is_short_close:
                covered = min(shorted_today.get(key, 0.0), qty)
                if covered > 0.0:
                    day_trades += 1
                    shorted_today[key] = max(0.0, shorted_today[key] - covered)
                remainder = qty - covered
                if remainder > 0.0 and "buy_to_close" not in intent:
                    bought_today[key] = bought_today.get(key, 0.0) + remainder
            elif side == "buy":
                bought_today[key] = bought_today.get(key, 0.0) + qty
            elif side == "sell" and bought_today.get(key, 0.0) > 0.0:
                day_trades += 1
                bought_today[key] = max(0.0, bought_today[key] - qty)
        return day_trades

    def _fetch_fill_activities(self, after_date):
        """Fetches all FILL account activities since `after_date` via the raw Alpaca REST endpoint (paginated)."""
        fills = []
        page_token = None
        page_size = 100
        for _ in range(20):  # hard cap: 2,000 fills
            params = {"after": f"{after_date.isoformat()}T00:00:00Z", "direction": "asc", "page_size": page_size}
            if page_token:
                params["page_token"] = page_token
            page = self.trading_client.get("/account/activities/FILL", params)
            if not isinstance(page, list):
                raise ValueError(f"Unexpected account activities response type: {type(page).__name__}")
            fills.extend(page)
            if len(page) < page_size:
                return fills
            last = page[-1]
            page_token = last.get("id") if isinstance(last, dict) else getattr(last, "id", None)
            if not page_token:
                return fills
        raise ValueError("Account activities pagination exceeded safety cap")

    def count_recent_day_trades(self):
        """
        Derives the rolling day-trade count from Alpaca FILL activities over the PDT window.
        Used when the broker account response returns daytrade_count = null. Cached briefly.
        """
        import time
        import datetime
        import zoneinfo
        cached = getattr(self, "_pdt_activity_cache", None)
        now = time.monotonic()
        if cached and now - cached[0] < self._PDT_ACTIVITY_CACHE_TTL_SECONDS:
            return cached[1]
        today_et = datetime.datetime.now(zoneinfo.ZoneInfo("America/New_York")).date()
        # Query from the day before the window (UTC boundary) and filter by ET date in the counter.
        window_start = self._pdt_window_start(today_et)
        fills = self._fetch_fill_activities(window_start - datetime.timedelta(days=1))
        tz = zoneinfo.ZoneInfo("America/New_York")
        in_window = []
        for f in fills:
            raw_time = f.get("transaction_time") if isinstance(f, dict) else getattr(f, "transaction_time", None)
            if not raw_time:
                continue
            ts = raw_time if isinstance(raw_time, datetime.datetime) else datetime.datetime.fromisoformat(str(raw_time).replace("Z", "+00:00"))
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=datetime.timezone.utc)
            if ts.astimezone(tz).date() >= window_start:
                in_window.append(f)
        count = self.count_day_trades_from_fills(in_window)
        self._pdt_activity_cache = (now, count)
        return count

    def check_pdt_rule_safety(self, account=None):
        """
        Guards against Pattern Day Trader (PDT) account suspension (FINRA Rule 4210).
        If equity is below $25,000 and daytrade_count >= 3, returns False to block new entries.
        When the broker reports daytrade_count as null, the count is derived from FILL activities
        over the rolling 5-business-day window. Any failure to determine the count fails closed.
        """
        if not self.trading_client:
            return True, ""
        try:
            if account is None:
                account = self.trading_client.get_account()
            equity_value = getattr(account, 'equity', None)
            if equity_value is None:
                equity_value = getattr(account, 'portfolio_value', None)
            if equity_value is None:
                raise ValueError("Broker account response omitted equity and portfolio_value")
            equity = float(equity_value)
            if equity >= 25000.0:
                return True, ""

            raw_count = getattr(account, 'daytrade_count', None)
            source = "broker"
            if raw_count is None:
                dt_count = self.count_recent_day_trades()
                source = "fill activities"
            else:
                dt_count = int(raw_count)
            if dt_count >= 3:
                reason = f"Account equity (${equity:,.2f}) < $25,000 and daytrade_count is {dt_count} (>= 3, from {source})"
                return False, reason
            return True, ""
        except Exception as e:
            reason = f"Unable to verify account equity/day-trade status: {e}"
            logger.error(f"[PDT SAFETY VETO] {reason}; failing closed.")
            return False, reason

    def calculate_kelly_fraction(self, win_rate=None, avg_win=None, avg_loss=None):
        """
        Calculates the Kelly fraction with Quarter-Kelly adjustment for conservative risk control.
        Handles edge cases such as division by zero, zero averages, and negative values.
        """
        wr = win_rate if win_rate is not None else self.win_rate
        aw = avg_win if avg_win is not None else self.avg_win
        al = avg_loss if avg_loss is not None else self.avg_loss

        if wr <= 0 or wr >= 1:
            return 0.0
        if al <= 0 or aw <= 0:
            return 0.0

        b = aw / al
        if b == 0:
            return 0.0

        kelly = (b * wr - (1 - wr)) / b

        # Quarter-Kelly sizing to reduce variance and protect against options drawdown
        quarter_kelly = kelly * 0.25

        return max(0.0, quarter_kelly)

    @staticmethod
    def _env_float(name, default):
        try:
            return float(os.getenv(name, str(default)))
        except (TypeError, ValueError):
            return float(default)

    def risk_params(self):
        """
        Risk-budget parameters (adapted from day-trader-skill's trader-budget / trader-risk).
        stress_loss_pct is the assumed loss per contract in a gap / IV-crush scenario. It is deliberately
        larger than the -25% software stop, because that stop is polled every 15s on the bid and cannot
        protect against overnight gaps (Alpaca has no bracket/OCO orders for options).
        """
        return {
            "stress_loss_pct": min(1.0, max(0.05, self._env_float("STRESS_LOSS_PCT", 0.50))),
            "max_risk_per_trade_pct": max(0.0, self._env_float("MAX_RISK_PER_TRADE_PCT", 0.01)),
            "max_notional_per_trade_pct": max(0.0, self._env_float("MAX_NOTIONAL_PER_TRADE_PCT", 0.05)),
            "min_one_contract_max_risk_mult": max(0.0, self._env_float("MIN_ONE_CONTRACT_MAX_RISK_MULT", 2.0)),
            "max_total_premium_pct": max(0.0, self._env_float("MAX_TOTAL_PREMIUM_PCT", 0.15)),
            "max_daily_committed_risk_pct": max(0.0, self._env_float("MAX_DAILY_COMMITTED_RISK_PCT", 0.03)),
        }

    def stressed_loss_dollars(self, option_price, quantity=1):
        """Dollar loss for `quantity` contracts under the stress scenario (used for committed-risk accounting)."""
        try:
            return float(option_price) * 100.0 * int(quantity) * self.risk_params()["stress_loss_pct"]
        except (TypeError, ValueError):
            return 0.0

    def calculate_position_size(self, option_price, size_modifier=1.0, win_rate=None, avg_win=None, avg_loss=None, max_cap_pct=None):
        """
        Returns the number of option contracts to buy.

        Default (SIZING_MODE=risk): size from a fixed fraction of equity at risk under a stress-loss scenario,
        bounded by a per-trade notional cap and options buying power. If that rounds to 0 but a single
        contract fits the notional cap and its stressed loss is within MIN_ONE_CONTRACT_MAX_RISK_MULT x the
        per-trade risk budget, 1 contract is allowed (removes the expensive-contract sizing cliff).

        Legacy (SIZING_MODE=kelly, or when Kelly inputs are passed explicitly): Quarter-Kelly on premium.
        Kelly needs >= ~100 closed trades of live data to estimate; see trade_journal_report.py.
        """
        kelly_inputs_given = any(v is not None for v in (win_rate, avg_win, avg_loss, max_cap_pct))
        mode = os.getenv("SIZING_MODE", "risk").strip().lower()
        if mode == "kelly" or kelly_inputs_given:
            return self._calculate_kelly_position_size(option_price, size_modifier, win_rate, avg_win, avg_loss, max_cap_pct)
        return self._calculate_risk_position_size(option_price, size_modifier)

    def _calculate_risk_position_size(self, option_price, size_modifier=1.0):
        try:
            option_price = float(option_price)
        except (TypeError, ValueError):
            return 0
        if not math.isfinite(option_price) or option_price <= 0:
            return 0
        portfolio_value = self.get_portfolio_value()
        if portfolio_value <= 0:
            return 0
        options_bp = self.get_options_buying_power()
        if options_bp <= 0:
            logger.warning("[SIZING VETO] Options buying power is zero or negative. Sizing to 0 contracts.")
            return 0

        params = self.risk_params()
        try:
            modifier = max(0.0, float(size_modifier if size_modifier is not None else 1.0))
        except (TypeError, ValueError):
            modifier = 1.0
        contract_cost = option_price * 100.0
        stress_per_contract = contract_cost * params["stress_loss_pct"]
        risk_budget = portfolio_value * params["max_risk_per_trade_pct"] * modifier
        notional_cap = portfolio_value * params["max_notional_per_trade_pct"]
        bp_cap = options_bp * 0.95

        quantity = int(min(risk_budget // stress_per_contract, notional_cap // contract_cost, bp_cap // contract_cost))
        if quantity <= 0 and modifier > 0:
            max_single_risk = portfolio_value * params["max_risk_per_trade_pct"] * params["min_one_contract_max_risk_mult"]
            if contract_cost <= notional_cap and contract_cost <= bp_cap and stress_per_contract <= max_single_risk:
                quantity = 1
        return max(0, quantity)

    def _calculate_kelly_position_size(self, option_price, size_modifier=1.0, win_rate=None, avg_win=None, avg_loss=None, max_cap_pct=None):
        """
        Legacy Quarter-Kelly sizing on premium, constrained by portfolio equity and options buying power.
        """
        portfolio_value = self.get_portfolio_value()
        if portfolio_value <= 0:
            return 0

        options_bp = self.get_options_buying_power()
        if options_bp <= 0:
            logger.warning("[SIZING VETO] Options buying power is zero or negative. Sizing to 0 contracts.")
            return 0

        if option_price <= 0:
            return 0

        # Option price is per share, a contract is 100 shares
        contract_cost = option_price * 100

        # Sizing capital is bounded by actual available options buying power
        sizing_capital = min(portfolio_value, options_bp)

        # 1. Compute the Kelly fraction
        half_kelly = self.calculate_kelly_fraction(win_rate, avg_win, avg_loss)

        # 2. Enforce the hard cap (e.g. 3% per position)
        cap = max_cap_pct if max_cap_pct is not None else self.max_cap
        risk_pct = min(half_kelly, cap)

        # 3. Calculate max dollars to allocate, scaled by the size modifier
        max_alloc_dollars = sizing_capital * risk_pct * size_modifier

        # 4. Cap allocation to 95% of available options buying power to avoid penny rounding rejections
        max_alloc_dollars = min(max_alloc_dollars, options_bp * 0.95)

        # 5. Calculate quantity of contracts
        quantity = int(max_alloc_dollars // contract_cost)

        return max(0, quantity)

    @staticmethod
    def _position_cost_basis(p) -> float:
        """
        Returns the entry cost basis (capital at risk) in dollars for an open position.
        Prefers broker cost_basis, falls back to |qty| * avg_entry_price * 100, and only
        falls back to market_value when cost fields are absent (e.g. legacy mock fixtures).
        """
        raw_cb = getattr(p, "cost_basis", None)
        if isinstance(raw_cb, (int, float, str)) and not isinstance(raw_cb, bool):
            s_cb = str(raw_cb).strip()
            if s_cb:
                try:
                    val = abs(float(s_cb))
                    if math.isfinite(val):
                        return val
                except (TypeError, ValueError):
                    pass

        raw_qty = getattr(p, "qty", None)
        raw_avg = getattr(p, "avg_entry_price", None)
        if (
            isinstance(raw_qty, (int, float, str)) and not isinstance(raw_qty, bool)
            and isinstance(raw_avg, (int, float, str)) and not isinstance(raw_avg, bool)
        ):
            s_qty = str(raw_qty).strip()
            s_avg = str(raw_avg).strip()
            if s_qty and s_avg:
                try:
                    val = abs(float(s_qty)) * abs(float(s_avg)) * 100.0
                    if math.isfinite(val):
                        return val
                except (TypeError, ValueError):
                    pass

        raw_mv = getattr(p, "market_value", 0.0)
        if isinstance(raw_mv, (int, float, str)) and not isinstance(raw_mv, bool):
            s_mv = str(raw_mv).strip()
            if s_mv:
                try:
                    val = abs(float(s_mv))
                    if math.isfinite(val):
                        return val
                except (TypeError, ValueError):
                    pass
        return 0.0

    def execute_trade(self, ticker, symbol, quantity, side='buy', delta=0, gamma=0, theta=0, price=None, limit_price=None, client_order_id=None):
        """
        Submits an options trade order to Alpaca using alpaca-py with client_order_id idempotency.
        `symbol` is the OCC option symbol (e.g., AAPL230120C00150000)
        """
        import time
        self.last_veto_scope = None
        if not client_order_id:
            client_order_id = f"bot_{uuid.uuid4().hex}"

        # Safety guard: prevent submitting orders with non-positive limit prices
        if limit_price is not None:
            try:
                limit_price = float(limit_price)
            except (TypeError, ValueError):
                limit_price = float('nan')
        if limit_price is not None and (not math.isfinite(limit_price) or limit_price <= 0.0):
            self.last_veto_scope = "contract"
            logger.error(f"[SAFETY VETO] Trade rejected for {symbol}: limit_price is non-positive (${limit_price}).")
            return None

        # --- Circuit Breakers ---
        is_put_contract = isinstance(symbol, str) and len(symbol) >= 9 and symbol[-9].upper() == 'P'
        effective_delta = abs(delta) if (delta is not None and is_put_contract) else delta
        if effective_delta is not None and (effective_delta < 0.10 or effective_delta > 1.0):
            self.last_veto_scope = "contract"
            logger.warning(f"[CIRCUIT BREAKER] Order Rejected for {symbol}: Delta {delta} out of bounds (0.10 - 1.0).")
            return None
        if gamma is not None and gamma > 0.50:
            self.last_veto_scope = "contract"
            logger.warning(f"[CIRCUIT BREAKER] Order Rejected for {symbol}: Gamma {gamma} explosively high.")
            return None

        # --- Portfolio-Level Limits ---
        if side.lower() == 'buy' and self.trading_client:
            try:
                positions = self.trading_client.get_all_positions()

                # 1. Duplicate Contract Check
                for p in positions:
                    if p.symbol == symbol:
                        self.last_veto_scope = "contract"
                        logger.warning(f"[PORTFOLIO VETO] Order Rejected for {symbol}: Position already exists for this option contract.")
                        return None

                # 2. Per-Ticker Position Limit Check (Anti-Laddering Guard)
                ticker_pos_count = sum(1 for p in positions if extract_ticker_from_occ(p.symbol) == ticker)
                if ticker_pos_count >= self.max_positions_per_ticker:
                    self.last_veto_scope = "portfolio"
                    logger.warning(
                        f"[PORTFOLIO VETO] Order Rejected for {symbol}: Open positions for ticker {ticker} "
                        f"({ticker_pos_count}) >= limit ({self.max_positions_per_ticker})."
                    )
                    return None

                # 3. Open Positions Count Check
                if len(positions) >= self.max_positions:
                    self.last_veto_scope = "portfolio"
                    logger.warning(f"[PORTFOLIO VETO] Order Rejected for {symbol}: Open positions ({len(positions)}) >= Max limit ({self.max_positions}).")
                    return None

                # 3. Pending/Open Orders Check
                try:
                    from alpaca.trading.requests import GetOrdersRequest
                    from alpaca.trading.enums import QueryOrderStatus
                    req = GetOrdersRequest(status=QueryOrderStatus.OPEN)
                    open_orders = self.trading_client.get_orders(filter=req)
                    if isinstance(open_orders, list):
                        for o in open_orders:
                            if getattr(o, 'symbol', None) == symbol:
                                self.last_veto_scope = "portfolio"
                                logger.warning(f"[PORTFOLIO VETO] Order Rejected for {symbol}: A pending order already exists for this option contract.")
                                return None
                            if extract_ticker_from_occ(getattr(o, 'symbol', '')) == ticker:
                                self.last_veto_scope = "portfolio"
                                logger.warning(f"[PORTFOLIO VETO] Order Rejected for {symbol}: A pending order already exists for underlying ticker {ticker}.")
                                return None
                except Exception as e:
                    self.last_veto_scope = "portfolio"
                    logger.error(
                        f"[SAFETY VETO] Order Rejected for {symbol}: Failed to verify pending orders with broker ({e}). "
                        f"Failing closed to prevent duplicate orders."
                    )
                    return None

                # 4. Daily Loss Limit Check
                account = self.trading_client.get_account()
                equity = float(account.equity)
                last_equity = float(account.last_equity)
                if last_equity > 0:
                    daily_pnl_pct = (equity - last_equity) / last_equity
                    if daily_pnl_pct <= -self.max_daily_loss_pct:
                        self.last_veto_scope = "portfolio"
                        logger.warning(f"[PORTFOLIO VETO] Order Rejected for {symbol}: Daily PnL ({daily_pnl_pct*100:.2f}%) exceeds daily loss limit (-{self.max_daily_loss_pct*100:.1f}%).")
                        return None

                # 4b. Pattern Day Trader (PDT) Protection (FINRA Rule 4210)
                pdt_safe, pdt_reason = self.check_pdt_rule_safety(account)
                if not pdt_safe:
                    self.last_veto_scope = "portfolio"
                    logger.warning(
                        f"[PDT SAFETY VETO] Order Rejected for {symbol}: {pdt_reason}"
                    )
                    return None

                # 5. Ticker Exposure Check (entry cost basis at risk)
                if price is not None:
                    new_order_value = quantity * float(price) * 100
                    existing_ticker_value = 0.0
                    for p in positions:
                        if extract_ticker_from_occ(p.symbol) == ticker:
                            existing_ticker_value += self._position_cost_basis(p)

                    total_projected_exposure = existing_ticker_value + new_order_value
                    exposure_pct = total_projected_exposure / equity
                    if exposure_pct > self.max_ticker_exposure_pct:
                        self.last_veto_scope = (
                            "portfolio"
                            if existing_ticker_value >= (equity * self.max_ticker_exposure_pct)
                            else "contract"
                        )
                        logger.warning(
                            f"[PORTFOLIO VETO] Order Rejected for {symbol}: "
                            f"Projected exposure for {ticker} ({exposure_pct*100:.2f}%) "
                            f"exceeds max ticker exposure limit ({self.max_ticker_exposure_pct*100:.1f}%). "
                            f"Current exposure: ${existing_ticker_value:.2f}, New order: ${new_order_value:.2f}."
                        )
                        return None

                # 6. Aggregate long-premium cap (entry cost basis) and daily committed-risk budget
                #    (trader-risk style: every entry placed today counts its full stressed loss, win or lose)
                if price is not None:
                    params = self.risk_params()
                    new_cost = quantity * float(price) * 100.0
                    if params["max_total_premium_pct"] > 0:
                        open_premium = sum(self._position_cost_basis(p) for p in positions)
                        premium_limit = equity * params["max_total_premium_pct"]
                        if open_premium + new_cost > premium_limit:
                            self.last_veto_scope = "portfolio" if open_premium >= premium_limit else "contract"
                            logger.warning(
                                f"[PORTFOLIO VETO] Order Rejected for {symbol}: total long premium "
                                f"${open_premium + new_cost:,.2f} (open cost basis ${open_premium:,.2f} + new ${new_cost:,.2f}) "
                                f"would exceed {params['max_total_premium_pct']*100:.1f}% "
                                f"of equity (${premium_limit:,.2f})."
                            )
                            return None
                    provider = getattr(self, "committed_risk_provider", None)
                    if callable(provider) and params["max_daily_committed_risk_pct"] > 0:
                        committed = float(provider() or 0.0)
                        new_risk = new_cost * params["stress_loss_pct"]
                        risk_limit = equity * params["max_daily_committed_risk_pct"]
                        if committed + new_risk > risk_limit:
                            self.last_veto_scope = "portfolio" if committed >= risk_limit else "contract"
                            logger.warning(
                                f"[PORTFOLIO VETO] Order Rejected for {symbol}: daily committed risk "
                                f"${committed:,.2f} + ${new_risk:,.2f} would exceed "
                                f"{params['max_daily_committed_risk_pct']*100:.1f}% of equity (${risk_limit:,.2f})."
                            )
                            return None

                # 7. Options Buying Power Pre-Flight Check
                effective_price = float(limit_price if limit_price is not None else (price or 0.0))
                order_cost = quantity * effective_price * 100
                options_bp = self.get_options_buying_power()
                if order_cost > options_bp:
                    self.last_veto_scope = "contract"
                    logger.warning(
                        f"[PORTFOLIO VETO] Order Rejected for {symbol}: Required capital (${order_cost:.2f}) "
                        f"exceeds available options buying power (${options_bp:.2f})."
                    )
                    return None
            except Exception as e:
                self.last_veto_scope = "portfolio"
                logger.error(f"Failed to check portfolio risk limits: {e}")
                return None

        if not self.trading_client:
            logger.info(f"[DRY RUN] Would have executed {side} for {quantity} contracts of {symbol} (client_order_id: {client_order_id})")
            import datetime
            class StubOrder:
                def __init__(self, sym, q, sd, cid):
                    self.id = str(uuid.uuid4())
                    self.client_order_id = cid
                    self.symbol = sym
                    self.qty = q
                    self.side = sd
                    self.submitted_at = datetime.datetime.now(datetime.timezone.utc)
                    self.status = "filled"
            return StubOrder(symbol, quantity, side, client_order_id)

        try:
            logger.info(f"Submitting {side} order for {quantity}x {symbol} (client_order_id: {client_order_id})...")

            # Using Stock/Option placeholder execution using alpaca-py request object
            order_side = OrderSide.BUY if side.lower() == 'buy' else OrderSide.SELL

            if limit_price is not None:
                logger.info(f"Creating Limit Order for {symbol} at limit price: ${limit_price:.2f}")
                req = LimitOrderRequest(
                    symbol=symbol,
                    qty=quantity,
                    side=order_side,
                    limit_price=limit_price,
                    time_in_force=TimeInForce.DAY,
                    client_order_id=client_order_id
                )
            else:
                req = MarketOrderRequest(
                    symbol=symbol,
                    qty=quantity,
                    side=order_side,
                    time_in_force=TimeInForce.DAY,
                    client_order_id=client_order_id
                )

            order = self.trading_client.submit_order(order_data=req)
            logger.info(f"Order submitted successfully: {order.id} (client_order_id: {client_order_id})")
            return order
        except Exception as e:
            logger.error(f"Order submission error for {symbol}: {e}")
            # Recovery: Only check broker if the failure was a network or server transport drop
            if is_network_or_server_error(e) and self.trading_client and client_order_id:
                logger.info(f"[NETWORK RECOVERY] Checking if order with client_order_id {client_order_id} reached broker...")
                try:
                    time.sleep(1.0)
                    recovered = self.trading_client.get_order_by_client_id(client_order_id)
                    if recovered:
                        logger.info(f"[RECOVERY SUCCESS] Recovered in-flight order {recovered.id} for {symbol}!")
                        return recovered
                except Exception as qe:
                    logger.warning(f"Could not recover order by client_order_id {client_order_id}: {qe}")
            return None

    def close_position(self, symbol, quantity, limit_price=None, replace_existing=False, client_order_id=None):
        """
        Closes an option position by submitting a SELL limit order (or market fallback if limit_price is None) to Alpaca.
        If replace_existing is True and an active sell order exists, it cancels the existing order before submitting.
        If limit_price is passed <= 0.0, the order is rejected to prevent accidental market dumps on missing quote data.
        """
        # Safety guard: prevent submitting orders with non-positive limit prices (checked for both dry-run and live)
        if limit_price is not None:
            try:
                limit_price = float(limit_price)
            except (TypeError, ValueError):
                limit_price = float('nan')
        if limit_price is not None and (not math.isfinite(limit_price) or limit_price <= 0.0):
            logger.error(f"[SAFETY VETO] Close order rejected for {symbol}: limit_price is non-positive (${limit_price}).")
            return None

        if not self.trading_client:
            logger.info(f"[DRY RUN] Would have closed position for {quantity} contracts of {symbol} at limit ${limit_price if limit_price is not None else 'MKT'}")
            class StubOrder:
                def __init__(self, sym, q):
                    self.id = str(uuid.uuid4())
                    self.symbol = sym
                    self.qty = q
                    self.side = "sell"
                    self.status = "filled"
            return StubOrder(symbol, quantity)

        import time
        if not client_order_id:
            client_order_id = f"bot_{uuid.uuid4().hex}"

        try:
            # Check for existing open SELL orders for this symbol
            from alpaca.trading.requests import GetOrdersRequest
            from alpaca.trading.enums import QueryOrderStatus, OrderSide
            req = GetOrdersRequest(status=QueryOrderStatus.OPEN)
            open_orders = self.trading_client.get_orders(filter=req)
            if isinstance(open_orders, list):
                for o in open_orders:
                    if getattr(o, 'symbol', None) == symbol and o.side == OrderSide.SELL:
                        if replace_existing:
                            logger.info(f"Attempting to cancel active sell order {o.id} for {symbol} before replacing...")
                            try:
                                self.trading_client.cancel_order_by_id(o.id)
                            except Exception as ce:
                                logger.warning(f"Exception sending cancel request for order {o.id}: {ce}")

                            # Verify the old order's terminal status before submitting replacement
                            order_cleared = False
                            for attempt in range(5):
                                time.sleep(0.5)
                                try:
                                    chk = self.trading_client.get_order_by_id(o.id)
                                    st = chk.status.value.lower() if hasattr(chk.status, 'value') else str(chk.status).lower()
                                    if st in ['canceled', 'expired', 'rejected']:
                                        logger.info(f"Confirmed existing order {o.id} is {st.upper()}. Safe to replace.")
                                        order_cleared = True
                                        break
                                    elif st == 'filled':
                                        logger.info(f"[RACE RESOLVED] Existing sell order {o.id} for {symbol} was FILLED while preparing replacement. Aborting duplicate replacement order.")
                                        return chk
                                except Exception as qe:
                                    logger.warning(f"Error checking cancel status of order {o.id}: {qe}")

                            if not order_cleared:
                                logger.error(f"[SAFETY VETO] Could not confirm cancellation of existing sell order {o.id} for {symbol}. Aborting replacement order to prevent duplicate orders.")
                                return None
                        else:
                            logger.warning(f"[PORTFOLIO VETO] Close Order Rejected for {symbol}: An active sell order already exists ({o.id}).")
                            return None

            if replace_existing:
                positions = self.trading_client.get_all_positions()
                position = next((p for p in positions if p.symbol == symbol), None)
                if position is None:
                    logger.warning(f"[SAFETY VETO] No open position remains for {symbol}; replacement exit skipped.")
                    return None
                remaining_qty = abs(int(float(position.qty)))
                quantity = min(int(quantity), remaining_qty)
                if quantity <= 0:
                    logger.warning(f"[SAFETY VETO] No contracts remain to close for {symbol}.")
                    return None

            from alpaca.trading.enums import TimeInForce

            if limit_price is not None and limit_price > 0.0:
                logger.info(f"Submitting SELL Limit Order to close {quantity}x {symbol} at limit price ${limit_price:.2f} (client_order_id: {client_order_id})...")
                from alpaca.trading.requests import LimitOrderRequest
                req_kwargs = {
                    "symbol": symbol,
                    "qty": quantity,
                    "side": OrderSide.SELL,
                    "limit_price": round(limit_price, 2),
                    "time_in_force": TimeInForce.DAY,
                    "client_order_id": client_order_id
                }
                req = LimitOrderRequest(**req_kwargs)
            else:
                logger.info(f"Submitting SELL Market Order to close {quantity}x {symbol} (client_order_id: {client_order_id})...")
                from alpaca.trading.requests import MarketOrderRequest
                req_kwargs = {
                    "symbol": symbol,
                    "qty": quantity,
                    "side": OrderSide.SELL,
                    "time_in_force": TimeInForce.DAY,
                    "client_order_id": client_order_id
                }
                req = MarketOrderRequest(**req_kwargs)

            order = self.trading_client.submit_order(order_data=req)
            logger.info(f"Sell order submitted successfully: {order.id} (client_order_id: {client_order_id})")
            return order
        except Exception as e:
            logger.error(f"Failed to submit sell order for {symbol}: {e}")
            if is_network_or_server_error(e) and self.trading_client and client_order_id:
                logger.info(f"[NETWORK RECOVERY] Checking if exit order {client_order_id} reached broker...")
                try:
                    time.sleep(1.0)
                    recovered = self.trading_client.get_order_by_client_id(client_order_id)
                    if recovered:
                        logger.info(f"[RECOVERY SUCCESS] Recovered in-flight exit order {recovered.id} for {symbol}!")
                        return recovered
                except Exception as qe:
                    logger.warning(f"Could not recover exit order by client_order_id {client_order_id}: {qe}")
            return None

    def cancel_order(self, order_id):
        """Cancels an open order by ID on Alpaca."""
        if not self.trading_client:
            logger.info(f"[DRY RUN] Would have canceled order {order_id}")
            return True
        try:
            logger.info(f"Canceling order {order_id} on Alpaca...")
            self.trading_client.cancel_order_by_id(order_id)
            logger.info(f"Cancel request submitted for order {order_id}.")
            return True
        except Exception as e:
            logger.error(f"Failed to cancel order {order_id}: {e}")
            return False

    def replace_order_limit_price(self, order_id, new_limit_price):
        """Replaces the limit price of an open order by ID on Alpaca."""
        if not self.trading_client:
            logger.info(f"[DRY RUN] Would have replaced order {order_id} limit price to ${new_limit_price:.2f}")
            return True
        try:
            from alpaca.trading.requests import ReplaceOrderRequest
            logger.info(f"Replacing order {order_id} with new limit price ${new_limit_price:.2f} on Alpaca...")
            req = ReplaceOrderRequest(limit_price=round(new_limit_price, 2))
            replaced = self.trading_client.replace_order_by_id(order_id, req)
            logger.info(f"Order {order_id} replaced successfully with new limit price ${new_limit_price:.2f}.")
            return replaced
        except Exception as e:
            logger.error(f"Failed to replace order {order_id} limit price to ${new_limit_price:.2f}: {e}")
            return None

    def get_portfolio_value_str(self):
        if not self.trading_client:
            return "DRY RUN - No Portfolio ($100,000 Mock)"
        try:
            account = self.trading_client.get_account()
            return f"${account.portfolio_value}"
        except:
            return "Error fetching portfolio"
