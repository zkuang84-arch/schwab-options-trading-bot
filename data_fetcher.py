import yfinance as yf
import pandas as pd
import datetime
import time
import os
import numpy as np
import threading
import zoneinfo
from logger import get_logger
from credential_paths import (
    build_locked_schwab_client,
    prepare_schwab_token_storage,
    resolve_schwab_token_path,
)

logger = get_logger("DataFetcher")


def _today_et() -> datetime.date:
    return datetime.datetime.now(zoneinfo.ZoneInfo("America/New_York")).date()

class DataFetcher:
    def __init__(self, quiver_token=None):
        self.quiver_token = quiver_token
        if quiver_token:
            import quiverquant
            self.quiver = quiverquant.quiver(quiver_token)
        else:
            self.quiver = None
            
        # Robinhood, Schwab & Alpaca Credentials
        self.robinhood_username = os.getenv("ROBINHOOD_USERNAME")
        self.robinhood_password = os.getenv("ROBINHOOD_PASSWORD")
        self.schwab_app_key = os.getenv("SCHWAB_APP_KEY")
        self.schwab_app_secret = os.getenv("SCHWAB_APP_SECRET")
        self.alpaca_api_key = os.getenv("ALPACA_API_KEY")
        self.alpaca_secret_key = os.getenv("ALPACA_SECRET_KEY")
        self.alpaca_options_client = None
        self.robinhood_logged_in = False
        self.schwab_logged_in = False
        self.alpaca_logged_in = False
        self._schwab_token_mtime = None
        self._schwab_disabled_token_mtime = None
        self._schwab_auth_lock = threading.RLock()
        self._schwab_client_gen = 0

        # Thread-Safety Lock
        self._cache_lock = threading.Lock()

        # Risk Parameters
        self.risk_free_rate = float(os.getenv("RISK_FREE_RATE", "0.04"))

        # Websocket State Memory
        self.realtime_prices = {}
        
        # Options Cache Memory: {ticker: {'calls': df, 'puts': df, 'timestamp': float}}
        self.options_cache = {}

        # Technicals Cache: {ticker: {'rsi': float, 'macd_hist': float, 'timestamp': float}}
        self.technicals_cache = {}

        # Macro Weather Cache: {'value': bool, 'timestamp': float, 'initialized': bool} (15m TTL)
        self._macro_weather_cache = {'value': False, 'timestamp': 0.0, 'initialized': False}

        # VIX Cache: {'value': bool, 'vix_value': float, 'timestamp': float, 'initialized': bool} (15m TTL)
        self._vix_cache = {'panic': True, 'vix_value': 35.0, 'timestamp': 0.0, 'initialized': False}

        # Quiver Congress Trading Cache: {ticker: {'data': dict, 'timestamp': float}} (1h TTL)
        self._quiver_cache = {}

    def update_realtime_price(self, ticker, price):
        """Called by the Websocket to push the newest real-time stock price into memory."""
        with self._cache_lock:
            self.realtime_prices[ticker] = {'price': price, 'ts': time.monotonic()}

    def fetch_stock_price(self, ticker):
        """Returns the real-time websocket price if available, else falls back to yfinance."""
        with self._cache_lock:
            cached = self.realtime_prices.get(ticker)
        if cached and (time.monotonic() - cached['ts']) < 30:
            return cached['price']
            
        # Fallback to slow network poll if websocket hasn't pushed yet
        stock = yf.Ticker(ticker)
        todays_data = stock.history(period='1d')
        if not todays_data.empty:
            return todays_data['Close'].iloc[-1]
        return None

    def login_robinhood(self):
        """Logs into Robinhood using credentials from the environment."""
        if not self.robinhood_username or not self.robinhood_password:
            logger.warning("[ROBINHOOD] Credentials not set in .env. Skipping login.")
            return False
        if "your_robinhood" in self.robinhood_username:
            logger.warning("[ROBINHOOD] Placeholders detected in .env. Skipping login.")
            return False

        try:
            import robin_stocks.robinhood as r
            logger.info(f"[ROBINHOOD] Logging in as {self.robinhood_username}...")
            # Note: This might block in terminal to ask for SMS/Email MFA code
            r.login(username=self.robinhood_username, password=self.robinhood_password, expiresIn=86400, by_sms=True)
            self.robinhood_logged_in = True
            logger.info("[ROBINHOOD] Logged in successfully!")
            return True
        except Exception as e:
            logger.error(f"[ROBINHOOD ERROR] Authentication failed: {e}")
            return False

    def _get_schwab_auth_lock(self):
        return self.__dict__.setdefault("_schwab_auth_lock", threading.RLock())

    def login_schwab(self):
        """Logs into Charles Schwab API using schwab-py with cross-process locked token I/O."""
        with self._get_schwab_auth_lock():
            self.schwab_app_key = os.getenv("SCHWAB_APP_KEY")
            self.schwab_app_secret = os.getenv("SCHWAB_APP_SECRET")
            self.schwab_callback_url = os.getenv("SCHWAB_CALLBACK_URL", "https://127.0.0.1:8182/")

            workspace_dir = os.path.dirname(os.path.abspath(__file__))
            token_path = resolve_schwab_token_path(os.getenv("SCHWAB_TOKEN_PATH"), workspace_dir)
            prepare_schwab_token_storage(token_path)
            self.schwab_token_path = token_path

            if not self.schwab_app_key or not self.schwab_app_secret:
                return False
            if "your_schwab" in self.schwab_app_key:
                return False

            try:
                curr_mtime = os.path.getmtime(self.schwab_token_path) if os.path.exists(self.schwab_token_path) else None
                if self._schwab_disabled_token_mtime is not None and curr_mtime == self._schwab_disabled_token_mtime:
                    self.schwab_logged_in = False
                    return False

                logger.info("[SCHWAB] Initializing/Refreshing Schwab API OAuth client...")
                self.schwab_client = build_locked_schwab_client(
                    self.schwab_token_path,
                    self.schwab_app_key,
                    self.schwab_app_secret,
                )
                self._schwab_client_gen = int(getattr(self, "_schwab_client_gen", 0)) + 1
                self._schwab_token_mtime = curr_mtime
                self._schwab_disabled_token_mtime = None
                self.schwab_logged_in = True
                logger.info("[SCHWAB] Logged in successfully!")
                return True
            except Exception as e:
                logger.error(f"[SCHWAB ERROR] Authentication failed: {e}")
                return False

    def login_alpaca(self):
        """Initializes Alpaca OptionHistoricalDataClient using static API keys from the environment."""
        self.alpaca_api_key = os.getenv("ALPACA_API_KEY")
        self.alpaca_secret_key = os.getenv("ALPACA_SECRET_KEY")

        if not self.alpaca_api_key or not self.alpaca_secret_key:
            logger.warning("[ALPACA OPTIONS] Credentials not set in .env. Skipping initialization.")
            return False
        if (
            "your_alpaca" in self.alpaca_api_key.lower()
            or "your_key" in self.alpaca_api_key.lower()
            or "your_secret" in self.alpaca_secret_key.lower()
        ):
            logger.warning("[ALPACA OPTIONS] Placeholders detected in .env. Skipping initialization.")
            return False

        try:
            import ssl
            from requests.adapters import HTTPAdapter
            from alpaca.data.historical.option import OptionHistoricalDataClient

            class _SystemSSLAdapter(HTTPAdapter):
                def init_poolmanager(self, *args, **kwargs):
                    ctx = ssl.create_default_context()
                    try:
                        import certifi
                        ctx.load_verify_locations(cafile=certifi.where())
                    except Exception:
                        pass
                    kwargs["ssl_context"] = ctx
                    return super().init_poolmanager(*args, **kwargs)

            logger.info("[ALPACA OPTIONS] Initializing OptionHistoricalDataClient...")
            client = OptionHistoricalDataClient(self.alpaca_api_key, self.alpaca_secret_key)
            if hasattr(client, "_session") and client._session is not None:
                client._session.mount("https://", _SystemSSLAdapter())
            self.alpaca_options_client = client
            self.alpaca_logged_in = True
            logger.info("[ALPACA OPTIONS] OptionHistoricalDataClient initialized successfully!")
            return True
        except Exception as e:
            logger.error(f"[ALPACA OPTIONS ERROR] Initialization failed: {e}")
            return False

    def _find_target_expiration(self, future_dates, sorted_dates, expiration_date=None):
        """Helper to find the target expiration date, targeting OPTION_TARGET_DAYS from today."""
        if expiration_date and expiration_date in sorted_dates:
            return expiration_date
        if not future_dates:
            return sorted_dates[0] if sorted_dates else None
            
        target_days = int(os.getenv("OPTION_TARGET_DAYS", "45"))
        target_date = _today_et() + datetime.timedelta(days=target_days)
        target_date_str = target_date.strftime("%Y-%m-%d")
        
        return min(future_dates, key=lambda d: abs((pd.to_datetime(d) - pd.to_datetime(target_date_str)).days))

    @staticmethod
    def parse_occ_symbol(symbol):
        """
        Parses compact ('INTC261120P00095000') or Schwab space-padded ('INTC  261120P00095000')
        OCC option symbols into metadata needed for direct contract lookups.
        Returns None if symbol is not a valid OCC option symbol.
        """
        import re
        if not isinstance(symbol, str):
            return None
        compact = symbol.replace(" ", "").strip().upper()
        match = re.match(r"^([A-Z0-9]{1,6})(\d{6})([CP])(\d{8})$", compact)
        if not match:
            return None
        root, yymmdd, cp_char, strike_str = match.groups()
        try:
            exp_str = datetime.datetime.strptime(yymmdd, "%y%m%d").strftime("%Y-%m-%d")
            strike = int(strike_str) / 1000.0
        except ValueError:
            return None
        opt_type = "call" if cp_char == "C" else "put"
        return {
            "compact_symbol": compact,
            "schwab_symbol": f"{root:<6}{yymmdd}{cp_char}{strike_str}",
            "ticker": root,
            "expiration_date": exp_str,
            "option_type": opt_type,
            "strike": strike,
        }

    def _execute_schwab_request(self, request_fn, context="option chain fetch"):
        """
        Executes a Schwab HTTP request callable with generation-aware OAuth token reload resilience
        and bounded exponential backoff for rate-limit (429) and transient 5xx/network errors.
        """
        max_retries = 3
        base_delay = 1.0
        auth_lock = self._get_schwab_auth_lock()

        for attempt in range(max_retries + 1):
            with auth_lock:
                gen_before = int(getattr(self, "_schwab_client_gen", 0))
            try:
                r = request_fn()
            except Exception as err:
                err_msg = str(err).lower()
                is_terminal_refresh_error = any(
                    w in err_msg for w in ["invalid_grant", "refresh token is invalid", "expired or revoked"]
                )
                if is_terminal_refresh_error:
                    with auth_lock:
                        curr_gen = int(getattr(self, "_schwab_client_gen", 0))
                        if attempt < max_retries and curr_gen != gen_before and self.schwab_logged_in:
                            logger.info(
                                f"[SCHWAB] Client generation advanced ({gen_before} -> {curr_gen}) during {context}; "
                                f"retrying with refreshed client..."
                            )
                            continue
                        token_path = getattr(self, "schwab_token_path", None) or os.getenv("SCHWAB_TOKEN_PATH")
                        curr_mtime = (
                            os.path.getmtime(token_path)
                            if (token_path and os.path.exists(token_path))
                            else None
                        )
                        if attempt == 0 and curr_mtime is not None and curr_mtime != self._schwab_token_mtime:
                            logger.info("[SCHWAB] Detected newer schwab_token.json on disk after invalid_grant; reloading once...")
                            if self.login_schwab():
                                continue
                        self._schwab_disabled_token_mtime = curr_mtime if curr_mtime is not None else -1.0
                        self.schwab_logged_in = False
                        logger.warning(
                            f"[SCHWAB] Refresh token is expired or revoked (invalid_grant). "
                            f"Pausing Schwab polling until {token_path or 'schwab_token.json'} is updated on disk; "
                            f"routing directly to Alpaca."
                        )
                    raise err

                is_auth_error = any(w in err_msg for w in ["token", "401", "403", "unauthorized", "expired"])
                if is_auth_error and attempt < max_retries:
                    with auth_lock:
                        curr_gen = int(getattr(self, "_schwab_client_gen", 0))
                        if curr_gen != gen_before and self.schwab_logged_in:
                            logger.info(
                                f"[SCHWAB] Client generation already refreshed ({gen_before} -> {curr_gen}) on {context}; retrying..."
                            )
                            continue
                        logger.warning(f"[SCHWAB] Authentication/token error on {context}: {err}. Attempting token re-login...")
                        if self.login_schwab():
                            continue
                response = getattr(err, 'response', None)
                status_code = getattr(err, 'status_code', None) or getattr(response, 'status_code', None)
                try:
                    status_code = int(status_code) if status_code is not None else None
                except (TypeError, ValueError):
                    status_code = None
                try:
                    from requests.exceptions import RequestException
                    network_error = isinstance(err, RequestException)
                except ImportError:
                    network_error = False
                network_error = network_error or isinstance(err, (TimeoutError, ConnectionError))
                retryable = (
                    status_code == 429 or status_code >= 500
                    if status_code is not None else network_error
                )
                if retryable and attempt < max_retries:
                    delay = min(30.0, base_delay * (2 ** attempt))
                    logger.warning(f"[SCHWAB] Transient request failure ({status_code or type(err).__name__}); retrying in {delay:.1f}s (attempt {attempt+1}/{max_retries}).")
                    time.sleep(delay)
                    continue
                raise err

            # Handle token expiration (401/403) with generation-aware OAuth token reload/refresh
            if r.status_code in [401, 403] and attempt < max_retries:
                with auth_lock:
                    curr_gen = int(getattr(self, "_schwab_client_gen", 0))
                    if curr_gen != gen_before and self.schwab_logged_in:
                        logger.info(
                            f"[SCHWAB] Received status {r.status_code}, but client already refreshed ({gen_before} -> {curr_gen}); retrying..."
                        )
                        continue
                    logger.warning(f"[SCHWAB] Received status {r.status_code}. Refreshing OAuth client token (attempt {attempt+1}/{max_retries})...")
                    if self.login_schwab():
                        continue

            # Handle rate limits (429) with exponential backoff (e.g. 1s, 2s, 4s)
            if r.status_code == 429 and attempt < max_retries:
                retry_after = r.headers.get("Retry-After") if hasattr(r, 'headers') and r.headers else None
                if retry_after and str(retry_after).isdigit():
                    delay = min(30.0, float(retry_after))
                else:
                    delay = min(30.0, base_delay * (2 ** attempt))
                logger.warning(f"[SCHWAB] Rate limit (429) encountered. Exponential backoff sleeping {delay:.1f}s (attempt {attempt+1}/{max_retries})...")
                time.sleep(delay)
                continue

            if 500 <= r.status_code < 600 and attempt < max_retries:
                delay = min(30.0, base_delay * (2 ** attempt))
                logger.warning(f"[SCHWAB] Server error ({r.status_code}); retrying in {delay:.1f}s (attempt {attempt+1}/{max_retries}).")
                time.sleep(delay)
                continue

            break

        if r.status_code != 200:
            raise ValueError(f"Schwab API returned status {r.status_code}: {r.text}")
        return r

    def _fetch_options_from_schwab(self, ticker, expiration_date=None):
        """
        Helper to fetch option chains and market data from Charles Schwab API
        with token re-auth resilience and bounded exponential backoff for transient failures.
        When expiration_date is explicitly provided (e.g. monitoring an open position),
        queries that single expiration without strike_count truncation so deep-ITM/OTM
        strikes remain visible.
        """
        exp_dt = None
        if expiration_date is not None:
            if isinstance(expiration_date, datetime.datetime):
                exp_dt = expiration_date.date()
            elif isinstance(expiration_date, datetime.date):
                exp_dt = expiration_date
            else:
                try:
                    exp_dt = datetime.date.fromisoformat(str(expiration_date).strip()[:10])
                except ValueError:
                    exp_dt = None

        if exp_dt is not None:
            def _targeted_chain_call():
                try:
                    return self.schwab_client.get_option_chain(ticker, from_date=exp_dt, to_date=exp_dt)
                except TypeError:
                    return self.schwab_client.get_option_chain(ticker, strike_count=30)

            r = self._execute_schwab_request(_targeted_chain_call, context="option chain fetch")
        else:
            r = self._execute_schwab_request(
                lambda: self.schwab_client.get_option_chain(ticker, strike_count=30),
                context="option chain fetch",
            )

        data = r.json()
        status = data.get('status')
        if status and status != 'SUCCESS':
            raise ValueError(f"Schwab option chain fetch status: {status}")

        call_map = data.get('callExpDateMap', {})
        put_map = data.get('putExpDateMap', {})

        # If a targeted date had no exact expiration match on Schwab, fall back to the multi-date chain
        # so _find_target_expiration can snap to the nearest listed expiration.
        if exp_dt is not None and (not call_map or not put_map):
            r = self._execute_schwab_request(
                lambda: self.schwab_client.get_option_chain(ticker, strike_count=30),
                context="option chain fallback fetch",
            )
            data = r.json()
            status = data.get('status')
            if status and status != 'SUCCESS':
                raise ValueError(f"Schwab option chain fetch status: {status}")
            call_map = data.get('callExpDateMap', {})
            put_map = data.get('putExpDateMap', {})
        
        if not call_map or not put_map:
            raise ValueError(f"No option maps found in Schwab response for {ticker}")
            
        # Parse available expiration dates and map them to keys
        date_to_key = {}
        for k in call_map.keys():
            d = k.split(':')[0]
            date_to_key[d] = k
            
        sorted_dates = sorted(date_to_key.keys())
        if not sorted_dates:
            raise ValueError(f"No expiration dates found in Schwab response for {ticker}")
            
        today_str = _today_et().strftime("%Y-%m-%d")
        future_dates = [d for d in sorted_dates if d > today_str]
        
        target_exp = self._find_target_expiration(future_dates, sorted_dates, expiration_date)
        target_key = date_to_key[target_exp]
        
        # Helper to parse contract list
        def parse_contracts(strike_map, opt_type):
            rows = []
            for strike_str, contracts in strike_map.items():
                if not contracts or not isinstance(contracts, list):
                    continue
                contract = contracts[0]
                strike = float(contract.get('strikePrice', strike_str))
                bid = float(contract.get('bid', 0.0))
                ask = float(contract.get('ask', 0.0))
                mark = float(contract.get('mark', (bid + ask) / 2.0))
                
                raw_symbol = contract.get('symbol', '')
                occ_symbol = raw_symbol.replace(' ', '')
                
                raw_iv = contract.get('volatility')
                if raw_iv is not None:
                    raw_iv = float(raw_iv)
                    # Schwab returns IV as a percentage (e.g. 25.0).
                    # If it's > 1.5, assume it is in percentage and divide by 100.
                    if raw_iv > 1.5:
                        raw_iv /= 100.0
                
                # Bisection solver fallback if IV is missing/invalid
                if not raw_iv or raw_iv < 0.01:
                    with self._cache_lock:
                        S = self.realtime_prices.get(ticker, {}).get('price')
                    if not S:
                        S = self.fetch_stock_price(ticker)
                    
                    r_rate = self.risk_free_rate
                    days = (pd.to_datetime(target_exp) - pd.Timestamp(_today_et())).days
                    T = max(0.001, days / 365.0)
                    try:
                        raw_iv = self.calculate_implied_volatility(S, strike, T, r_rate, mark, opt_type)
                    except:
                        with self._cache_lock:
                            cached_tech = self.technicals_cache.get(ticker, {})
                        raw_iv = cached_tech.get('realized_vol', 0.3)
                        
                sanitized_iv = np.clip(raw_iv, 0.01, 1.5)
                
                rows.append({
                    'strike': strike,
                    'lastPrice': mark,
                    'bid': bid,
                    'ask': ask,
                    'volume': float(contract.get('totalVolume', 0) or 0),
                    'openInterest': float(contract.get('openInterest', 0) or 0),
                    'impliedVolatility': sanitized_iv,
                    'contractSymbol': occ_symbol
                })
            return pd.DataFrame(rows)
            
        calls_df = parse_contracts(call_map[target_key], 'call')
        puts_df = parse_contracts(put_map[target_key], 'put')
        
        if not calls_df.empty:
            calls_df = calls_df.sort_values(by='strike').reset_index(drop=True)
        if not puts_df.empty:
            puts_df = puts_df.sort_values(by='strike').reset_index(drop=True)
            
        return calls_df, puts_df, target_exp

    def calculate_implied_volatility(self, S, K, T, r, market_price, option_type='call', q=0.0):
        """Calculates implied volatility using bisection method on Bjerksund-Stensland."""
        from pricing_models import PricingModels

        # Solver config
        low_sigma = 0.001
        high_sigma = 4.0

        def price_fn(sigma):
            pm = PricingModels(S, K, T, r, sigma)
            return pm.bjerksund_stensland_2002(option_type, q)

        low_price = price_fn(low_sigma)
        if market_price <= low_price:
            return low_sigma

        high_price = price_fn(high_sigma)
        if market_price >= high_price:
            return high_sigma

        for _ in range(30):
            mid_sigma = (low_sigma + high_sigma) / 2.0
            mid_price = price_fn(mid_sigma)
            if abs(mid_price - market_price) < 1e-4:
                return mid_sigma
            if mid_price < market_price:
                low_sigma = mid_sigma
            else:
                high_sigma = mid_sigma

        return (low_sigma + high_sigma) / 2.0

    def _fetch_options_from_robinhood(self, ticker, expiration_date=None):
        """Helper to fetch option chains and market data from Robinhood API."""
        import robin_stocks.robinhood as r
        
        # 1. Fetch chains to find valid expiration dates
        chains = r.options.get_chains(ticker)
        if not chains or 'expiration_dates' not in chains:
            raise ValueError(f"No option chains found for {ticker}")
            
        exp_dates = chains['expiration_dates']
        if not exp_dates:
            raise ValueError(f"No expiration dates found for {ticker}")
            
        # Filter for future dates
        today_str = _today_et().strftime("%Y-%m-%d")
        future_dates = [d for d in exp_dates if d > today_str]
        
        # Find closest expiration if target not in list
        target_exp = self._find_target_expiration(future_dates, exp_dates, expiration_date)
        
        # 2. Get calls and puts instruments
        calls_instr = r.options.find_options_by_expiration(ticker, expirationDate=target_exp, optionType='call')
        puts_instr = r.options.find_options_by_expiration(ticker, expirationDate=target_exp, optionType='put')
        
        # Merge both lists to batch download market data
        all_contracts = calls_instr + puts_instr
        if not all_contracts:
            raise ValueError(f"No option contracts found for {ticker} expiring on {target_exp}")
            
        # 3. Retrieve market data in bulk
        urls = [c['url'] for c in all_contracts if c.get('url')]
        market_data_list = []
        chunk_size = 50
        url = r.options.marketdata_options_url()
        
        for i in range(0, len(urls), chunk_size):
            chunk = urls[i:i+chunk_size]
            payload = {"instruments": ",".join(chunk)}
            res = r.options.request_get(url, 'results', payload)
            if res:
                market_data_list.extend(res)
                
        # 4. Map instruments back to their strike and symbol
        instr_map = {c['url']: c for c in all_contracts if c.get('url')}
        
        calls_rows = []
        puts_rows = []
        
        # Helper to generate OCC symbol
        def generate_occ_symbol(symbol, exp_str, opt_type, strike_val):
            yy = exp_str[2:4]
            mm = exp_str[5:7]
            dd = exp_str[8:10]
            t_str = "C" if opt_type.lower() == "call" else "P"
            strike_int = int(round(strike_val * 1000))
            return f"{symbol}{yy}{mm}{dd}{t_str}{strike_int:08d}"
            
        for item in market_data_list:
            instr_url = item.get('instrument')
            instr = instr_map.get(instr_url)
            if not instr:
                continue
                
            strike = float(instr['strike_price'])
            opt_type = instr['type'] # 'call' or 'put'
            
            bid = float(item['bid_price']) if item.get('bid_price') else 0.0
            ask = float(item['ask_price']) if item.get('ask_price') else 0.0
            mark = float(item['adjusted_mark_price']) if item.get('adjusted_mark_price') else (bid + ask) / 2.0
            
            # Sanitized/Capped Implied Volatility
            raw_iv = float(item['implied_volatility']) if item.get('implied_volatility') else None
            # If IV is missing or zero, solve for it or fallback to a default
            if not raw_iv or raw_iv < 0.01:
                with self._cache_lock:
                    S = self.realtime_prices.get(ticker, {}).get('price')
                if not S:
                    S = self.fetch_stock_price(ticker)
                
                r_rate = self.risk_free_rate
                days = (pd.to_datetime(target_exp) - pd.Timestamp(_today_et())).days
                T = max(0.001, days / 365.0)
                try:
                    raw_iv = self.calculate_implied_volatility(S, strike, T, r_rate, mark, opt_type)
                except:
                    with self._cache_lock:
                        cached_tech = self.technicals_cache.get(ticker, {})
                    raw_iv = cached_tech.get('realized_vol', 0.3)
            
            sanitized_iv = np.clip(raw_iv, 0.01, 1.5)
            occ_symbol = generate_occ_symbol(ticker, target_exp, opt_type, strike)
            
            row = {
                'strike': strike,
                'lastPrice': mark,
                'bid': bid,
                'ask': ask,
                'volume': float(item.get('volume', 0) or 0),
                'openInterest': float(item.get('open_interest', 0) or 0),
                'impliedVolatility': sanitized_iv,
                'contractSymbol': occ_symbol
            }
            
            if opt_type == 'call':
                calls_rows.append(row)
            else:
                puts_rows.append(row)
                
        df_calls = pd.DataFrame(calls_rows)
        df_puts = pd.DataFrame(puts_rows)
        
        if not df_calls.empty:
            df_calls = df_calls.sort_values(by='strike').reset_index(drop=True)
        if not df_puts.empty:
            df_puts = df_puts.sort_values(by='strike').reset_index(drop=True)
            
        return df_calls, df_puts, target_exp

    def _fetch_options_from_alpaca(self, ticker, expiration_date=None):
        """
        Helper to fetch option chains and market data from Alpaca OptionHistoricalDataClient
        with bounded exponential backoff for transient network/rate-limit errors.
        """
        import re
        from alpaca.data.requests import OptionChainRequest

        if self.alpaca_options_client is None:
            if not self.login_alpaca() or self.alpaca_options_client is None:
                raise ValueError("Alpaca OptionHistoricalDataClient is not initialized")

        max_retries = 2
        base_delay = 1.0

        def _query_chain(req):
            for attempt in range(max_retries + 1):
                try:
                    return self.alpaca_options_client.get_option_chain(req)
                except Exception as err:
                    response = getattr(err, "response", None)
                    status_code = getattr(err, "status_code", None) or getattr(response, "status_code", None)
                    try:
                        status_code = int(status_code) if status_code is not None else None
                    except (TypeError, ValueError):
                        status_code = None
                    try:
                        from requests.exceptions import RequestException
                        network_error = isinstance(err, RequestException)
                    except ImportError:
                        network_error = False
                    network_error = network_error or isinstance(err, (TimeoutError, ConnectionError))
                    retryable = (
                        status_code == 429 or status_code >= 500
                        if status_code is not None
                        else network_error
                    )
                    if retryable and attempt < max_retries:
                        delay = min(15.0, base_delay * (2 ** attempt))
                        logger.warning(
                            f"[ALPACA OPTIONS] Transient request failure ({status_code or type(err).__name__}); "
                            f"retrying in {delay:.1f}s (attempt {attempt+1}/{max_retries})."
                        )
                        time.sleep(delay)
                        continue
                    raise err

        today = _today_et()
        target_days = int(os.getenv("OPTION_TARGET_DAYS", "45"))
        target_date = today + datetime.timedelta(days=target_days)

        with self._cache_lock:
            spot_hint = self.realtime_prices.get(ticker, {}).get("price")
            if not spot_hint:
                tech_hint = self.technicals_cache.get(ticker, {})
                if isinstance(tech_hint, dict):
                    spot_hint = tech_hint.get("today_open") or tech_hint.get("sma_20")
        strike_bounds = {}
        if isinstance(spot_hint, (int, float)) and np.isfinite(spot_hint) and spot_hint > 0:
            strike_bounds = {
                "strike_price_gte": round(float(spot_hint) * 0.70, 2),
                "strike_price_lte": round(float(spot_hint) * 1.30, 2),
            }

        # Options data feed: 'indicative' (free, derived quotes, no IV/OI) or 'opra' (real NBBO; requires
        # a signed OPRA agreement / paid plan). The resolved feed is recorded so the chain source can be
        # tagged 'alpaca_indicative' or 'alpaca_opra' and indicative entries can be blocked downstream.
        configured_feed = os.getenv("ALPACA_OPTIONS_FEED", "indicative").strip().lower()
        feed_kwargs = {}
        if configured_feed == "opra":
            from alpaca.data.enums import OptionsFeed
            feed_kwargs = {"feed": OptionsFeed.OPRA}
            self.alpaca_options_feed = "opra"
        else:
            # Without an explicit feed Alpaca serves whatever the subscription allows (indicative for free
            # keys). Tag it indicative unless OPRA was explicitly requested, so the guard fails safe.
            self.alpaca_options_feed = "indicative"
        strike_bounds.update(feed_kwargs)

        snapshots = None
        if expiration_date:
            # Omit spot-relative strike_bounds when an explicit single expiration is requested
            # so deep-ITM/OTM open positions remain visible for exit evaluation.
            snapshots = _query_chain(
                OptionChainRequest(
                    underlying_symbol=ticker,
                    root_symbol=ticker,
                    expiration_date=expiration_date,
                    **feed_kwargs,
                )
            )

        if not snapshots:
            exp_gte = max(today + datetime.timedelta(days=1), target_date - datetime.timedelta(days=10))
            exp_lte = target_date + datetime.timedelta(days=10)
            snapshots = _query_chain(
                OptionChainRequest(
                    underlying_symbol=ticker,
                    root_symbol=ticker,
                    expiration_date_gte=exp_gte,
                    expiration_date_lte=exp_lte,
                    **strike_bounds,
                )
            )

        if not snapshots:
            snapshots = _query_chain(
                OptionChainRequest(
                    underlying_symbol=ticker,
                    root_symbol=ticker,
                    expiration_date_gte=today + datetime.timedelta(days=1),
                    expiration_date_lte=today + datetime.timedelta(days=max(75, target_days + 30)),
                    **strike_bounds,
                )
            )

        if not snapshots:
            snapshots = _query_chain(
                OptionChainRequest(
                    underlying_symbol=ticker,
                    root_symbol=ticker,
                    **feed_kwargs,
                )
            )

        if not snapshots or not isinstance(snapshots, dict):
            raise ValueError(f"No option snapshots found in Alpaca response for {ticker}")

        occ_pattern = re.compile(r"^([A-Z0-9]+?)(\d{6})([CP])(\d{8})$")
        records_by_exp = {}

        for raw_sym, snap in snapshots.items():
            occ_symbol = str(getattr(snap, "symbol", None) or raw_sym).replace(" ", "")
            match = occ_pattern.match(occ_symbol)
            if not match:
                continue
            root_sym, yymmdd, opt_char, strike_str = match.groups()
            if root_sym != ticker:
                continue
            try:
                exp_str = datetime.datetime.strptime(yymmdd, "%y%m%d").strftime("%Y-%m-%d")
                strike = int(strike_str) / 1000.0
            except ValueError:
                continue
            opt_type = "call" if opt_char == "C" else "put"
            records_by_exp.setdefault(exp_str, []).append((occ_symbol, strike, opt_type, snap))

        sorted_dates = sorted(records_by_exp.keys())
        if not sorted_dates:
            raise ValueError(f"No expiration dates found in Alpaca response for {ticker}")

        today_str = today.strftime("%Y-%m-%d")
        future_dates = [d for d in sorted_dates if d > today_str]
        target_exp = self._find_target_expiration(future_dates, sorted_dates, expiration_date)

        calls_rows = []
        puts_rows = []
        target_records = records_by_exp.get(target_exp, [])

        # Resolve underlying stock price S at most once per chain for the IV solver fallback
        with self._cache_lock:
            S_chain = self.realtime_prices.get(ticker, {}).get("price")
            cached_tech = self.technicals_cache.get(ticker, {})
        fallback_rv = cached_tech.get("realized_vol", 0.3) if isinstance(cached_tech, dict) else 0.3

        if not S_chain:
            # Infer underlying spot price from put-call parity (S ~= K + C_mid - P_mid at nearest-ATM strike)
            call_mids = {}
            put_mids = {}
            for _, k_val, o_type, s_obj in target_records:
                lq = getattr(s_obj, "latest_quote", None)
                b_v = float(getattr(lq, "bid_price", 0.0) or 0.0) if lq is not None else 0.0
                a_v = float(getattr(lq, "ask_price", 0.0) or 0.0) if lq is not None else 0.0
                if b_v > 0.0 and a_v >= b_v:
                    if o_type == "call":
                        call_mids[k_val] = (b_v + a_v) / 2.0
                    else:
                        put_mids[k_val] = (b_v + a_v) / 2.0
            common_strikes = [k for k in call_mids if k in put_mids]
            if common_strikes:
                atm_k = min(common_strikes, key=lambda k: abs(call_mids[k] - put_mids[k]))
                inferred_s = atm_k + call_mids[atm_k] - put_mids[atm_k]
                if inferred_s > 0.0:
                    S_chain = inferred_s

        s_fetched_once = False
        r_rate = self.risk_free_rate
        days = (pd.to_datetime(target_exp) - pd.Timestamp(_today_et())).days
        T = max(0.001, days / 365.0)

        for occ_symbol, strike, opt_type, snap in target_records:
            latest_quote = getattr(snap, "latest_quote", None)
            latest_trade = getattr(snap, "latest_trade", None)
            daily_bar = getattr(snap, "daily_bar", None)

            raw_bid = getattr(latest_quote, "bid_price", 0.0) if latest_quote is not None else 0.0
            raw_ask = getattr(latest_quote, "ask_price", 0.0) if latest_quote is not None else 0.0
            raw_trade = getattr(latest_trade, "price", 0.0) if latest_trade is not None else 0.0

            bid = float(raw_bid) if (raw_bid is not None and not pd.isna(raw_bid)) else 0.0
            ask = float(raw_ask) if (raw_ask is not None and not pd.isna(raw_ask)) else 0.0
            trade_price = float(raw_trade) if (raw_trade is not None and not pd.isna(raw_trade)) else 0.0

            if bid > 0.0 and ask > 0.0:
                mark = (bid + ask) / 2.0
            elif trade_price > 0.0:
                mark = trade_price
            else:
                mark = max(bid, ask, 0.0)

            raw_iv = getattr(snap, "implied_volatility", None)
            if raw_iv is not None and not pd.isna(raw_iv):
                raw_iv = float(raw_iv)
                if raw_iv > 1.5:
                    raw_iv /= 100.0
            else:
                raw_iv = None

            if not raw_iv or not np.isfinite(raw_iv) or raw_iv < 0.01:
                if not S_chain and not s_fetched_once:
                    s_fetched_once = True
                    S_chain = self.fetch_stock_price(ticker)
                try:
                    if S_chain and S_chain > 0.0 and mark > 0.0:
                        raw_iv = self.calculate_implied_volatility(S_chain, strike, T, r_rate, mark, opt_type)
                    else:
                        raw_iv = fallback_rv
                except Exception:
                    raw_iv = fallback_rv

            sanitized_iv = float(np.clip(raw_iv, 0.01, 1.5))

            raw_vol = getattr(daily_bar, "volume", None) if daily_bar is not None else None
            if raw_vol is None and latest_trade is not None:
                raw_vol = getattr(latest_trade, "size", 0.0)
            vol_val = float(raw_vol) if (raw_vol is not None and not pd.isna(raw_vol) and np.isfinite(float(raw_vol))) else 0.0
            vol_val = max(0.0, vol_val)

            raw_oi = getattr(snap, "open_interest", 0.0)
            oi_val = float(raw_oi) if (raw_oi is not None and not pd.isna(raw_oi) and np.isfinite(float(raw_oi))) else 0.0
            oi_val = max(0.0, oi_val)

            row = {
                "strike": float(strike),
                "lastPrice": float(mark),
                "bid": float(bid),
                "ask": float(ask),
                "volume": vol_val,
                "openInterest": oi_val,
                "impliedVolatility": sanitized_iv,
                "contractSymbol": occ_symbol,
            }
            if opt_type == "call":
                calls_rows.append(row)
            else:
                puts_rows.append(row)

        calls_df = pd.DataFrame(calls_rows)
        puts_df = pd.DataFrame(puts_rows)

        if not calls_df.empty:
            calls_df = calls_df.sort_values(by="strike").reset_index(drop=True)
        if not puts_df.empty:
            puts_df = puts_df.sort_values(by="strike").reset_index(drop=True)

        return calls_df, puts_df, target_exp

    def update_options_cache(self, ticker, expiration_date=None):
        """
        Polls the option chain (trying Robinhood first, falling back to Schwab, then Alpaca, and finally yfinance)
        and stores it in memory with a timestamp.
        Supports caching chains by both ticker (default) and (ticker, expiration_date).
        Designed to be run by a background asyncio polling task.
        """
        # 1. Try Robinhood first
        if self.robinhood_logged_in:
            try:
                calls, puts, date_used = self._fetch_options_from_robinhood(ticker, expiration_date)
                with self._cache_lock:
                    payload = {
                        'calls': calls,
                        'puts': puts,
                        'timestamp': time.time(),
                        'expiration_date': date_used,
                        'source': 'robinhood'
                    }
                    if expiration_date is None:
                        self.options_cache[ticker] = payload
                    self.options_cache[(ticker, str(date_used))] = payload
                return True
            except Exception as e:
                logger.error(f"[ROBINHOOD ERROR] Failed to fetch option chain for {ticker}: {e}. Falling back...")

        # 2. Try Schwab (auto-reenable if schwab_token.json was renewed on disk)
        if not self.schwab_logged_in and self._schwab_disabled_token_mtime is not None:
            token_path = getattr(self, "schwab_token_path", None) or os.getenv("SCHWAB_TOKEN_PATH")
            if token_path and os.path.exists(token_path):
                curr_mtime = os.path.getmtime(token_path)
                if curr_mtime != self._schwab_disabled_token_mtime:
                    logger.info("[SCHWAB] Detected updated schwab_token.json on disk. Re-authenticating Schwab client...")
                    self._schwab_disabled_token_mtime = None
                    self.login_schwab()

        if self.schwab_logged_in:
            try:
                calls, puts, date_used = self._fetch_options_from_schwab(ticker, expiration_date)
                with self._cache_lock:
                    payload = {
                        'calls': calls,
                        'puts': puts,
                        'timestamp': time.time(),
                        'expiration_date': date_used,
                        'source': 'schwab'
                    }
                    if expiration_date is None:
                        self.options_cache[ticker] = payload
                    self.options_cache[(ticker, str(date_used))] = payload
                return True
            except Exception as e:
                logger.error(f"[SCHWAB ERROR] Failed to fetch option chain for {ticker}: {e}. Falling back...")

        # 3. Try Alpaca OptionHistoricalDataClient
        if self.alpaca_logged_in:
            try:
                calls, puts, date_used = self._fetch_options_from_alpaca(ticker, expiration_date)
                with self._cache_lock:
                    payload = {
                        'calls': calls,
                        'puts': puts,
                        'timestamp': time.time(),
                        'expiration_date': date_used,
                        'source': f"alpaca_{getattr(self, 'alpaca_options_feed', None) or 'indicative'}"
                    }
                    if expiration_date is None:
                        self.options_cache[ticker] = payload
                    self.options_cache[(ticker, str(date_used))] = payload
                return True
            except Exception as e:
                logger.error(f"[ALPACA OPTIONS ERROR] Failed to fetch option chain for {ticker}: {e}. Falling back...")

        # 4. Fallback to yfinance
        try:
            stock = yf.Ticker(ticker)
            options_dates = stock.options
            if not options_dates:
                return False
                
            today_str = _today_et().strftime("%Y-%m-%d")
            future_dates = [d for d in options_dates if d > today_str]
            
            if not future_dates:
                logger.warning(f"[{ticker}] No future expiration dates available. Skipping.")
                return False
                
            date_to_use = self._find_target_expiration(future_dates, options_dates, expiration_date)
            chain = stock.option_chain(date_to_use)
            
            calls_df = chain.calls.copy()
            puts_df = chain.puts.copy()
            
            for df in [calls_df, puts_df]:
                if not df.empty:
                    df['strike'] = df['strike'].astype(float)
                    df['lastPrice'] = df['lastPrice'].astype(float)
                    if 'volume' in df.columns:
                        df['volume'] = pd.to_numeric(df['volume'], errors='coerce').fillna(0.0).clip(lower=0.0)
                    if 'openInterest' in df.columns:
                        df['openInterest'] = pd.to_numeric(df['openInterest'], errors='coerce').fillna(0.0).clip(lower=0.0)
                    if 'impliedVolatility' in df.columns:
                        df['impliedVolatility'] = np.clip(df['impliedVolatility'].astype(float), 0.01, 1.5)
            
            with self._cache_lock:
                payload = {
                    'calls': calls_df,
                    'puts': puts_df,
                    'timestamp': time.time(),
                    'expiration_date': date_to_use,
                    'source': 'yfinance'
                }
                if expiration_date is None:
                    self.options_cache[ticker] = payload
                self.options_cache[(ticker, str(date_to_use))] = payload
            return True
        except Exception as e:
            logger.error(f"[{ticker}] Failed to fetch options chain from yfinance: {e}")
            return False

    def get_options_chain(self, ticker, expiration_date=None):
        """
        Fetches and caches the latest option chain using the configured provider hierarchy
        (Robinhood -> Schwab -> Alpaca -> yfinance) and returns (calls, puts, timestamp, expiration_date).
        """
        if not self.update_options_cache(ticker, expiration_date=expiration_date):
            return None, None, 0.0, None
        return self.get_cached_options_chain(ticker, expiration_date=expiration_date)

    def get_cached_options_chain(self, ticker, expiration_date=None):
        """
        Returns the in-memory options chain, its fetch timestamp, and the expiration date.
        If expiration_date is specified, looks up the chain for that specific expiration date.
        Otherwise returns the default/latest cached chain for the ticker.
        """
        with self._cache_lock:
            cached = None
            if expiration_date:
                exp_key = str(expiration_date)
                cached = self.options_cache.get((ticker, exp_key))
                if not cached:
                    default_cached = self.options_cache.get(ticker)
                    if default_cached and str(default_cached.get('expiration_date')) == exp_key:
                        cached = default_cached
            else:
                cached = self.options_cache.get(ticker)

        if cached:
            return cached['calls'], cached['puts'], cached['timestamp'], cached.get('expiration_date')
        return None, None, 0.0, None

    def get_cached_options_source(self, ticker, expiration_date=None):
        """Returns the provider source ('robinhood', 'schwab', 'alpaca_opra', 'alpaca_indicative', or 'yfinance') for the cached option chain."""
        with self._cache_lock:
            cached = None
            if expiration_date:
                exp_key = str(expiration_date)
                cached = self.options_cache.get((ticker, exp_key))
                if not cached:
                    default_cached = self.options_cache.get(ticker)
                    if default_cached and str(default_cached.get('expiration_date')) == exp_key:
                        cached = default_cached
            else:
                cached = self.options_cache.get(ticker)
        if cached and isinstance(cached, dict):
            return cached.get('source')
        return None

    def get_option_contract_quote(self, symbol):
        """
        Fetches a fresh single-contract executable quote directly by OCC symbol
        (Schwab get_quotes -> Alpaca OptionSnapshotRequest fallback).
        Used when an open/exiting contract is absent from the cached option chain
        (e.g. deep-ITM/OTM strikes outside near-ATM strike windows).
        """
        meta = self.parse_occ_symbol(symbol)
        if not meta:
            return None

        compact = meta["compact_symbol"]
        schwab_sym = meta["schwab_symbol"]
        ticker = meta["ticker"]
        exp_str = meta["expiration_date"]
        opt_type = meta["option_type"]
        strike = meta["strike"]

        def _resolve_iv(raw_iv, mark, spot_override=None):
            val = None
            if raw_iv is not None and not pd.isna(raw_iv):
                try:
                    val = float(raw_iv)
                    if val > 1.5:
                        val /= 100.0
                except (TypeError, ValueError):
                    val = None
            if not val or not np.isfinite(val) or val < 0.01:
                S = spot_override
                if not S or S <= 0.0:
                    with self._cache_lock:
                        S = self.realtime_prices.get(ticker, {}).get("price")
                if not S or S <= 0.0:
                    S = self.fetch_stock_price(ticker)
                days = (pd.to_datetime(exp_str) - pd.Timestamp(_today_et())).days
                T = max(0.001, days / 365.0)
                try:
                    if S and S > 0.0 and mark > 0.0:
                        val = self.calculate_implied_volatility(S, strike, T, self.risk_free_rate, mark, opt_type)
                except Exception:
                    val = None
                if not val or not np.isfinite(val) or val < 0.01:
                    with self._cache_lock:
                        cached_tech = self.technicals_cache.get(ticker, {})
                    val = cached_tech.get("realized_vol", 0.3) if isinstance(cached_tech, dict) else 0.3
            return float(np.clip(val, 0.01, 1.5))

        # 1. Auto-reenable Schwab if schwab_token.json was renewed on disk
        if not self.schwab_logged_in and self._schwab_disabled_token_mtime is not None:
            token_path = getattr(self, "schwab_token_path", None) or os.getenv("SCHWAB_TOKEN_PATH")
            if token_path and os.path.exists(token_path):
                curr_mtime = os.path.getmtime(token_path)
                if curr_mtime != self._schwab_disabled_token_mtime:
                    logger.info("[SCHWAB] Detected updated schwab_token.json on disk. Re-authenticating Schwab client...")
                    self._schwab_disabled_token_mtime = None
                    self.login_schwab()

        if self.schwab_logged_in and getattr(self, "schwab_client", None) is not None:
            try:
                r = self._execute_schwab_request(
                    lambda: self.schwab_client.get_quotes([schwab_sym]),
                    context="single-contract option quote fetch",
                )
                data = r.json() if hasattr(r, "json") else {}
                entry = data.get(schwab_sym) if isinstance(data, dict) else None
                if entry is None and isinstance(data, dict):
                    for k, v in data.items():
                        if isinstance(k, str) and k.replace(" ", "").upper() == compact and isinstance(v, dict):
                            entry = v
                            break
                q = entry.get("quote", {}) if isinstance(entry, dict) else {}
                raw_bid = q.get("bidPrice", q.get("bid", 0.0))
                raw_ask = q.get("askPrice", q.get("ask", 0.0))
                bid = float(raw_bid) if (raw_bid is not None and not pd.isna(raw_bid)) else 0.0
                ask = float(raw_ask) if (raw_ask is not None and not pd.isna(raw_ask)) else 0.0
                if bid >= 0.0 and ask > 0.0 and bid <= ask:
                    raw_mark = q.get("mark")
                    mark = float(raw_mark) if (raw_mark is not None and not pd.isna(raw_mark) and float(raw_mark) > 0) else (bid + ask) / 2.0
                    spot_override = q.get("underlyingPrice")
                    spot_override = float(spot_override) if (spot_override is not None and not pd.isna(spot_override) and float(spot_override) > 0) else None
                    sanitized_iv = _resolve_iv(q.get("volatility"), mark, spot_override=spot_override)
                    return {
                        "contractSymbol": compact,
                        "strike": strike,
                        "bid": bid,
                        "ask": ask,
                        "lastPrice": mark,
                        "impliedVolatility": sanitized_iv,
                        "timestamp": time.time(),
                        "expiration_date": exp_str,
                        "source": "schwab",
                    }
            except Exception as e:
                logger.warning(f"[SCHWAB] Direct contract quote lookup failed for {compact}: {e}. Trying fallback...")

        # 2. Fallback to Alpaca OptionSnapshotRequest
        if self.alpaca_logged_in or getattr(self, "alpaca_options_client", None) is not None:
            try:
                from alpaca.data.requests import OptionSnapshotRequest

                if self.alpaca_options_client is None:
                    self.login_alpaca()
                if self.alpaca_options_client is not None:
                    configured_feed = os.getenv("ALPACA_OPTIONS_FEED", "indicative").strip().lower()
                    feed_kwargs = {}
                    if configured_feed == "opra":
                        from alpaca.data.enums import OptionsFeed
                        feed_kwargs = {"feed": OptionsFeed.OPRA}
                        self.alpaca_options_feed = "opra"
                    else:
                        self.alpaca_options_feed = "indicative"

                    snaps = self.alpaca_options_client.get_option_snapshot(
                        OptionSnapshotRequest(symbol_or_symbols=compact, **feed_kwargs)
                    )
                    snap = snaps.get(compact) if isinstance(snaps, dict) else None
                    if snap is not None:
                        lq = getattr(snap, "latest_quote", None)
                        raw_bid = getattr(lq, "bid_price", 0.0) if lq is not None else 0.0
                        raw_ask = getattr(lq, "ask_price", 0.0) if lq is not None else 0.0
                        bid = float(raw_bid) if (raw_bid is not None and not pd.isna(raw_bid)) else 0.0
                        ask = float(raw_ask) if (raw_ask is not None and not pd.isna(raw_ask)) else 0.0
                        if bid >= 0.0 and ask > 0.0 and bid <= ask:
                            mark = (bid + ask) / 2.0
                            sanitized_iv = _resolve_iv(getattr(snap, "implied_volatility", None), mark)
                            return {
                                "contractSymbol": compact,
                                "strike": strike,
                                "bid": bid,
                                "ask": ask,
                                "lastPrice": mark,
                                "impliedVolatility": sanitized_iv,
                                "timestamp": time.time(),
                                "expiration_date": exp_str,
                                "source": f"alpaca_{getattr(self, 'alpaca_options_feed', None) or 'indicative'}",
                            }
            except Exception as e:
                logger.warning(f"[ALPACA OPTIONS] Direct contract quote lookup failed for {compact}: {e}")

        return None

    def check_macro_weather(self, force_refresh=False):
        """
        Checks the overnight performance of major international indices.
        Returns True if the weather is 'good' (no major sell-offs).
        Results are cached in memory for 15 minutes (900s) to prevent blocking network choke points.
        On cold start failure with no verified state, fails closed (returns False).
        """
        now = time.time()
        with self._cache_lock:
            if not force_refresh and self._macro_weather_cache.get('initialized') and (now - self._macro_weather_cache['timestamp'] < 900.0):
                return self._macro_weather_cache['value']

        indices = ['^N225', '^FTSE']
        selloff_threshold = -0.02
        weather_good = True

        try:
            for idx in indices:
                ticker = yf.Ticker(idx)
                hist = ticker.history(period='5d')
                if hist is None or hist.empty or len(hist) < 2:
                    raise ValueError(f"Insufficient macro history returned for {idx} (rows: {len(hist) if hist is not None else 0})")

                prev_close = hist['Close'].iloc[-2]
                curr_close = hist['Close'].iloc[-1]
                if pd.isna(prev_close) or pd.isna(curr_close) or prev_close <= 0.0 or curr_close <= 0.0:
                    raise ValueError(f"Invalid non-positive or NaN close price for {idx} (prev={prev_close}, curr={curr_close})")

                change = (curr_close - prev_close) / prev_close
                if change <= selloff_threshold:
                    logger.warning(f"Macro Weather Warning: {idx} is down {change*100:.2f}%")
                    weather_good = False
                    break
        except Exception as e:
            logger.warning(f"[MACRO WEATHER] Error querying international indices ({e}); evaluating fallback.")
            with self._cache_lock:
                if not self._macro_weather_cache.get('initialized'):
                    logger.error("[MACRO WEATHER] Cold-start fetch failed with no verified prior state. Failing closed (favorable=False).")
                    return False
                return self._macro_weather_cache['value']

        with self._cache_lock:
            self._macro_weather_cache = {'value': weather_good, 'timestamp': now, 'initialized': True}
        return weather_good

    def check_vix(self, force_refresh=False):
        """
        Fetches the ^VIX index. Returns True if VIX > 30 (Panic mode), False otherwise.
        Results are cached in memory for 15 minutes (900s).
        On cold start failure with no verified state, fails closed (returns True, Panic mode).
        """
        now = time.time()
        with self._cache_lock:
            if not force_refresh and self._vix_cache.get('initialized') and (now - self._vix_cache['timestamp'] < 900.0):
                return self._vix_cache['panic']

        panic = False
        vix_val = 20.0
        try:
            vix = yf.Ticker('^VIX')
            hist = vix.history(period='1d')
            if not hist.empty:
                vix_val = float(hist['Close'].iloc[-1])
                if vix_val > 30:
                    logger.warning(f"VIX Panic Alert: VIX is at {vix_val:.2f}")
                    panic = True
            else:
                raise ValueError("VIX history empty")
        except Exception as e:
            logger.error(f"VIX Fetch Error: {e}")
            with self._cache_lock:
                if not self._vix_cache.get('initialized'):
                    logger.error("[VIX] Cold-start fetch failed with no verified prior state. Failing closed (panic=True).")
                    return True
                return self._vix_cache['panic']

        with self._cache_lock:
            self._vix_cache = {'panic': panic, 'vix_value': vix_val, 'timestamp': now, 'initialized': True}
        return panic

    def get_vix_value(self, force_refresh=False):
        """Returns the latest cached VIX numeric value (e.g. 18.5), refreshing if cache expired."""
        now = time.time()
        with self._cache_lock:
            if not force_refresh and self._vix_cache.get('initialized') and (now - self._vix_cache['timestamp'] < 900.0):
                return self._vix_cache.get('vix_value', 20.0)

        # Trigger refresh via check_vix()
        self.check_vix(force_refresh=force_refresh)
        with self._cache_lock:
            return self._vix_cache.get('vix_value', 20.0)
    def update_technicals_cache(self, ticker):
        """Fetches daily stock history from yfinance, calculates RSI/MACD, and computes 1-year rolling realized volatility range."""
        try:
            try:
                import pandas_ta as ta
            except ImportError:
                import pandas_ta_classic as ta
            stock = yf.Ticker(ticker)
            hist = stock.history(period="3mo")
            if hist.empty or len(hist) < 35:
                logger.error(f"[TECHNICAL ERROR] Not enough data for {ticker} to compute technicals")
                return False

            # Completed-bar discipline: during the session yfinance's last daily row is today's partial bar.
            # Indicators are computed on completed bars only; today's open still comes from the live bar.
            live_bar = hist.iloc[-1]
            hist = self._completed_daily_bars(hist)

            # Compute indicators
            hist.ta.rsi(length=14, append=True)
            try:
                hist.ta.rsi(length=2, append=True)
            except Exception:
                pass
            hist.ta.macd(fast=12, slow=26, signal=9, append=True)
            
            latest = hist.iloc[-1]
            rsi = float(latest.get('RSI_14', 50))
            raw_rsi2 = latest.get('RSI_2')
            rsi_2 = None
            if raw_rsi2 is not None:
                try:
                    rsi2_val = float(raw_rsi2)
                    if rsi2_val == rsi2_val and abs(rsi2_val) < float('inf'):
                        rsi_2 = rsi2_val
                except (TypeError, ValueError):
                    rsi_2 = None
            
            # Find MACD histogram column
            macd_hist_cols = [c for c in hist.columns if c.startswith('MACDh')]
            macd_hist = float(latest[macd_hist_cols[0]]) if macd_hist_cols else 0.0
            
            # Fetch 1-year history to calculate rolling realized volatility range (vol_min, vol_max)
            hist_1y = self._completed_daily_bars(stock.history(period="1y"))
            vol_min, vol_max = 0.1, 0.9 # Safe default range
            realized_vol = 0.3  # Dynamic fallback
            if not hist_1y.empty and len(hist_1y) >= 40:
                hist_1y['returns'] = np.log(hist_1y['Close'] / hist_1y['Close'].shift(1))
                raw_returns = hist_1y['returns'].dropna()
                ret_std = float(raw_returns.std()) if not raw_returns.empty else 0.0
                if ret_std > 0.0 and np.isfinite(ret_std):
                    ret_mean = float(raw_returns.mean())
                    clipped_returns = hist_1y['returns'].clip(
                        lower=ret_mean - 2.5 * ret_std,
                        upper=ret_mean + 2.5 * ret_std
                    )
                else:
                    clipped_returns = hist_1y['returns']

                # Winsorized 20-day and 10-day rolling realized volatility, annualized (std * sqrt(252))
                rolling_vol = clipped_returns.rolling(window=20).std() * np.sqrt(252)
                rolling_vol_10 = clipped_returns.rolling(window=10).std() * np.sqrt(252)
                
                # Filter out NaN elements
                valid_vols = rolling_vol.dropna()
                if not valid_vols.empty:
                    vol_min = float(valid_vols.min())
                    vol_max = float(valid_vols.max())
                    vol_20_latest = float(valid_vols.iloc[-1])
                    valid_vols_10 = rolling_vol_10.dropna()
                    vol_10_latest = float(valid_vols_10.iloc[-1]) if not valid_vols_10.empty else vol_20_latest
                    rv_mode = os.getenv("RV_FORECAST_MODE", "max").strip().lower()
                    rv_raw = min(vol_10_latest, vol_20_latest) if rv_mode == "min" else max(vol_10_latest, vol_20_latest)
                    realized_vol = float(np.clip(rv_raw, 0.05, 2.0))

            # Trailing 1-year continuous dividend yield q (clipped to [0.0, 0.15])
            dividend_yield = 0.0
            try:
                if not hist_1y.empty and 'Dividends' in hist_1y.columns and 'Close' in hist_1y.columns:
                    last_close = float(hist_1y['Close'].iloc[-1])
                    if np.isfinite(last_close) and last_close > 0.0:
                        div_sum = float(
                            pd.to_numeric(hist_1y['Dividends'], errors='coerce').fillna(0.0).clip(lower=0.0).sum()
                        )
                        if np.isfinite(div_sum) and div_sum > 0.0:
                            dividend_yield = float(np.clip(div_sum / last_close, 0.0, 0.15))
            except Exception as div_err:
                logger.warning(f"[TECHNICAL] Dividend yield calculation failed for {ticker}: {div_err}")
            
            # Calculate 200-day and 20-day SMAs plus today's session Open price
            sma_200 = None
            if not hist_1y.empty and len(hist_1y) >= 200:
                sma_200 = float(hist_1y['Close'].rolling(window=200).mean().iloc[-1])

            sma_20 = None
            if len(hist) >= 20:
                sma_20_val = hist['Close'].rolling(window=20).mean().iloc[-1]
                if not pd.isna(sma_20_val) and np.isfinite(float(sma_20_val)):
                    sma_20 = float(sma_20_val)

            today_open = None
            if 'Open' in live_bar and not pd.isna(live_bar['Open']):
                open_f = float(live_bar['Open'])
                if np.isfinite(open_f) and open_f > 0.0:
                    today_open = open_f

            # 14-day Average True Range on completed bars (used by the chase guard)
            atr_14 = None
            try:
                if all(col in hist.columns for col in ('High', 'Low', 'Close')) and len(hist) >= 15:
                    prev_close = hist['Close'].shift(1)
                    true_range = pd.concat([
                        hist['High'] - hist['Low'],
                        (hist['High'] - prev_close).abs(),
                        (hist['Low'] - prev_close).abs()
                    ], axis=1).max(axis=1)
                    atr_val = float(true_range.rolling(window=14).mean().iloc[-1])
                    if np.isfinite(atr_val) and atr_val > 0.0:
                        atr_14 = atr_val
            except Exception as atr_err:
                logger.warning(f"[TECHNICAL] ATR calculation failed for {ticker}: {atr_err}")
            
            with self._cache_lock:
                self.technicals_cache[ticker] = {
                    'rsi': rsi,
                    'rsi_2': rsi_2,
                    'macd_hist': macd_hist,
                    'vol_min': vol_min,
                    'vol_max': vol_max,
                    'realized_vol': realized_vol,
                    'sma_200': sma_200,
                    'sma_20': sma_20,
                    'today_open': today_open,
                    'atr_14': atr_14,
                    'dividend_yield': dividend_yield,
                    'timestamp': time.time()
                }
            return True
        except Exception as e:
            logger.error(f"[TECHNICAL ERROR] Failed to calculate technicals for {ticker}: {e}")
            return False

    def get_cached_technicals(self, ticker):
        """Returns cached RSI, MACD hist, 52w vol_min, 52w vol_max, and the fetch timestamp."""
        with self._cache_lock:
            cached = self.technicals_cache.get(ticker)
        if cached:
            return (
                cached['rsi'],
                cached['macd_hist'],
                cached.get('vol_min', 0.1),
                cached.get('vol_max', 0.9),
                cached['timestamp']
            )
        return None, None, 0.1, 0.9, 0.0

    def get_cached_realized_vol(self, ticker):
        """Returns the cached annualized realized volatility, falling back to 0.3 if not available."""
        with self._cache_lock:
            cached = self.technicals_cache.get(ticker)
        if cached:
            return cached.get('realized_vol', 0.3)
        return 0.3

    def get_cached_sma_200(self, ticker):
        """Returns the cached 200-day Simple Moving Average for the ticker."""
        with self._cache_lock:
            cached = self.technicals_cache.get(ticker)
        if cached:
            return cached.get('sma_200')
        return None

    def get_cached_sma_20(self, ticker):
        """Returns the cached 20-day Simple Moving Average for the ticker."""
        with self._cache_lock:
            cached = self.technicals_cache.get(ticker)
        if cached and isinstance(cached, dict):
            return cached.get('sma_20')
        return None

    @staticmethod
    def _completed_daily_bars(df, now_et=None):
        """Drops today's still-forming daily bar (before 16:00 ET) so daily indicators use completed bars only."""
        if df is None or getattr(df, "empty", True):
            return df
        import zoneinfo
        tz = zoneinfo.ZoneInfo("America/New_York")
        now_et = now_et or datetime.datetime.now(tz)
        try:
            last_ts = pd.Timestamp(df.index[-1])
            last_date = (last_ts.tz_convert(tz) if last_ts.tzinfo is not None else last_ts).date()
        except Exception:
            return df
        if last_date == now_et.date() and now_et.time() < datetime.time(16, 0):
            return df.iloc[:-1].copy()
        return df

    def get_cached_atr(self, ticker):
        """Returns the cached 14-day ATR (completed daily bars) for the ticker, or None."""
        with self._cache_lock:
            cached = self.technicals_cache.get(ticker)
        if cached and isinstance(cached, dict):
            return cached.get('atr_14')
        return None

    def get_cached_rsi_2(self, ticker):
        """Returns the cached 2-period Wilder RSI (completed daily bars) for the ticker, or None."""
        with self._cache_lock:
            cached = self.technicals_cache.get(ticker)
        if cached and isinstance(cached, dict):
            return cached.get('rsi_2')
        return None

    def get_cached_dividend_yield(self, ticker):
        """Returns the cached trailing 1-year continuous dividend yield for the ticker (default 0.0)."""
        with self._cache_lock:
            cached = self.technicals_cache.get(ticker)
        if cached and isinstance(cached, dict):
            val = cached.get('dividend_yield', 0.0)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and np.isfinite(float(val)) and float(val) >= 0.0:
                return float(val)
        return 0.0

    DEFAULT_ETF_TICKERS = "IWM,SLV,GDX,TLT,IBIT,SPY,QQQ,DIA,GLD,XLE,XLF,SMH,USO,HYG"

    def is_etf(self, ticker):
        etfs = {t.strip().upper() for t in os.getenv("ETF_TICKERS", self.DEFAULT_ETF_TICKERS).split(",") if t.strip()}
        return str(ticker).upper() in etfs

    @staticmethod
    def _extract_future_dates(values, today):
        dates = []
        for value in values if isinstance(values, (list, tuple)) else [values]:
            try:
                ts = pd.Timestamp(value)
            except Exception:
                continue
            if pd.isna(ts):
                continue
            d = ts.date()
            if d >= today:
                dates.append(d)
        return sorted(dates)

    def get_next_earnings_date(self, ticker, force_refresh=False):
        """
        Returns (next_earnings_date or None, known). ETFs have no earnings: (None, True).
        Uses yfinance's calendar, falling back to get_earnings_dates(); cached for 12 hours.
        known=False means the lookup failed, so callers can apply EARNINGS_UNKNOWN_POLICY.
        """
        if self.is_etf(ticker):
            return None, True
        now = time.time()
        cache = getattr(self, "_earnings_cache", None)
        if cache is None:
            cache = self._earnings_cache = {}
        with self._cache_lock:
            cached = cache.get(ticker)
        if not force_refresh and cached and now - cached["timestamp"] < 43200.0:
            return cached["date"], cached["known"]

        today = _today_et()
        next_date, known = None, False
        try:
            stock = yf.Ticker(ticker)
            calendar = stock.calendar
            raw = None
            if isinstance(calendar, dict):
                raw = calendar.get("Earnings Date")
            elif isinstance(calendar, pd.DataFrame) and not calendar.empty:
                if "Earnings Date" in calendar.index:
                    raw = list(calendar.loc["Earnings Date"].values)
                elif "Earnings Date" in calendar.columns:
                    raw = list(calendar["Earnings Date"].values)
            future = self._extract_future_dates(raw, today) if raw is not None else []
            if not future:
                try:
                    ed = stock.get_earnings_dates(limit=8)
                    if isinstance(ed, pd.DataFrame) and not ed.empty:
                        future = self._extract_future_dates(list(ed.index), today)
                except Exception:
                    pass
            if future:
                next_date, known = future[0], True
            elif raw is not None:
                # Calendar answered but lists no upcoming date (e.g. not yet scheduled)
                known = True
        except Exception as e:
            logger.warning(f"[EARNINGS] Earnings date lookup failed for {ticker}: {e}")
        with self._cache_lock:
            cache[ticker] = {"date": next_date, "known": known, "timestamp": now}
        return next_date, known

    def _load_event_calendar(self):
        path = os.getenv("EVENT_CALENDAR_PATH") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "event_calendar.json")
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            return {}
        cached = getattr(self, "_event_calendar_cache", None)
        if cached and cached[0] == path and cached[1] == mtime:
            return cached[2]
        try:
            import json
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception as e:
            logger.error(f"[EVENTS] Could not read event calendar {path}: {e}")
            data = {}
        self._event_calendar_cache = (path, mtime, data)
        return data

    def get_next_macro_event(self, ticker, today=None):
        """
        Returns (days_until, label) for the next scheduled macro event (FOMC/CPI/NFP...) affecting `ticker`,
        or (None, None) if the ticker is not macro-sensitive or no event is listed. Reads event_calendar.json.
        """
        data = self._load_event_calendar()
        sensitive = {t.upper() for t in data.get("macro_sensitive_tickers", [])}
        if str(ticker).upper() not in sensitive:
            return None, None
        today = today or _today_et()
        best = None
        for event in data.get("macro_events", []):
            try:
                d = datetime.date.fromisoformat(str(event.get("date")))
            except (TypeError, ValueError):
                continue
            if d >= today and (best is None or d < best[0]):
                best = (d, str(event.get("type", "MACRO")))
        if best is None:
            return None, None
        return (best[0] - today).days, best[1]

    def get_cached_today_open(self, ticker):
        """Returns the cached current session Open price for the ticker."""
        with self._cache_lock:
            cached = self.technicals_cache.get(ticker)
        if cached and isinstance(cached, dict):
            return cached.get('today_open')
        return None

    def get_quiver_congress_data(self, ticker, force_refresh=False):
        """Fetches Congressional trading data for the ticker, cached in memory for 1 hour."""
        now = time.time()
        with self._cache_lock:
            cached = self._quiver_cache.get(ticker)
            if not force_refresh and cached and (now - cached['timestamp'] < 3600.0):
                return cached['data']

        if self.quiver:
            try:
                df = self.quiver.congress_trading(ticker)
                
                # If df is empty or invalid, return neutral
                if df is None or not isinstance(df, pd.DataFrame) or df.empty:
                    result = {'signal': 'Neutral', 'recent_buys': 0, 'recent_sells': 0}
                    with self._cache_lock:
                        self._quiver_cache[ticker] = {'data': result, 'timestamp': now}
                    return result
                
                # Detect the date column
                date_col = None
                for col in ['TransactionDate', 'ReportDate', 'Date', 'date']:
                    if col in df.columns:
                        date_col = col
                        break
                if not date_col:
                    for col in df.columns:
                        if 'date' in col.lower():
                            date_col = col
                            break
                
                # Detect the transaction action type column
                trans_col = None
                for col in ['Transaction', 'transaction', 'Type', 'type']:
                    if col in df.columns:
                        trans_col = col
                        break
                if not trans_col:
                    for col in df.columns:
                        col_lower = col.lower()
                        if 'transaction' in col_lower or 'type' in col_lower or 'direction' in col_lower:
                            trans_col = col
                            break
                
                recent_df = df
                if date_col:
                    # Convert column to datetime (timezone-naive)
                    df_dates = pd.to_datetime(df[date_col], errors='coerce')
                    if df_dates.dt.tz is not None:
                        df_dates = df_dates.dt.tz_localize(None)
                    
                    today = pd.Timestamp(_today_et())
                    threshold_date = today - pd.Timedelta(days=90)
                    recent_df = df[df_dates >= threshold_date]
                
                recent_buys = 0
                recent_sells = 0
                
                if trans_col and not recent_df.empty:
                    actions = recent_df[trans_col].astype(str).str.lower().str.strip()
                    recent_buys = int(actions.str.contains('purchase|buy|increase').sum())
                    recent_sells = int(actions.str.contains('sale|sell|decrease').sum())
                
                if recent_buys > recent_sells:
                    signal = 'Bullish'
                elif recent_sells > recent_buys:
                    signal = 'Bearish'
                else:
                    signal = 'Neutral'
                
                result = {
                    'signal': signal,
                    'recent_buys': recent_buys,
                    'recent_sells': recent_sells
                }
                with self._cache_lock:
                    self._quiver_cache[ticker] = {'data': result, 'timestamp': now}
                return result
            except Exception as e:
                logger.error(f"Quiver API Error: {e}")
                with self._cache_lock:
                    cached = self._quiver_cache.get(ticker)
                    if cached:
                        return cached['data']
                result = {'signal': 'Neutral', 'recent_buys': 0, 'recent_sells': 0}
                with self._cache_lock:
                    self._quiver_cache[ticker] = {'data': result, 'timestamp': now}
                return result
                
        # Default behavior when Quiver API token is not configured
        return {'signal': 'Neutral', 'recent_buys': 0, 'recent_sells': 0}
