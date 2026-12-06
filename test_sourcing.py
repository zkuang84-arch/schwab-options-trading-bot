import sys
import os
import time
import pandas as pd
import numpy as np

# Ensure workspace is in path
workspace_dir = os.path.dirname(os.path.abspath(__file__))
if workspace_dir not in sys.path:
    sys.path.insert(0, workspace_dir)

from dotenv import load_dotenv
load_dotenv()

from data_fetcher import DataFetcher
from pricing_models import PricingModels
from execution import Executor

def test_iv_solver_mathematical():
    print("--- 1. Testing Implied Volatility Solver Mathematical Accuracy ---")
    # Base case: S=100, K=100, T=0.5, r=0.05, true vol = 25% (0.25)
    true_sigma = 0.25
    pm = PricingModels(S=100.0, K=100.0, T=0.5, r=0.05, sigma=true_sigma)
    market_price = pm.bjerksund_stensland_2002('call')
    print(f"Known Call Price (S=100, K=100, T=0.5, r=0.05, Vol=25%): {market_price:.6f}")
    
    fetcher = DataFetcher()
    solved_iv = fetcher.calculate_implied_volatility(S=100.0, K=100.0, T=0.5, r=0.05, market_price=market_price, option_type='call')
    print(f"Solved IV: {solved_iv:.6f} (Expected: {true_sigma:.6f})")
    
    diff = abs(solved_iv - true_sigma)
    print(f"Absolute Difference: {diff:.6f}")
    assert diff < 1e-3, f"IV solver did not converge correctly, diff: {diff}"
    print("IV solver mathematical test PASSED.\n")

def test_schwab_stub():
    print("--- 2. Testing Charles Schwab Stub Connection ---")
    from unittest.mock import patch, MagicMock
    
    fetcher = DataFetcher()
    
    # Save original env
    orig_key = os.environ.get("SCHWAB_APP_KEY")
    orig_secret = os.environ.get("SCHWAB_APP_SECRET")
    
    # 1. Test with missing credentials
    if "SCHWAB_APP_KEY" in os.environ:
        del os.environ["SCHWAB_APP_KEY"]
    if "SCHWAB_APP_SECRET" in os.environ:
        del os.environ["SCHWAB_APP_SECRET"]
        
    res = fetcher.login_schwab()
    print(f"Login with missing env returned: {res} (Expected: False)")
    assert res is False, "Schwab login should return False for missing keys"
    
    # 2. Test with placeholders
    os.environ["SCHWAB_APP_KEY"] = "your_schwab_app_consumer_key"
    os.environ["SCHWAB_APP_SECRET"] = "your_schwab_app_consumer_secret"
    res = fetcher.login_schwab()
    print(f"Login with placeholders returned: {res} (Expected: False)")
    assert res is False, "Schwab login should return False for placeholders"
    
    # 3. Test with mock valid keys
    os.environ["SCHWAB_APP_KEY"] = "mock_key"
    os.environ["SCHWAB_APP_SECRET"] = "mock_secret"
    
    with patch("schwab.auth.client_from_token_file") as mock_easy_client:
        mock_client_instance = MagicMock()
        mock_easy_client.return_value = mock_client_instance
        
        res = fetcher.login_schwab()
        print(f"Login with valid keys returned: {res} (Expected: True)")
        assert res is True, "Schwab login should return True for valid keys"
        assert fetcher.schwab_logged_in is True, "Schwab login state should be True"
        assert fetcher.schwab_client == mock_client_instance
        
    # Restore original environment
    if orig_key:
        os.environ["SCHWAB_APP_KEY"] = orig_key
    else:
        if "SCHWAB_APP_KEY" in os.environ:
            del os.environ["SCHWAB_APP_KEY"]
    if orig_secret:
        os.environ["SCHWAB_APP_SECRET"] = orig_secret
    else:
        if "SCHWAB_APP_SECRET" in os.environ:
            del os.environ["SCHWAB_APP_SECRET"]
            
    print("Schwab stub login test PASSED.\n")

def test_robinhood_login_fallback():
    print("--- 3. Testing Robinhood Login Credentials & Fallback ---")
    fetcher = DataFetcher()
    
    # Verify environment values
    print(f"Env Username: {os.getenv('ROBINHOOD_USERNAME')}")
    print(f"Env Password: {'*' * len(os.getenv('ROBINHOOD_PASSWORD')) if os.getenv('ROBINHOOD_PASSWORD') else None}")
    
    # Try logging in with current env credentials (should skip if they are placeholders)
    logged_in = fetcher.login_robinhood()
    print(f"Robinhood logged in status: {logged_in}")
    if not logged_in:
        print("[INFO] Robinhood credentials are not configured or are placeholders. This is expected if the user has not updated .env yet.")
    print("Robinhood login check PASSED.\n")

def test_options_fetching_and_clamping():
    print("--- 4. Testing Options Fetching & Volatility Clamping ---")
    fetcher = DataFetcher()
    
    # Manually configure credentials status based on dotenv
    fetcher.login_robinhood()
    fetcher.login_schwab()
    
    ticker = "AAPL"
    print(f"Triggering update_options_cache for {ticker}...")
    success = fetcher.update_options_cache(ticker)
    print(f"Options cache update status: {success}")
    assert success is True, "Failed to update options cache using available providers/fallbacks"
    
    calls, puts, ts, exp = fetcher.get_cached_options_chain(ticker)
    print(f"Cached Expiration: {exp}")
    print(f"Cached Timestamp: {ts}")
    print(f"Calls Count: {len(calls) if calls is not None else 0}")
    print(f"Puts Count: {len(puts) if puts is not None else 0}")
    
    assert calls is not None and not calls.empty, "Calls chain should not be empty"
    assert puts is not None and not puts.empty, "Puts chain should not be empty"
    
    # Check clamping of impliedVolatility
    for name, df in [("Calls", calls), ("Puts", puts)]:
        print(f"Checking {name} Implied Volatility values...")
        min_iv = df['impliedVolatility'].min()
        max_iv = df['impliedVolatility'].max()
        print(f"  Min IV: {min_iv:.4f}")
        print(f"  Max IV: {max_iv:.4f}")
        
        # Verify all IV values are clamped between 0.01 and 1.5
        out_of_bounds = df[(df['impliedVolatility'] < 0.01) | (df['impliedVolatility'] > 1.5)]
        print(f"  Out of bounds contracts: {len(out_of_bounds)}")
        assert len(out_of_bounds) == 0, f"Found IV values outside [0.01, 1.5] for {name}: {out_of_bounds['impliedVolatility'].tolist()}"
        
    print("Options fetching and clamping test PASSED.\n")

def test_kelly_position_sizing():
    print("--- 5. Testing Half-Kelly Position Sizing & Safety Caps ---")
    from unittest.mock import patch
    api_key = os.getenv("ALPACA_API_KEY")
    api_secret = os.getenv("ALPACA_SECRET_KEY")
    if not api_key or "your_alpaca" in api_key:
        api_key = None
        api_secret = None
    executor = Executor(api_key=api_key, api_secret=api_secret)
    executor.get_portfolio_value = lambda: 100000.0
    executor.get_options_buying_power = lambda: 100000.0
    
    # 1. Verify mathematical calculation of Kelly fraction
    # Sizing parameters: win_rate = 55% (0.55), avg_win = 1.1, avg_loss = 1.0
    # b = 1.1 / 1.0 = 1.1
    # Full Kelly = (1.1 * 0.55 - 0.45) / 1.1 = 0.155 / 1.1 = 0.140909 (14.09%)
    # Quarter Kelly = 0.140909 * 0.25 = 0.035227 (3.52%)
    fraction = executor.calculate_kelly_fraction(win_rate=0.55, avg_win=1.1, avg_loss=1.0)
    print(f"Kelly Fraction (win_rate=0.55, avg_win=1.1, avg_loss=1.0): {fraction:.6f}")
    assert abs(fraction - 0.03522727) < 1e-5, f"Incorrect Kelly fraction calculation: {fraction}"
    
    # 2. Verify robustness edge cases
    # Zero loss (should safely return 0)
    assert executor.calculate_kelly_fraction(win_rate=0.55, avg_win=1.1, avg_loss=0.0) == 0.0
    # Zero win (should safely return 0)
    assert executor.calculate_kelly_fraction(win_rate=0.55, avg_win=0.0, avg_loss=1.0) == 0.0
    # Negative values
    assert executor.calculate_kelly_fraction(win_rate=-0.5, avg_win=1.1, avg_loss=1.0) == 0.0
    assert executor.calculate_kelly_fraction(win_rate=0.55, avg_win=-1.1, avg_loss=1.0) == 0.0
    # Win rate >= 1.0
    assert executor.calculate_kelly_fraction(win_rate=1.1, avg_win=1.1, avg_loss=1.0) == 0.0
    print("Robustness edge cases verified.")
    
    # 3. Verify Position Sizing and Capital Caps (Portfolio = $100k, Option Price = $5.00)
    # Option price $5.00 -> contract cost is $500.
    # Case A: Quarter Kelly is 3.52%, cap is 2.5% (0.025). Since 3.52% > 2.5%, it caps risk at 2.5%.
    # Dollars risked = $100,000 * 0.025 = $2,500.
    # Quantity = $2,500 // $500 = 5 contracts.
    size_capped = executor.calculate_position_size(option_price=5.00, win_rate=0.55, avg_win=1.1, avg_loss=1.0, max_cap_pct=0.025)
    print(f"Capped Position Size (3.52% Kelly, 2.5% Cap, $500 cost): {size_capped} contracts")
    assert size_capped == 5, f"Expected 5 contracts, got {size_capped}"
    
    # Case B: Custom cap is 2% (0.02).
    # Dollars risked = $100,000 * 0.02 = $2,000.
    # Quantity = $2,000 // $500 = 4 contracts.
    size_custom_capped = executor.calculate_position_size(option_price=5.00, win_rate=0.55, avg_win=1.1, avg_loss=1.0, max_cap_pct=0.02)
    print(f"Custom Capped Position Size (3.52% Kelly, 2% Cap, $500 cost): {size_custom_capped} contracts")
    assert size_custom_capped == 4, f"Expected 4 contracts, got {size_custom_capped}"
    
    # Case C: Kelly fraction is below the cap.
    # win_rate = 52% (0.52), avg_win = 1.0, avg_loss = 1.0
    # b = 1.0 / 1.0 = 1.0
    # Full Kelly = (1.0 * 0.52 - 0.48) / 1.0 = 0.04 (4.0%)
    # Quarter Kelly = 0.01 (1.0%)
    # Since 1% < 2.5% cap, it uses 1% risk.
    # Dollars risked = $100,000 * 0.01 = $1,000.
    # Quantity = $1,000 // $500 = 2 contracts.
    size_uncapped = executor.calculate_position_size(option_price=5.00, win_rate=0.52, avg_win=1.0, avg_loss=1.0, max_cap_pct=0.05)
    print(f"Uncapped Position Size (1% Kelly, 5% Cap, $500 cost): {size_uncapped} contracts")
    assert size_uncapped == 2, f"Expected 2 contracts, got {size_uncapped}"

    # Case D: Enforce default max_cap from environment (KELLY_MAX_CAP=0.025 from .env)
    # Dollars risked = $100,000 * 0.025 = $2,500.
    # Quantity = $2,500 // $500 = 5 contracts.
    size_default_cap = executor.calculate_position_size(option_price=5.00, win_rate=0.55, avg_win=1.1, avg_loss=1.0)
    expected_default_cap = int(100000.0 * min(0.035227, executor.max_cap) // 500)
    assert size_default_cap == expected_default_cap, f"Expected {expected_default_cap} contracts, got {size_default_cap}"

    # Case E: Bad price or option_price <= 0 (should return 0)
    assert executor.calculate_position_size(option_price=-1.0) == 0
    assert executor.calculate_position_size(option_price=0.0) == 0
    
    # Case F: Verify code-level hard limit of 5%
    with patch.dict(os.environ, {"KELLY_MAX_CAP": "1.0"}):
        executor_hard = Executor(api_key=None, api_secret=None)
        assert executor_hard.max_cap == 0.05, f"Expected max_cap to be capped at 0.05, got {executor_hard.max_cap}"
        
    print("Kelly Sizing & Cap tests PASSED.\n")

def test_technicals_caching_and_atm_selection():
    print("--- 6. Testing Technicals Caching & ATM Option Selection ---")
    fetcher = DataFetcher()
    ticker = "AAPL"
    
    # 1. Test technicals cache update and retrieval
    print(f"Triggering update_technicals_cache for {ticker}...")
    success = fetcher.update_technicals_cache(ticker)
    print(f"Technicals cache update status: {success}")
    assert success is True, "Failed to update technicals cache"
    
    rsi, macd_hist, vol_min, vol_max, ts = fetcher.get_cached_technicals(ticker)
    print(f"Cached RSI: {rsi:.2f}")
    print(f"Cached MACD Histogram: {macd_hist:.4f}")
    print(f"Cached 52w Vol Min: {vol_min:.4f}")
    print(f"Cached 52w Vol Max: {vol_max:.4f}")
    print(f"Cached technicals timestamp: {ts}")
    
    assert rsi is not None and rsi > 0, "RSI should be a positive float"
    assert macd_hist is not None, "MACD histogram should not be None"
    assert vol_min > 0.0 and vol_max > vol_min, "Rolling realized vol range should be valid"
    assert ts > 0, "Timestamp should be valid"
    
    # 2. Test ATM Selection Logic
    print("Triggering update_options_cache to pre-warm option data...")
    fetcher.update_options_cache(ticker)
    
    calls, puts, options_ts, exp = fetcher.get_cached_options_chain(ticker)
    assert calls is not None and not calls.empty, "Calls cache must not be empty"
    
    # Mock stock price
    stock_price = fetcher.fetch_stock_price(ticker)
    print(f"Current Stock Price: {stock_price}")
    
    # Run the same ATM selection code as main.py
    closest_idx = (calls['strike'] - stock_price).abs().idxmin()
    atm_call = calls.iloc[closest_idx]
    strike = atm_call['strike']
    market_price = atm_call['lastPrice']
    option_symbol = atm_call['contractSymbol']
    
    print(f"ATM Call Selection Result:")
    print(f"  Underlying Price: {stock_price}")
    print(f"  Selected Strike: {strike} (Difference: {abs(strike - stock_price):.2f})")
    print(f"  Selected Symbol: {option_symbol}")
    print(f"  Selected Price: {market_price}")
    
    # Verify strike is indeed the closest one
    all_diffs = (calls['strike'] - stock_price).abs()
    assert abs(strike - stock_price) == all_diffs.min(), "ATM selection failed to find closest strike"
    print("ATM Call selection verified successfully!")
    print("Technicals Caching & ATM selection tests PASSED.\n")

def test_greek_filters_and_modifiers():
    print("--- 7. Testing Dynamic Entry Filters and Cliff-Edge Sizing ---")
    from signal_generator import SignalGenerator
    
    # Initialize generator without logger for clean test
    generator = SignalGenerator()
    
    # 1. Test Spread Limit check (liquidity disconnect)
    # Bid-Ask spread: ask = 2.0, bid = 1.0, market_price = 1.5 => spread = (2.0 - 1.0)/1.5 = 66.7% (> 15% limit)
    res = generator.generate_signal(
        ticker="AAPL", option_symbol="AAPL260527C00300000",
        S=100.0, K=100.0, T=0.1, market_price=1.5, bid=1.0, ask=2.0,
        r=0.04, sigma=0.25, vol_min=0.10, vol_max=0.90,
        macro_ok=True, vix_ok=True, quiver_signal='Bullish',
        rsi=50.0, macd_hist=0.5, options_age_seconds=10.0
    )
    print(f"Wide spread check returned action: {res['action']} (Reason: {res.get('reason')})")
    assert res['action'] == "VETO", "Wide spread check should veto the trade"
    assert "Illiquid option spread" in res['reason'], "Veto reason should specify illiquid spread"
    
    # 2. Test Volatility Check (Vega / IV Rank filter)
    # vol_min = 0.15, vol_max = 0.45.
    # Case A: sigma = 0.40 => IV Rank = (0.40 - 0.15)/(0.45 - 0.15) * 100 = 83.3% (> 65% limit) -> Veto
    res_high_iv = generator.generate_signal(
        ticker="AAPL", option_symbol="AAPL260527C00300000",
        S=100.0, K=100.0, T=0.1, market_price=1.5, bid=1.45, ask=1.55,
        r=0.04, sigma=0.40, vol_min=0.15, vol_max=0.45,
        macro_ok=True, vix_ok=True, quiver_signal='Bullish',
        rsi=50.0, macd_hist=0.5, options_age_seconds=10.0
    )
    print(f"High IV Rank check returned action: {res_high_iv['action']} (Reason: {res_high_iv.get('reason')})")
    assert res_high_iv['action'] == "VETO", "High IV Rank should veto the trade"
    assert "IV Rank too high" in res_high_iv['reason'], "Veto reason should specify IV Rank too high"
    
    # Case B: sigma = 0.25 => IV Rank = (0.25 - 0.15)/0.30 * 100 = 33.3% (< 65% limit) -> Pass
    res_low_iv = generator.generate_signal(
        ticker="AAPL", option_symbol="AAPL260527C00300000",
        S=100.0, K=100.0, T=0.1, market_price=1.5, bid=1.45, ask=1.55,
        r=0.04, sigma=0.25, vol_min=0.15, vol_max=0.45,
        macro_ok=True, vix_ok=True, quiver_signal='Bullish',
        rsi=50.0, macd_hist=0.5, options_age_seconds=10.0
    )
    print(f"Low IV Rank check returned action: {res_low_iv['action']}")
    assert res_low_iv['action'] == "BUY", "Low IV Rank should pass the trade"
    
    # 3. Test Cliff-Edge Sizing Modifier on Delta
    res_cliff = generator.generate_signal(
        ticker="AAPL", option_symbol="AAPL260527C00300000",
        S=95.0, K=100.0, T=0.1, market_price=0.80, bid=0.78, ask=0.82,
        r=0.04, sigma=0.25, vol_min=0.15, vol_max=0.45,
        macro_ok=True, vix_ok=True, quiver_signal='Bullish',
        rsi=50.0, macd_hist=0.5, options_age_seconds=10.0
    )
    delta_val = res_cliff.get('delta') or 0.0
    size_mod = res_cliff.get('size_modifier') or 1.0
    print(f"Delta: {delta_val:.4f} | Size Modifier: {size_mod:.4f}")
    if res_cliff['action'] == "BUY":
        delta_val = res_cliff['delta']
        modifier = res_cliff['size_modifier']
        if delta_val >= 0.25 and delta_val < 0.35:
            assert modifier <= 1.0 and modifier >= 0.5, "Cliff-edge modifier failed to scale down size correctly"
            print("Cliff-edge sizing modifier verified successfully!")
    else:
        print(f"Signal vetoed: {res_cliff.get('reason')}")
        
    print("Dynamic Entry Filters and Cliff-Edge sizing tests PASSED.\n")

def test_portfolio_positions_limit():
    print("--- 8. Testing Portfolio-Level Hard Positions Limit ---")
    from unittest.mock import MagicMock
    
    # Create an Executor with mock trading client
    executor = Executor()
    executor.trading_client = MagicMock()
    
    # Case A: Open positions < max_positions (e.g. 2 open, limit of 3)
    executor.max_positions = 3
    executor.trading_client.get_all_positions.return_value = [MagicMock(), MagicMock()]
    
    res = executor.execute_trade(ticker="AAPL", symbol="AAPL260527C00300000", quantity=1, side="buy", delta=0.50, gamma=0.01, theta=-0.05)
    print(f"Under-limit trade submission returned: {res} (Expected: Order object)")
    assert res is not None, "Trade should be permitted when open positions are below limit"
    
    # Case B: Open positions >= max_positions (e.g. 3 open, limit of 3)
    executor.trading_client.get_all_positions.return_value = [MagicMock(), MagicMock(), MagicMock()]
    res_blocked = executor.execute_trade(ticker="AAPL", symbol="AAPL260527C00300000", quantity=1, side="buy", delta=0.50, gamma=0.01, theta=-0.05)
    print(f"At-limit trade submission returned: {res_blocked} (Expected: None)")
    assert res_blocked is None, "Trade should be blocked when open positions are equal to limit"
    
    # Case C: Over-limit (e.g. 4 open, limit of 3)
    executor.trading_client.get_all_positions.return_value = [MagicMock(), MagicMock(), MagicMock(), MagicMock()]
    res_blocked_over = executor.execute_trade(ticker="AAPL", symbol="AAPL260527C00300000", quantity=1, side="buy", delta=0.50, gamma=0.01, theta=-0.05)
    print(f"Over-limit trade submission returned: {res_blocked_over} (Expected: None)")
    assert res_blocked_over is None, "Trade should be blocked when open positions exceed limit"
    
    # Case D: Sell order should not be blocked by position limit (e.g. closing trades)
    res_sell = executor.execute_trade(ticker="AAPL", symbol="AAPL260527C00300000", quantity=1, side="sell", delta=0.50, gamma=0.01, theta=-0.05)
    print(f"Sell/Close order when over-limit returned: {res_sell} (Expected: Order object)")
    assert res_sell is not None, "Sell orders should bypass the positions limit check"
    
    print("Portfolio-level hard positions limit tests PASSED.\n")

def test_new_risk_controls():
    print("--- 8b. Testing New Ticker Exposure, Duplicate Contract, and Pending Order Limits ---")
    from unittest.mock import MagicMock
    
    # 1. Setup Executor with Mock Client
    executor = Executor()
    executor.trading_client = MagicMock()
    executor.max_ticker_exposure_pct = 0.15 # 15% cap
    executor.max_positions_per_ticker = 2
    
    # 2. Test Duplicate Option Contract Block
    mock_pos = MagicMock()
    mock_pos.symbol = "AAPL260527C00300000"
    executor.trading_client.get_all_positions.return_value = [mock_pos]
    
    # Try buying same symbol
    res = executor.execute_trade(ticker="AAPL", symbol="AAPL260527C00300000", quantity=1, side="buy", delta=0.50, gamma=0.01, theta=-0.05)
    print(f"Duplicate contract trade submission returned: {res} (Expected: None)")
    assert res is None, "Should block duplicate contract purchases"

    # Try buying a different contract on same ticker - should pass duplicates check when ticker cap allows
    res_diff = executor.execute_trade(ticker="AAPL", symbol="AAPL260527C00301000", quantity=1, side="buy", delta=0.50, gamma=0.01, theta=-0.05)
    assert res_diff is not None, "Should allow different contract on same ticker when ticker limit allows"

    # Verify single-ticker position cap blocks when max_positions_per_ticker = 1
    executor.max_positions_per_ticker = 1
    res_ticker_capped = executor.execute_trade(ticker="AAPL", symbol="AAPL260527C00301000", quantity=1, side="buy", delta=0.50, gamma=0.01, theta=-0.05)
    assert res_ticker_capped is None, "Should block when single ticker position cap is 1"
    executor.max_positions_per_ticker = 2

    # 3. Test Ticker Exposure Limit Veto
    # Mock account for PDT/daily check
    mock_acc = MagicMock()
    mock_acc.equity = "100000.00"
    mock_acc.last_equity = "100000.00"
    mock_acc.portfolio_value = "100000.00"
    mock_acc.options_buying_power = "100000.00"
    mock_acc.buying_power = "100000.00"
    executor.trading_client.get_account.return_value = mock_acc
    
    # Currently holds: AAPL260527C00300000 (Market Value: $10,000)
    mock_pos.symbol = "AAPL260527C00300000"
    mock_pos.market_value = "10000.00" # 10% of portfolio
    executor.trading_client.get_all_positions.return_value = [mock_pos]
    
    # Buy 1 contract at price=$1.00 ($100 order) -> total exposure $10,100 (10.1%) -> under 15% -> Allowed
    res_allowed = executor.execute_trade(ticker="AAPL", symbol="AAPL260527C00301000", quantity=1, side="buy", delta=0.50, gamma=0.01, theta=-0.05, price=1.0)
    assert res_allowed is not None, "Should permit trade if total exposure is below 15% limit"
    
    # Buy 60 contracts at price=$1.00 ($6,000 order) -> total exposure $16,000 (16.0%) -> over 15% -> Blocked
    res_blocked = executor.execute_trade(ticker="AAPL", symbol="AAPL260527C00301000", quantity=60, side="buy", delta=0.50, gamma=0.01, theta=-0.05, price=1.0)
    print(f"Over-exposure trade submission returned: {res_blocked} (Expected: None)")
    assert res_blocked is None, "Should block trade that exceeds ticker exposure limit"
    
    # 4. Test Pending Orders Block
    # Clear active positions to isolate pending orders test
    executor.trading_client.get_all_positions.return_value = []
    
    # Mock an open order for INTC call options
    mock_order = MagicMock()
    mock_order.symbol = "INTC260702C00130000"
    executor.trading_client.get_orders.return_value = [mock_order]
    
    # Try buying same option contract -> Blocked by pending contract
    res_pending_contract = executor.execute_trade(ticker="INTC", symbol="INTC260702C00130000", quantity=1, side="buy", delta=0.50, gamma=0.01, theta=-0.05)
    assert res_pending_contract is None, "Should block trade if there is a pending order for same contract"
    
    # Try buying a different contract on same ticker -> Blocked by pending ticker
    res_pending_ticker = executor.execute_trade(ticker="INTC", symbol="INTC260702C00131000", quantity=1, side="buy", delta=0.50, gamma=0.01, theta=-0.05)
    print(f"Pending ticker trade submission returned: {res_pending_ticker} (Expected: None)")
    assert res_pending_ticker is None, "Should block trade if there is a pending order for same underlying ticker"
    
    # Try buying a completely different stock -> Allowed
    res_different_ticker = executor.execute_trade(ticker="TSLA", symbol="TSLA260702C00200000", quantity=1, side="buy", delta=0.50, gamma=0.01, theta=-0.05)
    assert res_different_ticker is not None, "Should allow trade on different ticker even if INTC has pending order"
    
    print("New risk control verification tests PASSED.\n")

def test_portfolio_daily_loss_limit():
    print("--- 9. Testing Portfolio-Level Daily Loss Limit (Circuit Breaker) ---")
    from unittest.mock import MagicMock
    
    # Create an Executor with mock trading client
    executor = Executor()
    executor.trading_client = MagicMock()
    executor.max_daily_loss_pct = 0.03 # 3% limit
    
    # Mock positions check to pass
    executor.trading_client.get_all_positions.return_value = []
    
    # Helper to mock account properties
    def mock_account(equity, last_equity):
        acc = MagicMock()
        acc.equity = str(equity)
        acc.last_equity = str(last_equity)
        acc.portfolio_value = str(equity)
        acc.options_buying_power = str(equity)
        return acc

    # Case A: Profit Day (+1%) -> Permitted
    executor.trading_client.get_account.return_value = mock_account(101000.0, 100000.0)
    res_profit = executor.execute_trade(ticker="AAPL", symbol="AAPL260527C00300000", quantity=1, side="buy", delta=0.50, gamma=0.01, theta=-0.05)
    print(f"Profit day trade submission returned: {res_profit} (Expected: Order object)")
    assert res_profit is not None, "Trade should be permitted when daily PnL is positive"
    
    # Case B: Small Loss Day (-2%) -> Permitted
    executor.trading_client.get_account.return_value = mock_account(98000.0, 100000.0)
    res_small_loss = executor.execute_trade(ticker="AAPL", symbol="AAPL260527C00300000", quantity=1, side="buy", delta=0.50, gamma=0.01, theta=-0.05)
    print(f"Under-limit loss day trade submission returned: {res_small_loss} (Expected: Order object)")
    assert res_small_loss is not None, "Trade should be permitted when loss is below the threshold"
    
    # Case C: At-Limit Loss Day (-3%) -> Blocked
    executor.trading_client.get_account.return_value = mock_account(97000.0, 100000.0)
    res_at_limit = executor.execute_trade(ticker="AAPL", symbol="AAPL260527C00300000", quantity=1, side="buy", delta=0.50, gamma=0.01, theta=-0.05)
    print(f"At-limit loss day trade submission returned: {res_at_limit} (Expected: None)")
    assert res_at_limit is None, "Trade should be blocked when daily drawdown hits the limit"
    
    # Case D: Over-Limit Loss Day (-5%) -> Blocked
    executor.trading_client.get_account.return_value = mock_account(95000.0, 100000.0)
    res_over_limit = executor.execute_trade(ticker="AAPL", symbol="AAPL260527C00300000", quantity=1, side="buy", delta=0.50, gamma=0.01, theta=-0.05)
    print(f"Over-limit loss day trade submission returned: {res_over_limit} (Expected: None)")
    assert res_over_limit is None, "Trade should be blocked when daily drawdown exceeds the limit"
    
    # Case E: Sell/Close Order when over-limit -> Permitted
    executor.trading_client.get_account.return_value = mock_account(95000.0, 100000.0)
    res_sell = executor.execute_trade(ticker="AAPL", symbol="AAPL260527C00300000", quantity=1, side="sell", delta=0.50, gamma=0.01, theta=-0.05)
    print(f"Sell order when over-limit returned: {res_sell} (Expected: Order object)")
    assert res_sell is not None, "Sell orders should bypass the daily drawdown limit check"
    
    print("Portfolio-level daily loss limit tests PASSED.\n")

def test_portfolio_pdt_shield():
    print("--- 10. Testing Portfolio-Level PDT Safety Shield ---")
    from unittest.mock import MagicMock
    
    # Create an Executor with mock trading client
    executor = Executor()
    executor.trading_client = MagicMock()
    
    # Mock positions check to pass
    executor.trading_client.get_all_positions.return_value = []
    
    # Helper to mock account properties for PDT
    def mock_account_pdt(portfolio_value, daytrade_count):
        acc = MagicMock()
        # Mock equity/last_equity to pass daily loss check
        acc.equity = "100000"
        acc.last_equity = "100000"
        acc.portfolio_value = str(portfolio_value)
        acc.daytrade_count = daytrade_count
        return acc

    # Case A: Account value > $25k, high daytrade count (4) -> Permitted (PDT doesn't lock out trade)
    executor.trading_client.get_account.return_value = mock_account_pdt(30000.0, 4)
    res_above_25k = executor.execute_trade(ticker="AAPL", symbol="AAPL260527C00300000", quantity=1, side="buy", delta=0.50, gamma=0.01, theta=-0.05)
    print(f"Above $25k daytrade trade submission returned: {res_above_25k} (Expected: Order object)")
    assert res_above_25k is not None, "Trade should be permitted when portfolio value is > $25,000"
    
    # Case B: Account value < $25k, low daytrade count (2) -> Permitted
    executor.trading_client.get_account.return_value = mock_account_pdt(20000.0, 2)
    res_under_limit = executor.execute_trade(ticker="AAPL", symbol="AAPL260527C00300000", quantity=1, side="buy", delta=0.50, gamma=0.01, theta=-0.05)
    print(f"Under-limit daytrade count trade submission returned: {res_under_limit} (Expected: Order object)")
    assert res_under_limit is not None, "Trade should be permitted when daytrade count is under 3"
    
    # Case C: Account value < $25k, at limit daytrade count (3) -> Blocked
    executor.trading_client.get_account.return_value = mock_account_pdt(20000.0, 3)
    res_at_limit = executor.execute_trade(ticker="AAPL", symbol="AAPL260527C00300000", quantity=1, side="buy", delta=0.50, gamma=0.01, theta=-0.05)
    print(f"At-limit daytrade count trade submission returned: {res_at_limit} (Expected: None)")
    assert res_at_limit is None, "Trade should be blocked when daytrade count is 3"
    
    # Case D: Account value < $25k, over limit daytrade count (4) -> Blocked
    executor.trading_client.get_account.return_value = mock_account_pdt(20000.0, 4)
    res_over_limit = executor.execute_trade(ticker="AAPL", symbol="AAPL260527C00300000", quantity=1, side="buy", delta=0.50, gamma=0.01, theta=-0.05)
    print(f"Over-limit daytrade count trade submission returned: {res_over_limit} (Expected: None)")
    assert res_over_limit is None, "Trade should be blocked when daytrade count exceeds 3"
    
    # Case E: Sell/Close Order when over limit -> Permitted
    executor.trading_client.get_account.return_value = mock_account_pdt(20000.0, 4)
    res_sell = executor.execute_trade(ticker="AAPL", symbol="AAPL260527C00300000", quantity=1, side="sell", delta=0.50, gamma=0.01, theta=-0.05)
    print(f"Sell order when over-limit daytrades returned: {res_sell} (Expected: Order object)")
    assert res_sell is not None, "Sell/Close orders should bypass the PDT limit check"
    
    print("Portfolio-level PDT Safety Shield tests PASSED.\n")

def test_execution_telemetry():
    print("--- 11. Testing Execution Telemetry Logging Subsystem ---")
    import sqlite3
    import uuid
    from logger import TradeLogger
    
    db_file = "test_telemetry.db"
    if os.path.exists(db_file):
        os.remove(db_file)
        
    try:
        logger = TradeLogger(db_file=db_file)
        order_id = str(uuid.uuid4())
        
        # 1. Log order submission (SENT)
        logger.log_trade_submitted(
            order_id=order_id,
            ticker="AAPL",
            symbol="AAPL260527C00300000",
            signal_price=2.50,
            signal_ivr=35.0,
            signal_delta=0.45,
            signal_theta=-0.08
        )
        
        # Verify inserted row
        with sqlite3.connect(db_file) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT ticker, status, signal_price, signal_ivr, signal_delta FROM trades WHERE order_id = ?", (order_id,))
            row = cursor.fetchone()
            
        assert row is not None, "Trade row should exist in database"
        assert row[0] == "AAPL"
        assert row[1] == "SENT"
        assert row[2] == 2.50
        assert row[3] == 35.0
        assert row[4] == 0.45
        print("Trade submission logged and verified.")
        
        # 2. Log order fill (FILLED)
        logger.log_trade_filled(
            order_id=order_id,
            fill_price=2.55, # $0.05 slippage
            fill_timestamp="2026-05-27 10:00:05",
            fill_delta=0.44, # 0.01 delta drift
            fill_theta=-0.085,
            latency_ms=1200 # 1.2s execution latency
        )
        
        # Verify updated row
        with sqlite3.connect(db_file) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT status, fill_price, fill_timestamp, fill_delta, latency_ms FROM trades WHERE order_id = ?", (order_id,))
            row = cursor.fetchone()
            
        assert row is not None
        assert row[0] == "FILLED"
        assert row[1] == 2.55
        assert row[2] == "2026-05-27 10:00:05"
        assert row[3] == 0.44
        assert row[4] == 1200
        print("Trade execution (fill) logged and verified.")
        
        # 3. Test status updates (e.g. TIMEOUT)
        order_id_2 = str(uuid.uuid4())
        logger.log_trade_submitted(order_id_2, "TSLA", "TSLA260527C00400000", 5.00, 45.0, 0.50, -0.15)
        logger.log_trade_status_update(order_id_2, "TIMEOUT")
        
        with sqlite3.connect(db_file) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT status FROM trades WHERE order_id = ?", (order_id_2,))
            row = cursor.fetchone()
        assert row is not None and row[0] == "TIMEOUT"
        print("Trade status updates logged and verified.")
        
        print("Execution Telemetry Logging Subsystem tests PASSED.\n")
    finally:
        if os.path.exists(db_file):
            try:
                os.remove(db_file)
            except:
                pass

def test_quiver_parsing():
    print("--- 12. Testing Quiver Quantitative Congressional Trading Data Parser ---")
    from unittest.mock import MagicMock
    import pandas as pd
    
    fetcher = DataFetcher(quiver_token="dummy_token")
    assert fetcher.quiver is not None
    
    # 1. Test case: Bullish signal (buys > sells) within 90 days
    today = pd.Timestamp.now().normalize()
    data_bullish = {
        'TransactionDate': [
            today - pd.Timedelta(days=10),
            today - pd.Timedelta(days=20),
            today - pd.Timedelta(days=30),
            today - pd.Timedelta(days=100), # old date
        ],
        'Transaction': ['Purchase', 'Purchase', 'Sale', 'Purchase']
    }
    df_bullish = pd.DataFrame(data_bullish)
    
    fetcher.quiver.congress_trading = MagicMock(return_value=df_bullish)
    res = fetcher.get_quiver_congress_data("AAPL", force_refresh=True)
    print(f"Bullish test returned: {res}")
    assert res['signal'] == 'Bullish'
    assert res['recent_buys'] == 2 # 2 purchases within 90 days
    assert res['recent_sells'] == 1 # 1 sale within 90 days
    
    # 2. Test case: Bearish signal (sells > buys) within 90 days
    data_bearish = {
        'TransactionDate': [
            today - pd.Timedelta(days=5),
            today - pd.Timedelta(days=15),
            today - pd.Timedelta(days=25),
        ],
        'Transaction': ['Sale', 'Purchase', 'Sale']
    }
    df_bearish = pd.DataFrame(data_bearish)
    fetcher.quiver.congress_trading = MagicMock(return_value=df_bearish)
    res = fetcher.get_quiver_congress_data("AAPL", force_refresh=True)
    print(f"Bearish test returned: {res}")
    assert res['signal'] == 'Bearish'
    assert res['recent_buys'] == 1
    assert res['recent_sells'] == 2

    # 3. Test case: Neutral signal (sells == buys)
    data_neutral = {
        'TransactionDate': [
            today - pd.Timedelta(days=5),
            today - pd.Timedelta(days=15),
        ],
        'Transaction': ['Purchase', 'Sale']
    }
    df_neutral = pd.DataFrame(data_neutral)
    fetcher.quiver.congress_trading = MagicMock(return_value=df_neutral)
    res = fetcher.get_quiver_congress_data("AAPL", force_refresh=True)
    print(f"Neutral test returned: {res}")
    assert res['signal'] == 'Neutral'
    assert res['recent_buys'] == 1
    assert res['recent_sells'] == 1

    # 4. Test case: Timezone-aware date parsing
    data_tz = {
        'TransactionDate': [
            pd.Timestamp.now(tz='UTC') - pd.Timedelta(days=5),
            pd.Timestamp.now(tz='UTC') - pd.Timedelta(days=15),
        ],
        'Transaction': ['Purchase', 'Purchase']
    }
    df_tz = pd.DataFrame(data_tz)
    fetcher.quiver.congress_trading = MagicMock(return_value=df_tz)
    res = fetcher.get_quiver_congress_data("AAPL", force_refresh=True)
    print(f"Timezone-aware test returned: {res}")
    assert res['signal'] == 'Bullish'
    assert res['recent_buys'] == 2
    assert res['recent_sells'] == 0

    # 5. Test case: Empty DataFrame
    df_empty = pd.DataFrame()
    fetcher.quiver.congress_trading = MagicMock(return_value=df_empty)
    res = fetcher.get_quiver_congress_data("AAPL", force_refresh=True)
    print(f"Empty DataFrame test returned: {res}")
    assert res['signal'] == 'Neutral'
    assert res['recent_buys'] == 0
    assert res['recent_sells'] == 0

    # 6. Test case: Missing columns
    data_missing = {
        'Representative': ['John Doe'],
        'Amount': ['$1,001 - $15,000']
    }
    df_missing = pd.DataFrame(data_missing)
    fetcher.quiver.congress_trading = MagicMock(return_value=df_missing)
    res = fetcher.get_quiver_congress_data("AAPL", force_refresh=True)
    print(f"Missing columns test returned: {res}")
    assert res['signal'] == 'Neutral'
    assert res['recent_buys'] == 0
    assert res['recent_sells'] == 0

    # 7. Test case: Fallback mode when quiver_token is None (should be Neutral)
    fetcher_mock = DataFetcher(quiver_token=None)
    assert fetcher_mock.quiver is None
    res = fetcher_mock.get_quiver_congress_data("AAPL")
    print(f"No-token fallback returned: {res}")
    assert res['signal'] == 'Neutral'
    assert res['recent_buys'] == 0
    assert res['recent_sells'] == 0
    
    print("Quiver Quantitative Congressional Trading Data Parser tests PASSED.\n")

def test_schwab_options_parsing():
    print("--- 13. Testing Charles Schwab Options Data Sourcing & Parsing ---")
    from unittest.mock import MagicMock
    import pandas as pd
    
    fetcher = DataFetcher()
    fetcher.schwab_logged_in = True
    fetcher.schwab_client = MagicMock()
    
    # 1. Mock Schwab chains response JSON
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "symbol": "AAPL",
        "status": "SUCCESS",
        "underlyingPrice": 150.0,
        "callExpDateMap": {
            "2026-05-27:30": {
                "150.0": [
                    {
                        "putCall": "CALL",
                        "symbol": "AAPL  260527C00150000",
                        "bid": 2.50,
                        "ask": 2.70,
                        "mark": 2.60,
                        "volatility": 25.0, # percentage format
                        "strikePrice": 150.0
                    }
                ],
                "155.0": [
                    {
                        "putCall": "CALL",
                        "symbol": "AAPL  260527C00155000",
                        "bid": 1.10,
                        "ask": 1.30,
                        "mark": 1.20,
                        "volatility": 0.28, # fractional format
                        "strikePrice": 155.0
                    }
                ]
            }
        },
        "putExpDateMap": {
            "2026-05-27:30": {
                "150.0": [
                    {
                        "putCall": "PUT",
                        "symbol": "AAPL  260527P00150000",
                        "bid": 2.10,
                        "ask": 2.30,
                        "mark": 2.20,
                        "volatility": None, # missing IV
                        "strikePrice": 150.0
                    }
                ]
            }
        }
    }
    
    fetcher.schwab_client.get_option_chain.return_value = mock_response
    
    # Run option cache update
    success = fetcher.update_options_cache("AAPL", expiration_date="2026-05-27")
    assert success is True
    
    calls, puts, ts, exp = fetcher.get_cached_options_chain("AAPL")
    print(f"Parsed Expiration: {exp}")
    print(f"Calls DataFrame:\n{calls}")
    print(f"Puts DataFrame:\n{puts}")
    
    assert exp == "2026-05-27"
    assert len(calls) == 2
    assert len(puts) == 1
    
    # Verify symbol normalization (remove spaces)
    assert calls.iloc[0]['contractSymbol'] == "AAPL260527C00150000"
    assert puts.iloc[0]['contractSymbol'] == "AAPL260527P00150000"
    
    # Verify IV scaling:
    # 25.0 should be scaled down to 0.25
    assert abs(calls.iloc[0]['impliedVolatility'] - 0.25) < 1e-4
    # 0.28 should remain 0.28
    assert abs(calls.iloc[1]['impliedVolatility'] - 0.28) < 1e-4
    # None should trigger solver fallback (non-zero value clamped)
    assert puts.iloc[0]['impliedVolatility'] > 0.01
    
    print("Charles Schwab Options Data Sourcing & Parsing tests PASSED.\n")

def test_exit_manager_rules():
    print("--- Testing Exit Manager Rules ---")
    from exit_manager import ExitManager
    mgr = ExitManager()

    # Test profit target trigger (40% TP)
    res = mgr.evaluate_exit(
        symbol="AAPL260527C00150000",
        entry_price=10.0,
        entry_delta=0.5,
        entry_theta=-0.1,
        current_mid=14.5, # +45% (limit is +40%)
        current_bid=14.0,
        current_ask=15.0,
        current_delta=0.5,
        current_theta=-0.1,
        days_to_expiry=30,
        vix=20.0,
        macro_ok=True,
        rsi=50.0,
        macd_hist=0.0
    )
    assert res is not None
    assert res['action'] == "SELL"
    assert "Profit target reached" in res['reason']

    # Test stop loss trigger (25% SL)
    res = mgr.evaluate_exit(
        symbol="AAPL260527C00150000",
        entry_price=10.0,
        entry_delta=0.5,
        entry_theta=-0.1,
        current_mid=7.2, # -28% (limit is -25%)
        current_bid=7.0,
        current_ask=7.4,
        current_delta=0.5,
        current_theta=-0.1,
        days_to_expiry=30,
        vix=20.0,
        macro_ok=True,
        rsi=50.0,
        macd_hist=0.0
    )
    assert res is not None
    assert res['action'] == "SELL"
    assert "Stop loss reached" in res['reason']

    # Test time decay trigger (15 DTE limit)
    res = mgr.evaluate_exit(
        symbol="AAPL260527C00150000",
        entry_price=10.0,
        entry_delta=0.5,
        entry_theta=-0.1,
        current_mid=9.5,
        current_bid=9.0,
        current_ask=10.0,
        current_delta=0.5,
        current_theta=-0.1,
        days_to_expiry=max(1, mgr.min_days_to_expiry - 2), # strictly below min_days_to_expiry limit
        vix=20.0,
        macro_ok=True,
        rsi=50.0,
        macd_hist=0.0
    )
    assert res is not None
    assert "Time decay threshold reached" in res['reason']

    # Test adverse delta drift (0.20 limit)
    res = mgr.evaluate_exit(
        symbol="AAPL260527C00150000",
        entry_price=10.0,
        entry_delta=0.50,
        entry_theta=-0.1,
        current_mid=9.0,
        current_bid=8.5,
        current_ask=9.5,
        current_delta=0.25, # drift of 0.25 >= 0.20 limit
        current_theta=-0.1,
        days_to_expiry=30,
        vix=20.0,
        macro_ok=True,
        rsi=50.0,
        macd_hist=0.0
    )
    assert res is not None
    assert "Adverse Delta drift" in res['reason']

    # Test VIX panic TP tightening (TP tightened to max(20%, 1.0R x 25% stop) = 25%)
    res = mgr.evaluate_exit(
        symbol="AAPL260527C00150000",
        entry_price=10.0,
        entry_delta=0.5,
        entry_theta=-0.1,
        current_mid=12.8, # bid +26% >= 25% panic TP
        current_bid=12.6,
        current_ask=13.0,
        current_delta=0.55,
        current_theta=-0.1,
        days_to_expiry=30,
        vix=35.0, # triggers panic TP tightening
        macro_ok=True,
        rsi=50.0,
        macd_hist=0.0
    )
    assert res is not None
    assert "Profit target reached" in res['reason']

    # Test no trigger
    res = mgr.evaluate_exit(
        symbol="AAPL260527C00150000",
        entry_price=10.0,
        entry_delta=0.5,
        entry_theta=-0.1,
        current_mid=9.8,
        current_bid=9.5,
        current_ask=10.1,
        current_delta=0.48,
        current_theta=-0.1,
        days_to_expiry=30,
        vix=20.0,
        macro_ok=True,
        rsi=50.0,
        macd_hist=0.0
    )
    assert res is None

    print("Exit Manager Rules tests PASSED.\n")

def test_position_exit_poller():
    print("--- Testing Position Exit Poller in TradingBot ---")
    from unittest.mock import MagicMock, patch
    from main import TradingBot
    import sqlite3
    import time
    import asyncio
    
    bot = TradingBot()
    bot.is_running = True
    
    # Mock Executor and DataFetcher
    bot.executor = MagicMock()
    bot.executor.trading_client = MagicMock()
    
    # Mock 1 open position
    mock_pos = MagicMock()
    mock_pos.symbol = "AAPL260527C00150000"
    mock_pos.qty = "5"
    mock_pos.avg_entry_price = "10.0"
    mock_pos.current_price = "13.5"
    bot.executor.trading_client.get_all_positions.return_value = [mock_pos]
    
    # Write mock trade record to test database to verify the metadata join
    bot.logger.db_file = "test_trading_snapshots.db"
    
    with sqlite3.connect(bot.logger.db_file) as conn:
        cursor = conn.cursor()
        cursor.execute("DROP TABLE IF EXISTS trades")
        cursor.execute('''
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
        cursor.execute('''
            INSERT INTO trades (order_id, ticker, option_symbol, status, fill_price, fill_delta, fill_theta, fill_timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', ("order-123", "AAPL", "AAPL260527C00150000", "FILLED", 10.0, 0.50, -0.10, "2026-06-30 10:00:00"))
        conn.commit()

    # Mock DataFetcher returns options chain and stock price
    import pandas as pd
    mock_calls = pd.DataFrame([{
        'contractSymbol': "AAPL260527C00150000",
        'bid': 13.0,
        'ask': 14.0,
        'impliedVolatility': 0.25
    }])
    bot.data_fetcher.get_cached_options_chain = MagicMock(return_value=(mock_calls, None, time.time(), "2026-05-27"))
    bot.data_fetcher.fetch_stock_price = MagicMock(return_value=150.0)
    bot.data_fetcher.check_macro_weather = MagicMock(return_value=True)
    bot.data_fetcher.check_vix = MagicMock(return_value=False)
    bot.data_fetcher.get_cached_technicals = MagicMock(return_value=(50.0, 0.0, 10.0, 20.0))
    
    # We patch close_position and push_webhook to verify execution flow
    with patch.object(bot.executor, 'close_position') as mock_close, \
         patch('main.push_webhook') as mock_webhook:
        
        # We start the poller task and run a single iteration
        async def run_poller_once():
            original_sleep = asyncio.sleep
            sleep_calls = 0
            async def mock_sleep(seconds):
                nonlocal sleep_calls
                sleep_calls += 1
                if sleep_calls > 1:
                    raise asyncio.CancelledError()
                await original_sleep(0.01)
                
            with patch('asyncio.sleep', mock_sleep):
                await bot.position_exit_poller()
                
        try:
            asyncio.run(run_poller_once())
        except asyncio.CancelledError:
            pass
            
        # Verify close_position was called with correct arguments
        mock_close.assert_called_once_with("AAPL260527C00150000", 5, limit_price=13.5)
        mock_webhook.assert_called_once()
        print("Webhook call args:", mock_webhook.call_args)
        
    # Clean up test db file
    try:
        import os
        os.remove("test_trading_snapshots.db")
    except:
        pass
        
    print("TradingBot position exit poller tests PASSED.\n")

def test_emergency_0dte_guard():
    print("--- Testing 0 DTE Emergency Liquidation Guard ---")
    from unittest.mock import MagicMock, patch
    from main import TradingBot
    import datetime
    import asyncio
    import zoneinfo
    
    bot = TradingBot()
    bot.is_running = True
    bot.executor = MagicMock()
    bot.executor.trading_client = MagicMock()
    
    # 1. Setup mock positions.
    tz_ny = zoneinfo.ZoneInfo("America/New_York")
    now_ny = datetime.datetime.now(tz_ny)
    today_yyymmdd = now_ny.strftime("%y%m%d")
    
    mock_pos = MagicMock()
    mock_pos.symbol = f"AAPL{today_yyymmdd}C00150000"
    mock_pos.qty = "3"
    mock_pos.avg_entry_price = "5.0"
    mock_pos.current_price = "5.0"  # Set to entry price so regular exit rules (TP/SL) do not trigger
    bot.executor.trading_client.get_all_positions.return_value = [mock_pos]
    
    # 2. Test Case A: Expiration day but time is BEFORE 3:30 PM EST (e.g. 10:00 AM)
    mock_dt_before = datetime.datetime(now_ny.year, now_ny.month, now_ny.day, 10, 0, 0, tzinfo=tz_ny)
    bot.get_ny_now = MagicMock(return_value=mock_dt_before)
    
    with patch.object(bot.executor, 'close_position') as mock_close, \
         patch('main.push_webhook') as mock_webhook, \
         patch('exit_manager.ExitManager.evaluate_exit', return_value={"action": "HOLD"}):
        
        async def run_poller_once():
            original_sleep = asyncio.sleep
            sleep_calls = 0
            async def mock_sleep(seconds):
                nonlocal sleep_calls
                sleep_calls += 1
                if sleep_calls > 1:
                    raise asyncio.CancelledError()
                await original_sleep(0.01)
                
            with patch('asyncio.sleep', mock_sleep):
                await bot.position_exit_poller()
                
        try:
            asyncio.run(run_poller_once())
        except Exception:
            pass
            
        mock_close.assert_not_called()
        mock_webhook.assert_not_called()
        
    # 3. Test Case B: Expiration day and time is AFTER 3:30 PM EST (e.g. 3:45 PM)
    mock_dt_after = datetime.datetime(now_ny.year, now_ny.month, now_ny.day, 15, 45, 0, tzinfo=tz_ny)
    bot.get_ny_now = MagicMock(return_value=mock_dt_after)
    
    with patch.object(bot.executor, 'close_position') as mock_close, \
         patch('main.push_webhook') as mock_webhook:
         
        mock_close.return_value = MagicMock()
        
        async def run_poller_once():
            original_sleep = asyncio.sleep
            sleep_calls = 0
            async def mock_sleep(seconds):
                nonlocal sleep_calls
                sleep_calls += 1
                if sleep_calls > 1:
                    raise asyncio.CancelledError()
                await original_sleep(0.01)
                
            with patch('asyncio.sleep', mock_sleep):
                await bot.position_exit_poller()
                
        try:
            asyncio.run(run_poller_once())
        except Exception:
            pass
            
        mock_close.assert_called_once_with(f"AAPL{today_yyymmdd}C00150000", 3)
        mock_webhook.assert_called_once()
        
    print("0 DTE Emergency Liquidation Guard tests PASSED.\n")

def test_market_open_cooldown():
    print("--- Testing Market-Open Cooldown Guard ---")
    from unittest.mock import MagicMock, patch
    from main import TradingBot
    import datetime
    import zoneinfo
    
    bot = TradingBot()
    bot.is_running = True
    
    # Mock data packet
    mock_data = MagicMock()
    mock_data.symbol = "AAPL"
    mock_data.ask_price = 150.0
    
    # 1. Test Case A: Time is 9:25 AM EST (Outside cooldown, before open)
    tz_ny = zoneinfo.ZoneInfo("America/New_York")
    dt_before = datetime.datetime(2026, 7, 7, 9, 25, 0, tzinfo=tz_ny)
    bot.get_ny_now = MagicMock(return_value=dt_before)
    
    with patch.object(bot.data_fetcher, 'update_realtime_price') as mock_update:
        bot.data_fetcher.get_cached_options_chain = MagicMock(return_value=(None, None, 0, ""))
        
        async def run_quote():
            await bot.on_quote(mock_data)
        import asyncio
        asyncio.run(run_quote())
        
        mock_update.assert_called_once_with("AAPL", 150.0)

    # 2. Test Case B: Time is 9:35 AM EST (Inside cooldown, 15 mins window)
    dt_inside = datetime.datetime(2026, 7, 7, 9, 35, 0, tzinfo=tz_ny)
    bot.get_ny_now = MagicMock(return_value=dt_inside)
    
    with patch.object(bot.data_fetcher, 'update_realtime_price') as mock_update:
        bot.last_evaluated["AAPL"] = 0
        
        async def run_quote():
            await bot.on_quote(mock_data)
        asyncio.run(run_quote())
        
        mock_update.assert_not_called()

    # 3. Test Case C: Time is 9:50 AM EST (Outside cooldown, after 15 mins)
    dt_after = datetime.datetime(2026, 7, 7, 9, 50, 0, tzinfo=tz_ny)
    bot.get_ny_now = MagicMock(return_value=dt_after)
    
    with patch.object(bot.data_fetcher, 'update_realtime_price') as mock_update:
        bot.last_evaluated["AAPL"] = 0
        bot.data_fetcher.get_cached_options_chain = MagicMock(return_value=(None, None, 0, ""))
        
        async def run_quote():
            await bot.on_quote(mock_data)
        asyncio.run(run_quote())
        
        mock_update.assert_called_once_with("AAPL", 150.0)
        
    print("Market-Open Cooldown Guard tests PASSED.\n")

def test_iv_recalculation_fallback():
    print("--- Testing IV Recalculation Fallback ---")
    from unittest.mock import MagicMock, patch
    from data_fetcher import DataFetcher
    from main import TradingBot
    import pandas as pd
    import numpy as np
    
    fetcher = DataFetcher()
    
    # 1. Verify fallback logic inside update_technicals_cache
    mock_stock = MagicMock()
    close_prices = [100.0 * (1.0 + 0.05 * (i % 2)) for i in range(50)]
    mock_stock.history.return_value = pd.DataFrame({
        'Open': close_prices, 'High': close_prices, 'Low': close_prices, 'Close': close_prices, 'Volume': [1000]*50
    })
    
    with patch('yfinance.Ticker', return_value=mock_stock):
        fetcher.update_technicals_cache("AAPL")
        
    cached_vol = fetcher.get_cached_realized_vol("AAPL")
    print(f"Cached realized volatility: {cached_vol}")
    assert cached_vol > 0.0, f"Expected non-zero realized volatility, got {cached_vol}"
    assert cached_vol != 0.3, "Expected computed realized volatility instead of default 0.3"
    
    # 2. Verify fallback behavior when live option chain has missing/corrupted IV
    mock_calls = pd.DataFrame([{
        'strike': 150.0,
        'lastPrice': 5.0,
        'bid': 4.8,
        'ask': 5.2,
        'impliedVolatility': np.nan,
        'contractSymbol': 'AAPL260724C00150000'
    }])
    mock_puts = pd.DataFrame([])
    
    bot = TradingBot()
    bot.is_running = True
    bot.data_fetcher = fetcher
    
    fetcher.technicals_cache["AAPL"] = {
        'rsi': 50.0,
        'macd_hist': 0.0,
        'vol_min': 0.1,
        'vol_max': 0.9,
        'realized_vol': 0.45,
        'sma_200': 100.0,
        'timestamp': 1234567.0
    }
    
    fetcher.get_cached_options_chain = MagicMock(return_value=(mock_calls, mock_puts, 123456.0, "2026-07-24"))
    bot.strategy.evaluate_option = MagicMock()
    
    mock_data = MagicMock()
    mock_data.symbol = "AAPL"
    mock_data.ask_price = 150.0
    
    bot.get_ny_now = MagicMock(return_value=pd.Timestamp('2026-07-07 10:00:00', tz='America/New_York'))
    
    import asyncio
    async def run_quote():
        await bot.on_quote(mock_data)
    asyncio.run(run_quote())
    
    call_args = bot.strategy.evaluate_option.call_args[1]
    print(f"Strategy call implied_vol parameter: {call_args.get('implied_vol')}")
    assert call_args.get('implied_vol') == 0.45, f"Expected fallback 0.45, got {call_args.get('implied_vol')}"
    
    print("IV Recalculation Fallback tests PASSED.\n")

def test_limit_order_execution():
    print("--- Testing Limit Order Submission in Executor ---")
    from unittest.mock import MagicMock, patch
    from execution import Executor
    from alpaca.trading.requests import LimitOrderRequest
    from alpaca.trading.enums import OrderSide
    
    executor = Executor()
    executor.trading_client = MagicMock()
    executor.get_options_buying_power = lambda: 100000.0
    
    # Run with limit_price
    executor.execute_trade(
        ticker="AAPL",
        symbol="AAPL260527C00150000",
        quantity=5,
        side="buy",
        limit_price=10.50,
        delta=0.50
    )
    
    # Verify submit_order was called with LimitOrderRequest
    assert executor.trading_client.submit_order.call_count == 1
    call_args = executor.trading_client.submit_order.call_args[1]['order_data']
    assert isinstance(call_args, LimitOrderRequest)
    assert call_args.symbol == "AAPL260527C00150000"
    assert call_args.qty == 5
    assert call_args.limit_price == 10.50
    assert call_args.side == OrderSide.BUY

    # Verify cancel_order method
    executor.cancel_order("order-123")
    executor.trading_client.cancel_order_by_id.assert_called_once_with("order-123")
    
    print("Limit Order Submission tests PASSED.\n")

def test_partial_fill_cancellation():
    print("--- Testing Limit Order Timeout and Partial Fill Telemetry ---")
    from unittest.mock import MagicMock, patch
    from main import TradingBot
    import asyncio
    import time
    import datetime
    
    bot = TradingBot()
    bot.is_running = True
    bot.executor = MagicMock()
    bot.executor.trading_client = MagicMock()
    
    # 1. Test complete timeout and cancellation
    bot.executor.cancel_order.return_value = True
    
    # Mock get_order_by_id to return status 'new' with filled_qty = 0
    mock_order = MagicMock()
    mock_order.status.value = "new"
    mock_order.filled_qty = 0
    bot.executor.trading_client.get_order_by_id.return_value = mock_order
    
    # We patch asyncio.sleep to run fast
    async def run_telemetry():
        with patch('asyncio.sleep', return_value=None), \
             patch('main.push_webhook') as mock_webhook:
            
            submitted_at = datetime.datetime.now(datetime.timezone.utc)
            await bot.poll_order_telemetry(
                order_id="order-timeout",
                ticker="AAPL",
                symbol="AAPL260527C00150000",
                strike=150.0,
                signal_price=10.0,
                signal_ivr=20.0,
                signal_delta=0.5,
                signal_theta=-0.1,
                submitted_at=submitted_at,
                limit_price=10.0
            )
            
            # Verify cancel_order was called
            bot.executor.cancel_order.assert_called_once_with("order-timeout")
            # Verify webhook registered TRADE_CANCELED
            from unittest.mock import ANY
            mock_webhook.assert_called_with("TRADE_CANCELED", ANY, status="WARNING")
            
    asyncio.run(run_telemetry())
    
    # 2. Test partial fill detection after cancel
    bot.executor.cancel_order.reset_mock()
    
    # Mock order status to be 'canceled' but filled_qty = 2
    mock_partial_order = MagicMock()
    mock_partial_order.status.value = "canceled"
    mock_partial_order.filled_qty = "2"
    mock_partial_order.filled_avg_price = "10.0"
    mock_partial_order.filled_at = datetime.datetime.now(datetime.timezone.utc)
    
    # We want get_order_by_id to return the new order during polling, then the partial order after cancellation
    order_responses = [mock_order] * 30 + [mock_partial_order]
    bot.executor.trading_client.get_order_by_id.side_effect = order_responses
    
    async def run_partial_telemetry():
        with patch('asyncio.sleep', return_value=None), \
             patch('main.push_webhook') as mock_webhook:
            
            submitted_at = datetime.datetime.now(datetime.timezone.utc)
            await bot.poll_order_telemetry(
                order_id="order-partial",
                ticker="AAPL",
                symbol="AAPL260527C00150000",
                strike=150.0,
                signal_price=10.0,
                signal_ivr=20.0,
                signal_delta=0.5,
                signal_theta=-0.1,
                submitted_at=submitted_at,
                limit_price=10.0
            )
            
            # Verify cancel_order was called
            bot.executor.cancel_order.assert_called_once_with("order-partial")
            # Verify webhook registered TRADE_PARTIALLY_FILLED
            from unittest.mock import ANY
            mock_webhook.assert_any_call("TRADE_PARTIALLY_FILLED", ANY, status="WARNING")
            
    asyncio.run(run_partial_telemetry())
    
    print("Limit Order Timeout and Partial Fill Telemetry tests PASSED.\n")

def test_bearish_sma_veto():
    print("--- Testing Bearish SMA Trend Veto ---")
    from data_fetcher import DataFetcher
    from signal_generator import SignalGenerator
    from strategy import TradingStrategy
    from unittest.mock import MagicMock, patch
    import pandas as pd
    import datetime
    
    # 1. Test data_fetcher cache calculation
    fetcher = DataFetcher()
    
    # Mock stock yfinance hist_1y and 3mo
    dates = pd.date_range(end=pd.Timestamp.today(), periods=250, freq='D')
    mock_hist = pd.DataFrame({'Close': [100.0] * 250}, index=dates)
    mock_hist.index.name = 'Date'
    
    mock_ticker = MagicMock()
    mock_ticker.history.return_value = mock_hist
    
    with patch('yfinance.Ticker', return_value=mock_ticker):
        success = fetcher.update_technicals_cache("AAPL")
        assert success is True
        
        sma_200 = fetcher.get_cached_sma_200("AAPL")
        assert sma_200 == 100.0
        
    # 2. Test signal generator veto logic
    gen = SignalGenerator()
    
    # Under SMA (S=95 < SMA=100) -> should VETO
    res_veto = gen.generate_signal(
        ticker="AAPL",
        option_symbol="AAPL260527C00150000",
        S=95.0,
        K=100.0,
        T=0.1,
        market_price=5.0,
        bid=4.8,
        ask=5.2,
        r=0.04,
        sigma=0.25,
        vol_min=0.1,
        vol_max=0.9,
        macro_ok=True,
        vix_ok=True,
        quiver_signal="Neutral",
        rsi=50.0,
        macd_hist=0.0,
        options_age_seconds=10,
        sma_200=100.0
    )
    assert res_veto is not None
    assert res_veto['action'] == "VETO"
    assert "Bearish Regime" in res_veto['reason']
    
    # Over/At SMA (S=105 >= SMA=100) -> should BUY (if undervalued/liquid/etc)
    res_allow = gen.generate_signal(
        ticker="AAPL",
        option_symbol="AAPL260527C00150000",
        S=105.0,
        K=100.0,
        T=0.1,
        market_price=5.0,
        bid=4.8,
        ask=5.2,
        r=0.04,
        sigma=0.25,
        vol_min=0.1,
        vol_max=0.9,
        macro_ok=True,
        vix_ok=True,
        quiver_signal="Neutral",
        rsi=50.0,
        macd_hist=0.0,
        options_age_seconds=10,
        sma_200=100.0
    )
    assert "Bearish Regime" not in res_allow.get('reason', '')
    
    print("Bearish SMA Trend Veto tests PASSED.\n")

if __name__ == "__main__":
    print("==================================================")
    print("Running Options Sourcing & IV Solver Verification")
    print("==================================================")
    
    try:
        test_iv_solver_mathematical()
        test_schwab_stub()
        test_robinhood_login_fallback()
        test_options_fetching_and_clamping()
        test_kelly_position_sizing()
        test_technicals_caching_and_atm_selection()
        test_greek_filters_and_modifiers()
        test_portfolio_positions_limit()
        test_new_risk_controls()
        test_exit_manager_rules()
        test_position_exit_poller()
        test_emergency_0dte_guard()
        test_market_open_cooldown()
        test_iv_recalculation_fallback()
        test_limit_order_execution()
        test_partial_fill_cancellation()
        test_bearish_sma_veto()
        test_portfolio_daily_loss_limit()
        test_portfolio_pdt_shield()
        test_execution_telemetry()
        test_quiver_parsing()
        test_schwab_options_parsing()
        print("All sourcing, solver, sizing, position limit, daily drawdown, PDT shield, telemetry, Quiver, and Schwab tests completed successfully!")
    except Exception as e:
        import traceback
        traceback.print_exc()
        sys.exit(1)
