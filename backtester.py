import os
import argparse
import datetime
import pandas as pd
import numpy as np
import scipy.stats as si
import yfinance as yf
from pricing_models import PricingModels
from exit_manager import ExitManager

# Standard watch list tickers
DEFAULT_TICKERS = ["AAPL", "SPY", "TSLA", "MU", "INTC", "OKLO", "QBTS", "UMAC", "ONDS"]
CASH_START = 66513.09

# Safe technical indicator implementations in numpy to avoid pandas-ta dependency issues
def calculate_rsi(prices, period=14):
    deltas = np.diff(prices)
    if len(deltas) < period:
        return np.zeros_like(prices)
    seed = deltas[:period+1]
    up = seed[seed >= 0].sum() / period
    down = -seed[seed < 0].sum() / period
    rs = up / down if down != 0 else 0
    rsi = np.zeros_like(prices)
    rsi[:period] = 100. - 100. / (1. + rs)
    
    for i in range(period, len(prices)):
        delta = deltas[i-1]
        upval = delta if delta > 0 else 0.
        downval = -delta if delta < 0 else 0.
        up = (up * (period - 1) + upval) / period
        down = (down * (period - 1) + downval) / period
        rs = up / down if down != 0 else 0
        rsi[i] = 100. - 100. / (1. + rs)
    return rsi

def calculate_macd(prices, fast=12, slow=26, signal=9):
    # Convert to pandas series for ease of rolling mean
    s = pd.Series(prices)
    exp1 = s.ewm(span=fast, adjust=False).mean()
    exp2 = s.ewm(span=slow, adjust=False).mean()
    macd = exp1 - exp2
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    macd_hist = macd - signal_line
    return macd_hist.values

def get_strike_increment(price):
    if price <= 10.0:
        return 0.50
    elif price <= 50.0:
        return 1.00
    elif price <= 100.0:
        return 2.50
    elif price <= 200.0:
        return 5.00
    else:
        return 10.00

def get_atm_strike(price):
    inc = get_strike_increment(price)
    return round(price / inc) * inc

def black_scholes_european_call(S, K, T, r, sigma):
    if T <= 0:
        return max(0.0, S - K)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S * si.norm.cdf(d1) - K * np.exp(-r * T) * si.norm.cdf(d2)

class Backtester:
    def __init__(self, tickers=None, start_date="2024-06-25", end_date="2026-06-24", cache_dir="backtest_data"):
        self.tickers = tickers if tickers else DEFAULT_TICKERS
        self.start_date = start_date
        self.end_date = end_date
        self.cache_dir = cache_dir
        self.data_cache = {}
        
        # Ensure absolute path for cache dir
        if not os.path.isabs(self.cache_dir):
            self.cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), self.cache_dir)
            
        if not os.path.exists(self.cache_dir):
            os.makedirs(self.cache_dir)
            
        self.option_cache = {}
            
    def download_data(self):
        print("Pre-loading historical data...")
        for ticker in self.tickers:
            cache_file = os.path.join(self.cache_dir, f"{ticker}.csv")
            if os.path.exists(cache_file):
                df = pd.read_csv(cache_file, parse_dates=True, index_col="Date")
                print(f"  Loaded {ticker} from cache ({len(df)} rows)")
            else:
                print(f"  Downloading {ticker} from yfinance...")
                # Download extra 1.5 years of history to allow for rolling indicator pre-warming
                end_dt = datetime.datetime.strptime(self.end_date, "%Y-%m-%d")
                start_dt = datetime.datetime.strptime(self.start_date, "%Y-%m-%d") - datetime.timedelta(days=400)
                
                stock = yf.Ticker(ticker)
                df = stock.history(start=start_dt.strftime("%Y-%m-%d"), end=end_dt.strftime("%Y-%m-%d"))
                if not df.empty:
                    df.to_csv(cache_file)
                    print(f"  Saved {ticker} cache ({len(df)} rows)")
                else:
                    print(f"  WARNING: Failed to download {ticker}")
                    continue
            
            # Precompute rolling metrics and technicals
            df['LogReturns'] = np.log(df['Close'] / df['Close'].shift(1))
            df['RollingVol'] = df['LogReturns'].rolling(window=30).std() * np.sqrt(252)
            
            # Floor rolling volatility to 10% and cap at 150% to keep option pricing sensible
            df['RollingVol'] = np.clip(df['RollingVol'].values, 0.10, 1.50)
            
            # Rolling 252-day Vol Min and Max for IV Rank calculations
            df['VolMin'] = df['RollingVol'].rolling(window=252).min()
            df['VolMax'] = df['RollingVol'].rolling(window=252).max()
            
            # Technical indicators
            close_prices = df['Close'].values
            df['RSI_14'] = calculate_rsi(close_prices, 14)
            df['MACD_Hist'] = calculate_macd(close_prices, 12, 26, 9)
            
            # Keep only the target backtest date range for simulation
            self.data_cache[ticker] = df.loc[self.start_date:self.end_date]
            
    def run_backtest(self, edge_pct=0.03, size_mult=0.5, rsi_max=80, macd_min=-0.10, duration_days=30, risk_free_rate=0.04, slippage_pct=0.06, use_exit_manager=True):
        """Run a historical underlying simulation with a synthetic percentage spread.

        This is not a replay of historical option NBBO quotes; option prices and
        executable bid/ask values are estimated from the underlying and volatility.
        """
        # Initialize simulation state
        cash = CASH_START
        portfolio_value = CASH_START
        
        # Open positions list: each is a dict
        # {'ticker', 'strike', 'qty', 'entry_price', 'entry_mid', 'entry_delta', 'entry_vol', 'entry_date_idx', 'expiration_date_idx', 'entry_equity'}
        open_positions = []
        completed_trades = []
        exit_manager = ExitManager()
        
        # Combine indices of all tickers to get a master timeline
        all_dates = sorted(list(set().union(*(df.index for df in self.data_cache.values()))))
        if not all_dates:
            return {
                "final_equity": CASH_START,
                "total_return": 0.0,
                "cagr": 0.0,
                "max_drawdown": 0.0,
                "sharpe": 0.0,
                "trades_count": 0,
                "completed_trades": [],
                "win_rate": 0.0,
                "profit_factor": 0.0,
                "win_loss_ratio": 0.0,
                "avg_win_pct": 0.0,
                "avg_loss_pct": 0.0,
                "expectancy_dollars": 0.0,
                "exit_breakdown": {},
                "execution_model": "synthetic_percentage_spread"
            }
            
        equity_curve = []
        
        # Track completed trade statistics for Kelly sizing
        win_rate = 0.55
        avg_win = 1.2
        avg_loss = 1.0
        
        # Daily simulation loop
        prev_equity = CASH_START
        for date_idx, current_date in enumerate(all_dates):
            # 1. Manage open positions (ExitManager logic or expiration resolution)
            still_open = []
            for pos in open_positions:
                ticker = pos['ticker']
                df = self.data_cache[ticker]

                # Check if position reached or passed expiration
                if date_idx >= pos['expiration_date_idx']:
                    idx = min(pos['expiration_date_idx'], len(df) - 1)
                    stock_close = df['Close'].iloc[idx]
                    payoff = max(0.0, stock_close - pos['strike'])
                    payout_cash = payoff * 100 * pos['qty']
                    cash += payout_cash
                    
                    entry_cost = pos['entry_price'] * 100 * pos['qty']
                    profit = payout_cash - entry_cost
                    pnl_pct = profit / entry_cost if entry_cost > 0 else 0.0
                    
                    completed_trades.append({
                        'ticker': ticker,
                        'strike': pos['strike'],
                        'qty': pos['qty'],
                        'entry_price': pos['entry_price'],
                        'exit_price': payoff,
                        'profit': profit,
                        'pnl_pct': pnl_pct,
                        'exit_reason': 'EXPIRATION'
                    })
                    exit_manager.forget_position(pos['option_symbol'])
                    continue

                # If position is still before expiration, evaluate dynamic exits if enabled
                if use_exit_manager and (current_date in df.index):
                    stock_price = df.loc[current_date, 'Close']
                    sigma = df.loc[current_date, 'RollingVol']
                    days_left = max(1, pos['expiration_date_idx'] - date_idx)
                    T_left = days_left / 365.0

                    # Model realistic executable bid and mid
                    current_mid = black_scholes_european_call(stock_price, pos['strike'], T_left, risk_free_rate, sigma)
                    current_bid = max(0.0, current_mid * (1.0 - slippage_pct / 2.0))

                    d1 = (np.log(stock_price / pos['strike']) + (risk_free_rate + 0.5 * sigma ** 2) * T_left) / (sigma * np.sqrt(T_left))
                    current_delta = si.norm.cdf(d1)

                    days_to_expiry_cal = int(round(days_left * (365.0 / 252.0)))
                    rsi = df.loc[current_date, 'RSI_14'] if 'RSI_14' in df.columns else 50.0
                    macd_hist = df.loc[current_date, 'MACD_Hist'] if 'MACD_Hist' in df.columns else 0.0

                    decision = exit_manager.evaluate_exit(
                        symbol=pos['option_symbol'],
                        entry_price=pos['entry_price'],
                        entry_delta=pos['entry_delta'],
                        entry_theta=pos['entry_theta'],
                        current_mid=current_mid,
                        current_bid=current_bid,
                        current_ask=current_mid * (1.0 + slippage_pct / 2.0),
                        current_delta=current_delta,
                        current_theta=pos['entry_theta'],
                        days_to_expiry=days_to_expiry_cal,
                        vix=20.0,
                        macro_ok=True,
                        rsi=rsi,
                        macd_hist=macd_hist
                    ) if use_exit_manager else None
                    exit_triggered = decision is not None
                    exit_price = current_bid
                    exit_reason = decision.get("exit_type") if decision else None

                    if exit_triggered:
                        payout_cash = exit_price * 100 * pos['qty']
                        cash += payout_cash
                        entry_cost = pos['entry_price'] * 100 * pos['qty']
                        profit = payout_cash - entry_cost
                        pnl_pct = profit / entry_cost if entry_cost > 0 else 0.0

                        completed_trades.append({
                            'ticker': ticker,
                            'strike': pos['strike'],
                            'qty': pos['qty'],
                            'entry_price': pos['entry_price'],
                            'exit_price': exit_price,
                            'profit': profit,
                            'pnl_pct': pnl_pct,
                            'exit_reason': exit_reason
                        })
                        exit_manager.forget_position(pos['option_symbol'])
                        continue

                still_open.append(pos)
            open_positions = still_open
            
            # Recalculate Kelly stats dynamically based on past trades
            if len(completed_trades) >= 5:
                recent_trades = completed_trades[-30:]
                wins = [t for t in recent_trades if t['profit'] > 0]
                losses = [t for t in recent_trades if t['profit'] <= 0]
                
                win_rate = len(wins) / len(recent_trades)
                # Keep win_rate within safe bounds to avoid division by zero or extreme sizing
                win_rate = np.clip(win_rate, 0.20, 0.85)
                
                avg_win = np.mean([t['pnl_pct'] for t in wins]) if wins else 1.1
                avg_loss = abs(np.mean([t['pnl_pct'] for t in losses])) if losses else 1.0
                
                avg_win = max(0.05, avg_win)
                avg_loss = max(0.05, avg_loss)
            
            # 2. Mark-to-market of currently open options
            options_value = 0.0
            for pos in open_positions:
                ticker = pos['ticker']
                df = self.data_cache[ticker]
                
                # Check if current_date exists in ticker history
                if current_date in df.index:
                    stock_price = df.loc[current_date, 'Close']
                    sigma = df.loc[current_date, 'RollingVol']
                else:
                    stock_price = pos['strike']
                    sigma = pos['entry_vol']
                    
                days_left = max(1, pos['expiration_date_idx'] - date_idx)
                T_left = days_left / 365.0
                
                # Price option using current parameters (using bid/mid conservative valuation)
                val_mid = black_scholes_european_call(stock_price, pos['strike'], T_left, risk_free_rate, sigma)
                val = val_mid * (1.0 - slippage_pct / 2.0) if slippage_pct > 0 else val_mid
                options_value += val * 100 * pos['qty']
                
            equity = cash + options_value
            equity_curve.append(equity)
            
            # 3. Apply Daily Loss Veto Check
            daily_change = (equity - prev_equity) / prev_equity if prev_equity > 0 else 0.0
            prev_equity = equity
            
            if daily_change <= -0.03:
                # Daily loss limit triggered: do not enter new trades today
                continue
                
            # 4. Strategy evaluation for each ticker
            for ticker in self.tickers:
                df = self.data_cache[ticker]
                if current_date not in df.index:
                    continue
                    
                # Skip if already holding a position in this ticker
                if any(p['ticker'] == ticker for p in open_positions):
                    continue
                    
                # Limit total concurrent open positions
                if len(open_positions) >= 5:
                    break
                    
                row = df.loc[current_date]
                S = row['Close']
                sigma = row['RollingVol']
                
                # Precompute required metrics
                vol_min = row['VolMin']
                vol_max = row['VolMax']
                rsi = row['RSI_14']
                macd_hist = row['MACD_Hist']
                
                if pd.isna(vol_min) or pd.isna(vol_max) or pd.isna(rsi) or pd.isna(macd_hist):
                    continue # Indicators warming up
                    
                # Check circuit breakers / Vetoes
                iv_rank = (sigma - vol_min) / (vol_max - vol_min) * 100.0 if (vol_max - vol_min) > 0 else 50.0
                if iv_rank > 80.0:
                    continue
                if rsi > rsi_max:
                    continue
                if macd_hist < macd_min:
                    continue
                    
                # Option setup
                K = get_atm_strike(S)
                T = duration_days / 365.0
                
                # Theoretical option fair value and mid
                theoretical_mid = black_scholes_european_call(S, K, T, risk_free_rate, sigma)
                # Realistic market execution price paying the ask
                ask_price = theoretical_mid * (1.0 + slippage_pct / 2.0)
                if ask_price < 0.05:
                    continue # Avoid extremely cheap options
                    
                # Option fair value (Ensemble of Merton & American Proxy)
                cache_key = (ticker, current_date, duration_days)
                if cache_key in self.option_cache:
                    fair_value, delta, gamma, theta = self.option_cache[cache_key]
                else:
                    try:
                        pm = PricingModels(S=S, K=K, T=T, r=risk_free_rate, sigma=sigma)
                        fair_value = pm.ensemble_fair_value(option_type='call')
                        delta, gamma, theta = pm.calculate_greeks(option_type='call')
                        self.option_cache[cache_key] = (fair_value, delta, gamma, theta)
                    except Exception:
                        continue
                    
                # Underpricing check: compare executable ask against fair value factoring required edge
                required_edge = edge_pct + (slippage_pct * 0.4)
                is_undervalued = ask_price < (fair_value * (1.0 - required_edge))
                if not is_undervalued:
                    continue
                    
                if delta < 0.15:
                    continue
                    
                # 5. Position Sizing (Kelly Criterion)
                b = avg_win / avg_loss
                kelly = (b * win_rate - (1 - win_rate)) / b if b > 0 else 0.0
                half_kelly = max(0.0, kelly * 0.5)
                
                # Hard limit allocation to 5% of portfolio equity
                risk_pct = min(half_kelly, 0.05)
                
                # Option contract costs $ask_price * 100
                contract_cost = ask_price * 100
                max_alloc_dollars = equity * risk_pct * size_mult
                
                qty = int(max_alloc_dollars // contract_cost)
                if qty <= 0:
                    continue
                    
                # Ensure we have enough physical cash
                if cash < contract_cost * qty:
                    qty = int(cash // contract_cost)
                    if qty <= 0:
                        continue
                        
                # Enter Position
                cash -= contract_cost * qty
                holding_sessions = max(1, int(round(duration_days * (252.0 / 365.0))))
                open_positions.append({
                    'ticker': ticker,
                    'strike': K,
                    'option_symbol': f"{ticker}:{K}:{date_idx}",
                    'qty': qty,
                    'entry_price': ask_price,
                    'entry_mid': theoretical_mid,
                    'entry_delta': delta,
                    'entry_theta': theta,
                    'entry_vol': sigma,
                    'entry_date_idx': date_idx,
                    'expiration_date_idx': date_idx + holding_sessions,
                    'entry_equity': equity
                })
                
        # Settle any remaining open positions at the end of simulation
        for pos in open_positions:
            ticker = pos['ticker']
            df = self.data_cache[ticker]
            stock_close = df['Close'].iloc[-1]
            payoff = max(0.0, stock_close - pos['strike'])
            cash += payoff * 100 * pos['qty']
            entry_cost = pos['entry_price'] * 100 * pos['qty']
            profit = (payoff * 100 * pos['qty']) - entry_cost
            pnl_pct = profit / entry_cost if entry_cost > 0 else 0.0
            completed_trades.append({
                'ticker': ticker,
                'strike': pos['strike'],
                'qty': pos['qty'],
                'entry_price': pos['entry_price'],
                'exit_price': payoff,
                'profit': profit,
                'pnl_pct': pnl_pct,
                'exit_reason': 'SIMULATION_END'
            })
            
        final_equity = cash
        equity_curve = np.array(equity_curve)
        
        # Calculate Backtest performance metrics
        trading_days = len(all_dates)
        years = trading_days / 252.0
        
        total_return = (final_equity - CASH_START) / CASH_START
        cagr = (final_equity / CASH_START) ** (1.0 / years) - 1.0 if final_equity > 0 else -1.0
        
        # Drawdown calculation
        peaks = np.maximum.accumulate(equity_curve)
        drawdowns = (equity_curve - peaks) / peaks if len(peaks) > 0 else np.array([0.0])
        max_dd = drawdowns.min() if len(drawdowns) > 0 else 0.0
        
        # Sharpe ratio
        daily_returns = np.diff(equity_curve) / equity_curve[:-1] if len(equity_curve) > 1 else np.array([0.0])
        std_dev = daily_returns.std()
        avg_ret = daily_returns.mean()
        sharpe = (avg_ret / std_dev) * np.sqrt(252) if std_dev > 0 else 0.0
        
        # Comprehensive Trade Performance Metrics
        wins = [t for t in completed_trades if t['profit'] > 0]
        losses = [t for t in completed_trades if t['profit'] <= 0]
        empirical_win_rate = len(wins) / len(completed_trades) if completed_trades else 0.0

        total_gains = sum(t['profit'] for t in wins)
        total_losses = abs(sum(t['profit'] for t in losses))
        profit_factor = (total_gains / total_losses) if total_losses > 0 else (float('inf') if total_gains > 0 else 0.0)

        avg_win_pct = np.mean([t['pnl_pct'] for t in wins]) if wins else 0.0
        avg_loss_pct = abs(np.mean([t['pnl_pct'] for t in losses])) if losses else 0.0
        win_loss_ratio = (avg_win_pct / avg_loss_pct) if avg_loss_pct > 0 else 0.0

        avg_win_dollars = np.mean([t['profit'] for t in wins]) if wins else 0.0
        avg_loss_dollars = abs(np.mean([t['profit'] for t in losses])) if losses else 0.0
        expectancy_dollars = (empirical_win_rate * avg_win_dollars) - ((1.0 - empirical_win_rate) * avg_loss_dollars)

        exit_breakdown = {}
        for t in completed_trades:
            reason = t.get('exit_reason', 'UNKNOWN')
            exit_breakdown[reason] = exit_breakdown.get(reason, 0) + 1

        return {
            "final_equity": final_equity,
            "total_return": total_return,
            "cagr": cagr,
            "max_drawdown": max_dd,
            "sharpe": sharpe,
            "trades_count": len(completed_trades),
            "completed_trades": completed_trades,
            "win_rate": empirical_win_rate,
            "profit_factor": profit_factor,
            "win_loss_ratio": win_loss_ratio,
            "avg_win_pct": avg_win_pct,
            "avg_loss_pct": avg_loss_pct,
            "expectancy_dollars": expectancy_dollars,
            "exit_breakdown": exit_breakdown,
            "execution_model": "synthetic_percentage_spread"
        }

def run_grid_search(backtester):
    print("\n" + "="*60)
    print("         RUNNING STRATEGY PARAMETER OPTIMIZATION")
    print("="*60)
    
    # Grid of parameters to optimize
    edges = [0.01, 0.03, 0.05, 0.07]
    size_multipliers = [0.25, 0.50, 0.75, 1.00]
    rsi_max_thresholds = [70, 80, 90]
    macd_min_thresholds = [-0.15, -0.10, -0.05, 0.0]
    durations = [20, 30, 45]
    
    best_cagr = -1.0
    best_params = {}
    
    results = []
    
    # We will sample combinations to keep the search time reasonable
    import random
    random.seed(42)
    
    combinations = []
    for edge in edges:
        for size in size_multipliers:
            for rsi in rsi_max_thresholds:
                for macd in macd_min_thresholds:
                    for duration in durations:
                        combinations.append((edge, size, rsi, macd, duration))
                        
    # Shuffle and sample 80 combinations to run quickly
    sampled = random.sample(combinations, min(85, len(combinations)))
    
    print(f"Sweeping {len(sampled)} parameter combinations across {len(backtester.tickers)} tickers...")
    
    count = 0
    for edge, size, rsi, macd, duration in sampled:
        count += 1
        res = backtester.run_backtest(edge_pct=edge, size_mult=size, rsi_max=rsi, macd_min=macd, duration_days=duration)
        cagr = res['cagr']
        max_dd = res['max_drawdown']
        
        # Display progress
        if count % 10 == 0 or cagr > best_cagr:
            print(f"  [{count}/{len(sampled)}] Edge: {edge:.2f} | Size: {size:.2f} | RSI: {rsi} | MACD: {macd:.2f} | T: {duration}d => CAGR: {cagr*100:.2f}% | Drawdown: {max_dd*100:.2f}% | Trades: {res['trades_count']}")
            
        results.append({
            "edge": edge, "size": size, "rsi": rsi, "macd": macd, "duration": duration,
            "cagr": cagr, "max_drawdown": max_dd, "sharpe": res['sharpe'], "trades_count": res['trades_count']
        })
        
        # We look for maximum CAGR, but filter for drawdown < -30% to prevent blow-ups
        if cagr > best_cagr and max_dd > -0.30:
            best_cagr = cagr
            best_params = {
                "edge_pct": edge,
                "size_mult": size,
                "rsi_max": rsi,
                "macd_min": macd,
                "duration_days": duration,
                "cagr": cagr,
                "max_drawdown": max_dd,
                "sharpe": res['sharpe'],
                "trades": res['trades_count']
            }
            
    print("\n" + "="*60)
    print("         OPTIMAL STRATEGY PARAMETERS FOUND")
    print("="*60)
    for k, v in best_params.items():
        if k in ['cagr', 'max_drawdown']:
            print(f"  {k:15}: {v*100:.2f}%")
        else:
            print(f"  {k:15}: {v}")
    print("="*60)
    
    # Save optimal settings to .env suggestion
    print("\nRecommended updates for your .env:")
    print(f"  # Sizing Multiplier (Kelly scale): {best_params['size_mult']}")
    print(f"  # Target Option Expiration: {best_params['duration_days']} days")
    print(f"  # Veto Thresholds: RSI_Max={best_params['rsi_max']}, MACD_Min={best_params['macd_min']}")

def main():
    parser = argparse.ArgumentParser(description="Options Backtester and Parameter Optimizer")
    parser.add_argument("--ticker", type=str, help="Backtest a single ticker")
    parser.add_argument("--optimize", action="store_true", help="Run strategy parameter grid search optimization")
    parser.add_argument("--tickers", type=str, help="Comma-separated tickers (override standard list)")
    parser.add_argument("--slippage", type=float, default=0.06, help="Bid-ask spread slippage fraction (default 0.06 = 6%)")
    parser.add_argument("--no-exit-manager", action="store_true", help="Disable dynamic ExitManager rules (hold all to expiration)")
    args = parser.parse_args()
    
    tickers = DEFAULT_TICKERS
    if args.tickers:
        tickers = [t.strip().upper() for t in args.tickers.split(",")]
    elif args.ticker:
        tickers = [args.ticker.strip().upper()]
        
    backtester = Backtester(tickers=tickers)
    backtester.download_data()
    
    if args.optimize:
        run_grid_search(backtester)
    else:
        # Run standard backtest with current bot parameters
        use_em = not args.no_exit_manager
        print(f"\nRunning backtest across: {tickers} from {backtester.start_date} to {backtester.end_date} (Slippage: {args.slippage*100:.1f}%, ExitManager: {use_em})...")
        res = backtester.run_backtest(
            edge_pct=0.03,
            size_mult=0.5,
            rsi_max=80,
            macd_min=-0.10,
            duration_days=30,
            slippage_pct=args.slippage,
            use_exit_manager=use_em
        )
        
        print("\n" + "="*55)
        print("            BACKTEST RESULTS SUMMARY")
        print("="*55)
        print(f"  Initial Capital       : ${CASH_START:,.2f}")
        print(f"  Final Capital         : ${res['final_equity']:,.2f}")
        print(f"  Total Return          : {res['total_return']*100:.2f}%")
        print(f"  CAGR (Annualized)     : {res['cagr']*100:.2f}%")
        print(f"  Max Drawdown          : {res['max_drawdown']*100:.2f}%")
        print(f"  Sharpe Ratio          : {res['sharpe']:.2f}")
        print(f"  Total Trades          : {res['trades_count']}")
        print(f"  Empirical Win Rate    : {res['win_rate']*100:.2f}%")
        print(f"  Profit Factor         : {res['profit_factor']:.2f}")
        print(f"  Win / Loss Ratio      : {res['win_loss_ratio']:.2f}")
        print(f"  Avg Win % / Avg Loss %: +{res['avg_win_pct']*100:.1f}% / -{res['avg_loss_pct']*100:.1f}%")
        print(f"  Expectancy per Trade  : ${res['expectancy_dollars']:,.2f}")
        print("-" * 55)
        print("  Exit Reasons Breakdown:")
        for r_name, r_cnt in sorted(res.get('exit_breakdown', {}).items(), key=lambda x: -x[1]):
            print(f"    • {r_name:22}: {r_cnt} trades ({r_cnt/max(1, res['trades_count'])*100:.1f}%)")
        print("="*55)

if __name__ == "__main__":
    main()
