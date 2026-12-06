#!/usr/bin/env python
"""
Stage 3 Anti-Overfitting Execution Protocol.

Implements:
1. Immutable pre-registered trial ledger (`N = 15` prior strategy configurations + `K = 3` Stage 3 hypotheses,
   plus `8` Stage 2B IS ablations logged separately for `N = 26` sensitivity).
2. Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (`expected_max_sr`, `deflated_sharpe_ratio`).
3. Phase 1: Disjoint multi-regime underlying pre-test (`2015-01-02` -> `2023-12-29`) across `PRE2015_UNIVERSE`
   (16 pre-2015 liquid tickers vs `SPY` and `^VIX`), checking Signal Close and Next-Session Open execution,
   daily-cohort Newey-West HAC `t`-stats (`h = 1, 5`), 4 distinct regimes, and net-of-2bps/side 5d swing DSR.
4. Phase 2: Strict `K = 3` pre-registered In-Sample (`2024-03-01` -> `2025-06-30`) option backtests at both
   `ask / fill_prob=1.0` and `mid / fill_prob=0.10`, using isolated `options_backtester.run()` and aligned
   `signal_diagnostics.evaluate_scan()`.
5. Phase 3 (Objective OOS Gate): Run `2025-07-01` -> `2026-11-13` OOS at most ONCE for the single highest
   `mid_fp010` Sharpe candidate passing BOTH Phase 1 and Phase 2; otherwise stop at `K = 3` with
   `"NO PROVEN OPTION EDGE"`.
"""
import datetime as dt
import json
import math
import os
import pickle
from statistics import NormalDist
import sys
import zoneinfo

import numpy as np
import pandas as pd
import yfinance as yf

try:
    import pandas_ta as ta
except ImportError:
    import pandas_ta_classic as ta

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import options_backtester as ob
import signal_diagnostics as sd

EULER_GAMMA = 0.5772156649015329
NY = zoneinfo.ZoneInfo("America/New_York")

PRE2015_START = dt.date(2015, 1, 2)
PRE2015_END = dt.date(2023, 12, 29)
IS_START = dt.date(2024, 3, 1)
IS_END = dt.date(2025, 6, 30)
OOS_START = dt.date(2025, 7, 1)
OOS_END = dt.date(2026, 11, 13)

PRE2015_CACHE_DIR = os.path.join(ob.CACHE_DIR, "_stage3_pre2024_daily")
DEFAULT_OUT_DIR = os.path.join(ob.RESULTS_DIR, "stage3_anti_overfit_20261118")

# 9 pre-2015 names from DEFAULT_TICKERS + 7 liquid pre-2015 sector ETFs / large-caps (no IPOs after 2014)
PRE2015_UNIVERSE = [
    "IWM", "SLV", "GDX", "TLT", "INTC", "NVDA", "ORCL", "XOM", "OXY",
    "QQQ", "XLF", "XLE", "AAPL", "MSFT", "AMD", "JPM",
]

PHASE1_REGIMES = [
    ("R1_2015_2017_lowvol_chop", dt.date(2015, 1, 2), dt.date(2017, 12, 29)),
    ("R2_2018_2019_volshock_fed", dt.date(2018, 1, 2), dt.date(2019, 12, 31)),
    ("R3_2020_2021_covid_qe", dt.date(2020, 1, 2), dt.date(2021, 12, 31)),
    ("R4_2022_2023_rate_bear_ai", dt.date(2022, 1, 3), dt.date(2023, 12, 29)),
]

SWING_COST_PER_SIDE = 0.0002  # 2 bps per side -> 4 bps round-trip
SWING_ROUND_TRIP_COST = 2.0 * SWING_COST_PER_SIDE

# 15 prior strategy trials documented prior to Stage 3 execution
PRIOR_TRIALS_LEDGER = [
    {"id": "P01_legacy_stock_backtester", "era": "pre-options", "window": "historical", "sharpe_ann": None, "total_return": None, "note": "Original stock backtester.py"},
    {"id": "P02_full_legacy", "era": "pre-Stage1", "window": "2024-03-01..2026-11-13", "sharpe_ann": -3.41, "total_return": -0.8512, "trades": 1075},
    {"id": "P03_full_base_hs030", "era": "Audit-V2", "window": "2024-03-01..2026-11-13", "sharpe_ann": -1.82, "total_return": -0.5338, "trades": 972},
    {"id": "P04_full_entry_mid", "era": "Audit-V2", "window": "2024-03-01..2026-11-13", "sharpe_ann": -0.21, "total_return": -0.1101, "trades": 1089},
    {"id": "P05_full_touch", "era": "Audit-V2", "window": "2024-03-01..2026-11-13", "sharpe_ann": -0.93, "total_return": -0.3670, "trades": 1001},
    {"id": "P06_full_target_first", "era": "Audit-V2", "window": "2024-03-01..2026-11-13", "sharpe_ann": -1.81, "total_return": -0.5211, "trades": 989},
    {"id": "P07_full_base_hs010", "era": "Audit-V2", "window": "2024-03-01..2026-11-13", "sharpe_ann": 0.04, "total_return": -0.0122, "trades": 1136},
    {"id": "P08_dte20_B_wide_mid", "era": "IS-grid", "window": "2024-03-01..2025-06-30", "sharpe_ann": None, "total_return": -0.164, "trades": 344},
    {"id": "P09_dte20_A_base_mid", "era": "IS-grid", "window": "2024-03-01..2025-06-30", "sharpe_ann": None, "total_return": -0.206, "trades": 442},
    {"id": "P10_dte20_D_time_mid", "era": "IS-grid", "window": "2024-03-01..2025-06-30", "sharpe_ann": None, "total_return": -0.289, "trades": 155},
    {"id": "P11_dte20_D_time_ask", "era": "IS-grid", "window": "2024-03-01..2025-06-30", "sharpe_ann": None, "total_return": -0.312, "trades": 154},
    {"id": "P12_dte20_C_vwide_mid", "era": "IS-grid", "window": "2024-03-01..2025-06-30", "sharpe_ann": None, "total_return": -0.319, "trades": 221},
    {"id": "P13_dte20_B_wide_ask", "era": "IS-grid", "window": "2024-03-01..2025-06-30", "sharpe_ann": None, "total_return": -0.358, "trades": 337},
    {"id": "P14_dte20_C_vwide_ask", "era": "IS-grid", "window": "2024-03-01..2025-06-30", "sharpe_ann": None, "total_return": -0.375, "trades": 216},
    {"id": "P15_dte20_A_base_ask", "era": "IS-grid", "window": "2024-03-01..2025-06-30", "sharpe_ann": None, "total_return": -0.395, "trades": 435},
]

# Logged separately for sensitivity (cumulative N = 26)
STAGE2B_ABLATION_LEDGER = [
    {"id": "S2B_0_pre_stage1_ref", "sharpe_ann_ask": -2.88, "sharpe_ann_mid_fp010": -0.96},
    {"id": "S2B_1_bugfix_baseline", "sharpe_ann_ask": -2.11, "sharpe_ann_mid_fp010": -1.45},
    {"id": "S2B_1a_rv_min", "sharpe_ann_ask": -1.25, "sharpe_ann_mid_fp010": 0.08},
    {"id": "S2B_1b_no_merton_jump", "sharpe_ann_ask": -2.08, "sharpe_ann_mid_fp010": -0.64},
    {"id": "S2B_1c_put_sma200_filter", "sharpe_ann_ask": -1.72, "sharpe_ann_mid_fp010": -1.23},
    {"id": "S2B_1d_put_no_macro_panic", "sharpe_ann_ask": -2.14, "sharpe_ann_mid_fp010": -1.45},
    {"id": "S2B_1e_macd_atr_exit", "sharpe_ann_ask": -2.11, "sharpe_ann_mid_fp010": -1.45},
    {"id": "S2B_1abc_combined_entry", "sharpe_ann_ask": -1.60, "sharpe_ann_mid_fp010": -0.19},
]

# Pre-registered K = 3 hypotheses (HARD CAP: no grid search, no adaptive branching)
STAGE3_HYPOTHESES = [
    {
        "id": "H1_no_breakeven_20dte",
        "phase1_rule": "momentum_1abc",
        "hypothesis": "Raising breakeven trigger from +15% to +24.9% removes premature flat trailing exits while keeping Stage 2B 1abc momentum entry + 20 DTE.",
        "env_overrides": {
            "ENTRY_SIGNAL_MODE": "momentum",
            "RV_FORECAST_MODE": "min",
            "INCLUDE_MERTON_JUMP": "False",
            "PUT_SMA200_REGIME_FILTER": "True",
            "PUT_PANIC_ON_BAD_MACRO": "True",
            "MACD_EXIT_ATR_NORM": "False",
            "OPTION_TARGET_DAYS": "20",
            "MIN_DAYS_TO_EXPIRY": "7",
            "SCANNER_DELTA_BAND": "0.40,0.70",
            "TRAILING_BREAKEVEN_TRIGGER_PCT": "0.249",
        },
    },
    {
        "id": "H2_rsi2_pullback_45dte",
        "phase1_rule": "rsi2_pullback",
        "hypothesis": "Connors RSI(2) regime pullback (<10 above 200-SMA for calls; >90 below 200-SMA for puts) at 45 DTE eliminates r0<0 breakout chase and reduces theta bleed.",
        "env_overrides": {
            "ENTRY_SIGNAL_MODE": "rsi2_pullback",
            "RV_FORECAST_MODE": "min",
            "INCLUDE_MERTON_JUMP": "False",
            "PUT_SMA200_REGIME_FILTER": "True",
            "PUT_PANIC_ON_BAD_MACRO": "True",
            "MACD_EXIT_ATR_NORM": "False",
            "OPTION_TARGET_DAYS": "45",
            "MIN_DAYS_TO_EXPIRY": "21",
            "SCANNER_DELTA_BAND": "0.40,0.70",
            "TRAILING_BREAKEVEN_TRIGGER_PCT": "0.249",
        },
    },
    {
        "id": "H3_stock_replace_45dte_high_delta",
        "phase1_rule": "rsi2_pullback",
        "hypothesis": "Stock-replacement high-|delta| (0.65-0.85) 45-DTE contracts on the RSI(2) regime pullback rule minimize extrinsic theta/vega drag and bid-ask % friction.",
        "env_overrides": {
            "ENTRY_SIGNAL_MODE": "rsi2_pullback",
            "RV_FORECAST_MODE": "min",
            "INCLUDE_MERTON_JUMP": "False",
            "PUT_SMA200_REGIME_FILTER": "True",
            "PUT_PANIC_ON_BAD_MACRO": "True",
            "MACD_EXIT_ATR_NORM": "False",
            "OPTION_TARGET_DAYS": "45",
            "MIN_DAYS_TO_EXPIRY": "21",
            "SCANNER_DELTA_BAND": "0.65,0.85",
            "TRAILING_BREAKEVEN_TRIGGER_PCT": "0.249",
        },
    },
]


def _clean_json(obj):
    """Recursively convert NaN/Inf and numpy/date scalars into RFC-8259 JSON-safe values."""
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (dt.date, dt.datetime)):
        return obj.isoformat()
    return obj


def _moment_stats(arr):
    """Compute sample mean, std (ddof=1), skewness, and Pearson kurtosis (3.0 for normal)."""
    x = np.asarray(arr, dtype=float)
    x = x[np.isfinite(x)]
    n = int(len(x))
    if n < 2:
        return {"n": n, "mean": float(x.mean()) if n else 0.0, "std": 0.0, "skew": 0.0, "kurtosis_pearson": 3.0}
    mean = float(x.mean())
    diff = x - mean
    std = float(x.std(ddof=1))
    if std <= 0.0:
        return {"n": n, "mean": mean, "std": 0.0, "skew": 0.0, "kurtosis_pearson": 3.0}
    m2 = float(np.mean(diff ** 2))
    if m2 <= 0.0:
        return {"n": n, "mean": mean, "std": std, "skew": 0.0, "kurtosis_pearson": 3.0}
    m3 = float(np.mean(diff ** 3))
    m4 = float(np.mean(diff ** 4))
    skew = m3 / (m2 ** 1.5)
    kurt_pearson = m4 / (m2 ** 2)
    return {"n": n, "mean": mean, "std": std, "skew": float(skew), "kurtosis_pearson": float(kurt_pearson)}


def expected_max_sr(n_trials, var_sr=None, sr_std=None):
    """
    Bailey & Lopez de Prado (2014) Eq. (8) expected maximum Sharpe ratio across N trials:
        E[max SR] ~ sr_std * ((1 - gamma) * Z^{-1}(1 - 1/N) + gamma * Z^{-1}(1 - 1/(N*e)))
    """
    n = int(n_trials)
    if n <= 1:
        return 0.0
    if sr_std is None:
        sr_std = math.sqrt(max(0.0, float(var_sr))) if var_sr is not None else 1.0
    else:
        sr_std = float(sr_std)
    if not math.isfinite(sr_std) or sr_std <= 0.0:
        return 0.0
    norm = NormalDist()
    z1 = norm.inv_cdf(1.0 - 1.0 / n)
    z2 = norm.inv_cdf(1.0 - 1.0 / (n * math.e))
    return float(sr_std * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def deflated_sharpe_ratio(returns, n_trials=1, trial_srs_ann=None, sr_std_ann=None, annualization=252.0):
    """
    Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR):
    Computes PSR against the multiple-testing hurdle SR_0 derived from `n_trials`.
    Uses non-annualized (per-period) Sharpe in the skewness/kurtosis denominator.
    """
    m = _moment_stats(returns)
    n = m["n"]
    if n < 3 or m["std"] <= 0.0:
        return {
            "n_obs": n,
            "n_trials": int(n_trials),
            "sharpe_period": 0.0,
            "sharpe_ann": 0.0,
            "skew": m["skew"],
            "kurtosis_pearson": m["kurtosis_pearson"],
            "sr_std_ann": 0.0,
            "sr0_ann": 0.0,
            "sr0_period": 0.0,
            "z_stat": 0.0,
            "dsr": 0.0,
        }

    sqrt_ann = math.sqrt(float(annualization))
    sr_period = m["mean"] / m["std"]
    sr_ann = sr_period * sqrt_ann

    # Theoretical cross-trial std under zero-mean i.i.d. null for T observations
    null_sr_std_ann = math.sqrt(float(annualization) / max(2, n - 1))
    if sr_std_ann is not None:
        used_sr_std_ann = float(sr_std_ann)
    elif trial_srs_ann is not None:
        valid_srs = [float(v) for v in trial_srs_ann if v is not None and math.isfinite(float(v))]
        if len(valid_srs) >= 2:
            used_sr_std_ann = float(np.std(valid_srs, ddof=1))
        else:
            used_sr_std_ann = null_sr_std_ann
    else:
        used_sr_std_ann = null_sr_std_ann

    sr0_ann = expected_max_sr(n_trials, sr_std=used_sr_std_ann)
    sr0_period = sr0_ann / sqrt_ann

    denom_var = 1.0 - m["skew"] * sr_period + ((m["kurtosis_pearson"] - 1.0) / 4.0) * (sr_period ** 2)
    denom = math.sqrt(max(1e-12, denom_var))
    z_stat = ((sr_period - sr0_period) * math.sqrt(max(1, n - 1))) / denom
    dsr = float(NormalDist().cdf(z_stat))

    return {
        "n_obs": n,
        "n_trials": int(n_trials),
        "sharpe_period": float(sr_period),
        "sharpe_ann": float(sr_ann),
        "skew": float(m["skew"]),
        "kurtosis_pearson": float(m["kurtosis_pearson"]),
        "sr_std_ann": float(used_sr_std_ann),
        "sr0_ann": float(sr0_ann),
        "sr0_period": float(sr0_period),
        "z_stat": float(z_stat),
        "dsr": dsr,
    }


def _compute_daily_indicators(df):
    """Attach SMA_20, SMA_200, RSI_14, RSI_2, and MACDh columns identically to DataFetcher."""
    out = df.copy()
    close = out["Close"].astype(float)
    out["SMA_20"] = close.rolling(20).mean()
    out["SMA_200"] = close.rolling(200).mean()

    rsi14 = ta.rsi(close, length=14)
    rsi2 = ta.rsi(close, length=2)
    macd_df = ta.macd(close, fast=12, slow=26, signal=9)

    out["RSI_14"] = rsi14
    out["RSI_2"] = rsi2
    macdh_col = None
    if macd_df is not None and not macd_df.empty:
        macdh_cols = [c for c in macd_df.columns if str(c).startswith("MACDh")]
        if macdh_cols:
            macdh_col = macd_df[macdh_cols[0]]
    out["MACDh"] = macdh_col if macdh_col is not None else np.nan
    return out


def fetch_or_load_pre2024_daily(symbols, cache_dir=PRE2015_CACHE_DIR):
    """Download/load auto-adjusted daily OHLCV for 2014-01-01..2024-01-12."""
    os.makedirs(cache_dir, exist_ok=True)
    frames = {}
    for sym in symbols:
        safe = sym.replace("^", "_IDX_")
        path = os.path.join(cache_dir, f"{safe}_2014_2024.pkl")
        df = None
        if os.path.exists(path):
            with open(path, "rb") as fh:
                df = pickle.load(fh)
        else:
            raw = yf.Ticker(sym).history(start="2014-01-01", end="2024-01-12", auto_adjust=True)
            if raw is None or raw.empty:
                raise RuntimeError(f"Empty pre-2024 daily history for {sym}")
            df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
            idx = pd.DatetimeIndex(df.index)
            if idx.tz is not None:
                idx = idx.tz_localize(None)
            df.index = idx.normalize()
            df = df[~df.index.duplicated(keep="last")].sort_index()
            with open(path, "wb") as fh:
                pickle.dump(df, fh)
        frames[sym] = df
    return frames


def _signal_dir_for_row(rule_name, close_px, sma20, sma200, rsi14, rsi2, macdh, hyst=0.01):
    """Return +1 (call/long), -1 (put/short), or 0 (no signal) for a single day's indicators."""
    vals = (close_px, sma200)
    if not all(v is not None and math.isfinite(v) and v > 0 for v in vals):
        return 0
    if rule_name == "momentum_1abc":
        if not all(v is not None and math.isfinite(v) for v in (sma20, rsi14, macdh)) or sma20 <= 0:
            return 0
        if close_px >= sma200 * (1.0 - hyst) and close_px >= sma20 and 45.0 <= rsi14 <= 70.0 and macdh >= 0.0:
            return 1
        if close_px <= sma200 * (1.0 + hyst) and close_px < sma20 and 30.0 <= rsi14 <= 55.0 and macdh <= 0.0:
            return -1
        return 0
    if rule_name == "rsi2_pullback":
        if rsi2 is None or not math.isfinite(rsi2):
            return 0
        if close_px >= sma200 * (1.0 - hyst) and rsi2 < 10.0:
            return 1
        if close_px <= sma200 * (1.0 + hyst) and rsi2 > 90.0:
            return -1
        return 0
    raise ValueError(f"Unknown Phase 1 rule: {rule_name}")


def _max_drawdown_from_returns(daily_rets):
    eq = np.cumprod(1.0 + np.asarray(daily_rets, dtype=float))
    if len(eq) == 0:
        return 0.0
    peaks = np.maximum.accumulate(np.insert(eq, 0, 1.0))[1:]
    dd = (eq / peaks) - 1.0
    return float(dd.min())


def _simulate_5d_swing_daily(signals_by_entry_idx, daily_frames_by_ticker, spy_dates, exec_mode):
    """
    Simulate 5 overlapping staggered daily cohorts (0.20 weight each) over `spy_dates` (2015-01-02..2023-12-29),
    net of 2 bps/side entry/exit transaction costs.
    exec_mode == 'close': signal on date i executes at Close[i], held Close[i+1..i+5].
    exec_mode == 'open':  signal on date i executes at Open[i+1], held Open[i+1]->Close[i+1] + Close[i+2..i+5].
    """
    n_days = len(spy_dates)
    spy_pos = {d: idx for idx, d in enumerate(spy_dates)}
    # Fast per-ticker date->row position maps
    ticker_date_idx = {}
    for t, df in daily_frames_by_ticker.items():
        dates_t = [ts.date() for ts in df.index]
        ticker_date_idx[t] = {d: pos for pos, d in enumerate(dates_t)}

    # Pre-build active tranche daily net returns added to day d
    tranche_daily_rets = np.zeros(n_days, dtype=float)
    for trigger_date, sigs in signals_by_entry_idx.items():
        if not sigs or trigger_date not in spy_pos:
            continue
        i_sig = spy_pos[trigger_date]
        if i_sig + 5 >= n_days:
            continue
        w = 0.20 / float(len(sigs))
        for sym, direction in sigs:
            df_t = daily_frames_by_ticker[sym]
            pos_t = ticker_date_idx[sym].get(trigger_date)
            if pos_t is None or pos_t + 5 >= len(df_t):
                continue
            opens = df_t["Open"].to_numpy(dtype=float)
            closes = df_t["Close"].to_numpy(dtype=float)
            for k in range(1, 6):
                target_day = i_sig + k
                if k == 1:
                    entry_ref = closes[pos_t] if exec_mode == "close" else opens[pos_t + 1]
                    leg_ret = direction * (closes[pos_t + 1] / entry_ref - 1.0) - SWING_COST_PER_SIDE
                else:
                    leg_ret = direction * (closes[pos_t + k] / closes[pos_t + k - 1] - 1.0)
                if k == 5:
                    leg_ret -= SWING_COST_PER_SIDE
                tranche_daily_rets[target_day] += w * leg_ret

    total_return = float(np.prod(1.0 + tranche_daily_rets) - 1.0)
    dsr_n18 = deflated_sharpe_ratio(tranche_daily_rets, n_trials=18)
    dsr_n26 = deflated_sharpe_ratio(tranche_daily_rets, n_trials=26)
    return {
        "exec_mode": exec_mode,
        "n_days": n_days,
        "total_return": total_return,
        "max_drawdown": _max_drawdown_from_returns(tranche_daily_rets),
        "sharpe_ann": dsr_n18["sharpe_ann"],
        "dsr_n18": dsr_n18["dsr"],
        "sr0_n18_ann": dsr_n18["sr0_ann"],
        "dsr_n26": dsr_n26["dsr"],
        "sr0_n26_ann": dsr_n26["sr0_ann"],
        "skew": dsr_n18["skew"],
        "kurtosis_pearson": dsr_n18["kurtosis_pearson"],
    }


def evaluate_phase1_rule(rule_name, frames_with_ind, spy_df, vix_df, start=PRE2015_START, end=PRE2015_END):
    """Evaluate a single underlying entry rule over 2015-2023 across all 4 regimes and both execution timings."""
    spy_dates_all = [ts.date() for ts in spy_df.index]
    spy_opens = spy_df["Open"].to_numpy(dtype=float)
    spy_closes = spy_df["Close"].to_numpy(dtype=float)
    spy_idx_map = {d: i for i, d in enumerate(spy_dates_all)}

    vix_map = {}
    if vix_df is not None and not vix_df.empty:
        for ts, v in zip(vix_df.index, vix_df["Close"].to_numpy(dtype=float)):
            if math.isfinite(float(v)):
                vix_map[ts.date()] = float(v)

    eval_spy_dates = [d for d in spy_dates_all if start <= d <= end]
    rows = []
    signals_by_date = {}

    for sym, df in frames_with_ind.items():
        dates_t = [ts.date() for ts in df.index]
        opens = df["Open"].to_numpy(dtype=float)
        closes = df["Close"].to_numpy(dtype=float)
        sma20s = df["SMA_20"].to_numpy(dtype=float)
        sma200s = df["SMA_200"].to_numpy(dtype=float)
        rsi14s = df["RSI_14"].to_numpy(dtype=float)
        rsi2s = df["RSI_2"].to_numpy(dtype=float)
        macdhs = df["MACDh"].to_numpy(dtype=float)

        for i, d in enumerate(dates_t):
            if d < start or d > end or i + 5 >= len(df):
                continue
            i_spy = spy_idx_map.get(d)
            if i_spy is None or i_spy + 5 >= len(spy_dates_all):
                continue
            # Ensure next-1d and 5d dates align identically between stock and SPY
            if dates_t[i + 1] != spy_dates_all[i_spy + 1] or dates_t[i + 5] != spy_dates_all[i_spy + 5]:
                continue

            direction = _signal_dir_for_row(rule_name, closes[i], sma20s[i], sma200s[i], rsi14s[i], rsi2s[i], macdhs[i])
            if direction == 0:
                continue

            signals_by_date.setdefault(d, []).append((sym, direction))

            stock_c1 = closes[i + 1] / closes[i] - 1.0
            stock_c5 = closes[i + 5] / closes[i] - 1.0
            spy_c1 = spy_closes[i_spy + 1] / spy_closes[i_spy] - 1.0
            spy_c5 = spy_closes[i_spy + 5] / spy_closes[i_spy] - 1.0

            stock_o1 = closes[i + 1] / opens[i + 1] - 1.0
            stock_o5 = closes[i + 5] / opens[i + 1] - 1.0
            spy_o1 = spy_closes[i_spy + 1] / spy_opens[i_spy + 1] - 1.0
            spy_o5 = spy_closes[i_spy + 5] / spy_opens[i_spy + 1] - 1.0

            c5_ex_gross = direction * (stock_c5 - spy_c5)
            o5_ex_gross = direction * (stock_o5 - spy_o5)
            rows.append({
                "date": d,
                "ticker": sym,
                "side": "call" if direction > 0 else "put",
                "vix": vix_map.get(d, float("nan")),
                "close_1d_raw_net": direction * stock_c1 - SWING_ROUND_TRIP_COST,
                "close_1d_excess_net": direction * (stock_c1 - spy_c1) - SWING_ROUND_TRIP_COST,
                "close_5d_raw_net": direction * stock_c5 - SWING_ROUND_TRIP_COST,
                "close_5d_excess_gross": c5_ex_gross,
                "close_5d_excess_net": c5_ex_gross - SWING_ROUND_TRIP_COST,
                "open_1d_raw_net": direction * stock_o1 - SWING_ROUND_TRIP_COST,
                "open_1d_excess_net": direction * (stock_o1 - spy_o1) - SWING_ROUND_TRIP_COST,
                "open_5d_raw_net": direction * stock_o5 - SWING_ROUND_TRIP_COST,
                "open_5d_excess_gross": o5_ex_gross,
                "open_5d_excess_net": o5_ex_gross - SWING_ROUND_TRIP_COST,
            })

    df_sig = pd.DataFrame(rows)
    if df_sig.empty:
        return {
            "rule": rule_name,
            "n_signals": 0,
            "n_unique_dates": 0,
            "regimes_positive_close_5d_excess_net": 0,
            "regimes_positive_open_5d_excess_net": 0,
            "passed_phase1": False,
        }

    stats = {
        "close_1d_raw_net": sd.daily_cohort_stats(df_sig, "close_1d_raw_net", maxlags=1),
        "close_1d_excess_net": sd.daily_cohort_stats(df_sig, "close_1d_excess_net", maxlags=1),
        "close_5d_raw_net": sd.daily_cohort_stats(df_sig, "close_5d_raw_net", maxlags=5),
        "close_5d_excess_gross": sd.daily_cohort_stats(df_sig, "close_5d_excess_gross", maxlags=5),
        "close_5d_excess_net": sd.daily_cohort_stats(df_sig, "close_5d_excess_net", maxlags=5),
        "open_1d_raw_net": sd.daily_cohort_stats(df_sig, "open_1d_raw_net", maxlags=1),
        "open_1d_excess_net": sd.daily_cohort_stats(df_sig, "open_1d_excess_net", maxlags=1),
        "open_5d_raw_net": sd.daily_cohort_stats(df_sig, "open_5d_raw_net", maxlags=5),
        "open_5d_excess_gross": sd.daily_cohort_stats(df_sig, "open_5d_excess_gross", maxlags=5),
        "open_5d_excess_net": sd.daily_cohort_stats(df_sig, "open_5d_excess_net", maxlags=5),
    }

    regimes_out = {}
    pos_close_regimes = 0
    pos_open_regimes = 0
    for r_name, r_start, r_end in PHASE1_REGIMES:
        sub = df_sig[(df_sig["date"] >= r_start) & (df_sig["date"] <= r_end)]
        c5 = sd.daily_cohort_stats(sub, "close_5d_excess_net", maxlags=5)
        o5 = sd.daily_cohort_stats(sub, "open_5d_excess_net", maxlags=5)
        vix_vals = sub["vix"].dropna()
        regimes_out[r_name] = {
            "window": [r_start.isoformat(), r_end.isoformat()],
            "n_signals": int(len(sub)),
            "n_unique_dates": int(sub["date"].nunique()) if not sub.empty else 0,
            "median_signal_vix": float(vix_vals.median()) if len(vix_vals) else None,
            "close_5d_excess_net": c5,
            "open_5d_excess_net": o5,
        }
        if math.isfinite(c5["cohort_mean"]) and c5["cohort_mean"] > 0.0:
            pos_close_regimes += 1
        if math.isfinite(o5["cohort_mean"]) and o5["cohort_mean"] > 0.0:
            pos_open_regimes += 1

    swing_close = _simulate_5d_swing_daily(signals_by_date, frames_with_ind, eval_spy_dates, "close")
    swing_open = _simulate_5d_swing_daily(signals_by_date, frames_with_ind, eval_spy_dates, "open")

    c5_t = stats["close_5d_excess_net"]["t_hac"]
    o5_t = stats["open_5d_excess_net"]["t_hac"]
    passed_phase1 = bool(
        math.isfinite(c5_t) and math.isfinite(o5_t)
        and c5_t >= 2.5 and o5_t >= 2.5
        and pos_close_regimes >= 3 and pos_open_regimes >= 3
    )

    return {
        "rule": rule_name,
        "window": [start.isoformat(), end.isoformat()],
        "n_tickers": len(frames_with_ind),
        "n_signals": int(len(df_sig)),
        "n_unique_dates": int(df_sig["date"].nunique()),
        "n_calls": int((df_sig["side"] == "call").sum()),
        "n_puts": int((df_sig["side"] == "put").sum()),
        "cohort_stats": stats,
        "regimes": regimes_out,
        "regimes_positive_close_5d_excess_net": pos_close_regimes,
        "regimes_positive_open_5d_excess_net": pos_open_regimes,
        "swing_5d_net_close_exec": swing_close,
        "swing_5d_net_open_exec": swing_open,
        "passed_phase1": passed_phase1,
    }


def run_phase1_pre2024_underlying(tickers=PRE2015_UNIVERSE, cache_dir=PRE2015_CACHE_DIR):
    """Fetch/load cached 2014-2023 daily data and test both Phase 1 underlying rules (`momentum_1abc`, `rsi2_pullback`)."""
    print(f"\n=== PHASE 1: Disjoint Multi-Regime Underlying Pre-Test ({PRE2015_START} -> {PRE2015_END}) ===")
    raw_frames = fetch_or_load_pre2024_daily(list(tickers) + ["SPY", "^VIX"], cache_dir=cache_dir)
    spy_df = raw_frames["SPY"]
    vix_df = raw_frames["^VIX"]
    frames_with_ind = {t: _compute_daily_indicators(raw_frames[t]) for t in tickers}

    results = {}
    for rule_name in ("momentum_1abc", "rsi2_pullback"):
        res = evaluate_phase1_rule(rule_name, frames_with_ind, spy_df, vix_df)
        results[rule_name] = res
        cs = res["cohort_stats"]
        c5, o5 = cs["close_5d_excess_net"], cs["open_5d_excess_net"]
        print(
            f"  {rule_name:<15} n={res['n_signals']:>5} ({res['n_unique_dates']}d, "
            f"{res['n_calls']}C/{res['n_puts']}P) | "
            f"close5d_ex={c5['cohort_mean']*100:+.3f}% (t_HAC={c5['t_hac']:+.2f}, reg={res['regimes_positive_close_5d_excess_net']}/4) | "
            f"open5d_ex={o5['cohort_mean']*100:+.3f}% (t_HAC={o5['t_hac']:+.2f}, reg={res['regimes_positive_open_5d_excess_net']}/4) | "
            f"PASS={res['passed_phase1']}"
        )
    return results


def _run_option_backtest_scenario(hyp, scenario_name, entry_price, fill_prob, eval_start, eval_end,
                                  store, days_by_ticker, market_ctx, base_env, out_root, trial_srs_n18,
                                  trial_srs_n26, rescan=False, workers=4):
    """Run one options_backtester scenario with isolated env preservation and compute DSR + scan diagnostics."""
    env = dict(base_env)
    env.update(hyp["env_overrides"])

    saved_env = {k: os.environ.get(k) for k in env}
    try:
        for k, v in env.items():
            os.environ[k] = v

        argv = [
            "--start", store.start.isoformat(),
            "--end", store.end.isoformat(),
            "--eval-start", eval_start.isoformat(),
            "--eval-end", eval_end.isoformat(),
            "--half-spread", "0.03",
            "--entry-price", entry_price,
            "--fill-prob", str(fill_prob),
            "--fee-per-contract", "0.05",
            "--intrabar-order", "stop-first",
            "--bar-extremes", "mid",
            "--workers", str(workers),
        ]
        if rescan:
            argv.append("--rescan")
        args = ob.parse_args(argv)
        args.eval_window = (eval_start, eval_end)
        out_dir = os.path.join(out_root, f"{hyp['id']}_{scenario_name}")
        summary = ob.run(args, 0.03, env, store, days_by_ticker, market_ctx, out_dir)
    finally:
        for k, prev in saved_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev

    eq_path = os.path.join(out_dir, "equity.csv")
    daily_rets = np.array([], dtype=float)
    if os.path.exists(eq_path):
        eq_df = pd.read_csv(eq_path)
        if len(eq_df) > 1:
            eq_vals = eq_df["equity"].to_numpy(dtype=float)
            daily_rets = np.diff(eq_vals) / eq_vals[:-1]

    dsr_null_18 = deflated_sharpe_ratio(daily_rets, n_trials=18)
    dsr_emp_18 = deflated_sharpe_ratio(daily_rets, n_trials=18, trial_srs_ann=trial_srs_n18)
    dsr_null_26 = deflated_sharpe_ratio(daily_rets, n_trials=26)

    diag_summary = None
    scan_path = summary.get("scan_path")
    if scan_path and os.path.exists(scan_path):
        with open(scan_path, "rb") as fh:
            scan = pickle.load(fh)
        _, diag_summary = sd.evaluate_scan(scan, store, eval_start, eval_end, horizons=(1, 3, 5, 10))

    return {
        "scenario": scenario_name,
        "entry_price": entry_price,
        "fill_prob": fill_prob,
        "out_dir": out_dir,
        "scan_path": scan_path,
        "code_fingerprint": summary.get("code_fingerprint"),
        "total_return": summary["total_return"],
        "cagr": summary["cagr"],
        "max_drawdown": summary["max_drawdown"],
        "sharpe_daily": summary["sharpe_daily"],
        "spy_buy_hold_return": summary["spy_buy_hold_return"],
        "trades": summary["trades"],
        "bootstrap_daily_return_block10": summary.get("bootstrap_daily_return_block10"),
        "dsr_null_n18": dsr_null_18,
        "dsr_empirical_n18": dsr_emp_18,
        "dsr_null_n26": dsr_null_26,
        "signal_diagnostics": diag_summary,
    }


def select_oos_candidate(phase1_results, phase2_results, hypotheses=STAGE3_HYPOTHESES):
    """
    Objective OOS Gate:
    Candidate MUST pass BOTH:
      1. Phase 1 (`5d` excess-vs-SPY t_HAC >= 2.5 on close & next-open net AND >= 3/4 positive regimes)
      2. Phase 2 (`total_return > 0` in BOTH `ask_fp100` AND `mid_fp010` on In-Sample 2024-03-01..2025-06-30)
    Returns at most ONE winning hypothesis (highest `mid_fp010` Sharpe ratio), or None.
    """
    eligible = []
    for hyp in hypotheses:
        hid = hyp["id"]
        p1 = phase1_results.get(hyp["phase1_rule"], {})
        p2 = phase2_results.get(hid, {})
        ask_res = p2.get("ask_fp100", {})
        mid_res = p2.get("mid_fp010", {})

        p1_ok = bool(p1.get("passed_phase1"))
        ask_ok = (ask_res.get("total_return") is not None) and (ask_res["total_return"] > 0.0)
        mid_ok = (mid_res.get("total_return") is not None) and (mid_res["total_return"] > 0.0)
        p2_ok = bool(ask_ok and mid_ok)
        if p1_ok and p2_ok:
            sr_mid = mid_res.get("sharpe_daily")
            score = float(sr_mid) if sr_mid is not None and math.isfinite(float(sr_mid)) else -1e9
            eligible.append((score, hid, hyp))

    if not eligible:
        return None
    eligible.sort(key=lambda item: (-item[0], item[1]))
    return eligible[0][2]


def run_phase2_is_options(phase1_results, hypotheses=STAGE3_HYPOTHESES, out_root=DEFAULT_OUT_DIR, workers=4):
    """Run all K = 3 pre-registered hypotheses on In-Sample (2024-03-01..2025-06-30) at ask_fp100 & mid_fp010."""
    print(f"\n=== PHASE 2: Pre-Registered K={len(hypotheses)} IS Option Hypotheses ({IS_START} -> {IS_END}) ===")
    if os.path.exists(os.path.join(HERE, ".env")):
        ob.load_env_file(os.path.join(HERE, ".env"), override=False)
    base_env = ob.load_env_file(os.path.join(HERE, "backtest_profile.env"), override=True)

    store_is = ob.DataStore(IS_START, IS_END, cache_dir=ob.CACHE_DIR, refresh=False)
    days_by_ticker = {}
    for target_dte in (20, 45):
        for t in ob.DEFAULT_TICKERS:
            ob.prepare_ticker(store_is, t, target_days=target_dte, verbose=False)
    for t in ob.DEFAULT_TICKERS:
        days_by_ticker[t] = ob.trading_days_from_hourly(store_is.underlying_hourly(t), IS_START, IS_END)
    store_is.daily("SPY")
    all_days = sorted({d for ds in days_by_ticker.values() for d in ds})
    market_ctx = ob.market_context(store_is, all_days)

    trial_srs_n18 = [p["sharpe_ann"] for p in PRIOR_TRIALS_LEDGER if p.get("sharpe_ann") is not None]
    trial_srs_n26 = trial_srs_n18 + [a["sharpe_ann_mid_fp010"] for a in STAGE2B_ABLATION_LEDGER]

    results = {}
    for hyp in hypotheses:
        hid = hyp["id"]
        print(f"\n--- Running IS {hid} ---")
        ask_res = _run_option_backtest_scenario(
            hyp, "ask_fp100", "ask", 1.0, IS_START, IS_END,
            store_is, days_by_ticker, market_ctx, base_env, out_root,
            trial_srs_n18, trial_srs_n26, rescan=True, workers=workers,
        )
        mid_res = _run_option_backtest_scenario(
            hyp, "mid_fp010", "mid", 0.10, IS_START, IS_END,
            store_is, days_by_ticker, market_ctx, base_env, out_root,
            trial_srs_n18, trial_srs_n26, rescan=False, workers=workers,
        )
        if mid_res["scan_path"] != ask_res["scan_path"]:
            raise RuntimeError(f"Scan mismatch for {hid}: {ask_res['scan_path']} vs {mid_res['scan_path']}")
        p1_ok = bool(phase1_results.get(hyp["phase1_rule"], {}).get("passed_phase1"))
        p2_ok = ask_res["total_return"] > 0.0 and mid_res["total_return"] > 0.0
        results[hid] = {
            "hypothesis": hyp,
            "phase1_rule": hyp["phase1_rule"],
            "passed_phase1": p1_ok,
            "passed_phase2_is": p2_ok,
            "eligible_for_oos": bool(p1_ok and p2_ok),
            "ask_fp100": ask_res,
            "mid_fp010": mid_res,
        }
    return results, base_env, trial_srs_n18, trial_srs_n26


def run_phase3_single_oos(winner_hyp, base_env, trial_srs_n18, trial_srs_n26, out_root=DEFAULT_OUT_DIR, workers=4):
    """Executed ONLY if at least 1 candidate passed both Phase 1 & Phase 2."""
    print(f"\n=== PHASE 3: Single OOS Confirmation ({OOS_START} -> {OOS_END}) for {winner_hyp['id']} ===")
    store_full = ob.DataStore(IS_START, OOS_END, cache_dir=ob.CACHE_DIR, refresh=False)
    dte = int(winner_hyp["env_overrides"]["OPTION_TARGET_DAYS"])
    days_by_ticker = {}
    for t in ob.DEFAULT_TICKERS:
        ob.prepare_ticker(store_full, t, target_days=dte, verbose=False)
        days_by_ticker[t] = ob.trading_days_from_hourly(store_full.underlying_hourly(t), IS_START, OOS_END)
    store_full.daily("SPY")
    all_days = sorted({d for ds in days_by_ticker.values() for d in ds})
    market_ctx = ob.market_context(store_full, all_days)

    ask_oos = _run_option_backtest_scenario(
        winner_hyp, "oos_ask_fp100", "ask", 1.0, OOS_START, OOS_END,
        store_full, days_by_ticker, market_ctx, base_env, out_root,
        trial_srs_n18, trial_srs_n26, rescan=True, workers=workers,
    )
    mid_oos = _run_option_backtest_scenario(
        winner_hyp, "oos_mid_fp010", "mid", 0.10, OOS_START, OOS_END,
        store_full, days_by_ticker, market_ctx, base_env, out_root,
        trial_srs_n18, trial_srs_n26, rescan=False, workers=workers,
    )
    return {
        "oos_status": "EXECUTED_SINGLE_CANDIDATE",
        "winner_id": winner_hyp["id"],
        "window": [OOS_START.isoformat(), OOS_END.isoformat()],
        "ask_fp100": ask_oos,
        "mid_fp010": mid_oos,
    }


def write_trial_ledger(out_root=DEFAULT_OUT_DIR):
    os.makedirs(out_root, exist_ok=True)
    ledger = {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "protocol": "Stage 3 Anti-Overfitting Protocol (N = 15 prior + K = 3 pre-registered = 18; +8 Stage 2B ablations = 26 sensitivity)",
        "n_prior": len(PRIOR_TRIALS_LEDGER),
        "n_stage2b_ablations": len(STAGE2B_ABLATION_LEDGER),
        "k_stage3": len(STAGE3_HYPOTHESES),
        "n_primary_cumulative": len(PRIOR_TRIALS_LEDGER) + len(STAGE3_HYPOTHESES),
        "n_with_ablations": len(PRIOR_TRIALS_LEDGER) + len(STAGE2B_ABLATION_LEDGER) + len(STAGE3_HYPOTHESES),
        "oos_gate": {
            "phase1": "Both close_5d_excess_net.t_hac >= 2.5 and open_5d_excess_net.t_hac >= 2.5, AND >= 3/4 regimes positive cohort mean (2015-01-02..2023-12-29)",
            "phase2": "In-Sample (2024-03-01..2025-06-30) total_return > 0 in BOTH ask_fp100 and mid_fp010",
            "phase3": "Execute OOS (2025-07-01..2026-11-13) at most once for the single highest mid_fp010 Sharpe candidate passing Phase 1 & Phase 2; else stop at K=3",
        },
        "prior_trials": PRIOR_TRIALS_LEDGER,
        "stage2b_ablations": STAGE2B_ABLATION_LEDGER,
        "stage3_hypotheses": STAGE3_HYPOTHESES,
    }
    path = os.path.join(out_root, "trial_ledger.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_clean_json(ledger), fh, indent=2)
    return path, ledger


def _fmt_pct(val, decimals=2):
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "n/a"
    return f"{val * 100:+.{decimals}f}%"


def _fmt_num(val, decimals=2):
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "n/a"
    return f"{val:.{decimals}f}"


def write_stage3_report(summary_payload, out_root=DEFAULT_OUT_DIR):
    p1 = summary_payload["phase1"]
    p2 = summary_payload["phase2"]
    p3 = summary_payload["phase3"]

    lines = [
        "# Stage 3 Anti-Overfitting Verification Report",
        "",
        f"* **Protocol:** Pre-registered `K = {len(STAGE3_HYPOTHESES)}` Stage 3 hypotheses (`N = 18` cumulative primary trials; `N = 26` including 8 Stage 2B IS ablations).",
        f"* **Verdict:** **{summary_payload['verdict']}**",
        f"* **OOS Gate Status:** `{p3['oos_status']}`",
        "",
        "## 1. Phase 1: Disjoint Multi-Regime Underlying Pre-Test (`2015-01-02` -> `2023-12-29`, 16 Pre-2015 Tickers vs `SPY`)",
        "",
        "*Net returns subtract `2 bps`/side (`4 bps` round-trip). Gate requires `t_HAC >= 2.5` on `5d` excess-vs-`SPY` net (both Close and Next-Open execution) and positive `5d` excess cohort mean in `>= 3/4` regimes.*",
        "",
        "| Rule | Signals (Dates) | C / P | Exec | `1d` Excess Net (`t_HAC`) | `5d` Excess Net (`t_HAC`) | Regimes > 0 | 5d Swing Ret | Sharpe / DSR (`N=18`) | Pass Phase 1 |",
        "|---|---|---:|---|---|---|---|---|---:|---|",
    ]

    for rule_name, r in p1.items():
        cs = r.get("cohort_stats", {})
        for exec_lbl, key_1d, key_5d, reg_cnt, sw_key in (
            ("Close", "close_1d_excess_net", "close_5d_excess_net", r.get("regimes_positive_close_5d_excess_net", 0), "swing_5d_net_close_exec"),
            ("Next Open", "open_1d_excess_net", "open_5d_excess_net", r.get("regimes_positive_open_5d_excess_net", 0), "swing_5d_net_open_exec"),
        ):
            s1, s5, sw = cs.get(key_1d, {}), cs.get(key_5d, {}), r.get(sw_key, {})
            lines.append(
                f"| `{rule_name}` | {r.get('n_signals', 0)} ({r.get('n_unique_dates', 0)}) | "
                f"{r.get('n_calls', 0)} / {r.get('n_puts', 0)} | {exec_lbl} | "
                f"{_fmt_pct(s1.get('cohort_mean'), 3)} ({_fmt_num(s1.get('t_hac'))}) | "
                f"{_fmt_pct(s5.get('cohort_mean'), 3)} ({_fmt_num(s5.get('t_hac'))}) | "
                f"{reg_cnt}/4 | {_fmt_pct(sw.get('total_return'), 1)} | "
                f"{_fmt_num(sw.get('sharpe_ann'))} / {_fmt_num(sw.get('dsr_n18'), 3)} | "
                f"{'YES' if r.get('passed_phase1') else 'NO'} |"
            )

    lines += [
        "",
        "### Phase 1 Regime Breakdown (`5d` Excess vs `SPY`, Net of `4 bps` RT)",
        "",
        "| Rule | Regime | Signals (Dates) | Med VIX | Close `5d` Ex Net (`t_HAC`) | Next-Open `5d` Ex Net (`t_HAC`) |",
        "|---|---|---:|---:|---|---|",
    ]
    for rule_name, r in p1.items():
        for reg_name, reg in r.get("regimes", {}).items():
            c5, o5 = reg.get("close_5d_excess_net", {}), reg.get("open_5d_excess_net", {})
            lines.append(
                f"| `{rule_name}` | `{reg_name}` | {reg.get('n_signals', 0)} ({reg.get('n_unique_dates', 0)}) | "
                f"{_fmt_num(reg.get('median_signal_vix'), 1)} | "
                f"{_fmt_pct(c5.get('cohort_mean'), 3)} ({_fmt_num(c5.get('t_hac'))}) | "
                f"{_fmt_pct(o5.get('cohort_mean'), 3)} ({_fmt_num(o5.get('t_hac'))}) |"
            )

    lines += [
        "",
        "## 2. Phase 2: Strict `K = 3` In-Sample Option Backtests (`2024-03-01` -> `2025-06-30`, `SPY +22.75%`)",
        "",
        "*Caveats: Synthetic bid/ask (`+/-3.0%` around hourly option trades), stop-first hourly bars, `q=0.0` on cached adjusted daily OHLCV, `--fill-prob` applied per order attempt (`0.10` calibrated to VM `74/773 = 9.6%`).*",
        "",
        "| Hypothesis | Fill Scenario | Trades | Win / BE | Expectancy | Total Return | Max DD | Sharpe | DSR (`N=18` Null / Emp) | 10d Block CI (`P>0`) | Gate (P1 / P2) |",
        "|---|---|---:|---|---:|---:|---:|---:|---|---|---|",
    ]
    for hid, rec in p2.items():
        for sc_key, sc_lbl in (("ask_fp100", "ask / fp=1.0"), ("mid_fp010", "mid / fp=0.10")):
            s = rec[sc_key]
            t = s.get("trades", {})
            bb = s.get("bootstrap_daily_return_block10") or {}
            ci = bb.get("ci95_total_return_pct") or [None, None]
            ci_str = f"[{_fmt_num(ci[0], 1)}%, {_fmt_num(ci[1], 1)}%] ({_fmt_num(bb.get('finite_resample_prop_gt_0'), 3)})"
            d_null = s["dsr_null_n18"]
            d_emp = s["dsr_empirical_n18"]
            gate_str = f"{'P1:PASS' if rec['passed_phase1'] else 'P1:FAIL'} / {'P2:PASS' if rec['passed_phase2_is'] else 'P2:FAIL'}"
            lines.append(
                f"| `{hid}` | `{sc_lbl}` | {t.get('n', 0)} | "
                f"{_fmt_pct(t.get('win_rate'), 1)} / {_fmt_pct(t.get('break_even_win_rate'), 1)} | "
                f"{_fmt_num(t.get('expectancy_pct'), 2)}% | **{_fmt_pct(s.get('total_return'), 2)}** | "
                f"{_fmt_pct(s.get('max_drawdown'), 1)} | {_fmt_num(s.get('sharpe_daily'), 2)} | "
                f"{_fmt_num(d_null['dsr'], 3)} / {_fmt_num(d_emp['dsr'], 3)} | {ci_str} | {gate_str} |"
            )

    lines += [
        "",
        "### Phase 2 Aligned Underlying Signal Diagnostics (`signal_diagnostics.py` on Option Scans)",
        "",
        "| Hypothesis | Sig-Days (Dates) | C / P | `r0` Same-Day (`t_HAC`) | `r1` Dec->C[i+1] (`t_HAC`) | `r5` Dec->C[i+5] (`t_HAC`) | `cc5` vs `SPY` (`t_HAC`) | `RV10_fwd > IV` |",
        "|---|---:|---:|---|---|---|---|---:|",
    ]
    for hid, rec in p2.items():
        sd_sum = rec["ask_fp100"].get("signal_diagnostics") or {}
        r0 = sd_sum.get("intraday_r0") or {}
        h1 = (sd_sum.get("horizons") or {}).get("1", {}).get("raw_from_decision", {})
        h5_raw = (sd_sum.get("horizons") or {}).get("5", {}).get("raw_from_decision", {})
        h5_ex = (sd_sum.get("horizons") or {}).get("5", {}).get("excess_vs_spy_cc", {})
        vol = sd_sum.get("volatility") or {}
        lines.append(
            f"| `{hid}` | {sd_sum.get('n_signal_days', 0)} ({sd_sum.get('n_unique_dates', 0)}) | "
            f"{sd_sum.get('n_calls', 0)} / {sd_sum.get('n_puts', 0)} | "
            f"{_fmt_pct(r0.get('cohort_mean'), 2)} ({_fmt_num(r0.get('t_hac'))}) | "
            f"{_fmt_pct(h1.get('cohort_mean'), 2)} ({_fmt_num(h1.get('t_hac'))}) | "
            f"{_fmt_pct(h5_raw.get('cohort_mean'), 2)} ({_fmt_num(h5_raw.get('t_hac'))}) | "
            f"{_fmt_pct(h5_ex.get('cohort_mean'), 2)} ({_fmt_num(h5_ex.get('t_hac'))}) | "
            f"{_fmt_pct(vol.get('frac_rv_gt_iv'), 1)} |"
        )

    lines += ["", "## 3. Phase 3: Objective Out-of-Sample (`2025-07-01` -> `2026-11-13`) Holdout Gate", ""]
    if p3["oos_status"] != "EXECUTED_SINGLE_CANDIDATE":
        lines.append(
            "**Result:** `0` candidates cleared both Phase 1 (`2015–2023` multi-regime `t_HAC >= 2.5`) and "
            "Phase 2 (`2024–2025` IS `total_return > 0` in both `ask/fp=1.0` and `mid/fp=0.10`). "
            "Per the Stage 3 anti-overfitting stop rule, Out-of-Sample (`2025-07-01` -> `2026-11-13`) was **NOT** run "
            "and tuning stopped at `K = 3` pre-registered trials (`NO PROVEN OPTION EDGE`)."
        )
    else:
        lines.append(f"**Executed for:** `{p3['winner_id']}` (`{p3['window'][0]}` -> `{p3['window'][1]}`).")
        for sc_key, sc_lbl in (("ask_fp100", "ask / fp=1.0"), ("mid_fp010", "mid / fp=0.10")):
            s = p3[sc_key]
            t = s.get("trades", {})
            lines.append(
                f"* `{sc_lbl}`: trades={t.get('n', 0)}, total_return={_fmt_pct(s.get('total_return'), 2)}, "
                f"max_dd={_fmt_pct(s.get('max_drawdown'), 1)}, sharpe={_fmt_num(s.get('sharpe_daily'), 2)}, "
                f"DSR(N=18 null)={_fmt_num(s['dsr_null_n18']['dsr'], 3)}"
            )

    report_path = os.path.join(out_root, "stage3_report.md")
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return report_path


def main(out_root=DEFAULT_OUT_DIR, workers=4):
    os.makedirs(out_root, exist_ok=True)
    ledger_path, ledger = write_trial_ledger(out_root=out_root)
    print(f"Pre-registered immutable trial ledger written: {ledger_path} (N_primary={ledger['n_primary_cumulative']})")

    phase1_results = run_phase1_pre2024_underlying()
    phase2_results, base_env, trial_srs_n18, trial_srs_n26 = run_phase2_is_options(
        phase1_results, hypotheses=STAGE3_HYPOTHESES, out_root=out_root, workers=workers,
    )

    winner = select_oos_candidate(phase1_results, phase2_results, hypotheses=STAGE3_HYPOTHESES)
    if winner is None:
        print("\n=== PHASE 3: OOS SKIPPED (0 candidates cleared both Phase 1 & Phase 2; verdict = NO PROVEN OPTION EDGE) ===")
        phase3_results = {
            "oos_status": "NOT_RUN_NO_ELIGIBLE_CANDIDATE",
            "winner_id": None,
            "window": [OOS_START.isoformat(), OOS_END.isoformat()],
        }
        verdict = "NO PROVEN OPTION EDGE (STOPPED AT K=3 PRE-REGISTERED TRIALS; OOS UNTOUCHED)"
    else:
        phase3_results = run_phase3_single_oos(
            winner, base_env, trial_srs_n18, trial_srs_n26, out_root=out_root, workers=workers,
        )
        oos_mid = phase3_results["mid_fp010"]
        oos_ask = phase3_results["ask_fp100"]
        if oos_ask["total_return"] > 0.0 and oos_mid["total_return"] > 0.0 and oos_mid["dsr_null_n18"]["dsr"] >= 0.95:
            verdict = f"CONFIRMED EDGE ON OOS ({winner['id']})"
        else:
            verdict = f"OOS FAILED VALIDATION ({winner['id']}; NO PROVEN OPTION EDGE)"

    summary_payload = {
        "protocol": ledger["protocol"],
        "trial_ledger_path": ledger_path,
        "verdict": verdict,
        "phase1": phase1_results,
        "phase2": phase2_results,
        "phase3": phase3_results,
    }
    summary_path = os.path.join(out_root, "stage3_summary.json")
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(_clean_json(summary_payload), fh, indent=2)
    report_path = write_stage3_report(summary_payload, out_root=out_root)
    print(f"\nStage 3 summary JSON : {summary_path}")
    print(f"Stage 3 markdown report: {report_path}")
    return summary_payload


if __name__ == "__main__":
    main()
