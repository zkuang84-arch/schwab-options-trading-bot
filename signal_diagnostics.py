#!/usr/bin/env python
"""
signal_diagnostics.py - evaluates whether the entry signal predicts underlying direction or volatility
with matched forward horizons and dependence-aware (daily cohort + Newey-West HAC) inference.

For every BUY decision in a cached signal scan (first per ticker per day) on day `d` (daily index `i`):
  1. Direction (aligned forward horizons):
     * `r0`: intraday remainder from decision spot `entry_px` (`10:00..15:00 ET`) to same-day `Close[i]`.
     * `r1, r3, r5, r10`: full forward move from decision spot `entry_px` to `Close[i + h]` (`h` full trading
       sessions after signal day `d`), signed by side (`+1` call, `-1` put).
     * `cc1, cc3, cc5, cc10`: post-signal close-to-close move `Close[i] -> Close[i + h]` (signed), matched on
       exact timestamps against:
         (a) `excess_spy_h`: signed close-to-close return minus `SPY` close-to-close return over `[i, i + h]`, and
         (b) `ctrl_diff_h`: signed close-to-close return minus the same-ticker non-signal-day mean `h`-day return.
     * Inference aggregates same-day signals into equal-weight daily cohorts first (removing cross-ticker same-day
       duplication) and applies Newey-West (1987) HAC standard errors (`maxlags = h`) for overlapping horizons.
  2. Volatility input check:
     * Option implied vol `IV` at entry vs subsequent 10-session realized vol `RV10_fwd` (`i+1 .. i+10`).
     * Diagnostic of the volatility-underpricing input assumption only — NOT a standalone measure of long-option
       profitability after bid-ask spreads, theta decay, and path-dependent exit rules.

Usage:
    python signal_diagnostics.py --scan <scan_path.pkl> [--start 2024-03-01] [--end 2025-06-30] [--json-out out.json]
"""
import argparse
import datetime as dt
import glob
import json
import math
import os
import pickle
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import options_backtester as ob


def newey_west_tstat(values, maxlags=0):
    """
    Computes mean, HAC standard error, and t-statistic using the Newey-West (1987) Bartlett-kernel
    estimator on a 1D chronological series (e.g. daily equal-weight signal cohort returns).
    When `maxlags == 0`, reduces identically to the standard i.i.d. Student t-statistic.
    Returns dict: {"n": int, "mean": float, "se": float, "t_stat": float, "maxlags": int}.
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(len(arr))
    if n < 3:
        return {
            "n": n,
            "mean": float(arr.mean()) if n > 0 else float("nan"),
            "se": float("nan"),
            "t_stat": float("nan"),
            "maxlags": int(maxlags),
        }
    mean = float(arr.mean())
    resid = arr - mean
    lags = max(0, min(int(maxlags), n - 1))
    gamma0 = float(np.dot(resid, resid) / n)
    omega = gamma0
    for lag in range(1, lags + 1):
        weight = 1.0 - (lag / (lags + 1.0))
        gamma_l = float(np.dot(resid[lag:], resid[:-lag]) / n)
        omega += 2.0 * weight * gamma_l
    # Small-sample degrees-of-freedom adjustment n/(n-1) so maxlags=0 equals sample s^2 / n exactly
    var_mean = max(0.0, omega / (n - 1.0))
    se = math.sqrt(var_mean)
    t_stat = (mean / se) if se > 0.0 else float("nan")
    return {"n": n, "mean": mean, "se": se, "t_stat": t_stat, "maxlags": lags}


def daily_cohort_stats(df, col, maxlags):
    """Aggregates signal rows into equal-weight daily cohorts and computes Newey-West HAC stats."""
    sub = df[["date", col]].dropna()
    if sub.empty:
        return {"n_signals": 0, "n_days": 0, "signal_mean": float("nan"), "cohort_mean": float("nan"),
                "hit_rate": float("nan"), "t_hac": float("nan"), "t_naive": float("nan")}
    sig_vals = sub[col].to_numpy(dtype=float)
    t_naive = (
        float(sig_vals.mean() / (sig_vals.std(ddof=1) / math.sqrt(len(sig_vals))))
        if len(sig_vals) > 2 and sig_vals.std(ddof=1) > 0
        else float("nan")
    )
    daily = sub.groupby("date", sort=True)[col].mean()
    nw = newey_west_tstat(daily.to_numpy(dtype=float), maxlags=maxlags)
    return {
        "n_signals": int(len(sig_vals)),
        "n_days": int(nw["n"]),
        "signal_mean": float(sig_vals.mean()),
        "cohort_mean": float(nw["mean"]),
        "hit_rate": float((sig_vals > 0.0).mean()),
        "t_hac": float(nw["t_stat"]),
        "t_naive": t_naive,
    }


def evaluate_scan(scan, store, start, end, horizons=(1, 3, 5, 10)):
    """Computes aligned forward-horizon diagnostics on an in-memory `scan` dict."""
    spy_daily = store.daily("SPY")
    spy_closes = spy_daily["Close"]
    spy_dates = [d.date() for d in spy_closes.index]
    spy_idx = {d: i for i, d in enumerate(spy_dates)}

    rows = []
    uncond_all = {h: [] for h in horizons}
    non_signal_ctrl = {}

    for ticker, res in scan.items():
        daily = store.daily(ticker)
        splits = store.splits(ticker)
        closes = daily["Close"]
        dates = [d.date() for d in closes.index]
        idx = {d: i for i, d in enumerate(dates)}
        logret = np.log(closes / closes.shift(1))

        # Identify which trading days triggered a signal for this ticker in [start, end]
        signal_days_for_ticker = set()
        for dcs in res["decisions"]:
            d = pd.Timestamp(dcs["t"]).date()
            if start <= d <= end and d in idx:
                signal_days_for_ticker.add(d)

        # Unconditional and non-signal control close-to-close forward returns for this ticker
        ctrl_by_h = {h: [] for h in horizons}
        for i, d in enumerate(dates):
            if start <= d <= end:
                for h in horizons:
                    if i + h < len(closes):
                        cc_ret = float(closes.iloc[i + h] / closes.iloc[i] - 1.0)
                        uncond_all[h].append(cc_ret)
                        if d not in signal_days_for_ticker:
                            ctrl_by_h[h].append(cc_ret)
        non_signal_ctrl[ticker] = {
            h: (float(np.mean(ctrl_by_h[h])) if ctrl_by_h[h] else 0.0) for h in horizons
        }

        seen = set()
        for dcs in res["decisions"]:
            t = pd.Timestamp(dcs["t"])
            d = t.date()
            if not (start <= d <= end) or (ticker, d) in seen or d not in idx:
                continue
            seen.add((ticker, d))
            c = dcs["candidates"][0]
            i = idx[d]
            sign = 1.0 if c["side"] == "call" else -1.0
            factor = ob.split_factor(d, splits)
            entry_px = float(c["S"])
            same_day_close_raw = float(closes.iloc[i]) * factor
            row = {
                "ticker": ticker,
                "date": d,
                "side": c["side"],
                "iv": float(c["iv"]),
                "r0": sign * (same_day_close_raw / entry_px - 1.0),
            }
            i_spy = spy_idx.get(d)
            for h in horizons:
                if i + h < len(closes):
                    # Full h-session forward return from decision spot to Close[i + h]
                    row[f"r{h}"] = sign * (float(closes.iloc[i + h]) * factor / entry_px - 1.0)
                    # Timestamp-matched Close[i] -> Close[i + h] return for benchmark/control comparison
                    raw_cc = float(closes.iloc[i + h] / closes.iloc[i] - 1.0)
                    row[f"cc{h}"] = sign * raw_cc
                    row[f"ctrl_diff{h}"] = sign * (raw_cc - non_signal_ctrl[ticker][h])
                    if i_spy is not None and (i_spy + h) < len(spy_closes):
                        spy_cc = float(spy_closes.iloc[i_spy + h] / spy_closes.iloc[i_spy] - 1.0)
                        row[f"excess_spy{h}"] = sign * (raw_cc - spy_cc)
            fwd = logret.iloc[i + 1 : i + 11].dropna()
            row["rv10_fwd"] = float(fwd.std() * math.sqrt(252)) if len(fwd) >= 8 else None
            rows.append(row)

    df = pd.DataFrame(rows)
    out = {
        "window": [start.isoformat(), end.isoformat()],
        "n_signal_days": int(len(df)),
        "n_unique_dates": int(df["date"].nunique()) if not df.empty else 0,
        "n_calls": int((df["side"] == "call").sum()) if not df.empty else 0,
        "n_puts": int((df["side"] == "put").sum()) if not df.empty else 0,
        "intraday_r0": daily_cohort_stats(df, "r0", maxlags=0) if not df.empty else {},
        "horizons": {},
        "sides_r5": {},
        "volatility": {},
    }

    if not df.empty:
        for h in horizons:
            out["horizons"][str(h)] = {
                "raw_from_decision": daily_cohort_stats(df, f"r{h}", maxlags=h),
                "close_to_close": daily_cohort_stats(df, f"cc{h}", maxlags=h),
                "excess_vs_spy_cc": daily_cohort_stats(df, f"excess_spy{h}", maxlags=h)
                if f"excess_spy{h}" in df.columns
                else {},
                "vs_non_signal_ctrl_cc": daily_cohort_stats(df, f"ctrl_diff{h}", maxlags=h),
                "unconditional_mean_cc": float(np.mean(uncond_all[h])) if uncond_all[h] else float("nan"),
            }
        for side in ("call", "put"):
            sub_side = df[df["side"] == side]
            out["sides_r5"][side] = daily_cohort_stats(sub_side, "r5", maxlags=5)
        v = df.dropna(subset=["rv10_fwd", "iv"])
        if not v.empty:
            out["volatility"] = {
                "n": int(len(v)),
                "median_iv": float(v["iv"].median()),
                "median_rv10_fwd": float(v["rv10_fwd"].median()),
                "frac_rv_gt_iv": float((v["rv10_fwd"] > v["iv"]).mean()),
                "median_rv_iv_ratio": float(np.median(v["rv10_fwd"] / v["iv"])),
            }
    return df, out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scan", default=None, help="explicit path to scan_*.pkl (recommended over newest-file fallback)")
    p.add_argument("--start", default="2024-03-01")
    p.add_argument("--end", default="2025-06-30")
    p.add_argument("--data-start", default="2024-03-01")
    p.add_argument("--data-end", default="2026-11-13")
    p.add_argument("--json-out", default=None, help="optional path to write structured JSON diagnostics")
    args = p.parse_args(argv)

    if args.scan:
        path = args.scan
    else:
        scans = sorted(glob.glob(os.path.join(ob.CACHE_DIR, "_scans", "scan_*_hs030_*.pkl")), key=os.path.getmtime)
        if not scans:
            raise SystemExit("No cached scan found; run options_backtester.py first and pass --scan <path>.")
        path = scans[-1]
        print(f"[WARN] --scan not specified; defaulting to newest scan by mtime: {path}")

    with open(path, "rb") as fh:
        scan = pickle.load(fh)
    store = ob.DataStore(dt.date.fromisoformat(args.data_start), dt.date.fromisoformat(args.data_end))
    start, end = dt.date.fromisoformat(args.start), dt.date.fromisoformat(args.end)
    horizons = (1, 3, 5, 10)
    _, summary = evaluate_scan(scan, store, start, end, horizons=horizons)
    summary["scan_path"] = os.path.abspath(path)

    print(
        f"scan: {os.path.basename(path)} | window {start} -> {end} | "
        f"{summary['n_signal_days']} signal-ticker days across {summary['n_unique_dates']} unique dates "
        f"({summary['n_calls']} calls / {summary['n_puts']} puts)"
    )
    if summary.get("intraday_r0"):
        r0 = summary["intraday_r0"]
        print(
            f"   0d (decision->same close): sig mean {r0['signal_mean']*100:+6.2f}% | "
            f"daily cohort {r0['cohort_mean']*100:+6.2f}% | hit {r0['hit_rate']*100:5.1f}% | t_HAC {r0['t_hac']:+5.2f}"
        )

    print("\n1) Direction (aligned forward horizons; daily-cohort Newey-West HAC t-stats)")
    print("   h   | decision->Close[i+h] (t_HAC) | hit%  | Close[i]->Close[i+h] vs SPY (t_HAC) | vs non-sig ctrl (t_HAC)")
    for h in horizons:
        hrec = summary["horizons"].get(str(h), {})
        raw = hrec.get("raw_from_decision", {})
        ex_spy = hrec.get("excess_vs_spy_cc", {})
        ctrl = hrec.get("vs_non_signal_ctrl_cc", {})
        print(
            f"   {h:>2}d | {raw.get('cohort_mean', float('nan'))*100:+6.2f}% ({raw.get('t_hac', float('nan')):+5.2f})          "
            f"| {raw.get('hit_rate', float('nan'))*100:5.1f}% "
            f"| {ex_spy.get('cohort_mean', float('nan'))*100:+6.2f}% ({ex_spy.get('t_hac', float('nan')):+5.2f})              "
            f"| {ctrl.get('cohort_mean', float('nan'))*100:+6.2f}% ({ctrl.get('t_hac', float('nan')):+5.2f})"
        )
    for side in ("call", "put"):
        srec = summary["sides_r5"].get(side, {})
        if srec.get("n_signals", 0):
            print(
                f"   5d {side:<4}: signal mean {srec['signal_mean']*100:+.2f}%, daily cohort {srec['cohort_mean']*100:+.2f}% "
                f"(t_HAC {srec['t_hac']:+.2f}, naive t {srec['t_naive']:+.2f}), hit {srec['hit_rate']*100:.1f}%, "
                f"n={srec['n_signals']} ({srec['n_days']} dates)"
            )

    v = summary.get("volatility", {})
    if v:
        print("\n2) Volatility input check (entry IV vs subsequent 10-session realized vol)")
        print(
            f"   n={v['n']} | median IV {v['median_iv']*100:.1f}% | median forward RV {v['median_rv10_fwd']*100:.1f}% | "
            f"forward RV > IV in {v['frac_rv_gt_iv']*100:.1f}% of signals | median RV/IV {v['median_rv_iv_ratio']:.2f}"
        )
        print(
            "   [Caveat: RV_fwd > IV tests the volatility-forecast input only; it does NOT establish positive "
            "long-option expectancy after bid-ask spreads, theta decay, and path-dependent exit rules.]"
        )

    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
