#!/usr/bin/env python
"""
run_experiments.py - structured strategy experiments on top of options_backtester.py.

Protocol (to avoid fitting noise):
  * Tune ONLY on the in-sample window (default 2024-03-01 .. 2025-06-30).
  * Pick candidates by in-sample results at the realistic 3% half-spread.
  * Run the out-of-sample window (2025-07-01 .. end) once, for the chosen candidates plus the baseline.

Usage:
    python run_experiments.py --phase is --group dte20          # in-sample grid, 20-DTE options
    python run_experiments.py --phase is --group dte45          # needs the 45-DTE data download
    python run_experiments.py --phase oos --configs D_time,A_base
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "backtest_results")
IS_WINDOW = ("2024-03-01", "2025-06-30")
OOS_WINDOW = ("2025-07-01", None)

# Exit profiles. "off" values keep ExitManager's validation happy while never triggering.
TRAIL_OFF = {"TRAILING_BREAKEVEN_TRIGGER_PCT": "0.97", "TRAILING_ACTIVATION_PCT": "0.98", "TRAILING_STOP_PCT": "0.5"}
EXITS = {
    "A_base": {},                                                     # live: +30% / -20%, trailing on
    "B_wide": {"TAKE_PROFIT_PCT": "0.50", "STOP_LOSS_PCT": "-0.35", "TRAILING_BREAKEVEN_TRIGGER_PCT": "0.25",
               "TRAILING_ACTIVATION_PCT": "0.40", "TRAILING_STOP_PCT": "0.15"},
    "C_vwide": {"TAKE_PROFIT_PCT": "1.00", "STOP_LOSS_PCT": "-0.50", **TRAIL_OFF},
    "D_time": {"TAKE_PROFIT_PCT": "10", "STOP_LOSS_PCT": "-0.99", "MAX_ADVERSE_DELTA_DRIFT": "5", **TRAIL_OFF},
}
GROUPS = {
    # name: (base overrides that change the signal scan, list of exit profiles)
    "dte20": ({}, list(EXITS)),
    "dte20_short": ({"MIN_DAYS_TO_EXPIRY": "14"}, ["A_base", "D_time"]),
    "dte45": ({"OPTION_TARGET_DAYS": "45", "MIN_DAYS_TO_EXPIRY": "21"}, list(EXITS)),
}


def configs_for(group):
    base, exits = GROUPS[group]
    out = {}
    for exit_name in exits:
        for entry in ("ask", "mid"):
            name = f"{group}_{exit_name}_{entry}"
            out[name] = {"settings": {**base, **EXITS[exit_name]}, "entry": entry}
    return out


def run_one(name, cfg, window, half_spread, phase, workers):
    out = f"exp_{phase}_{name}_hs{int(half_spread * 1000):03d}"
    cmd = [sys.executable, "-u", os.path.join(HERE, "options_backtester.py"), "--out", out,
           "--half-spread", str(half_spread), "--entry-price", cfg["entry"], "--workers", str(workers),
           "--eval-start", window[0]]
    if window[1]:
        cmd += ["--eval-end", window[1]]
    for k, v in cfg["settings"].items():
        cmd += ["--set", f"{k}={v}"]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    summary_path = os.path.join(RESULTS, out, "summary.json")
    if proc.returncode != 0 or not os.path.exists(summary_path):
        print(f"  {name}: FAILED\n{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}")
        return None
    with open(summary_path, encoding="utf-8") as fh:
        s = json.load(fh)
    t = s["trades"]
    row = {"config": name, "entry": cfg["entry"], "half_spread": half_spread, "trades": t.get("n", 0),
           "return": s["total_return"], "max_dd": s["max_drawdown"], "win_rate": t.get("win_rate"),
           "be_win_rate": t.get("break_even_win_rate"), "expectancy_pct": t.get("expectancy_pct"),
           "ci_low": (s.get("bootstrap_trade_return_pct") or {}).get("ci95", [None, None])[0],
           "ci_high": (s.get("bootstrap_trade_return_pct") or {}).get("ci95", [None, None])[1],
           "avg_days_held": t.get("avg_days_held"), "spy": s["spy_buy_hold_return"], "dir": out,
           "seconds": round(time.time() - t0)}
    print(f"  {name:<34} trades {row['trades']:>4}  return {row['return']*100:7.1f}%  maxDD {row['max_dd']*100:6.1f}%  "
          f"exp {row['expectancy_pct'] if row['expectancy_pct'] is None else round(row['expectancy_pct'], 2):>6}%  "
          f"hold {row['avg_days_held'] if row['avg_days_held'] is None else round(row['avg_days_held'], 1)}d  ({row['seconds']}s)")
    return row


def write_table(rows, path, title):
    fmt = lambda x, pct=True: "n/a" if x is None else (f"{x*100:.1f}%" if pct else f"{x:.2f}")
    lines = [f"# {title}", "", "| config | entry | trades | return | max DD | win / BE | expectancy | 95% CI | hold (d) | SPY |",
             "|---|---|---:|---:|---:|---|---:|---|---:|---:|"]
    for r in sorted(rows, key=lambda r: -(r["return"] if r["return"] is not None else -9)):
        lines.append(f"| {r['config']} | {r['entry']} | {r['trades']} | {fmt(r['return'])} | {fmt(r['max_dd'])} | "
                     f"{fmt(r['win_rate'])} / {fmt(r['be_win_rate'])} | {fmt(r['expectancy_pct'], False)}% | "
                     f"{fmt(r['ci_low'], False)}% to {fmt(r['ci_high'], False)}% | {fmt(r['avg_days_held'], False)} | {fmt(r['spy'])} |")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"table: {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase", choices=("is", "oos"), required=True)
    p.add_argument("--group", default="dte20", help=f"one of {', '.join(GROUPS)} (in-sample)")
    p.add_argument("--configs", default="", help="comma-separated config names (default: whole group)")
    p.add_argument("--half-spread", type=float, default=0.03)
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()

    all_cfgs = {}
    for g in GROUPS:
        all_cfgs.update(configs_for(g))
    if args.configs:
        selected = {c: all_cfgs[c] for c in args.configs.split(",")}
    else:
        selected = configs_for(args.group)
    window = IS_WINDOW if args.phase == "is" else OOS_WINDOW
    print(f"{args.phase.upper()} window {window[0]} -> {window[1] or 'end'} | half-spread {args.half_spread*100:.0f}% | {len(selected)} configs")
    rows = [r for r in (run_one(n, c, window, args.half_spread, args.phase, args.workers) for n, c in selected.items()) if r]
    tag = args.group if not args.configs else "selected"
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, f"experiments_{args.phase}_{tag}_hs{int(args.half_spread*1000):03d}.json"), "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2)
    write_table(rows, os.path.join(RESULTS, f"experiments_{args.phase}_{tag}_hs{int(args.half_spread*1000):03d}.md"),
                f"{args.phase.upper()} experiments ({tag}), half-spread {args.half_spread*100:.0f}%, window {window[0]} to {window[1] or 'end'}")


if __name__ == "__main__":
    main()
