"""
Trade journal & execution-quality report (read-only).

Answers three questions from trading_snapshots.db before any strategy tuning:
  1. Funnel:     BUY signals -> orders submitted -> filled / cancelled, per day and per ticker.
  2. Fill rate:  how often entry limit orders fill, and (when recorded) how far the limit sat from the ask.
  3. Expectancy: win rate vs break-even win rate, average win/loss, profit factor, by exit reason.

Usage:
    python trade_journal_report.py                       # default DB, last 30 days
    python trade_journal_report.py --db path/to.db --days 60
    python trade_journal_report.py --json                # machine-readable output
"""
import argparse
import contextlib
import datetime
import json
import os
import sqlite3
import sys

FILLED_STATUSES = ("FILLED", "PARTIALLY_FILLED", "CLOSED")
UNFILLED_STATUSES = ("CANCELED", "CANCELLED", "EXPIRED", "REJECTED", "CANCELED_ON_RECONCILE", "UNCONFIRMED_TIMEOUT")


def _connect_readonly(db_path):
    uri = "file:" + os.path.abspath(db_path).replace("\\", "/") + "?mode=ro"
    return sqlite3.connect(uri, uri=True, timeout=15.0)


def _columns(conn, table):
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def break_even_win_rate(avg_win_pct, avg_loss_pct):
    """Win rate at which expectancy is zero: loss / (loss + win). Inputs are positive magnitudes."""
    if avg_win_pct is None or avg_loss_pct is None or (avg_win_pct + avg_loss_pct) <= 0:
        return None
    return avg_loss_pct / (avg_win_pct + avg_loss_pct)


def expectancy_stats(pnl_pcts, pnl_dollars=None):
    """Computes win rate, average win/loss, profit factor and break-even win rate from closed-trade returns (in %)."""
    values = [float(v) for v in pnl_pcts if v is not None]
    n = len(values)
    if n == 0:
        return {"n": 0}
    wins = [v for v in values if v > 0]
    losses = [-v for v in values if v <= 0]
    avg_win = sum(wins) / len(wins) if wins else 0.0
    avg_loss = sum(losses) / len(losses) if losses else 0.0
    gross_win = sum(wins)
    gross_loss = sum(losses)
    stats = {
        "n": n,
        "win_rate": len(wins) / n,
        "avg_win_pct": avg_win,
        "avg_loss_pct": avg_loss,
        "expectancy_pct": sum(values) / n,
        "profit_factor": (gross_win / gross_loss) if gross_loss > 0 else None,
        "break_even_win_rate": break_even_win_rate(avg_win, avg_loss) if wins and losses else None,
    }
    if pnl_dollars is not None:
        dollars = [float(v) for v in pnl_dollars if v is not None]
        stats["total_pnl_dollars"] = sum(dollars)
    return stats


def build_report(db_path, days):
    cutoff = (datetime.datetime.now() - datetime.timedelta(days=days)).strftime("%Y-%m-%d %H:%M:%S")
    report = {"db": db_path, "days": days, "generated_at": datetime.datetime.now().isoformat(timespec="seconds")}
    with contextlib.closing(_connect_readonly(db_path)) as conn:
        trade_cols = _columns(conn, "trades")

        # 1. Funnel per day
        signals_by_day = dict(conn.execute(
            "SELECT substr(timestamp,1,10), COUNT(*) FROM evaluations "
            "WHERE signal_result='BUY' AND timestamp >= ? GROUP BY 1", (cutoff,)
        ).fetchall())
        rows = conn.execute(
            "SELECT substr(signal_timestamp,1,10) AS d, status, COUNT(*) FROM trades "
            "WHERE signal_timestamp >= ? GROUP BY d, status", (cutoff,)
        ).fetchall()
        funnel = {}
        for day, status, count in rows:
            entry = funnel.setdefault(day, {"buy_signals": signals_by_day.get(day), "submitted": 0, "filled": 0, "unfilled": 0, "other": 0})
            entry["submitted"] += count
            status_u = (status or "").upper()
            if status_u in FILLED_STATUSES:
                entry["filled"] += count
            elif status_u in UNFILLED_STATUSES:
                entry["unfilled"] += count
            else:
                entry["other"] += count
        for day, n in signals_by_day.items():
            funnel.setdefault(day, {"buy_signals": n, "submitted": 0, "filled": 0, "unfilled": 0, "other": 0})
        report["funnel_by_day"] = dict(sorted(funnel.items()))

        # 2. Fill rate per ticker (+ entry quote context when recorded)
        extra = [c for c in ("entry_bid", "entry_ask", "limit_price", "max_walk_price", "final_limit_price") if c in trade_cols]
        select_extra = (", " + ", ".join(extra)) if extra else ""
        trade_rows = conn.execute(
            f"SELECT ticker, status, signal_price, fill_price{select_extra} FROM trades WHERE signal_timestamp >= ?",
            (cutoff,)
        ).fetchall()
        per_ticker = {}
        limit_gap_filled, limit_gap_unfilled = [], []
        for row in trade_rows:
            ticker, status = row[0], (row[1] or "").upper()
            rec = dict(zip(extra, row[4:]))
            t = per_ticker.setdefault(ticker, {"submitted": 0, "filled": 0})
            t["submitted"] += 1
            filled = status in FILLED_STATUSES
            if filled:
                t["filled"] += 1
            ask = rec.get("entry_ask")
            final_limit = rec.get("final_limit_price") or rec.get("limit_price")
            if ask and final_limit and ask > 0:
                gap = (ask - final_limit) / ask
                (limit_gap_filled if filled else limit_gap_unfilled).append(gap)
        for t in per_ticker.values():
            t["fill_rate"] = t["filled"] / t["submitted"] if t["submitted"] else None

        # Distinct contract-days: the bot re-submits the same contract after each timeout, which
        # inflates "submitted". A contract-day counts as filled if any of its orders filled.
        attempts = conn.execute(
            "SELECT substr(signal_timestamp,1,10), option_symbol, "
            "MAX(CASE WHEN UPPER(status) IN ('FILLED','PARTIALLY_FILLED','CLOSED') THEN 1 ELSE 0 END), COUNT(*) "
            "FROM trades WHERE signal_timestamp >= ? GROUP BY 1, 2", (cutoff,)
        ).fetchall()
        n_cd = len(attempts)
        n_cd_filled = sum(a[2] for a in attempts)
        resubmits = [a[3] for a in attempts]
        report["fill_rate_contract_days"] = {
            "contract_days": n_cd,
            "filled": n_cd_filled,
            "fill_rate": (n_cd_filled / n_cd) if n_cd else None,
            "avg_orders_per_contract_day": (sum(resubmits) / n_cd) if n_cd else None,
            "max_orders_per_contract_day": max(resubmits) if resubmits else None,
        }
        report["fill_rate_by_ticker"] = dict(sorted(per_ticker.items(), key=lambda kv: -kv[1]["submitted"]))
        total_sub = sum(t["submitted"] for t in per_ticker.values())
        total_fill = sum(t["filled"] for t in per_ticker.values())
        report["fill_rate_overall"] = {"submitted": total_sub, "filled": total_fill,
                                       "fill_rate": (total_fill / total_sub) if total_sub else None}
        if limit_gap_filled or limit_gap_unfilled:
            avg = lambda xs: (sum(xs) / len(xs)) if xs else None
            report["final_limit_below_ask_pct"] = {"filled_avg": avg(limit_gap_filled), "unfilled_avg": avg(limit_gap_unfilled)}
        else:
            report["final_limit_below_ask_pct"] = "not recorded yet (entry_bid/entry_ask/final_limit_price columns are new)"

        # 3. Expectancy on closed trades
        all_closed = conn.execute(
            "SELECT exit_reason, realized_pnl_pct, realized_pnl, option_symbol, fill_price, exit_price, "
            "exit_slippage_pct, fill_timestamp, exit_timestamp FROM trades "
            "WHERE status='CLOSED' AND realized_pnl_pct IS NOT NULL AND COALESCE(exit_timestamp, signal_timestamp) >= ?",
            (cutoff,)
        ).fetchall()
        # Startup reconciliation closes ledger rows with a placeholder 0% P&L; they are bookkeeping, not trades.
        closed = [r for r in all_closed if not (r[0] or "").lower().startswith("reconciled")]
        report["excluded_reconciled_rows"] = len(all_closed) - len(closed)
        report["closed_trades"] = [
            {"symbol": r[3], "entry": r[4], "exit": r[5], "pnl_pct": r[1], "pnl": r[2], "exit_slippage_pct": r[6],
             "filled_at": r[7], "exited_at": r[8], "reason": (r[0] or "")[:90]}
            for r in closed
        ]
        report["expectancy_overall"] = expectancy_stats([r[1] for r in closed], [r[2] for r in closed])
        by_reason = {}
        for reason, pct, dollars, *_ in closed:
            key = (reason or "UNKNOWN").split("(")[0].strip()[:60]
            by_reason.setdefault(key, {"pcts": [], "dollars": []})
            by_reason[key]["pcts"].append(pct)
            by_reason[key]["dollars"].append(dollars)
        report["expectancy_by_exit_reason"] = {
            k: expectancy_stats(v["pcts"], v["dollars"]) for k, v in sorted(by_reason.items(), key=lambda kv: -len(kv[1]["pcts"]))
        }
        n_closed = report["expectancy_overall"].get("n", 0)
        report["kelly_ready"] = n_closed >= 100
        report["kelly_note"] = (
            f"{n_closed} closed trades; need >= 100 before estimating Kelly inputs from live data."
        )

        # 4. Top veto reasons (evaluations are pruned to ~7 days by the bot)
        vetoes = conn.execute(
            "SELECT veto_reason FROM evaluations WHERE signal_result='VETO' AND timestamp >= ?", (cutoff,)
        ).fetchall()
        veto_counts = {}
        for (reason,) in vetoes:
            key = (reason or "").split("(")[0].strip()[:80]
            veto_counts[key] = veto_counts.get(key, 0) + 1
        report["top_veto_reasons"] = dict(sorted(veto_counts.items(), key=lambda kv: -kv[1])[:15])
    return report


def _fmt_pct(x):
    return "n/a" if x is None else f"{x*100:.1f}%"


def print_report(r):
    print(f"Trade journal report  |  db={r['db']}  |  last {r['days']} days  |  {r['generated_at']}")
    print("\n1) Funnel by day (BUY signals -> submitted -> filled / unfilled / other)")
    for day, f in r["funnel_by_day"].items():
        sig = "-" if f["buy_signals"] is None else f["buy_signals"]
        print(f"   {day}: signals={sig:>6}  submitted={f['submitted']:>4}  filled={f['filled']:>3}  unfilled={f['unfilled']:>4}  other={f['other']:>3}")
    o = r["fill_rate_overall"]
    print(f"\n2) Entry fill rate: {o['filled']}/{o['submitted']} = {_fmt_pct(o['fill_rate'])}")
    cd = r["fill_rate_contract_days"]
    if cd["contract_days"]:
        print(f"   Distinct contract-days: {cd['filled']}/{cd['contract_days']} = {_fmt_pct(cd['fill_rate'])} "
              f"(avg {cd['avg_orders_per_contract_day']:.1f} orders per contract-day, max {cd['max_orders_per_contract_day']})")
    for ticker, t in r["fill_rate_by_ticker"].items():
        print(f"   {ticker:<6} {t['filled']:>3}/{t['submitted']:<4} {_fmt_pct(t['fill_rate'])}")
    gap = r["final_limit_below_ask_pct"]
    if isinstance(gap, dict):
        print(f"   Final limit below ask: filled avg {_fmt_pct(gap['filled_avg'])}, unfilled avg {_fmt_pct(gap['unfilled_avg'])}")
    else:
        print(f"   Final limit below ask: {gap}")
    e = r["expectancy_overall"]
    print("\n3) Closed-trade expectancy")
    if e.get("n"):
        print(f"   n={e['n']}  win rate={_fmt_pct(e['win_rate'])}  break-even win rate={_fmt_pct(e['break_even_win_rate'])}")
        print(f"   avg win={e['avg_win_pct']:.1f}%  avg loss={e['avg_loss_pct']:.1f}%  expectancy/trade={e['expectancy_pct']:.2f}%  "
              f"profit factor={'n/a' if e['profit_factor'] is None else round(e['profit_factor'], 2)}  total P&L=${e.get('total_pnl_dollars', 0):.2f}")
        for reason, s in r["expectancy_by_exit_reason"].items():
            print(f"   - {reason:<40} n={s['n']:>3} win={_fmt_pct(s.get('win_rate'))} exp={s.get('expectancy_pct', 0):.1f}%")
        print("   Closed trades:")
        for t in r["closed_trades"]:
            slip = "n/a" if t["exit_slippage_pct"] is None else f"{t['exit_slippage_pct']:+.1f}%"
            print(f"     {str(t['exited_at'])[:16]}  {t['symbol']:<22} entry={t['entry']} exit={t['exit']} "
                  f"pnl={t['pnl_pct']:+.1f}% slip={slip}  {t['reason'][:45]}")
    else:
        print("   no closed trades in window")
    print(f"   ({r['excluded_reconciled_rows']} 'Reconciled on startup' ledger rows excluded)")
    print(f"   {r['kelly_note']}")
    print("\n4) Top veto reasons")
    for reason, n in r["top_veto_reasons"].items():
        print(f"   {n:>7}  {reason}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "trading_snapshots.db"))
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if not os.path.exists(args.db):
        print(f"Database not found: {args.db}", file=sys.stderr)
        return 2
    report = build_report(args.db, args.days)
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print_report(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
