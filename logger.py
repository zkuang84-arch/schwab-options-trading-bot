import sqlite3
import datetime
import os
import logging
import logging.handlers
import sys
import threading
import urllib.request
import json


def setup_logging():
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        root_logger.setLevel(logging.INFO)
        formatter = logging.Formatter('[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s')

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)

        try:
            workspace_dir = os.path.dirname(os.path.abspath(__file__))
            log_file = os.path.join(workspace_dir, "trading_bot.log")
            file_handler = logging.handlers.RotatingFileHandler(
                log_file, maxBytes=10*1024*1024, backupCount=30, encoding='utf-8'
            )
            file_handler.setFormatter(formatter)
            root_logger.addHandler(file_handler)
        except Exception:
            pass

def get_logger(name):
    setup_logging()
    return logging.getLogger(name)


class TradeLogger:
    def __init__(self, db_file="trading_snapshots.db"):
        self.db_file = db_file
        self._init_db()

    def _init_db(self):
        """Initialize the SQLite database and create the evaluations and trades tables if they don't exist."""
        with sqlite3.connect(self.db_file, timeout=15.0) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS evaluations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT,
                    ticker TEXT,
                    option_symbol TEXT,
                    market_price REAL,
                    fair_value REAL,
                    delta REAL,
                    theta REAL,
                    signal_result TEXT,
                    veto_reason TEXT
                )
            ''')
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS trades (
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
                    latency_ms INTEGER,
                    qty INTEGER DEFAULT 1
                )
            ''')
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS position_exit_state (
                    option_symbol TEXT PRIMARY KEY,
                    peak_bid REAL NOT NULL,
                    updated_at TEXT NOT NULL
                )
            ''')
            # Check and add exit and quantity columns if they don't exist yet
            existing_cols = [col[1] for col in cursor.execute("PRAGMA table_info(trades)").fetchall()]
            new_cols = {
                "qty": "INTEGER DEFAULT 1",
                "exit_order_id": "TEXT",
                "exit_timestamp": "TEXT",
                "exit_price": "REAL",
                "exit_reason": "TEXT",
                "realized_pnl": "REAL",
                "realized_pnl_pct": "REAL",
                "exit_slippage": "REAL",
                "exit_slippage_pct": "REAL",
                # Entry execution context (diagnoses fill quality / resubmission behaviour)
                "entry_bid": "REAL",
                "entry_ask": "REAL",
                "limit_price": "REAL",
                "max_walk_price": "REAL",
                "final_limit_price": "REAL",
                "options_source": "TEXT",
                "option_type": "TEXT",
                # Per-trade exit plan frozen at entry (later .env edits do not change open trades)
                "plan_take_profit_pct": "REAL",
                "plan_stop_loss_pct": "REAL",
                "plan_breakeven_trigger_pct": "REAL",
                "plan_trailing_activation_pct": "REAL",
                "plan_trailing_stop_pct": "REAL",
                "plan_min_days_to_expiry": "INTEGER",
                "planned_risk_dollars": "REAL"
            }
            for col_name, col_type in new_cols.items():
                if col_name not in existing_cols:
                    try:
                        cursor.execute(f"ALTER TABLE trades ADD COLUMN {col_name} {col_type}")
                    except sqlite3.OperationalError:
                        pass
            # Add performance indexes
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_evaluations_ticker ON evaluations(ticker)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_trades_symbol ON trades(option_symbol)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_evaluations_timestamp_ticker ON evaluations(timestamp, ticker)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_trades_status_symbol ON trades(status, option_symbol)')
            cursor.execute('DROP INDEX IF EXISTS idx_evaluations_timestamp')
            cursor.execute('DROP INDEX IF EXISTS idx_trades_status')

            conn.commit()

    def prune_evaluations(self, days_to_keep=7, vacuum=False):
        """
        Prunes old evaluation snapshots to prevent uncontrolled SQLite database growth.
        Keeps evaluations from the last `days_to_keep` days.
        """
        cutoff = (datetime.datetime.now() - datetime.timedelta(days=days_to_keep)).strftime("%Y-%m-%d %H:%M:%S")
        try:
            with sqlite3.connect(self.db_file, timeout=15.0) as conn:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM evaluations WHERE timestamp < ?", (cutoff,))
                deleted = cursor.rowcount
                conn.commit()
                if deleted > 0:
                    logging.getLogger("TradeLogger").info(
                        f"[DB MAINTENANCE] Pruned {deleted} evaluation records older than {days_to_keep} days."
                    )
                if vacuum and deleted > 10000:
                    cursor.execute("VACUUM")
                    logging.getLogger("TradeLogger").info("[DB MAINTENANCE] Database VACUUM complete.")
            return deleted
        except Exception as e:
            logging.getLogger("TradeLogger").error(f"[DB MAINTENANCE] Error pruning evaluations: {e}")
            raise

    def get_exit_peak_bid(self, option_symbol):
        with sqlite3.connect(self.db_file, timeout=15.0) as conn:
            row = conn.execute(
                "SELECT peak_bid FROM position_exit_state WHERE option_symbol = ?",
                (option_symbol,)
            ).fetchone()
        return float(row[0]) if row else None

    def save_exit_peak_bid(self, option_symbol, peak_bid):
        with sqlite3.connect(self.db_file, timeout=15.0) as conn:
            conn.execute(
                """
                INSERT INTO position_exit_state (option_symbol, peak_bid, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(option_symbol) DO UPDATE SET
                    peak_bid = MAX(position_exit_state.peak_bid, excluded.peak_bid),
                    updated_at = excluded.updated_at
                """,
                (option_symbol, float(peak_bid), datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
            )

    def delete_exit_peak_bid(self, option_symbol):
        with sqlite3.connect(self.db_file, timeout=15.0) as conn:
            conn.execute(
                "DELETE FROM position_exit_state WHERE option_symbol = ?",
                (option_symbol,)
            )

    def clear_exit_peak_bids(self):
        with sqlite3.connect(self.db_file, timeout=15.0) as conn:
            conn.execute("DELETE FROM position_exit_state")

    def log_evaluation(self, ticker, option_symbol, market_price, fair_value, delta, theta, signal_result, veto_reason=""):
        """
        Logs a single evaluation to the SQLite database.
        """
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Convert nones/infs to standard floats or None for SQLite
        try:
            m_price = float(market_price) if market_price is not None else None
            f_val = float(fair_value) if fair_value is not None else None
            d_val = float(delta) if delta is not None else None
            t_val = float(theta) if theta is not None else None
        except ValueError:
            m_price, f_val, d_val, t_val = None, None, None, None

        with sqlite3.connect(self.db_file, timeout=15.0) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO evaluations (
                    timestamp, ticker, option_symbol, market_price,
                    fair_value, delta, theta, signal_result, veto_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (timestamp, ticker, option_symbol, m_price, f_val, d_val, t_val, signal_result, veto_reason))
            conn.commit()

    # Columns that callers may set through log_trade_submitted(extra=...) / update_trade_fields()
    TRADE_EXTRA_COLUMNS = frozenset({
        "entry_bid", "entry_ask", "limit_price", "max_walk_price", "final_limit_price", "options_source", "option_type",
        "plan_take_profit_pct", "plan_stop_loss_pct", "plan_breakeven_trigger_pct", "plan_trailing_activation_pct",
        "plan_trailing_stop_pct", "plan_min_days_to_expiry", "planned_risk_dollars",
    })
    PLAN_COLUMNS = (
        "plan_take_profit_pct", "plan_stop_loss_pct", "plan_breakeven_trigger_pct",
        "plan_trailing_activation_pct", "plan_trailing_stop_pct", "plan_min_days_to_expiry",
    )

    def update_trade_fields(self, order_id, **fields):
        """Updates whitelisted extra columns on a trade row. Unknown keys are ignored."""
        clean = {k: v for k, v in fields.items() if k in self.TRADE_EXTRA_COLUMNS}
        if not clean:
            return
        assignments = ", ".join(f"{k} = ?" for k in clean)
        with sqlite3.connect(self.db_file, timeout=15.0) as conn:
            conn.execute(f"UPDATE trades SET {assignments} WHERE order_id = ?", (*clean.values(), str(order_id)))
            conn.commit()

    def get_trade_plan(self, option_symbol):
        """Returns the exit plan frozen at entry for the latest open trade on this contract, or None."""
        cols = ", ".join(self.PLAN_COLUMNS)
        with sqlite3.connect(self.db_file, timeout=15.0) as conn:
            row = conn.execute(
                f"SELECT {cols} FROM trades WHERE option_symbol = ? AND status IN ('FILLED', 'PARTIALLY_FILLED') "
                f"ORDER BY fill_timestamp DESC LIMIT 1",
                (option_symbol,)
            ).fetchone()
        if not row or all(v is None for v in row):
            return None
        names = ("take_profit_pct", "stop_loss_pct", "trailing_breakeven_trigger_pct",
                 "trailing_activation_pct", "trailing_stop_pct", "min_days_to_expiry")
        return {name: value for name, value in zip(names, row) if value is not None}

    def get_committed_risk_since(self, since_timestamp):
        """
        Sum of planned (stressed) risk for entries submitted since `since_timestamp` (local 'YYYY-mm-dd HH:MM:SS')
        that are filled, closed or still working. Every placed entry counts its full planned risk, win or lose.
        """
        with sqlite3.connect(self.db_file, timeout=15.0) as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(planned_risk_dollars), 0) FROM trades WHERE signal_timestamp >= ? "
                "AND status IN ('SENT', 'FILLED', 'PARTIALLY_FILLED', 'CLOSED')",
                (since_timestamp,)
            ).fetchone()
        return float(row[0] or 0.0)

    def log_trade_submitted(self, order_id, ticker, symbol, signal_price, signal_ivr, signal_delta, signal_theta, qty=1, extra=None):
        """
        Logs a trade order submission (status='SENT').
        """
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        try:
            s_price = float(signal_price) if signal_price is not None else None
            s_ivr = float(signal_ivr) if signal_ivr is not None else None
            s_delta = float(signal_delta) if signal_delta is not None else None
            s_theta = float(signal_theta) if signal_theta is not None else None
            q_val = int(qty) if qty is not None else 1
        except (ValueError, TypeError):
            s_price, s_ivr, s_delta, s_theta, q_val = None, None, None, None, 1

        with sqlite3.connect(self.db_file, timeout=15.0) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT OR REPLACE INTO trades (
                    order_id, ticker, option_symbol, status, signal_timestamp,
                    signal_price, signal_ivr, signal_delta, signal_theta, qty
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (str(order_id), ticker, symbol, 'SENT', timestamp, s_price, s_ivr, s_delta, s_theta, q_val))
            conn.commit()
        if extra:
            self.update_trade_fields(order_id, **extra)

    def log_trade_filled(self, order_id, fill_price, fill_timestamp, fill_delta, fill_theta, latency_ms, filled_qty=None):
        """
        Updates a trade record when the order has been successfully filled, optionally updating filled quantity.
        """
        try:
            f_price = float(fill_price) if fill_price is not None else None
            f_delta = float(fill_delta) if fill_delta is not None else None
            f_theta = float(fill_theta) if fill_theta is not None else None
            lat = int(latency_ms) if latency_ms is not None else None
            f_ts = str(fill_timestamp) if (fill_timestamp is not None and "mock" not in str(type(fill_timestamp)).lower()) else datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            q_val = int(filled_qty) if (filled_qty is not None and "mock" not in str(type(filled_qty)).lower()) else None
        except (ValueError, TypeError):
            f_price, f_delta, f_theta, lat, q_val = None, None, None, None, None
            f_ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with sqlite3.connect(self.db_file, timeout=15.0) as conn:
            cursor = conn.cursor()
            if q_val is not None:
                cursor.execute('''
                    UPDATE trades SET
                        status = 'FILLED',
                        fill_timestamp = ?,
                        fill_price = ?,
                        fill_delta = ?,
                        fill_theta = ?,
                        latency_ms = ?,
                        qty = ?
                    WHERE order_id = ?
                ''', (f_ts, f_price, f_delta, f_theta, lat, q_val, str(order_id)))
            else:
                cursor.execute('''
                    UPDATE trades SET
                        status = 'FILLED',
                        fill_timestamp = ?,
                        fill_price = ?,
                        fill_delta = ?,
                        fill_theta = ?,
                        latency_ms = ?
                    WHERE order_id = ?
                ''', (f_ts, f_price, f_delta, f_theta, lat, str(order_id)))
            conn.commit()

    def log_trade_status_update(self, order_id, status):
        """
        Updates trade status (e.g. to 'CANCELLED', 'REJECTED', 'TIMEOUT').
        """
        with sqlite3.connect(self.db_file, timeout=15.0) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                UPDATE trades SET status = ? WHERE order_id = ?
            ''', (status, str(order_id)))
            conn.commit()

    def log_trade_closed(self, option_symbol, exit_order_id, exit_price, exit_timestamp, exit_reason, realized_pnl, realized_pnl_pct, exit_slippage=None, exit_slippage_pct=None):
        """
        Updates trade record when an exit order has filled, setting status to 'CLOSED'
        and recording realized PnL, exit execution metrics, and exit slippage.
        """
        try:
            e_price = float(exit_price) if exit_price is not None else None
            pnl = float(realized_pnl) if realized_pnl is not None else None
            pnl_pct = float(realized_pnl_pct) if realized_pnl_pct is not None else None
            slip = float(exit_slippage) if exit_slippage is not None else None
            slip_pct = float(exit_slippage_pct) if exit_slippage_pct is not None else None
        except ValueError:
            e_price, pnl, pnl_pct, slip, slip_pct = None, None, None, None, None

        with sqlite3.connect(self.db_file, timeout=15.0) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                UPDATE trades SET
                    status = 'CLOSED',
                    exit_order_id = ?,
                    exit_timestamp = ?,
                    exit_price = ?,
                    exit_reason = ?,
                    realized_pnl = ?,
                    realized_pnl_pct = ?,
                    exit_slippage = ?,
                    exit_slippage_pct = ?
                WHERE rowid = (
                    SELECT rowid FROM trades
                    WHERE option_symbol = ? AND status IN ('FILLED', 'PARTIALLY_FILLED')
                    ORDER BY fill_timestamp DESC LIMIT 1
                )
            ''', (str(exit_order_id), exit_timestamp, e_price, exit_reason, pnl, pnl_pct, slip, slip_pct, option_symbol))
            conn.commit()


def _send_webhook_thread(url, payload):
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "TradingBot-Monitor"}
        )
        with urllib.request.urlopen(req, timeout=5.0) as response:
            response.read()
    except Exception as e:
        # Silently fail so that webhook issues don't impact trading operations
        pass


def push_webhook(event_type, message, status="INFO"):
    url = os.getenv("MONITORING_WEBHOOK_URL")
    if not url or not isinstance(url, str) or not url.strip():
        return

    url = url.strip()
    now_iso = datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")

    payload = {}
    if "discord.com" in url:
        # Color mapping for Discord embeds
        color_hex = 9807270  # default grey
        if status == "SUCCESS" or "FILL" in event_type:
            color_hex = 3066993  # green
        elif status == "ERROR" or "FAIL" in event_type:
            color_hex = 15158332  # red
        elif status == "WARNING" or "TIMEOUT" in event_type:
            color_hex = 15105570  # orange
        elif "STARTUP" in event_type:
            color_hex = 3447003  # blue

        payload = {
            "embeds": [{
                "title": f"🤖 Bot Event: {event_type}",
                "description": message,
                "color": color_hex,
                "fields": [
                    {"name": "Status", "value": status, "inline": True},
                    {"name": "Timestamp", "value": now_iso, "inline": True}
                ]
            }]
        }
    elif "slack.com" in url:
        emoji = "ℹ️"
        if status == "SUCCESS" or "FILL" in event_type:
            emoji = "✅"
        elif status == "ERROR" or "FAIL" in event_type:
            emoji = "🚨"
        elif status == "WARNING" or "TIMEOUT" in event_type:
            emoji = "⚠️"
        elif "STARTUP" in event_type:
            emoji = "🚀"

        payload = {
            "text": f"{emoji} *[{event_type}]* ({status})\n{message}\n_Time: {now_iso}_"
        }
    else:
        # Generic webhook JSON payload
        payload = {
            "event_type": event_type,
            "message": message,
            "status": status,
            "timestamp": now_iso
        }

    t = threading.Thread(target=_send_webhook_thread, args=(url, payload), daemon=True)
    t.start()
