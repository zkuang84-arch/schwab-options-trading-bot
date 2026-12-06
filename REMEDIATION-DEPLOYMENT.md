# Trading Bot Remediation Changes

**Prepared:** October 13, 2026 (Updated: October 14, 2026)  
**Status:** Committed to `main`; pending VM deployment.

This document summarizes the current local patch for review and deployment. It does not certify live-account status or authorize live trading.

## Changes in this patch

- **Order safeguards (`execution.py`, `main.py`):** Pending-order lookups fail closed. PDT status is checked using the broker account response already fetched for order checks; an unavailable or malformed account response blocks new entries. `Executor.execute_trade` also records `last_veto_scope` (`"contract"` vs. `"portfolio"`) so the multi-strike scanner continues evaluating remaining candidate strikes when a single contract is rejected (e.g., `gamma > 0.50`, duplicate contract, or single-order cost/exposure), while immediately stopping the scan on portfolio-, ticker-, or PDT-level vetoes.
- **Exit handling (`main.py`, `exit_manager.py`):** Stop-loss and profit-target decisions use the option bid as the liquidation reference. Wide spreads no longer prevent exit evaluation. Momentum reversals and trailing stops are urgent exit types (`URGENT_EXIT_TYPES`) and start at the bid rather than midpoint. On a 30-second urgent exit timeout, `_monitor_exit_telemetry_impl` queries the latest cached option bid—walking the limit down if the live bid dropped, or escalating directly to a market order (`limit_price=None`) if the order already rested at or below the current bid. `EXIT_ORDER_SUBMITTED` webhooks now accurately report `"bid limit"` vs. `"mid limit"` and compute estimated PnL from the submitted target exit price.
- **Trailing profit protection (`exit_manager.py`, `logger.py`):** After a 15% gain the stop ratchets to breakeven; after a 25% gain it trails the peak bid by 10%. Peak bids are persisted in SQLite (`position_exit_state`) so the trail survives a bot restart and stale state is removed when positions close.
- **Feed health & startup resilience (`main.py`):** The watchdog checks option-refresh and quote freshness per ticker rather than allowing one current ticker to mask stale data for another. Evaluation rate is measured over time. Option refresh failures are logged, startup and periodic 24-hour database maintenance (`prune_evaluations`) are guarded with `try/except` and synchronize `last_db_prune` (preventing a duplicate prune on startup), startup pre-warming records `last_successful_options_refresh[ticker]`, and `heartbeat()` waits one 60-second cycle before its first evaluation to avoid false-positive `HEALTH_DEGRADED` alerts at $t=0$.
- **Options scanning & watchlist pruning (`main.py`, `data_fetcher.py`, `signal_generator.py`):** Removed illiquid Tier-3 small-caps (`UMAC`, `QBTS`, `ONDS`, `OKLO`) from `TICKERS_TO_WATCH` in favor of liquid large-cap/index options (`SPY`, `QQQ`, `AAPL`, `NVDA`, `MSFT`, `AMZN`, `META`, `TSLA`, `AMD`, `MU`, `INTC`), and capped `TICKER_SPREAD_LIMITS` at `8%–12%` max (down from `20%–35%`). The scanner considers up to five executable calls with estimated delta from 0.40 to 0.70, ranked by volume/open interest, relative spread, and distance from ATM, with `NaN` volume/open-interest sanitization across all providers.
- **Delayed-feed guard, Alpaca options fallback, intraday trend confirmation, & outlier-resistant RV (`data_fetcher.py`, `strategy.py`, `signal_generator.py`, `main.py`):**
  - Integrated Alpaca's `OptionHistoricalDataClient` (`login_alpaca`, `_fetch_options_from_alpaca`, `get_options_chain`) as an automatic non-expiring API fallback right behind Schwab and ahead of delayed `yfinance` (`Robinhood -> Schwab -> Alpaca -> yfinance`), with put-call parity spot-price inference for cold-start Bjerksund-Stensland IV solving.
  - Option chain cache entries record their provider source (`robinhood`, `schwab`, `alpaca`, `yfinance`), and `SignalGenerator` blocks live/paper `BUY` entries when running on delayed `yfinance` fallback chains (`BLOCK_DELAYED_YFINANCE_ENTRIES=True`).
  - `DataFetcher.update_technicals_cache` winsorizes daily log returns at $\pm 2.5\sigma$ and takes `min(10d_vol, 20d_vol)` so single-day historical jumps do not inflate `realized_vol` after volatility cools.
  - Added 20-day SMA and intraday session Open trend confirmation (`S >= sma_20` and `S >= today_open * 0.998`), tightened `MACD_MIN_VETO` to `0.0` (blocking negative MACD histograms) and `RSI` bounds to `[45.0, 70.0]`, and extended post-stop-loss re-entry lockouts to 6 hours (`STOP_LOSS_COOLDOWN_SECONDS=21600.0`).
- **Pricing (`pricing_models.py`):** Default fair value now averages the American proxy, 200-step CRR binomial estimate, and Merton jump-diffusion estimate. The Merton inputs remain fixed assumptions, not calibrated parameters.
- **Database and logs (`logger.py`):** Composite query indexes were added (`idx_evaluations_timestamp_ticker`, `idx_trades_status_symbol`), legacy single-column indexes (`idx_evaluations_timestamp`, `idx_trades_status`) are dropped on init, old evaluation records are pruned after seven days, and the database is vacuumed when more than 10,000 records are removed. File logging retains up to 30 rotated backups. Per-evaluation timing was lowered from `INFO` to `DEBUG` level.
- **Backtesting (`backtester.py`):** The simulator uses the shared `ExitManager` rules and reports validated trade metrics. Its option execution prices are still theoretical prices with a synthetic percentage spread; this is not a replay of historical option quotes.
- **Tests (`test_overhaul.py`):** Added coverage for fail-closed PDT checks, per-symbol health, trailing stops, the pricing ensemble, scanner behavior (`NaN` liquidity sanitization and contract vs. portfolio veto continuation), urgent exit bid/market escalation, Alpaca options fallback behind Schwab, delayed `yfinance` entry blocking, short-term/intraday trend and MACD/RSI vetoes, winsorized realized volatility, database state/indexes, and backtest metrics.

## Files to sync

Sync these files from the local working tree to the VM bot checkout (`/home/ubuntu/ai-investment-bot`):

```text
backtester.py
data_fetcher.py
execution.py
exit_manager.py
logger.py
main.py
pricing_models.py
signal_generator.py
strategy.py
```

`test_overhaul.py` is for validation and need not be installed on the VM to run the bot. `.env.example` is a reference template; update the VM's existing `.env` manually rather than replacing it, so existing credentials and settings are preserved.

## VM configuration

Add or update these values in the bot's actual `.env`:

```dotenv
MAX_POSITIONS_PER_TICKER=1
RSI_MIN_VETO=45.0
RSI_MAX_VETO=70.0
MACD_MIN_VETO=0.0
BLOCK_DELAYED_YFINANCE_ENTRIES=True
INTRADAY_TREND_VETO_ENABLED=True
STOP_LOSS_COOLDOWN_SECONDS=21600.0
OPTIONS_REFRESH_INTERVAL_SECONDS=15.0
TRAILING_BREAKEVEN_TRIGGER_PCT=0.15
TRAILING_ACTIVATION_PCT=0.25
TRAILING_STOP_PCT=0.10
```

Keep `.env`, Alpaca credentials, Schwab credentials, and `schwab_token.json` private. Do not commit or include them in a code sync.

## Deployment and verification checklist

1. **Review local diff and line endings:**
   Review the local diff (`git diff`) and ensure the intended patch is complete. Because Windows working copies may introduce `CRLF` line endings, ensure files transferred to the Linux VM preserve Unix `LF` line endings (or normalize on the VM after transfer).

2. **Check VM disk space before startup `VACUUM`:**
   On the VM, verify sufficient free disk space before deploying. On startup, `prune_evaluations(7, True)` deletes evaluations older than 7 days and runs SQLite `VACUUM` if `> 10,000` rows are removed, which requires up to **2x the database file size** in temporary free space:

   ```bash
   df -h /home/ubuntu/ai-investment-bot /tmp
   ```

3. **Stop the service before backing up or syncing files:**
   Stop `ai-investment-bot.service` first so SQLite is not mid-transaction during backup and running background tasks do not lazy-import partially synced `.py` files:

   ```bash
   sudo systemctl stop ai-investment-bot.service
   ```

4. **Back up current VM code, configuration, and SQLite database:**
   Create a timestamped backup directory on the VM (and optionally use `sqlite3 .backup` for extra safety):

   ```bash
   cd /home/ubuntu/ai-investment-bot
   mkdir -p backups/$(date +%Y%m%d_%H%M%S)
   cp -p backtester.py data_fetcher.py execution.py exit_manager.py logger.py main.py pricing_models.py signal_generator.py strategy.py .env trading_snapshots.db backups/$(date +%Y%m%d_%H%M%S)/
   ```

5. **Sync runtime files and update `.env`:**
   Sync the nine runtime files listed above to `/home/ubuntu/ai-investment-bot/`. Append or update the new `.env` keys in `/home/ubuntu/ai-investment-bot/.env` without replacing existing secrets.

6. **Verify Schwab token & API resilience before starting the service:**
   Renew and install `schwab_token.json` separately if required. Run the resilience check on the VM to confirm OAuth token validity before removing any backup token:

   ```bash
   /home/ubuntu/ai-investment-bot/venv/bin/python /home/ubuntu/ai-investment-bot/check_resilience.py
   ```

7. **Start the service:**

   ```bash
   sudo systemctl start ai-investment-bot.service
   ```

8. **Verify startup, reconciliation, and feed health:**
   Inspect service status and startup logs on the VM:

   ```bash
   sudo systemctl status ai-investment-bot.service --no-pager
   sudo journalctl -u ai-investment-bot.service -n 100 --no-pager
   ```

   Then run the automated health dashboard from your local machine:

   ```bash
   python verify_bot.py
   ```

   - Confirm `service_active` is running, `[RECONCILIATION COMPLETE]` and startup DB maintenance succeeded, and `[POLLER] Refreshed options cache` logs are appearing.
   - Verify that after the initial 60-second heartbeat window, the watchdog logs `[HEALTH WATCHDOG] Healthy: True`.

9. **Monitor paper trading:**
   Keep the bot in paper trading while evaluating quote freshness, actual fills, exit behavior, slippage, completed-trade metrics, and errors. Do not treat a fixed observation period or passing unit tests as proof of profitability.

## Rollback procedure

If startup fails (e.g., reconciliation error, SQLite `VACUUM` failure, or unexpected runtime exception) or post-deployment verification indicates regressions, roll back immediately:

```bash
sudo systemctl stop ai-investment-bot.service
cd /home/ubuntu/ai-investment-bot
# Replace <BACKUP_DIR> with the backup folder created in Step 4:
cp -p backups/<BACKUP_DIR>/*.py backups/<BACKUP_DIR>/.env backups/<BACKUP_DIR>/trading_snapshots.db ./
sudo systemctl start ai-investment-bot.service
sudo systemctl status ai-investment-bot.service --no-pager
```

> **Why database restoration matters on rollback:** The new `logger.py` drops legacy single-column indexes (`idx_evaluations_timestamp`, `idx_trades_status`), creates `position_exit_state`, and prunes evaluation rows older than 7 days on startup. Restoring `trading_snapshots.db` from the Step 4 backup restores the exact pre-deployment schema and historical evaluation rows.

## Validation performed locally

The `test_overhaul` and `test_sourcing` unit test suites passed together: **80 tests, OK**. Editor diagnostics reported no errors, and `git diff --check` passed.

## Intentionally unchanged / known limitations

- **Directional Call + Put entry strategy:** The bot trades **Calls** during uptrends (`S >= 20-day SMA`) and **Puts** during short-term downtrends (`S < 20-day SMA` when `ENABLE_PUT_TRADING=True`); multi-leg spreads/hedges are not used.
- **Schwab `invalid_grant` circuit breaker:** When `schwab_token.json`'s 7-day OAuth refresh token expires, `DataFetcher` immediately pauses Schwab polling and routes directly to Alpaca (`OptionHistoricalDataClient`) with zero retries until `schwab_token.json` is updated on disk (auto-reloaded via `mtime` detection).
- **15 DTE time-decay exit:** The time-decay exit remains at **15 DTE**, as requested.
- **Synthetic backtest execution:** Backtest spreads and option prices are synthetic; historical executable option NBBO data is not modeled.
- **Uncalibrated jump-diffusion inputs:** Fair-value ensemble assumptions, especially the Merton jump parameters (`m=0`, `v=0.15`, `lam=0.2`), have not been empirically calibrated.
- **PDT entry guard scope:** The PDT check is an entry guard based on Alpaca-reported account fields. It is not a guarantee against restrictions, and the previously cited equity was from the paper account, not proof of live-account equity or PDT status.
- **Deployment requirement:** None of these local changes take effect on the VM until they are reviewed, synced, configured, and restarted.
