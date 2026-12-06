"""
Scanner rules shared by the live bot (main.py on_quote) and the options backtester, so both pick the same
side (call/put) and the same candidate strikes from a chain.
"""
import math
import os

import pandas as pd


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def parse_delta_band(default=(0.40, 0.70)):
    """Parse optional `SCANNER_DELTA_BAND` (`\"lo,hi\"`), falling back to `default`."""
    raw = os.getenv("SCANNER_DELTA_BAND", "").strip()
    if not raw:
        return default
    try:
        parts = [float(p.strip()) for p in raw.split(",")]
        if (len(parts) == 2 and math.isfinite(parts[0]) and math.isfinite(parts[1])
                and 0.05 <= parts[0] < parts[1] <= 0.99):
            return (parts[0], parts[1])
    except ValueError:
        pass
    return default


def choose_option_side(stock_price, sma_20, today_open, puts_available, enable_puts=True,
                       sma_200=None, put_sma200_filter=False, sma_hysteresis_pct=0.01,
                       entry_mode="momentum", rsi_2=None):
    """
    Directional regime: in `momentum` mode (default), scan puts in short-term downtrends (price below
    the 20-day SMA and not rallying more than 0.2% above today's open) when puts are enabled and a put
    chain exists; otherwise calls. In `rsi2_pullback` mode, scan puts on bear-market dead-cat bounces
    (`S <= sma_200 * (1 + sma_hysteresis_pct)` and `rsi_2 > 90`) when puts are available; otherwise calls.
    """
    if str(entry_mode or "momentum").strip().lower() == "rsi2_pullback":
        if (enable_puts and puts_available and _is_number(stock_price)
                and _is_number(sma_200) and sma_200 > 0
                and stock_price <= sma_200 * (1.0 + float(sma_hysteresis_pct))
                and _is_number(rsi_2) and float(rsi_2) > 90.0):
            return "put"
        return "call"

    intraday_put_ok = (not _is_number(today_open)) or today_open <= 0 or stock_price <= today_open * 1.002
    put_regime_ok = True
    if put_sma200_filter and _is_number(sma_200) and sma_200 > 0 and _is_number(stock_price):
        put_regime_ok = stock_price <= sma_200 * (1.0 + float(sma_hysteresis_pct))
    if (enable_puts and _is_number(sma_20) and sma_20 > 0 and stock_price < sma_20
            and intraday_put_ok and put_regime_ok and puts_available):
        return "put"
    return "call"


def rank_option_candidates(chain_df, stock_price, days_to_expiry, option_type, risk_free_rate, realized_vol,
                           max_candidates=5, delta_band=(0.40, 0.70), logger=None, ticker="", dividend_yield=0.0):
    """
    Returns up to `max_candidates` executable chain rows in the target |delta| band, ranked by liquidity
    (volume + open interest), then tighter spread, then closeness to the money.
    Each item: {"row", "delta", "spread_pct", "liquidity", "strike_dist"}.
    """
    q_val = float(dividend_yield) if (_is_number(dividend_yield) and float(dividend_yield) >= 0.0) else 0.0
    time_to_expiry = max(1, days_to_expiry) / 365.0
    div_df = math.exp(-q_val * time_to_expiry) if q_val > 0.0 else 1.0
    candidates = []
    for _, row in chain_df.iterrows():
        try:
            strike = float(row["strike"])
            bid = float(row["bid"])
            ask = float(row["ask"])
            if not (math.isfinite(strike) and math.isfinite(bid) and math.isfinite(ask)):
                continue
            if strike <= 0.0 or bid < 0.02 or ask < bid or ask <= 0.0:
                continue
            sigma = row.get("impliedVolatility")
            if sigma is None or pd.isna(sigma) or not math.isfinite(float(sigma)) or float(sigma) <= 0.0:
                sigma = realized_vol
            sigma = float(sigma)
            d1 = (
                math.log(stock_price / strike)
                + (risk_free_rate - q_val + 0.5 * sigma ** 2) * time_to_expiry
            ) / (sigma * math.sqrt(time_to_expiry))
            if option_type == "put":
                estimated_delta = 0.5 * (1.0 - math.erf(d1 / math.sqrt(2.0))) * div_df
            else:
                estimated_delta = 0.5 * (1.0 + math.erf(d1 / math.sqrt(2.0))) * div_df
            if not delta_band[0] <= estimated_delta <= delta_band[1]:
                continue

            raw_vol = row.get("volume", 0)
            raw_oi = row.get("openInterest", 0)
            volume = float(raw_vol) if (raw_vol is not None and not pd.isna(raw_vol) and math.isfinite(float(raw_vol)) and float(raw_vol) > 0.0) else 0.0
            open_interest = float(raw_oi) if (raw_oi is not None and not pd.isna(raw_oi) and math.isfinite(float(raw_oi)) and float(raw_oi) > 0.0) else 0.0
            candidates.append({
                "row": row,
                "delta": estimated_delta,
                "spread_pct": (ask - bid) / ((ask + bid) / 2.0),
                "liquidity": volume + open_interest,
                "strike_dist": abs(strike - stock_price)
            })
        except (TypeError, ValueError, OverflowError) as exc:
            if logger is not None:
                logger.warning(f"[SCANNER] Skipping malformed option candidate for {ticker}: {exc}")

    return sorted(
        candidates,
        key=lambda candidate: (-candidate["liquidity"], candidate["spread_pct"], candidate["strike_dist"])
    )[:max_candidates]
