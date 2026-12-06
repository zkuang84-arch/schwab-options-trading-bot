# Algorithmic Options Trading & Quantitative Pricing Bot

![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![Financial Engineering](https://img.shields.io/badge/Quantitative-Black--Scholes-emerald.svg)
![Broker Execution](https://img.shields.io/badge/Execution-Alpaca%20Markets-yellow.svg)
![Market Data](https://img.shields.io/badge/Data-Charles%20Schwab%20%7C%20Yahoo-red.svg)
![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)

An end-to-end, production-ready quantitative options trading and risk management system built in Python. The system interfaces with the **Charles Schwab API** (`schwab-py`) and **Yahoo Finance** for real-time and historical options market data, combined with automated execution via the **Alpaca Trading API** (`alpaca-py`). It features advanced financial engineering modules including **Ensemble Black-Scholes / Binomial Tree / Merton Jump-Diffusion option pricing**, **analytical Greeks calculations**, **Realized Volatility edge verification**, **Half-Kelly Criterion position sizing with options buying power constraints**, **dynamic limit order walking**, and **crash-resilient broker state reconciliation**.

---

## 🏛️ System Architecture

```mermaid
sequenceDiagram
    autonumber
    participant Schwab as Charles Schwab & Yahoo API
    participant DF as Data Fetcher (Cached)
    participant PM as Pricing Models (Ensemble & Greeks)
    participant SG as Signal Generator & Strategy
    participant EE as Execution Engine (Alpaca)
    participant EM as Exit Manager
    participant DB as SQLite State & Logger

    loop Real-Time Market Cycle
        DF->>Schwab: Fetch Live Quotes & Option Chains
        Schwab-->>DF: Option Prices, Implied Volatility, Bid/Ask
        DF->>PM: Compute Theoretical RV Fair Value & Greeks (Delta, Gamma, Theta)
        PM-->>SG: Pass Greek Profiles & Realized Volatility Discount
        SG->>SG: Check Macro Weather, VIX Panic, Quiver Signals & Technicals
        alt Valid Trade Signal & Edge Verified
            SG->>EE: Request Position Sizing (Half-Kelly + Options Buying Power)
            EE->>EE: Check Single-Ticker Position Caps & Available Margin
            EE->>EE: Place Limit Order at Midpoint & Dynamically Walk Limit
            EE->>DB: Log Trade Execution & Save Real-Time Greeks
        end
        EM->>EE: Poll Open Positions from Broker State
        EM->>EM: Evaluate Take-Profit (+50%), Stop-Loss (-30%), DTE (<=15) & Regime Shifts
        alt Exit Threshold Reached
            EM->>EE: Transmit Sell Order with Idempotent Pre-flight Cancel Check
            EM->>DB: Record Position Exit & Realized PnL
        end
    end
```

---

## 🛠️ Key Features & Engineering Highlights

* **Automated Order Execution & Routing via Alpaca Markets**:
  * Real-time live and paper trading via `alpaca-py`.
  * Idempotent order tracking via `client_order_id` to prevent duplicate submissions on network blips.
  * **Dynamic Order Walking**: Steps limit orders towards prevailing ask within strict statistical discount boundaries (`fair_value * 0.98`), eliminating cancel loops without overpaying.
  * **Options Buying Power Pre-flight Checks**: Sizing strictly bounded by `min(portfolio_value, options_buying_power)`.
  * **Single-Ticker Concentration Limits**: Enforces `MAX_POSITIONS_PER_TICKER = 1` to prevent multi-strike laddering disasters.
* **Hybrid Market Data & Multi-Tier Caching**:
  * Multi-tenor options chain caching indexed by `(ticker, expiration_date)` with on-demand tenor resolution.
  * 15-minute TTL caching for macro indicators (`^N225`, `^FTSE`, `^VIX`) and 1-hour caching for Quiver Congressional trades.
  * Schwab OAuth2 client with exponential backoff and automatic token refresh.
* **Quantitative Signal Generation & True Statistical Edge**:
  * Options pricing evaluated against 20-day historical Realized Volatility (RV) to guarantee true statistical edge.
  * Intraday fractional time resolution for 0-DTE options, eliminating false expiration day vetoes.
* **Broker State Reconciliation & Concurrency Control**:
  * Startup reconciliation: sweeps stale unfilled limit orders, marks ghost positions as closed, and registers untracked positions.
  * In-memory exit locks (`_exit_in_progress`) to eliminate duplicate exit task races.
* **Structured SQLite Telemetry & Audit Trail**:
  * Persistent tracking of evaluations and orders in `trading_snapshots.db` including contract quantities (`qty`), execution latencies, fill Greeks, and realized PnL.

---

## 📁 Repository Structure

```
.
├── main.py                     # Main operational event loop, websocket streaming, & telemetry
├── data_fetcher.py             # Schwab & Yahoo market data handler with multi-tier caching
├── pricing_models.py           # Ensemble pricing (Black-Scholes, Binomial, Merton), Greeks, & IV
├── signal_generator.py         # Statistical edge verification & multi-factor trade filters
├── strategy.py                 # Expiration normalization & multi-source strategy router
├── execution.py                # Alpaca order execution, Kelly sizing, buying power, & order walking
├── exit_manager.py             # Deterministic position monitoring & multi-condition exit rules
├── logger.py                   # Structured logging, webhook dispatcher, & SQLite trade ledger
├── check_resilience.py         # System resilience check & API health telemetry
├── backtester.py               # Historical strategy simulation & parameter analysis
├── login_schwab.py             # Interactive OAuth2 login & token generation tool
├── complete_schwab_login.py    # Manual redirect URL token exchange helper
├── requirements.txt            # Python dependencies manifest
├── .env.example                # Template for environment configuration & API credentials
└── README.md                   # System documentation
```

---

## 🚀 Quick Start Guide

### 1. Prerequisites

* **Python 3.10+** installed.
* An active **Charles Schwab Developer Account** with an App Key, App Secret, and Callback URL configured.

### 2. Installation

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/YOUR_USERNAME/schwab-algorithmic-options-trading.git
   cd schwab-algorithmic-options-trading
   ```

2. **Set Up Virtual Environment**:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

### 3. Environment Configuration

Copy `.env.example` to `.env` and fill in your Schwab API credentials:

```bash
cp .env.example .env
```

Edit `.env` with your preferred text editor:
```ini
# Charles Schwab API Credentials
SCHWAB_APP_KEY=your_schwab_app_key
SCHWAB_APP_SECRET=your_schwab_app_secret
SCHWAB_CALLBACK_URL=https://127.0.0.1:8182/
SCHWAB_TOKEN_PATH=schwab_token.json

# Strategy & Risk Parameters
KELLY_WIN_RATE=0.55
KELLY_AVG_WIN=1.2
KELLY_AVG_LOSS=1.0
KELLY_MAX_CAP=0.03
MAX_OPEN_POSITIONS=5
MAX_POSITIONS_PER_TICKER=1
MAX_DAILY_LOSS_PCT=0.03
MAX_TICKER_EXPOSURE_PCT=0.15
MAX_OPTIONS_AGE_SECONDS=30.0
OPTION_TARGET_DAYS=45
TAKE_PROFIT_PCT=0.40
STOP_LOSS_PCT=-0.25
MIN_DAYS_TO_EXPIRY=15
RISK_FREE_RATE=0.04
```

> [!IMPORTANT]
> **Expectancy & Profitability Notice**: The Kelly defaults (`KELLY_WIN_RATE=0.55`, `KELLY_AVG_WIN=1.2`) and pricing thresholds in the configuration are baseline assumptions for position sizing math, **not** empirical evidence of positive expectancy. Unit tests verify execution plumbing, risk guards, and order lifecycle safety. True algorithmic profitability requires realistic live-streamed options bid/ask spreads, fill slippage modeling, and statistical out-of-sample edge validation.

---

## 🔑 Authentication Flow

Run the included authentication script to authenticate with Charles Schwab:

```bash
python login_schwab.py
```

* **Automated Flow**: Opens a browser window for login and saves `schwab_token.json` automatically.
* **Manual Flow**: Follow the printed authorization URL, log in to Schwab, and paste the redirected URL into the terminal.

To verify token health and system connectivity:
```bash
python check_resilience.py
```

---

## 📈 Running the System

### 1. Run Strategy Backtester
Simulate strategy performance against historical option dataset snapshots:
```bash
python backtester.py
```

### 2. Launch Main Operational Loop
Execute the main trading system in paper or live mode:
```bash
python main.py
```

---

## 🛡️ Security & Privacy Notice

* **No Hardcoded Credentials**: All API credentials, access tokens, and environment parameters are externalized using `python-dotenv`.
* **Git Exclusions**: Secret tokens (`schwab_token.json`), `.env` files, local database snapshots (`*.db`), and raw execution log files (`*.log`) are explicitly excluded from source control via `.gitignore`.

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for more information.
