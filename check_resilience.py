import os
import sys
import logging
from dotenv import load_dotenv
from credential_paths import (
    build_locked_schwab_client,
    prepare_schwab_token_storage,
    resolve_schwab_token_path,
    schwab_token_file_lock,
)

# Setup logging to console and a resilience log file
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("resilience.log", encoding="utf-8")
    ]
)
logger = logging.getLogger("ResilienceCheck")

# Load environment
workspace_dir = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(workspace_dir, ".env"))

def check_schwab_token():
    app_key = os.getenv("SCHWAB_APP_KEY")
    app_secret = os.getenv("SCHWAB_APP_SECRET")
    token_path = resolve_schwab_token_path(os.getenv("SCHWAB_TOKEN_PATH"), workspace_dir)
    prepare_schwab_token_storage(token_path)
        
    logger.info(f"Checking Schwab Token Health at: {token_path}")
    
    if not os.path.exists(token_path):
        logger.error(f"CRITICAL: Schwab token file not found at {token_path}! The bot cannot start or pull data.")
        return False
        
    try:
        from schwab import auth
    except ImportError:
        logger.error("CRITICAL: schwab-py is not installed in the current environment.")
        return False
        
    try:
        # Serialize cross-process access/refresh against the running bot via schwab_token_file_lock
        with schwab_token_file_lock(token_path, timeout=20.0):
            client = build_locked_schwab_client(token_path, app_key, app_secret)
            r = client.get_quote("SPY")
        if r.status_code == 200:
            logger.info("SUCCESS: Schwab token is healthy. Test quote fetched successfully.")
            return True
        else:
            logger.error(f"CRITICAL: Schwab API returned error status {r.status_code} on test quote: {r.text}")
            return False
    except Exception as e:
        logger.error(f"CRITICAL: Schwab token verification failed with error: {e}")
        return False

def check_alpaca_stream():
    # Verify Alpaca credentials are set and valid
    api_key = os.getenv("ALPACA_API_KEY")
    api_secret = os.getenv("ALPACA_SECRET_KEY")
    base_url = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")
    
    if not api_key or api_key == "YOUR_KEY":
        logger.warning("WARNING: Alpaca credentials are not configured. Running in DRY-RUN mode.")
        return True
        
    try:
        from alpaca.trading.client import TradingClient
        client = TradingClient(api_key, api_secret, paper=True, url_override=base_url)
        account = client.get_account()
        logger.info(f"SUCCESS: Alpaca account is active. Account status: {account.status}")
        return True
    except Exception as e:
        logger.error(f"CRITICAL: Failed to connect to Alpaca API: {e}")
        return False

def main():
    logger.info("=" * 60)
    logger.info("Starting Autonomous Trading Bot Resilience & Health Check")
    logger.info("=" * 60)
    
    schwab_ok = check_schwab_token()
    alpaca_ok = check_alpaca_stream()
    
    if not schwab_ok or not alpaca_ok:
        logger.error("HEALTH CHECK FAILED! One or more critical credentials/connections are down.")
        sys.exit(1)
        
    logger.info("HEALTH CHECK PASSED! All systems are operational.")
    sys.exit(0)

if __name__ == "__main__":
    main()
