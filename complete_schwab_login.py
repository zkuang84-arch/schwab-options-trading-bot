import os
import sys
import json
import time
from dotenv import load_dotenv
from credential_paths import (
    atomic_write_schwab_token,
    build_locked_schwab_client,
    prepare_schwab_token_storage,
    resolve_schwab_token_path,
)

workspace_dir = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(workspace_dir, ".env"))

app_key = os.getenv("SCHWAB_APP_KEY")
app_secret = os.getenv("SCHWAB_APP_SECRET")
callback_url = os.getenv("SCHWAB_CALLBACK_URL", "https://127.0.0.1:8182/")
token_path = resolve_schwab_token_path(os.getenv("SCHWAB_TOKEN_PATH"), workspace_dir)
prepare_schwab_token_storage(token_path)

def complete_login(received_url):
    try:
        import schwab.auth as auth
        from schwab.auth import OAuth2Client, TOKEN_ENDPOINT, TokenMetadata
    except ImportError:
        print("ERROR: schwab-py is not installed.")
        sys.exit(1)

    print(f"Exchanging redirect URL for fresh Schwab token...")
    print(f"Token Path: {token_path}")
    
    oauth = OAuth2Client(app_key, redirect_uri=callback_url)
    
    try:
        import urllib.parse
        parsed = urllib.parse.urlparse(received_url.strip())
        qs = urllib.parse.parse_qs(parsed.query)
        state = qs.get("state", [None])[0]

        token = oauth.fetch_token(
            TOKEN_ENDPOINT,
            authorization_response=received_url.strip(),
            client_id=app_key,
            auth=(app_key, app_secret),
            state=state
        )
        
        # Write token to file atomically under cross-process lock
        def token_write_func(t, *args, **kwargs):
            atomic_write_schwab_token(token_path, t, *args, **kwargs)

        metadata_manager = TokenMetadata(token, int(time.time()), token_write_func)
        writer = metadata_manager.wrapped_token_write_func()
        writer(token)

        print("\nSUCCESS: Token written to", token_path)
        
        # Test connection
        print("Testing quote fetch with new token...")
        client = build_locked_schwab_client(token_path, app_key, app_secret)
        r = client.get_quote("SPY")
        if r.status_code == 200:
            print("HEALTH CHECK PASSED! SPY Quote fetched successfully.")
            print(f"SPY Last Price: ${r.json()['SPY']['quote']['lastPrice']}")
        else:
            print(f"WARNING: Token written, but test quote returned status {r.status_code}: {r.text}")

    except Exception as e:
        print(f"\nERROR exchanging token: {e}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python complete_schwab_login.py <redirected_url>")
        sys.exit(1)
    
    received_url = sys.argv[1]
    complete_login(received_url)
