"""Charles Schwab API login helper (works on Windows and macOS).

Run this yourself in a terminal -- not through an AI agent. Schwab's
authorization code expires roughly 30 seconds after the redirect, so any
delay between logging in and pasting the redirect URL makes the login fail.

Easiest way to launch it:
    macOS:   bash renew_schwab_token.sh
    Windows: renew_schwab_token.bat
"""
import os
import sys

workspace_dir = os.path.dirname(os.path.abspath(__file__))
# Ensure the project directory is importable (credential_paths lives here).
sys.path.insert(0, workspace_dir)

from credential_paths import prepare_schwab_token_storage, resolve_schwab_token_path


def _fail_missing_packages(exc):
    print("ERROR: Required packages are not available in this Python environment.")
    print(f"       ({exc})")
    print(f"       Python in use: {sys.executable}")
    print()
    if sys.platform == "darwin":
        print("On macOS, run the Mac launcher instead (it sets everything up the first time):")
        print('    bash "' + os.path.join(workspace_dir, "renew_schwab_token.sh") + '"')
    elif os.name == "nt":
        print("On Windows, use the project's virtual environment:")
        print('    "' + os.path.join(workspace_dir, "renew_schwab_token.bat") + '"')
    else:
        print("Install the dependencies into a virtual environment: pip install schwab-py python-dotenv")
    sys.exit(1)


if sys.version_info < (3, 10):
    print(f"ERROR: Python 3.10+ is required (this is {sys.version.split()[0]} at {sys.executable}).")
    _fail_missing_packages("Python too old for schwab-py")

try:
    from dotenv import load_dotenv
    from schwab import auth
except ImportError as _exc:
    _fail_missing_packages(_exc)

# Load .env from the project folder regardless of the current working directory.
load_dotenv(os.path.join(workspace_dir, ".env"))


def main():
    print("=" * 60)
    print("         Charles Schwab API Login Helper Tool")
    print("=" * 60)

    app_key = os.getenv("SCHWAB_APP_KEY")
    app_secret = os.getenv("SCHWAB_APP_SECRET")
    callback_url = os.getenv("SCHWAB_CALLBACK_URL", "https://127.0.0.1:8182/")
    token_path = resolve_schwab_token_path(os.getenv("SCHWAB_TOKEN_PATH"), workspace_dir)
    prepare_schwab_token_storage(token_path)

    print(f"App Key:      {'Configured' if app_key else 'Missing'}")
    print(f"App Secret:   {'Configured' if app_secret else 'Missing'}")
    print(f"Callback URL: {callback_url}")
    print(f"Token Path:   {token_path}")
    print("-" * 60)

    if not app_key or not app_secret or "your_schwab" in app_key:
        print("ERROR: Schwab API credentials are not set or are placeholders in your .env file.")
        print("Please configure SCHWAB_APP_KEY and SCHWAB_APP_SECRET first.")
        sys.exit(1)

    print("Choose login method:")
    print("1. Manual Flow    - you copy the redirect URL from the browser and paste it here")
    print("2. Automatic Flow - opens the browser and captures the redirect itself (no pasting)")

    choice = input("Enter choice (1 or 2): ").strip()

    # Note: the existing token file is NOT deleted up front. schwab-py overwrites
    # it only after a successful login, so a failed attempt leaves it untouched.
    if choice == "2":
        print("\nStarting automatic flow...")
        print("Your browser will show a certificate warning for 127.0.0.1 after you log in.")
        print("  Chrome/Edge: click 'Advanced' -> 'Proceed to 127.0.0.1 (unsafe)'")
        print("  Safari:      click 'Show Details' -> 'visit this website'")
        print("This is expected: schwab-py is receiving the redirect on your own machine.")
        try:
            auth.client_from_login_flow(app_key, app_secret, callback_url, token_path)
            print("\nSUCCESS: Authentication complete! Token written to:", token_path)
        except Exception as e:
            print(f"\nERROR during automatic login: {e}")
            sys.exit(1)
    else:
        print("\nStarting manual flow...")
        print("Follow these steps:")
        print("1. Copy the authorization URL printed below and paste it into your browser.")
        print("2. Log in to Charles Schwab and select the accounts to link.")
        print("3. Click 'Authorize'. You will be redirected to your Callback URL.")
        print("4. The browser will say 'This site can't be reached' -- that's expected.")
        print("   Copy the ENTIRE URL from the address bar (starts with " + callback_url + ").")
        print("5. Paste it here IMMEDIATELY -- the code expires in about 30 seconds.")
        print("-" * 60)

        try:
            auth.client_from_manual_flow(app_key, app_secret, callback_url, token_path)
            print("\nSUCCESS: Authentication complete! Token written to:", token_path)
        except Exception as e:
            print(f"\nERROR during manual login: {e}")
            print("If the error mentions an invalid/expired code, just run this again and paste faster.")
            sys.exit(1)


if __name__ == "__main__":
    main()
