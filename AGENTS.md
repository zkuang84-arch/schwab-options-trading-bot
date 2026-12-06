# Agent rules for the AI Investment project

## Schwab API token renewal

- **Never run the Schwab login yourself** (`login_schwab.py`, `complete_schwab_login.py`, or any
  OAuth code exchange), and never ask the user to paste the Schwab redirect URL into chat.
  Schwab's authorization code expires about 30 seconds after the redirect, so any agent round-trip
  makes the login fail and causes a repeat-the-login loop.
- Instead, tell the user to run the launcher **in their own terminal**:
  - macOS: `bash renew_schwab_token.sh` (creates a Mac environment in `~/.venvs/ai-investment` on first run)
  - Windows: `renew_schwab_token.bat` (uses the project `venv`)
- Do **not** write custom/stdlib OAuth fallbacks or alternative login flows. If `schwab` or `dotenv`
  fails to import, the wrong Python interpreter is being used -- fix the environment, not the code.
- The token file (`schwab_token.json`, set via `SCHWAB_TOKEN_PATH` in `.env`) lives in this shared
  Google Drive folder and is used by both machines. Never print or paste its contents.
- After the user reports success, you may verify with `check_resilience.py`.

## Python environments

- `venv/` is a **Windows** virtual environment (`venv\Scripts\python.exe`). It cannot run on macOS.
- On macOS use `~/.venvs/ai-investment/bin/python` (created by `renew_schwab_token.sh`; add
  `--full` to install all of `requirements.txt`). Never create a virtual environment inside this
  Google Drive folder.

## Known environment issue (Windows PC)

- Avast Web Shield HTTPS scanning breaks Python TLS (`CERTIFICATE_VERIFY_FAILED: unable to get local
  issuer certificate`). The fix is an Avast exception for the host, not disabling verification.
  Never use `verify=False` or otherwise turn off certificate checks.
