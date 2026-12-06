#!/usr/bin/env bash
# Renew the Charles Schwab API token from macOS.
#
# Usage (from Terminal -- run it yourself, not through an AI agent):
#     bash "<path to>/AI Investment/renew_schwab_token.sh"
#
# First run: creates a Mac-only Python environment OUTSIDE Google Drive
# (default: ~/.venvs/ai-investment) and installs schwab-py into it.
# Later runs: just launches login_schwab.py with that environment.
#
# Options:
#     --full      also install everything in requirements.txt (needed to run the bot on the Mac)
#     --rebuild   delete and recreate the Mac environment
#
# The project's "venv" folder is a Windows environment and cannot be used on macOS.
# The token is written to the shared Google Drive folder, so the Windows PC picks it up too.

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${AI_INVESTMENT_VENV:-$HOME/.venvs/ai-investment}"
# Keep in sync with the Windows venv so both machines read/write the same token format.
CORE_PACKAGES=("schwab-py==1.5.1" "python-dotenv==1.2.2")

FULL=0
REBUILD=0
for arg in "$@"; do
    case "$arg" in
        --full) FULL=1 ;;
        --rebuild) REBUILD=1 ;;
        -h|--help) sed -n '2,17p' "$0"; exit 0 ;;
        *) echo "Unknown option: $arg" >&2; exit 2 ;;
    esac
done

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "This script is for macOS. On Windows, run renew_schwab_token.bat instead." >&2
    exit 1
fi

find_python() {
    # Prefer explicitly versioned / Homebrew / python.org interpreters before the
    # Apple stub at /usr/bin/python3 (which is 3.9 -- too old for schwab-py).
    local candidates=(
        python3.13 python3.12 python3.11 python3.10 python3.14
        /opt/homebrew/bin/python3 /usr/local/bin/python3
        /Library/Frameworks/Python.framework/Versions/Current/bin/python3
        python3
    )
    local c
    for c in "${candidates[@]}"; do
        if command -v "$c" >/dev/null 2>&1; then
            if "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
                command -v "$c"
                return 0
            fi
        fi
    done
    return 1
}

if [[ "$REBUILD" -eq 1 && -d "$VENV_DIR" ]]; then
    echo "Removing existing Mac environment at $VENV_DIR ..."
    rm -rf "$VENV_DIR"
fi

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    echo "First-time setup: creating Mac Python environment at $VENV_DIR"
    if ! PYTHON_BIN="$(find_python)"; then
        echo
        echo "ERROR: Python 3.10 or newer was not found on this Mac."
        echo "Install it from https://www.python.org/downloads/macos/  (or: brew install python)"
        echo "then run this script again."
        exit 1
    fi
    echo "Using $PYTHON_BIN ($("$PYTHON_BIN" --version 2>&1))"
    mkdir -p "$(dirname "$VENV_DIR")"
    "$PYTHON_BIN" -m venv "$VENV_DIR"
    "$VENV_DIR/bin/python" -m pip install --quiet --upgrade pip
    echo "Installing ${CORE_PACKAGES[*]} ..."
    "$VENV_DIR/bin/python" -m pip install --quiet "${CORE_PACKAGES[@]}"
fi

if [[ "$FULL" -eq 1 ]]; then
    echo "Installing full bot requirements from requirements.txt ..."
    "$VENV_DIR/bin/python" -m pip install --quiet -r "$PROJECT_DIR/requirements.txt" "${CORE_PACKAGES[@]}"
fi

# Sanity check before starting the login (fails fast instead of mid-login).
if ! "$VENV_DIR/bin/python" -c 'import schwab, dotenv' >/dev/null 2>&1; then
    echo "Mac environment is missing packages; repairing ..."
    "$VENV_DIR/bin/python" -m pip install --quiet "${CORE_PACKAGES[@]}"
fi

exec "$VENV_DIR/bin/python" "$PROJECT_DIR/login_schwab.py"
