import os
import sys
import subprocess
import datetime
import urllib.request
import json

# Terminal colors
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
BOLD = "\033[1m"
RESET = "\033[0m"

def load_env():
    env_data = {}
    workspace_dir = os.path.dirname(os.path.abspath(__file__))
    env_path = os.path.join(workspace_dir, ".env")
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" in line:
                    k, v = line.split("=", 1)
                    val = v.strip()
                    # Strip surrounding quotes if present
                    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
                        val = val[1:-1]
                    env_data[k.strip()] = val
    # Process environment variables take precedence over .env file defaults
    for k, v in os.environ.items():
        env_data[k] = v
    return env_data

def run_ssh_command(ip, user, key_path, cmd):
    ssh_cmd = [
        "ssh",
        "-i", key_path,
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", "ConnectTimeout=5",
        f"{user}@{ip}",
        cmd
    ]
    try:
        res = subprocess.run(ssh_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=12)
        return res.returncode, res.stdout, res.stderr
    except subprocess.TimeoutExpired:
        return -999, "", "SSH request timed out after 12 seconds."
    except Exception as e:
        return -998, "", str(e)

def check_alpaca_orders(env):
    api_key = env.get("ALPACA_API_KEY")
    api_secret = env.get("ALPACA_SECRET_KEY")
    base_url = env.get("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")

    if not api_key or api_key == "YOUR_KEY" or "your_alpaca" in api_key:
        return "WARNING: Alpaca credentials not configured in local .env"

    url = f"{base_url}/v2/orders?status=all&limit=3&nested=true"
    req = urllib.request.Request(
        url,
        headers={
            "APCA-API-KEY-ID": api_key,
            "APCA-API-SECRET-KEY": api_secret
        }
    )
    try:
        with urllib.request.urlopen(req, timeout=5.0) as response:
            return json.loads(response.read().decode("utf-8"))
    except Exception as e:
        return f"ERROR: {e}"

def format_age(seconds):
    if seconds < 60:
        return f"{seconds}s"
    elif seconds < 3600:
        return f"{seconds // 60}m {seconds % 60}s"
    else:
        return f"{seconds // 3600}h {(seconds % 3600) // 60}m"

def main():
    env = load_env()

    # VM Settings (Read strictly from .env / environment variables)
    VM_IP = env.get("VM_IP")
    VM_USER = env.get("VM_USER", "ubuntu")
    VM_KEY_PATH = env.get("VM_KEY_PATH")

    print("=" * 70)
    print(f"{BOLD}                Trading Bot Health Verification Dashboard{RESET}")
    print("=" * 70)

    if not VM_IP or not VM_KEY_PATH:
        print(f"\n[{RED}CONFIGURATION ERROR{RESET}] Missing required VM connection parameters:")
        if not VM_IP:
            print(f"  {YELLOW}-{RESET} VM_IP is not set. Please define VM_IP in your .env or environment.")
        if not VM_KEY_PATH:
            print(f"  {YELLOW}-{RESET} VM_KEY_PATH is not set. Please define VM_KEY_PATH in your .env or environment.")
        print(f"\n{BOLD}Required configuration in .env:{RESET}")
        print("  VM_IP=<your_oracle_cloud_ip>")
        print("  VM_USER=ubuntu")
        print("  VM_KEY_PATH=<path_to_ssh_private_key>")
        sys.exit(1)

    if not os.path.exists(VM_KEY_PATH):
        print(f"\n[{RED}CONFIGURATION ERROR{RESET}] SSH private key file not found at path:")
        print(f"  {VM_KEY_PATH}")
        print("Please verify VM_KEY_PATH in your .env or environment.")
        sys.exit(1)
    elif not os.path.isfile(VM_KEY_PATH):
        print(f"\n[{RED}CONFIGURATION ERROR{RESET}] SSH private key path is a directory, not a valid file:")
        print(f"  {VM_KEY_PATH}")
        print("Please verify VM_KEY_PATH in your .env or environment.")
        sys.exit(1)

    overall_health = True

    # 1. VM Connection & Process Status
    print(f"\n{BOLD}1. VM CONNECTION & PROCESS STATUS{RESET}")
    print(f"Connecting to VM: {VM_IP} as {VM_USER}...")

    status_cmd = "systemctl show -p ActiveState,SubState,MainPID,ActiveEnterTimestamp ai-investment-bot"
    code, out, err = run_ssh_command(VM_IP, VM_USER, VM_KEY_PATH, status_cmd)

    if code != 0:
        print(f"[{RED}FAIL{RESET}] Failed to connect to VM or query status: {err or out}")
        overall_health = False
        service_active = False
    else:
        print(f"[{GREEN}PASS{RESET}] SSH Connection established successfully.")
        status_dict = {}
        for line in out.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                status_dict[k.strip()] = v.strip()

        active_state = status_dict.get("ActiveState", "unknown")
        sub_state = status_dict.get("SubState", "unknown")
        pid = status_dict.get("MainPID", "0")
        uptime = status_dict.get("ActiveEnterTimestamp", "unknown")

        if active_state == "active" and sub_state == "running":
            state_color = GREEN
            service_active = True
        else:
            state_color = RED
            service_active = False
            overall_health = False

        print(f"    - Service State: {state_color}{active_state} ({sub_state}){RESET}")
        print(f"    - Main PID: {pid}")
        print(f"    - Uptime since: {uptime}")

    # 2. Log Freshness & Database Updates
    if service_active:
        print(f"\n{BOLD}2. VM LOG & DATABASE FRESHNESS{RESET}")

        # Check ages of log and db on VM
        age_check_cmd = (
            "python3 -c \""
            "import os, time; "
            "log_age = int(time.time() - os.path.getmtime('/home/ubuntu/ai-investment-bot/trading_bot.log')) if os.path.exists('/home/ubuntu/ai-investment-bot/trading_bot.log') else -1; "
            "db_age = int(time.time() - os.path.getmtime('/home/ubuntu/ai-investment-bot/trading_snapshots.db')) if os.path.exists('/home/ubuntu/ai-investment-bot/trading_snapshots.db') else -1; "
            "print(f'{log_age},{db_age}')\""
        )
        code, out, err = run_ssh_command(VM_IP, VM_USER, VM_KEY_PATH, age_check_cmd)

        if code != 0:
            print(f"[{RED}FAIL{RESET}] Failed to check log/db file ages on VM: {err}")
            overall_health = False
        else:
            try:
                log_age, db_age = map(int, out.strip().split(','))

                # Check log age
                if log_age < 0:
                    print(f"    - [{RED}FAIL{RESET}] Log file does not exist!")
                    overall_health = False
                elif log_age > 120:  # Older than 2 minutes
                    print(f"    - [{YELLOW}WARN{RESET}] Last log entry age: {format_age(log_age)} (Is websocket asleep?)")
                    overall_health = False
                else:
                    print(f"    - [{GREEN}PASS{RESET}] Last log entry age: {format_age(log_age)}")

                # Check db age (DB only updates on evaluations/trades. Options are evaluated frequently, so it should update if market open)
                # Note: If market is closed, DB age might be hours old. We handle this with a loose warning.
                is_market_hours = 9 <= datetime.datetime.now().hour < 16 and datetime.datetime.now().weekday() < 5

                if db_age < 0:
                    print(f"    - [{RED}FAIL{RESET}] Database file does not exist!")
                    overall_health = False
                elif db_age > 900 and is_market_hours:  # Older than 15 minutes during market hours
                    print(f"    - [{YELLOW}WARN{RESET}] Last database write age: {format_age(db_age)} (High age during market hours!)")
                else:
                    db_status = GREEN if db_age < 3600 else YELLOW
                    print(f"    - [{db_status}INFO{RESET}] Last database write age: {format_age(db_age)}")
            except Exception as e:
                print(f"[{RED}FAIL{RESET}] Failed to parse log/db ages: {e}. Output was: {out}")
                overall_health = False

        # Fetch last 3 lines from the log to verify active state
        tail_cmd = "tail -n 3 /home/ubuntu/ai-investment-bot/trading_bot.log"
        code, out, err = run_ssh_command(VM_IP, VM_USER, VM_KEY_PATH, tail_cmd)
        if code == 0:
            print("    - Last log lines:")
            for line in out.strip().splitlines():
                print(f"      {line}")
    else:
        print(f"\n{BOLD}2. VM LOG & DATABASE FRESHNESS{RESET}")
        print(f"    - [{RED}SKIP{RESET}] Service is not active. Skipping log and database checks.")

    # 3. Schwab Token & Credentials Health
    if service_active:
        print(f"\n{BOLD}3. SCHWAB CREDENTIALS & HEALTH CHECK{RESET}")
        print("Running remote check_resilience.py on VM...")
        res_cmd = "/home/ubuntu/ai-investment-bot/venv/bin/python /home/ubuntu/ai-investment-bot/check_resilience.py"
        code, out, err = run_ssh_command(VM_IP, VM_USER, VM_KEY_PATH, res_cmd)

        if code == 0:
            print(f"[{GREEN}PASS{RESET}] Remote resilience health check passed successfully.")
            for line in out.splitlines():
                if "SUCCESS:" in line or "HEALTH CHECK" in line:
                    print(f"    - {line.strip()}")
        else:
            print(f"[{RED}FAIL{RESET}] Remote resilience health check failed (exit code {code}).")
            overall_health = False
            for line in out.splitlines():
                if "CRITICAL:" in line or "HEALTH CHECK" in line:
                    print(f"    - {line.strip()}")
    else:
        print(f"\n{BOLD}3. SCHWAB CREDENTIALS & HEALTH CHECK{RESET}")
        print(f"    - [{RED}SKIP{RESET}] Service is not active. Skipping remote credentials checks.")

    # 4. Alpaca Order History
    print(f"\n{BOLD}4. ALPACA ORDER HISTORY (Local Check){RESET}")
    print("Checking order history via local Alpaca API request...")
    orders = check_alpaca_orders(env)

    if isinstance(orders, str):
        if "WARNING" in orders:
            print(f"[{YELLOW}WARN{RESET}] {orders}")
        else:
            print(f"[{RED}FAIL{RESET}] {orders}")
            overall_health = False
    elif not isinstance(orders, list):
        print(f"[{RED}FAIL{RESET}] Invalid orders response: {orders}")
        overall_health = False
    else:
        if not orders:
            print("    - No orders found in Alpaca history.")
        else:
            print("    +-------------------------+------------+-------+-----------+------------+")
            print("    | Submitted At            | Symbol     | Side  | Status    | Fill Price |")
            print("    +-------------------------+------------+-------+-----------+------------+")
            for order in orders:
                submitted_at = order.get("submitted_at", "unknown")
                if "T" in submitted_at:
                    # Format timestamp: 2026-06-24T18:30:15.123456Z -> 2026-06-24 18:30:15
                    date_part, time_part = submitted_at.split("T")
                    submitted_at = f"{date_part} {time_part[:8]}"

                symbol = order.get("symbol", "unknown")
                side = order.get("side", "unknown").upper()
                status = order.get("status", "unknown")

                fill_price = order.get("filled_avg_price")
                if fill_price is not None:
                    fill_price = f"${float(fill_price):.2f}"
                else:
                    fill_price = "-"

                print(f"    | {submitted_at:<23} | {symbol:<10} | {side:<5} | {status:<9} | {fill_price:<10} |")
            print("    +-------------------------+------------+-------+-----------+------------+")

    # 5. Summary
    print("\n" + "=" * 70)
    if overall_health:
        print(f"{BOLD}{GREEN}SYSTEM HEALTH STATUS: ALL SYSTEMS NOMINAL{RESET}")
    else:
        print(f"{BOLD}{RED}SYSTEM HEALTH STATUS: DEGRADED / UNHEALTHY{RESET}")
    print("=" * 70)

if __name__ == "__main__":
    main()
