#!/usr/bin/env python3
"""Watchdog that stops Colab sessions if idle for >= threshold minutes (default 25 min)."""
import argparse
import datetime
import re
import subprocess
import time

COLAB = "/home/dirigent/.local/bin/colab"


def check_and_enforce(session: str, max_idle_minutes: float):
    proc = subprocess.run([COLAB, "status", "-s", session], capture_output=True, text=True)
    out = proc.stdout + "\n" + proc.stderr
    if "No active sessions" in out or "not found" in out.lower():
        return "gone"
    if "Status: BUSY" in out:
        return "busy"
    m = re.search(r"Last Execution:.*at (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", out)
    if not m:
        return "unknown"
    last_dt = datetime.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
    now = datetime.datetime.now()
    idle_min = (now - last_dt).total_seconds() / 60.0
    if idle_min >= max_idle_minutes:
        print(f"[watchdog] Session '{session}' idle for {idle_min:.1f}m >= {max_idle_minutes}m. Stopping...", flush=True)
        subprocess.run([COLAB, "stop", "-s", session], check=False)
        return "stopped"
    return f"idle({idle_min:.1f}m)"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--session", "-s", default="halali-exp")
    p.add_argument("--max-idle-min", type=float, default=25.0)
    p.add_argument("--poll-sec", type=int, default=180)
    args = p.parse_args()
    while True:
        state = check_and_enforce(args.session, args.max_idle_min)
        print(f"[watchdog {datetime.datetime.now().isoformat(timespec='seconds')}] {args.session}: {state}", flush=True)
        if state in ("gone", "stopped"):
            break
        time.sleep(args.poll_sec)


if __name__ == "__main__":
    main()
