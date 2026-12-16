#!/usr/bin/env python3
"""Resilient Colab remote job runner.

Solves two Google Colab long-run hazards permanently:
  1. Websocket drops (~1h OAuth/proxy TTL): launches the target Python script
     in a detached session (`setsid`) on the remote VM logging to a file, then
     streams the log in 20-minute `colab exec` heartbeat segments so the Colab
     kernel stays BUSY (never idle-reaped!) and auto-reconnects seamlessly if
     a websocket ever blips.
  2. Continuous local checkpoint backup: every ~20 minutes downloads specified
     remote checkpoint/experiment files to `/home/dirigent/halali-ai/...` so
     even a hard VM preemption loses at most ~15 minutes.
"""

import argparse
import os
import shlex
import subprocess
import sys
import time

COLAB = "/home/dirigent/.local/bin/colab"
LOCAL_ROOT = "/home/dirigent/halali-ai"
REMOTE_ROOT = "/content/halali-ai"


def colab_exec(session: str, code: str, timeout: int = 1500, env_vars=None, check: bool = False):
    cmd = [COLAB, "exec", "-s", session, "--timeout", str(timeout)]
    for kv in (env_vars or []):
        cmd += ["--env", kv]
    return subprocess.run(cmd, input=code.encode(), check=check)


def backup_files(session: str, rel_paths):
    for rel in rel_paths:
        remote_path = f"{REMOTE_ROOT}/{rel}"
        local_path = f"{LOCAL_ROOT}/{rel}"
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        # Silent best-effort download (file might not exist yet in early iters)
        r = subprocess.run(
            [COLAB, "download", "-s", session, remote_path, local_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if r.returncode == 0:
            sz_mb = os.path.getsize(local_path) / (1024 * 1024)
            print(f"[ResilientBackup] Synced {rel} ({sz_mb:.2f} MB) locally", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-s", "--session", default="halali-gpu")
    p.add_argument("--job", required=True, help="Short job identifier, e.g. track2")
    p.add_argument("--script", required=True, help="Remote script path under /content/halali-ai")
    p.add_argument("--script-args", nargs=argparse.REMAINDER, default=[])
    p.add_argument("--env", action="append", default=[])
    p.add_argument("--backup", action="append", default=[], help="Relative paths to auto-download every cycle")
    p.add_argument("--segment-sec", type=int, default=1200, help="Heartbeat segment seconds (default 20 min)")
    p.add_argument("--attach", action="store_true", help="Attach to already-running detached job without relaunching")
    args = p.parse_args()

    log_path = f"{REMOTE_ROOT}/logs/{args.job}.log"
    pid_path = f"/tmp/{args.job}.pid"
    rc_path = f"/tmp/{args.job}.rc"

    # Build remote launch script
    extra_args = list(args.script_args)
    if extra_args and extra_args[0] == "--":
        extra_args = extra_args[1:]
    full_cmd = ["python3", "-u", args.script] + extra_args
    cmd_str = " ".join(shlex.quote(x) for x in full_cmd)
    env_exports = ""
    for kv in args.env:
        k, v = kv.split("=", 1)
        env_exports += f"export {k}={shlex.quote(v)}\n"

    launch_py = f"""
import os, subprocess
os.makedirs("{REMOTE_ROOT}/logs", exist_ok=True)
for p in ("{rc_path}", "{pid_path}", "{log_path}"):
    if os.path.exists(p):
        os.remove(p)
wrapper = f'''#!/usr/bin/env bash
set -o pipefail
cd {REMOTE_ROOT}
export PYTHONUNBUFFERED=1
{env_exports}
{cmd_str} > {log_path} 2>&1
echo $? > {rc_path}
'''
wp = "/tmp/run_{args.job}.sh"
with open(wp, "w") as f:
    f.write(wrapper)
os.chmod(wp, 0o755)
proc = subprocess.Popen(["setsid", "bash", wp], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
with open("{pid_path}", "w") as f:
    f.write(str(proc.pid))
print(f"[Resilient] Launched {args.job} detached (pid={{proc.pid}}) -> {log_path}", flush=True)
"""
    if not args.attach:
        print(f"[Resilient] Starting detached job '{args.job}' on {args.session}...", flush=True)
        r = colab_exec(args.session, launch_py, timeout=90, check=False)
        if r.returncode != 0:
            print(f"[Resilient] ERROR: failed to launch {args.job} (rc={r.returncode})", flush=True)
            sys.exit(1)
    else:
        print(f"[Resilient] Attaching to running job '{args.job}' on {args.session}...", flush=True)

    offset_file = f"/tmp/{args.job}.offset"
    consecutive_errors = 0

    while True:
        # Tail log for up to `segment_sec` seconds, keeping kernel actively busy
        tail_py = f"""
import os, sys, time
log_p = "{log_path}"
rc_p = "{rc_path}"
off_p = "{offset_file}"
pos = 0
if os.path.exists(off_p):
    try:
        pos = int(open(off_p).read().strip())
    except Exception:
        pos = 0

deadline = time.time() + {args.segment_sec}
while True:
    if os.path.exists(log_p):
        with open(log_p, "rb") as f:
            f.seek(pos)
            chunk = f.read()
            if chunk:
                pos += len(chunk)
                sys.stdout.write(chunk.decode("utf-8", errors="replace"))
                sys.stdout.flush()
                with open(off_p, "w") as of:
                    of.write(str(pos))
    if os.path.exists(rc_p):
        # Drain any trailing bytes
        time.sleep(1.0)
        if os.path.exists(log_p):
            with open(log_p, "rb") as f:
                f.seek(pos)
                chunk = f.read()
                if chunk:
                    pos += len(chunk)
                    sys.stdout.buffer.write(chunk)
                    sys.stdout.buffer.flush()
                    with open(off_p, "w") as of:
                        of.write(str(pos))
        rc = int(open(rc_p).read().strip())
        print(f"\\n__RESILIENT_DONE__={{rc}}", flush=True)
        sys.exit(0)
    if time.time() >= deadline:
        print("\\n__RESILIENT_HEARTBEAT__", flush=True)
        sys.exit(0)
    time.sleep(5.0)
"""
        proc = subprocess.Popen(
            [COLAB, "exec", "-s", args.session, "--timeout", str(args.segment_sec + 120)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(tail_py)
        proc.stdin.close()

        done_rc = None
        for raw_line in proc.stdout:
            line = raw_line.rstrip("\r\n")
            if "Could not read the OAuth token" in line or "Could not save the OAuth token" in line:
                continue
            if line.startswith("__RESILIENT_DONE__="):
                done_rc = int(line.split("=", 1)[1].strip())
                continue
            if line == "__RESILIENT_HEARTBEAT__":
                continue
            print(line, flush=True)
        rc_exec = proc.wait()

        if done_rc is not None:
            print(f"[Resilient] Job '{args.job}' finished with exit code {done_rc}!", flush=True)
            backup_files(args.session, args.backup)
            sys.exit(done_rc)

        if rc_exec != 0:
            consecutive_errors += 1
            print(f"[Resilient] Segment ended with rc={rc_exec} (err #{consecutive_errors}); backing up & reconnecting...", flush=True)
            if consecutive_errors >= 5:
                print(f"[Resilient] FATAL: 5 consecutive connection failures — VM may have been preempted!", flush=True)
                sys.exit(2)
            time.sleep(8)
        else:
            consecutive_errors = 0

        # Periodically back up checkpoints locally every segment (~20 min)
        backup_files(args.session, args.backup)


if __name__ == "__main__":
    main()
