#!/usr/bin/env python3
"""Ultra-Resilient Colab Remote Job Runner (SSH-poll + Kernel Keepalive + Auto-Backup).

Avoids long-lived Jupyter websockets completely (which drop after ~1h on Colab):
  1. Launches the target Python script detached (`setsid`) via `colab exec`.
  2. Polls new log bytes every 30s via short `colab ssh` calls (never hangs!).
  3. Sends a 1-second `colab exec "print('ka')"` kernel keepalive every 10 minutes
     to keep the notebook connected during training.
  4. Downloads specified checkpoints locally every 20 minutes.
"""

import argparse
import json
import tempfile
import zipfile
import os
import shlex
import subprocess
import sys
import time

COLAB = "/home/dirigent/.local/bin/colab"
LOCAL_ROOT = "/home/dirigent/halali-ai"
REMOTE_ROOT = "/content/halali-ai"


def run_ssh(session: str, bash_cmd: str, timeout: int = 30) -> subprocess.CompletedProcess:
    return subprocess.run(
        [COLAB, "ssh", "-s", session, "--", bash_cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )


def kernel_keepalive(session: str) -> bool:
    try:
        r = subprocess.run(
            [COLAB, "exec", "-s", session, "--timeout", "30"],
            input=b"print('ka')",
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=45,
        )
        return r.returncode == 0
    except Exception:
        return False


def backup_files(session: str, rel_paths):
    failed = []
    for rel in rel_paths:
        remote_path = f"{REMOTE_ROOT}/{rel}"
        local_path = f"{LOCAL_ROOT}/{rel}"
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        try:
            with tempfile.TemporaryDirectory(dir=os.path.dirname(local_path)) as tmp:
                candidate = os.path.join(tmp, os.path.basename(local_path))
                subprocess.run(
                    [COLAB, "download", "-s", session, remote_path, candidate],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=300 if rel.endswith("_resume.pt") else 90,
                    check=True,
                )
                size = os.path.getsize(candidate)
                if not size:
                    raise ValueError("empty file")
                if rel.endswith(".json"):
                    with open(candidate) as f:
                        json.load(f)
                elif rel.endswith(".pt"):
                    # Current torch.save archives include a central directory and CRCs.
                    with zipfile.ZipFile(candidate) as archive:
                        if not archive.namelist() or archive.testzip() is not None:
                            raise ValueError("invalid checkpoint archive")
                os.replace(candidate, local_path)
                print(f"[ResilientBackup] Synced {rel} ({size / 2**20:.2f} MB) locally", flush=True)
        except (OSError, ValueError, zipfile.BadZipFile, subprocess.SubprocessError) as error:
            failed.append(rel)
            print(f"[ResilientBackup] Could not sync {rel}: {error}", flush=True)
    return failed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-s", "--session", default="halali-gpu")
    p.add_argument("--job", required=True)
    p.add_argument("--script", required=True)
    p.add_argument("--env", action="append", default=[])
    p.add_argument("--backup", action="append", default=[])
    p.add_argument("--poll-sec", type=int, default=30)
    p.add_argument("--keepalive-sec", type=int, default=600)
    p.add_argument("--backup-sec", type=int, default=1200)
    p.add_argument("--backup-marker", help="Also sync whenever a new log line contains this marker")
    p.add_argument("--attach", action="store_true")
    p.add_argument("--script-args", nargs=argparse.REMAINDER, default=[])
    args = p.parse_args()

    log_path = f"{REMOTE_ROOT}/logs/{args.job}.log"
    pid_path = f"/tmp/{args.job}.pid"
    rc_path = f"/tmp/{args.job}.rc"

    extra_args = list(args.script_args)
    if extra_args and extra_args[0] == "--":
        extra_args = extra_args[1:]
    full_cmd = ["python3", "-u", args.script] + extra_args
    cmd_str = " ".join(shlex.quote(x) for x in full_cmd)
    env_exports = ""
    for kv in args.env:
        k, v = kv.split("=", 1)
        env_exports += f"export {k}={shlex.quote(v)}\n"

    if not args.attach:
        launch_py = f"""
import os, subprocess
os.makedirs("{REMOTE_ROOT}/logs", exist_ok=True)
for p in ("{rc_path}", "{pid_path}", "{log_path}"):
    if os.path.exists(p):
        os.remove(p)
wrapper = '''#!/usr/bin/env bash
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
proc = subprocess.Popen(
    ["bash", wp],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
    close_fds=True,
)
with open("{pid_path}", "w") as f:
    f.write(str(proc.pid))
print(f"STARTED_PID={{proc.pid}}", flush=True)
"""
        print(f"[Resilient] Launching detached job '{args.job}' on {args.session}...", flush=True)
        r = subprocess.run(
            [COLAB, "exec", "-s", args.session, "--timeout", "60"],
            input=launch_py,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=90,
        )
        for ln in (r.stdout or "").splitlines():
            if "Could not read the OAuth token" not in ln and "Could not save the OAuth token" not in ln:
                print(ln, flush=True)
        if r.returncode != 0:
            sys.exit(1)
    else:
        print(f"[Resilient] Attaching to running job '{args.job}' on {args.session} via SSH...", flush=True)

    byte_pos = 0
    last_ka = time.time()
    last_bak = time.time()
    consecutive_err = 0

    while True:
        try:
            poll_cmd = (
                f"if [ -f {log_path} ]; then "
                f"  SZ=$(stat -c%s {log_path}); "
                f"  if [ $SZ -gt {byte_pos} ]; then "
                f"    dd if={log_path} bs=1 skip={byte_pos} count=$((SZ - {byte_pos})) status=none; "
                f"  fi; "
                f"  echo ''; echo __SZ__=$SZ; "
                f"else echo __SZ__=0; fi; "
                f"if [ -f {rc_path} ]; then echo __RC__=$(cat {rc_path}); fi"
            )
            r = run_ssh(args.session, poll_cmd, timeout=35)
            if r.returncode != 0:
                raise RuntimeError(f"ssh rc={r.returncode}: {r.stderr.strip()}")
            consecutive_err = 0
            done_rc = None
            checkpoint_ready = False
            for line in r.stdout.splitlines():
                if line.startswith("__SZ__="):
                    byte_pos = int(line.split("=", 1)[1].strip())
                elif line.startswith("__RC__="):
                    done_rc = int(line.split("=", 1)[1].strip())
                elif line != "":
                    if args.backup_marker and args.backup_marker in line:
                        checkpoint_ready = True
                    print(line, flush=True)

            if done_rc is not None:
                print(f"[Resilient] Job '{args.job}' finished with exit code {done_rc}!", flush=True)
                missing = backup_files(args.session, args.backup)
                if missing and done_rc == 0:
                    print(f"Remote success, incomplete backup: {missing}. Retry via --attach.", flush=True)
                    sys.exit(3)
                sys.exit(done_rc)
            if checkpoint_ready:
                backup_files(args.session, args.backup)
                last_bak = time.time()
        except Exception as e:
            consecutive_err += 1
            print(f"[Resilient] Poll warning (#{consecutive_err}): {e}", flush=True)
            if consecutive_err >= 8:
                print("[Resilient] FATAL: 8 consecutive SSH poll failures.", flush=True)
                sys.exit(2)

        now = time.time()
        if now - last_ka >= args.keepalive_sec:
            ok = kernel_keepalive(args.session)
            last_ka = now
            if not ok:
                print("[Resilient] Keepalive warning (will retry next cycle)", flush=True)
        if now - last_bak >= args.backup_sec:
            backup_files(args.session, args.backup)
            last_bak = now

        time.sleep(args.poll_sec)


if __name__ == "__main__":
    main()
