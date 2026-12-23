#!/usr/bin/env python3
"""Verify and stop halali-study. Launchers must use the same local flock
(/tmp/halali-study-launch.lock) around token rotation and job launch.
Use a fresh token and job name, and write TOKEN to /tmp/halali.owner and
/tmp/JOB.owner on the remote. Pass each expected result with --backup.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import time

from colab_run_resilient import COLAB, LOCAL_ROOT, REMOTE_ROOT

SESSION = "halali-study"
ROOT = Path(LOCAL_ROOT).resolve()
LOCK = "/tmp/halali-study-launch.lock"
SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
ARTIFACT = re.compile(
    r"(checkpoints/track1[89]_[\w.-]+\.pt|data/track1[89]_[\w.-]+\.npz|"
    r"experiments/track1[89]_[\w.-]+\.json)", re.ASCII
)

# A single framed response keeps unrelated CLI output out of the manifest.
PROBE = r"""
import hashlib, json, os, sys
from pathlib import Path
root, job, token, *files = sys.argv[1:]
def inspect():
    for marker in (Path('/tmp/halali.owner'), Path('/tmp') / (job + '.owner')):
        if not marker.is_file() or marker.read_text().strip() != token:
            return ['owner changed', {}]
    rc = Path('/tmp') / (job + '.rc')
    code = rc.read_text().strip() if rc.exists() else ''
    if code and code != '0':
        return ['job failed (' + code[:12] + ')', {}]
    for proc in (Path('/proc').glob('[0-9]*') if code else []):
        if proc.name == str(os.getpid()):
            continue
        try:
            if not Path(os.readlink(proc / 'exe')).name.startswith('python'):
                continue
            cwd = os.readlink(proc / 'cwd')
            argv = (proc / 'cmdline').read_bytes().split(b'\0')
        except (FileNotFoundError, ProcessLookupError):
            continue
        if cwd == root or cwd.startswith(root + '/') or any(
            root.encode() + b'/' in arg for arg in argv
        ):
            return ['busy', {}]
    manifest = {}
    for rel in files:
        p = Path(root) / rel
        if p.resolve() != p or not p.is_file() or p.stat().st_size == 0:
            if not code:
                continue
            return ['incomplete ' + rel, {}]
        h = hashlib.sha256()
        with p.open('rb') as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b''):
                h.update(chunk)
        manifest[rel] = h.hexdigest()
    return ['ready' if code else 'running', manifest]
print('HALALI_GUARD=' + json.dumps(inspect()))
"""


class Halt(Exception):
    pass


def digest(path):
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True)
    parser.add_argument("--token", required=True)
    parser.add_argument("--backup", action="append", required=True)
    parser.add_argument("--timeout-sec", type=int, default=24 * 3600)
    parser.add_argument("--poll-sec", type=int, default=30)
    args = parser.parse_args()
    if not all(SAFE_ID.fullmatch(s) for s in (args.job, args.token)):
        parser.error("invalid job or token")
    if min(args.timeout_sec, args.poll_sec) <= 0:
        parser.error("timeouts must be positive")
    files = list(dict.fromkeys(args.backup))
    if not all(ARTIFACT.fullmatch(s) for s in files):
        parser.error("expected individual track18 checkpoint, dataset or JSON output paths")
    deadline = time.monotonic() + args.timeout_sec

    def remaining():
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise Halt("Guard timed out. Session left running.")
        return seconds

    def colab(command, limit):
        return subprocess.run(
            [COLAB, command[0], "-s", SESSION, *command[1:]], check=True,
            text=True, capture_output=True, timeout=min(remaining(), limit),
        ).stdout

    remote = shlex.join(["python3", "-c", PROBE, REMOTE_ROOT, args.job, args.token, *files])

    def snapshot():
        lines = colab(["ssh", "--", remote], 600).splitlines()
        replies = [line[len("HALALI_GUARD="):] for line in lines if line.startswith("HALALI_GUARD=")]
        if len(replies) != 1:
            raise ValueError("unrecognized remote response")
        status, manifest = json.loads(replies[0])
        if status == "owner changed" or status.startswith("job failed"):
            raise Halt(status + ". Session left running.")
        if status not in ("ready", "running"):
            raise ValueError(status)
        if not set(manifest).issubset(files) or not all(
            re.fullmatch(r"[a-f0-9]{64}", checksum) for checksum in manifest.values()
        ):
            raise ValueError("incomplete remote manifest")
        if status == "ready" and set(manifest) != set(files):
            raise ValueError("missing final outputs")
        return status, manifest

    def destination(rel):
        path = ROOT / rel
        if path.resolve() != path:
            raise Halt("Refusing symlinked destination " + rel)
        return path

    def finish():
        status, expected = snapshot()
        for rel, checksum in expected.items():
            dest = destination(rel)
            original = digest(dest)
            if original == checksum:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                candidate = Path(tmp) / dest.name
                colab(["download", REMOTE_ROOT + "/" + rel, str(candidate)], 1800)
                if digest(candidate) != checksum:
                    raise ValueError("download checksum mismatch for " + rel)
                if digest(destination(rel)) != original:
                    raise ValueError("destination changed during download of " + rel)
                os.replace(candidate, dest)
            print("Verified download " + rel, flush=True)
        if status == "running":
            raise ValueError(f"job running, {len(expected)} of {len(files)} artifacts synced")
        for rel, checksum in expected.items():
            if digest(destination(rel)) != checksum:
                raise ValueError("local checksum mismatch for " + rel)
        if snapshot() != ("ready", expected):
            raise ValueError("remote manifest changed")
        remaining()
        try:
            colab(["stop"], 120)
        except (subprocess.SubprocessError, OSError):
            raise Halt("Stop returned an error or timed out. Session state unconfirmed.")
        print(f"Verified {len(expected)} outputs and stopped {SESSION}.", flush=True)

    while True:
        try:
            with open(LOCK, "a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                finish()
                return
        except (ValueError, OSError, subprocess.SubprocessError) as error:
            # Command-line errors can contain the whole probe, including the token.
            detail = str(error) if isinstance(error, ValueError) else type(error).__name__
            print("Waiting: " + detail, flush=True)
        time.sleep(min(args.poll_sec, remaining()))


if __name__ == "__main__":
    try:
        main()
    except Halt as error:
        sys.exit(str(error))
