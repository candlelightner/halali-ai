#!/usr/bin/env python3
"""Helper to sync /home/dirigent/halali-ai code to Google Colab and run commands cleanly."""
import argparse
import os
import subprocess
import sys
import tarfile
import tempfile

COLAB = "/home/dirigent/.local/bin/colab"
LOCAL_ROOT = "/home/dirigent/halali-ai"
REMOTE_ROOT = "/content/halali-ai"


def run(cmd, check=True):
    return subprocess.run(cmd, check=check)


def sync_to_colab(session: str, include_checkpoints: bool = False):
    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tf:
        tar_path = tf.name
    try:
        exclude_dirs = {".git", "__pycache__", ".pytest_cache", "logs"}
        if not include_checkpoints:
            exclude_dirs.add("checkpoints")
        with tarfile.open(tar_path, "w:gz") as tar:
            for root, dirs, files in os.walk(LOCAL_ROOT):
                dirs[:] = [d for d in dirs if d not in exclude_dirs]
                for f in files:
                    if f.endswith((".pyc", ".so", ".o")):
                        continue
                    full = os.path.join(root, f)
                    rel = os.path.relpath(full, LOCAL_ROOT)
                    tar.add(full, arcname=rel)
        run([COLAB, "upload", "-s", session, tar_path, "/content/halali_sync.tar.gz"])
        extract_code = (
            "import os, tarfile\n"
            f"os.makedirs('{REMOTE_ROOT}', exist_ok=True)\n"
            "with tarfile.open('/content/halali_sync.tar.gz', 'r:gz') as t:\n"
            f"    t.extractall('{REMOTE_ROOT}')\n"
            "os.remove('/content/halali_sync.tar.gz')\n"
            "print('Synced halali-ai to Colab successfully.')\n"
        )
        subprocess.run(
            [COLAB, "exec", "-s", session, "--timeout", "120"],
            input=extract_code.encode(),
            check=True,
        )
    finally:
        if os.path.exists(tar_path):
            os.remove(tar_path)


def download_from_colab(session: str, remote_rel: str, local_rel: str):
    remote_path = os.path.join(REMOTE_ROOT, remote_rel)
    local_path = os.path.join(LOCAL_ROOT, local_rel)
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    run([COLAB, "download", "-s", session, remote_path, local_path])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--session", "-s", default="halali-exp")
    p.add_argument("--include-checkpoints", action="store_true")
    p.add_argument("--download", nargs=2, metavar=("REMOTE_REL", "LOCAL_REL"))
    args = p.parse_args()
    if args.download:
        download_from_colab(args.session, args.download[0], args.download[1])
    else:
        sync_to_colab(args.session, args.include_checkpoints)
