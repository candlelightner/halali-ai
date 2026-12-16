#!/usr/bin/env python3
"""Send push updates to the user's phone via ntfy.sh (reads private topic from ~/.config/halali-ntfy-topic)."""
import argparse
import os
import sys
import urllib.request

TOPIC_FILE = os.path.expanduser("~/.config/halali-ntfy-topic")


def send_ntfy(message: str, title: str = "Halali AI", tags: str = "robot", priority: str = "default") -> bool:
    topic = os.environ.get("HALALI_NTFY_TOPIC", "").strip()
    if not topic and os.path.exists(TOPIC_FILE):
        with open(TOPIC_FILE) as f:
            topic = f.read().strip()
    if not topic:
        return False
    safe_title = title.encode("ascii", "replace").decode("ascii")
    safe_tags = tags.encode("ascii", "ignore").decode("ascii")
    req = urllib.request.Request(
        f"https://ntfy.sh/{topic}",
        data=message.encode("utf-8"),
        headers={
            "Title": safe_title,
            "Tags": safe_tags,
            "Priority": priority,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return 200 <= resp.status < 300
    except Exception as e:
        print(f"[notify] warning: failed to send ntfy: {e}", file=sys.stderr)
        return False


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("message")
    p.add_argument("--title", default="Halali AI")
    p.add_argument("--tags", default="robot")
    p.add_argument("--priority", default="default")
    args = p.parse_args()
    ok = send_ntfy(args.message, title=args.title, tags=args.tags, priority=args.priority)
    print("sent" if ok else "failed")
