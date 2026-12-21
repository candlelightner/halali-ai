"""Fresh Track 6 games on reserved boards, disjoint from the Track 12 review sets."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    os.environ["HALALI_TRACK12_COHORT"] = "track13"
    from scripts.track12_config import folder
    for name in ("data", "experiments"):
        folder(args.smoke, name).mkdir(parents=True, exist_ok=True)
    for script in ("collect_track12", "scan_track12"):
        if (script == "collect_track12" and not args.smoke and
                (folder(False, "data") / "track12_positions.json").exists()):
            continue
        cmd = [sys.executable, "-u", str(ROOT / "scripts" / (script + ".py"))]
        if args.smoke:
            cmd.append("--smoke")
        subprocess.run(cmd, check=True, cwd=ROOT)
        print("Stage finished", script, flush=True)


if __name__ == "__main__":
    main()
