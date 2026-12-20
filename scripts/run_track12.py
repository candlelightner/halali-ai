"""Orchestrate the L4 decision study. Restore JSON backups before resuming."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--replicate", action="store_true", help="Repeat on a separate set of boards")
    args = parser.parse_args()
    os.environ["HALALI_TRACK12_COHORT"] = "replication" if args.replicate else "initial"
    from scripts.track12_config import folder as cohort_folder
    src = cohort_folder(args.smoke, "data") / "track12_positions.json"
    dest = cohort_folder(args.smoke)
    dest.mkdir(parents=True, exist_ok=True)
    src.parent.mkdir(parents=True, exist_ok=True)
    for name, opts, path in (
        ("collect_track12", [], src),
        ("scan_track12", [], dest / "track12_search.json"),
        ("paired_track12", [], dest / "track12_screen.json"),
        ("paired_track12", ["--confirm"], dest / "track12_confirm.json"),
        ("summarize_track12", [], dest / "track12_summary.json"),
    ):
        if not args.smoke and path == src and path.exists():
            stored = json.loads(path.read_text())
            assert stored["config"]["games"] == len(stored["outcomes"]) == 256
            assert stored["config"]["sims"] == 64
            print("Reusing", path, flush=True)
            continue
        cmd = [sys.executable, "-u", str(ROOT / "scripts" / (name+".py")), *opts]
        if args.smoke:
            cmd.append("--smoke")
        subprocess.run(cmd, check=True, cwd=ROOT)
        assert path.stat().st_size
        print("Stage finished", path, flush=True)

    # Export positions for review, not automatic policy targets.
    summary = json.loads((dest / "track12_summary.json").read_text())
    states = json.loads(src.read_text())["samples"]
    search = json.loads((dest / "track12_search.json").read_text())
    assert search["config"]["source"] == hashlib.sha256(src.read_bytes()).hexdigest()
    cases = []
    for stage in ("confirm", "screen"):
        for decision in summary[stage]["decisions"]:
            if stage == "screen" and (decision["hidden"] or decision["score"]["delta"] == 0):
                continue
            i = decision["id"]
            r = search["rows"][i]
            assert i == states[i]["id"] == r["id"]
            cases.append(dict(id=i, public_state=states[i]["state"], stage=stage,
                              base=r["base"], deep=r["deep"], evidence=decision))
    path = dest / "track12_review.json"
    path.write_text(json.dumps(dict(cases=cases), indent=2, allow_nan=False) + "\n")
    print("Exported", len(cases), "cases", flush=True)


if __name__ == "__main__":
    main()
