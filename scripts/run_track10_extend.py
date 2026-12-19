"""Continue the full-game arm for six iterations at its terminal learning rate."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_track8_matched import configuration, digest, initialize, run, save_resume


def main():
    os.chdir(ROOT)
    os.environ["HALALI_CHANCE_MODE"] = "baseline"
    source = ROOT / "checkpoints/track8_full_resume.pt"
    target = ROOT / "checkpoints/track8_extended_resume.pt"
    base = configuration("full", False)
    cfg = dict(base, arm="extended", num_iters=12, fixed_lr_after_six=1e-5,
               resume_source_sha256=digest(source))
    if not target.exists():
        trainer, scheduler, history = initialize(base, source)
        if len(history) != 6 or any(r["ply_cap_games"] for r in history):
            raise ValueError("Completed full-game state required")
        if any(group["lr"] != trainer.eta_min for group in trainer.optimizer.param_groups):
            raise ValueError("Unexpected final learning rate")
        # A cosine scheduler with equal base and minimum stays constant on resume.
        scheduler.base_lrs = [trainer.eta_min for _ in scheduler.base_lrs]
        scheduler.T_max = cfg["num_iters"]
        save_resume(target, trainer, scheduler, cfg, history)
        del trainer, scheduler
    run(cfg, ROOT)


if __name__ == "__main__":
    main()
