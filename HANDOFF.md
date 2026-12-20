# Halali AI experiment handoff

Completed on 20 December 2026. Colab reported **zero active assignments, 0.00 CU/hour and 177.96 CU remaining** after the L4 shutdown. No job or replacement probe is pending.

## Results and saved state

- Track 12 finished on an L4 using 7.11 CU. Section 17 of the report covers the two independent 256-board cohorts and 7,002 paired continuations. All 23 code and result files matched SHA-256 checks before release. Local collections are `data/track12_positions.json` and `data/track12_replication/track12_positions.json`. The two cohorts' review cases and final verification are under `experiments/`. No training or reference promotion occurred.
- Recommended next test is a comparison of phase-dependent and fixed search at the same compute budget. For later training, collect new middle and late decisions and use the review cases for regression tests.

- Track 11 completed on an L4 after two A100 attempts timed out. Both checkpoints, the two datasets, four JSON results and the code matched the remote SHA-256 hashes before shutdown. The local files are `checkpoints/track11_distribution.pt`, `checkpoints/track11_control.pt`, `data/score_holdout.npz` and `data/score_confirm.npz`. No new candidate was promoted. Section 16 of the report gives the run order and the forecast API.
- [Experiment report](EXPERIMENT_REPORT.md) sections 12–17 summarize the tournament, matched full-game study, search distillation, six-iteration extension, final-margin study and search decision audit. Start with PFSP-5A or Track 6 for future comparisons.
- All training histories and evaluation summaries are in `experiments/`. The experiment machine retains the candidate weights, restart files and teacher archive. The selected reference models are in the repository.
- The A100 was reclaimed after the first Track 10 match. The existing JSON was restored on an L4 with the matching checkpoints and all remaining tests completed. The extended training state is `checkpoints/track8_extended_resume.pt`. The corresponding weights are `checkpoints/track8_extended.pt`. Use `scripts/eval_track8_matched.py --extended` for this roster.

## Recovery for future runs


- Use Colab only for experiments, compilation and testing. If the VM is reclaimed during work, try only A100 then L4, roughly every 30 minutes overnight. Check the existing assignment and detached jobs before allocating or launching anything.
- On a live VM inspect `/content/halali-ai/logs/` and `/tmp/<job>.{pid,rc}`. Attach with `scripts/colab_run_resilient.py --attach` to avoid duplicate launches. On a replacement, restore the latest code, compile the three C++ libraries and restore backups from this machine.
- Track 8 training commands use `python3 scripts/run_track8_matched.py --arm capped` or `--arm full`. Each arm restores its own `checkpoints/track8_<arm>_resume.pt`, including optimizer, scheduler, model, random state and compressed replay. Keep those restart files local. Copy the lightweight final checkpoints back to Colab for evaluation if necessary.
- Track 9 resumes from `data/track9_distill.npz` and `checkpoints/track9_distill_resume.pt`. Evaluations resume from the matching JSON files in `experiments/`.
- Verify saved results and weights against remote hashes before shutdown. Stop the VM at completion or when idle and verify the hourly rate and active assignment count.
