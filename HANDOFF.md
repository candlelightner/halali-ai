# Halali AI experiment handoff

## Active Track 18

21 December 2026, 20:40 Vienna. Follow [the plan](docs/TRACK18_PLAN.md) and [results](docs/TRACK18_RESULTS.md). L4 halali-study started at 20:21 from 153.81 CU. Keep at least 23.81 CU. Experiment execution is on Colab L4 only. Never duplicate a job. Keep new weights and replay local. Publish reviewed code and results.

- Check `colab usage`, `colab sessions` and the user services `halali-rate18-guard`, `halali-rate18-monitor` and `halali-study18-monitor`. See logs/study18.tmp, logs/rate18.tmp and logs/rate18_guard.tmp. Remote directory is /content/halali-ai. Check /tmp/{study18,rate18}.pid and corresponding .rc files plus logs and actual processes. Occasional SSH 429 can occur during a monitor poll. Retry after a delay.
- All 1,536 games finished and all 95,403 retained positions matched the three archive hashes. All 32,768 reanalysed positions and all 24 full fits passed local hash checks. Paired games began around 21:06 Vienna. See the results for held-out metrics. The study18 direct matches are in progress. At 22:44 the rate18 follow-up was queued on this same L4, with a successful end-to-end smoke test. It waits for successful study18 completion and runs schedule_track18.py then schedule_track18.py --arena. This compares step size, stopping and pooled games with the same Track 15 public odds architecture. The study18 surprise match for seed 3 overlaps the brief scheduling smoke test, so its wall time is unsuitable for throughput comparisons.
- Shutdown ownership was deliberately transferred from study18 to rate18. The study18 guard exited with owner changed as intended. The rate18 guard covers all 53 artifacts across both studies and stops the L4 only on successful terminal verification. The rate18 monitor waits for the study18 monitor to finish before polling. Let the guard finish and confirm actual release and remaining balance. If interrupted, restore verified artifacts before resuming with a unique job name.
- Hourly overnight recovery uses the local user timer `halali-recover18.timer` in Europe/Vienna until 09:21 on 22 December. It only resumes this active goal after a recorded usage-limit stop. The separate cloud check could not access the machine and is paused.
- After the first study, review treatment scores and calibration, audit live noise settings, implement forced root exploration with corresponding target pruning as a separate matched test, and take survivors to independent confirmation. Keep Track 15 extended as incumbent until fresh evidence clears the planned gates.

Track 17 completed on 21 December 2026. All 18 files matched remote SHA-256 checks before L4 release. Colab reported **zero active assignments, 0.00 CU/hour and 153.81 CU remaining**. Track 18 starts from that balance and has a 130 CU working ceiling (reserve 23.81 CU).

## Results and saved state

- Track 17 completed seven matched fits and 3,328 games. Keep Track 15 extended. See section 22 for prediction, speed, confidence and strength. Local data are in `data/track17_targets.npz` and `checkpoints/track17_*.pt`. The P32 visit-gap rule scored 53.52% [48.83, 58.20%] against fixed P64. Treat it as exploratory. Follow [the Track 18 plan](docs/TRACK18_PLAN.md) for the next six research areas.

- Track 16 finished 2,880 games on 160 fresh paired boards. The self-play checkpoint gained 5.47 percentage points over Track 6 across PFSP-5A and depth-4 (95% interval +0.70 to +10.16). The direct self-play vs distilled score was 50.47% [45.94, 55.00]. See section 21 for results and the proposed counts-only control. No weights changed. Track 16 used 6.48 CU.

- Track 15 passed the predeclared teacher test with 59.38% at equal P512. After 2,304 self-play games the final candidate scored 59.69% on a new set of boards at equal P128 against Track 6. See section 20. Keep both candidates and the reference. Track 16 completed the direct and outside comparisons. A counts-only control is still needed to isolate the odds contribution.
- Local candidate files are `checkpoints/track15_distilled.pt`, `checkpoints/track15_selfplay.pt` and `checkpoints/track15_extended.pt`. The last has a matching `checkpoints/track15_extended_resume.pt` with optimizer state and replay. The extension completed eight rounds following four initial rounds. Do not mix a completed evaluation file with new model weights. Code and JSON reports are in Git. Private training archives and new checkpoints stay local.
- Track 13 finished the adaptive P64 comparison and label generation. Its local source file is `data/track13/track12_positions.json`. Track 14 finished the frozen-head forecast comparison. The targeted fine-tunes and full-game head tests were deferred in favor of Track 15. See sections 18 and 19.

- Track 12 finished on an L4 using 7.11 CU. Section 17 of the report covers the two independent 256-board cohorts and 7,002 paired continuations. All 23 code and result files matched SHA-256 checks before release. Local collections are `data/track12_positions.json` and `data/track12_replication/track12_positions.json`. The two cohorts' review cases and final verification are under `experiments/`. No training or reference promotion occurred.

- Track 11 completed on an L4 after two A100 attempts timed out. Both checkpoints, the two datasets, four JSON results and the code matched the remote SHA-256 hashes before shutdown. The local files are `checkpoints/track11_distribution.pt`, `checkpoints/track11_control.pt`, `data/score_holdout.npz` and `data/score_confirm.npz`. No new candidate was promoted. Section 16 of the report gives the run order and the forecast API.
- [Experiment report](EXPERIMENT_REPORT.md) sections 12–17 summarize the tournament, matched full-game study, search distillation, six-iteration extension, final-margin study and search decision audit. Start with PFSP-5A or Track 6 for future comparisons.
- All training histories and evaluation summaries are in `experiments/`. The experiment machine retains the candidate weights, restart files and teacher archive. The selected reference models are in the repository.
- The A100 was reclaimed after the first Track 10 match. The existing JSON was restored on an L4 with the matching checkpoints and all remaining tests completed. The extended training state is `checkpoints/track8_extended_resume.pt`. The corresponding weights are `checkpoints/track8_extended.pt`. Use `scripts/eval_track8_matched.py --extended` for this roster.

## Recovery for future runs


- Use Colab only for experiments, compilation and testing. For the current study use L4 only. Retry unavailable capacity about every 30 minutes. Check the existing assignment and detached jobs before allocating or launching anything.
- On a live VM inspect `/content/halali-ai/logs/` and `/tmp/<job>.{pid,rc}`. Attach with `scripts/colab_run_resilient.py --attach` to avoid duplicate launches. On a replacement, restore the latest code, compile the three C++ libraries and restore backups from this machine.
- Track 8 training commands use `python3 scripts/run_track8_matched.py --arm capped` or `--arm full`. Each arm restores its own `checkpoints/track8_<arm>_resume.pt`, including optimizer, scheduler, model, random state and compressed replay. Keep those restart files local. Copy the lightweight final checkpoints back to Colab for evaluation if necessary.
- Track 9 resumes from `data/track9_distill.npz` and `checkpoints/track9_distill_resume.pt`. Evaluations resume from the matching JSON files in `experiments/`.
- Verify saved results and weights against remote hashes before shutdown. Stop the VM at completion or when idle and verify the hourly rate and active assignment count.
