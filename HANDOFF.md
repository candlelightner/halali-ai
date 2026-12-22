# Halali AI experiment handoff

## Live Status — 22 December 2026, 13:27 Vienna

**Overnight Track 18 campaign complete; L4 cleanly released.** Colab reports **zero active assignments, 0.00 CU/hour, and 107.94 CU remaining** (84.13 CU usable above the 23.81 CU reserve; ~45.87 CU spent across all of Track 18 so far). All **96/96 artifacts** matched remote SHA-256 hashes before automatic shutdown (`halali-confirm18-guard`). Local `/` has 1.7 GB free; `/mnt/storage` (40 GB `ext4`) has 37 GB free.

- **All six overnight Track 18 studies finished with exit code 0** and are published in [docs/TRACK18_RESULTS.md](docs/TRACK18_RESULTS.md):
  1. `rate18` (4,608 games): tripling independent games (384 → 1,152) at `lr=4e-5` jumped **+7.42 pp `[+3.45, +11.39]`** (`high_pooled` **51.69% `[49.02, 54.30]`**, winning all 3 seeds: 50.39%, 50.78%, 53.91%); `low_pooled` (`1e-5`) scored 49.02% `[46.22, 51.82]`.
  2. `mix18` (2,304 games): substituting refreshed Track 10 replay into 1,152 fresh games at `1e-5` gave no clear gain (`51.04% [48.37, 53.71]` direct; `-0.78 pp [-4.49, +2.86]` vs Track 15).
  3. `chance18` (1,536 games): `fpu=0.075` flat (`50.20%` P64, `48.83%` P128); `mixed` screened at `56.45% [51.17, 61.72]` at P128.
  4. **3-seed `online_track18_v2` (12,288 new games @ P256/48 + 1,536 eval games):** P64 **52.73% `[49.67, 55.66]`** (`m=+1.10`, seeds `57.03 / 48.44 / 52.73`; all 3 gen-7 gates >53%), P128 **49.02% `[46.09, 51.95]`** (`m=-0.25`, seeds `43.95 / 54.49 / 48.63`).
  5. **Held-out diagnosis (`diag_track18_v2`):** `v2` strongly improved value/margin calibration (**Brier `0.3114 → 0.2973`**, outcome CE `0.5743 → 0.5370`, **margin MAE `14.45 → 14.01`**), **but worsened `policy_ce` (`1.7885 → 1.8013`)** vs both Track 15 and noise-free `high_pooled` (`1.7532`), diagnosing root Dirichlet noise smearing without KataGo policy target pruning + `P256` targets being shallower than Track 15's `P512`.
  6. **`confirm18` (1,536 games @ P128, fresh confirmation boards):** Refuted the `mixed` P128 screening spike (**50.20% `[46.58, 53.81]`** on 256 pairs, `m=+1.13`; `-1.95 pp` vs `PFSP-5A`, `+3.71 pp` vs `depth-4`). Track 15 extended (`baseline`) remains strong against outside baselines at P128 (**60.16%** vs `PFSP-5A`, **61.72%** vs `depth-4`) and remains the incumbent.
- **Recommended next step:** Bind-mount `checkpoints/` and `data/` onto `/mnt/storage/halali-ai/` (freeing ~2.3 GB on `/`), implement KataGo **forced playouts + policy target pruning** (plus `alpha = 10/n_legal`) in `halali/fast_mcts.cpp`, and run **`online_track18_v3`** at **`P512/64`** (optionally with `TD(λ=0.7)` and 20% PFSP league opponents).

---

## Handoff to Agy — 21 December 2026, 23:26 Vienna

The user is transferring monitoring and research to Agy now. Codex hourly recovery was stopped and the cloud task is paused. Existing experiment jobs and their backup and shutdown services were deliberately left running. Take over the existing L4. Do not start a second session or duplicate the queue.

### Live state and immediate checks

Local repo `/home/dirigent/halali-ai`, remote `/content/halali-ai`, Colab session `halali-study` on L4. At handoff Colab reported 145.47 CU at 2.73 CU/hour. Track 18 started with 153.81 CU. Keep at least 23.81 CU in reserve across all sessions. Use L4 only for experiment execution. Retry unavailable capacity about every 30 minutes. Use the local machine for editing, transport, backups and reporting. Publish code and aggregate results only. Keep weights, replay, operational logs and restart files private.

```bash
cd /home/dirigent/halali-ai
colab sessions
colab usage
systemctl --user is-active halali-rate18-monitor.service halali-online18-monitor.service halali-online18-guard.service
tail -n 5 logs/rate18.tmp logs/online18_guard.tmp
colab ssh -s halali-study -- 'cd /content/halali-ai && tail -n 4 logs/rate18.log logs/online18.log && ps -C python3 -o pid,etime,cmd'
```

- **study18 finished with exit code 0.** All 1,536 games, 95,403 retained positions, 32,768 refreshed rows, 24 fits and 4,608 direct games are backed up. Results and code are published. See [measurements](docs/TRACK18_RESULTS.md) and [full goal](docs/TRACK18_PLAN.md).
- **rate18 is running.** The 18 fitted checkpoints all verified locally. At least one of 18 match blocks had completed remotely at 23:25. The arena process was PID 37110. Confirm progress in `logs/rate18.log` and `experiments/track18_schedule_games.json` on Colab. The local report can lag. Wait for all 4,608 games, the paired contrasts and `/tmp/rate18.rc` equal to 0. Check scores versus Track 15 and the differences between matched conditions. Publish the final report with uncertainty and update this file.
- **online18 is already queued.** Its wrapper PID 38885 waits for successful rate18 completion, then runs `scripts/online_track18.py` and its `--arena` mode. This adds 4,096 new self-play games per learner, 12,288 total, across 3 runs, followed by 768 paired-color evaluation games. Smoke training, completed checkpoint reload and arena passed. Recheck `/tmp/online18.rc`, the online logs, the three learner reports and `experiments/track18_online_games.json`. Inspect the current command and PID before any restart. All three learners start from Track 15 extended and retain the same 1,152-game training pool. Their subsequent games are independent.
- **Backups and release.** The rate18 monitor polls now. The online18 monitor starts polling when that monitor exits. The online18 guard owns automatic shutdown, polls roughly every 125 seconds and covers 87 files from all three studies. The previous guards exited on deliberate ownership transfer and may appear failed in systemd. The guard checks local and remote SHA-256, current ownership, successful exit and absence of other Halali Python jobs before stopping this session. Its timeout is around 10:06 Vienna on 22 December. On failure it leaves the VM running. Check `logs/online18_guard.tmp` and confirm zero active assignments and 0 CU/hour after shutdown. Local disk had about 1.8 GB free. Do not delete user files. A temporary SSH 429 or observation timeout is common when a monitor is polling. Retry after a delay. Verify remote processes, logs, owner and exit codes before recovery. If restarting after interruption, restore the matching reports, checkpoints, inputs and generation archives first. The launch lock is `/tmp/halali-study-launch.lock` locally. See scripts/colab_finish_verified.py for ownership requirements.

### What the user wants next

The user means more independent games when scaling training, including online RL. Report unique games, reuse and compute spent. Keep the 46-plane architecture including exact reveal probabilities in both sides. The incumbent is `checkpoints/track15_extended.pt`. The current schedule study compares both 0.00004 and 0.00001 at 64 or 512 updates, and 384 vs 1,152 training games at fixed 512 updates. The pooled runs share one dataset. The low-rate pooled fit had a mean held-out Brier of 0.2930 vs 0.3122 for low-rate 384 games and 0.3114 for the frozen parent. These are prediction metrics. Wait for match evidence before promotion.

**Priority follow-up prepared but untested and not queued.** The user approved testing replay refresh with 1,152 games at the lower rate. The original refresh scored 53.39% [50.39, 56.38] against ordinary retraining, which itself scored 43.23% against the incumbent. `scripts/mix_track18.py` is on both machines with matching hashes. It replaces randomly selected rows with eligible refreshed examples, retains coverage of all 1,152 fresh games and pairs each mix fit with the matching low-rate pooled control and Track 15. Use the smoke commands first on L4. Production needs the three fresh NPZs, reanalysis NPZ, training and schedule JSONs, Track 15 extended, the three low_pooled checkpoints and compiled engine. Smoke inputs are in the current VM's logs directory. If this VM disappears, regenerate the smoke inputs with the earlier collection, reanalysis, training and schedule scripts in smoke mode.

```bash
python3 -u scripts/mix_track18.py --smoke
python3 -u scripts/mix_track18.py --smoke --arena
python3 -u scripts/mix_track18.py
python3 -u scripts/mix_track18.py --arena
```

The current guard does not cover the mix study. Give it its own supervised session after verified release, or coordinate an explicit guard transfer before adding work. Back up `checkpoints/track18_mix_{0,1,2}.pt`, `experiments/track18_mix.json` and `experiments/track18_mix_games.json`. Check them against remote hashes. Other open work includes noise settings, forced exploration paired with pruning, any warranted optimization follow-up, and independent confirmation against PFSP-5A and depth 4. No new incumbent has been established.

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
