# Track 18 results

## Search reuse and first-play urgency

On 21 December 2026 we tested the frozen Track 15 extended model on 1,024 public positions sampled by phase and side from Track 17 tuning games. The [audit](../experiments/track18_audit.json) records the seeds, inputs, sampling and timing runs. This set is reserved for diagnostics. See the [plan](TRACK18_PLAN.md) for the fresh-board strength tests.

A search with 128 simulations per move requested 129,190 evaluations, of which 2,596 (2.01%) repeated an exact input within the same tree. Another 1,122 repeated an input across trees in a batch and 5,526 repeated one from an earlier batch. We cached only the network outputs within a tree. All five paired runs gave identical visits, actions and root values. Padding to multiples of 16 left the same 132,096 evaluated batch slots. Cache lookup and copying reduced median throughput to 89.2% of baseline. Leave this cache disabled. Shared search statistics would be a different intervention and would need to preserve the flip distribution.

At 64 simulations, subtracting different amounts from the parent's current value before exploring a new move produced the following results. A reduction of zero still uses the parent's estimate. Agreement counts tied maxima in the 512-simulation reference as correct.

| Reduction | Agrees with P512 | Missed every P512 maximum | Unvisited prior mass | Policy total variation vs P512 |
|---:|---:|---:|---:|---:|
| 0 | 78.81% | 0.29% | 6.89% | 0.148 |
| 0.075 | 79.30% | 0.98% | 9.38% | 0.157 |
| 0.15 (current) | 79.30% | 1.07% | 11.83% | 0.166 |
| 0.30 | 80.18% | 2.25% | 16.80% | 0.198 |

The larger penalty concentrates visits. It also leaves more of the reference's best moves unexplored. The smaller penalty improves distributional agreement. Neither measure establishes a gain in playing strength. Keep the current setting for the first training comparisons. The audit used no root noise, so it cannot identify an optimal Dirichlet weight.

## First training study design

Each replica uses 512 fresh games, with 64 held out for testing and 64 for tuning. The incumbent searches at P128 on 45% of plies and P32 otherwise. A single random budget applies to all still-active games on each ply within a batch. We retain at most 64 distinct P128 decisions per game from ply six onward and omit forced moves. The value calculation uses every ply, including skipped and forced decisions. Held-out positions and their board symmetries are excluded from training within the replica.

Each fit runs 512 AdamW updates of 256 positions. All fits use the last update, a cosine learning rate schedule from 0.00004 to 0.000005 and identical symmetry draws within each replica. This is a fixed-data fine-tune. It isolates the interventions before a longer online training test.

| Comparison | What changes |
|---|---|
| Base vs parent | Ordinary retraining from Track 15 extended vs the frozen parent |
| Surprise vs base | Policy examples get half uniform weight and half weight proportional to KL of search visits against the frozen legal prior, normalized within game |
| TD vs base | Auxiliary utility target changes from 75% terminal and 25% current root to a multi-step return with λ = 0.7 |
| Carry vs reset | Both start on the first half of the training games. The second stage mixes both halves or drops the first half |
| Refresh vs base | Substitute a disjoint sample of historical public observations refreshed at P128 for fresh positions, matching learner updates |
| Odds vs counts | Expand Track 6 by ten zero-initialized channels and train on identical examples with ten public odds or seven counts plus three zeros |

The utility uses 92% win minus loss and 8% smooth margin, switching perspective after each ply. Only the WDL loss applies the 0.25 draw penalty. The auxiliary utility is zero-sum. Track 15 previously sampled the historical replay pool. The refresh comparison also changes the position mix and retains historical outcomes. It measures the effect of substituting replay at equal learner steps. Report generation costs separately. The input comparison uses a teacher that already has the odds feature.

The direct matches use three disjoint board ranges starting at 18,800,001 with stride 10,000, shared within each replica. Each pair swaps colors and plays to natural termination. The three seeds together give 384 pairs per comparison. All six comparisons are screening tests. Hold fresh boards for confirmation.

## Data collection and held-out predictions

The [fresh collection](../experiments/track18_fresh.json) retained 95,403 positions from 1,536 finished games. The [refresh](../experiments/track18_reanalysis.json) re-searched 32,768 historical positions from 446,194 distinct eligible observations. All sampled states round-tripped with identical encoded features and legal moves. The most visited action changed on 28.71% of positions. The old searches also differed in noise, pruning and budget. This percentage measures label drift.

Collection took 1,567 seconds including archive writes, about 61 retained rows per second. Refresh took 227 seconds including setup and writes, about 144 rows per second. At the observed 2.73 CU/hour these times correspond to approximately 1.19 CU and 0.17 CU respectively. Fresh games had some overlap with smoke tests. Refresh uses historical outcomes and does not provide new trajectories. The 24 fits took 559 seconds in total inside the fitting function, about 0.42 CU. These estimates omit time between stages and do not replace the billed balance.

The [training report](../experiments/track18_training.json) includes the three separate test sets, learning curves and checkpoint hashes. Each row below is an equal average over three replicas, with 64 held-out games each. Agreement allows any tied P128 maximum. The Brier score sums squared errors over the three win/draw/loss probabilities. Lower is better for every column except agreement.

| Model | Policy cross-entropy | Agreement | Brier | Root utility MSE | Margin MAE in points |
|---|---:|---:|---:|---:|---:|
| Track 15 extended | 1.7885 | 84.64% | 0.3114 | 0.0256 | 14.45 |
| Ordinary retraining | 1.7585 | 81.24% | 0.3590 | 0.1253 | 15.10 |
| Surprise | 1.7612 | 81.00% | 0.3564 | 0.1205 | 15.06 |
| TD | 1.7555 | 81.57% | 0.3340 | 0.0765 | 14.85 |
| Reset | 1.7608 | 81.25% | 0.3484 | 0.1061 | 14.86 |
| Carry | 1.7607 | 81.17% | 0.3545 | 0.1145 | 14.96 |
| Refresh | 1.7541 | 81.99% | 0.3386 | 0.0851 | 14.68 |
| Track 6 | 1.8573 | 76.36% | 0.3234 | 0.0671 | 15.07 |
| Counts from Track 6 | 1.7793 | 79.46% | 0.3674 | 0.1357 | 15.25 |
| Odds from Track 6 | 1.7790 | 79.57% | 0.3672 | 0.1351 | 15.25 |

Ordinary retraining improved policy cross-entropy while agreement and outcome prediction deteriorated. TD and refresh each reduced Brier error relative to ordinary retraining in all three replicas. Both remained worse than the frozen parent on all three. Root utility and agreement use the incumbent's own search as a reference and favor imitation. The Brier score uses game outcomes. The matched odds comparison shows little predictive separation. Playing strength remains an independent question.

## Follow-up on learning rate and number of independent games

In the first two replicas ordinary retraining lost to Track 15. The third baseline match agreed. This prompted the following exploratory study on new paired boards. In the first study, average tuning Brier error worsened at each checkpoint from 0.329 at update 128 to 0.384 at update 512, even as policy cross-entropy fell from 1.749 to 1.743. The original fixed-data learning rate of 0.00004 came from distillation. It was four times the starting self-play rate of Track 15. A single training split contained 384 independent games. About 24,000 positions shared these games' terminal outcomes.

Use the same Track 15 starting weights, loss, batch size, seed and augmentation sequence for each comparison. Test both 0.00004 and 0.00001 on a 512-update cosine schedule with a floor of 0.000005. At each rate compare update 64 with update 512 using a prefix of the same training run. In a separate fit, increase the number of training games from 384 to 1,152 at fixed 512 updates. This reduces average reuse from about 5.5 to 1.8 passes. Both sizes exclude all three replicas' tuning and test positions and their symmetries. All pooled fits share one dataset. The three seeds measure optimization variability for this arm.

All six versions face the frozen incumbent at P64 on 128 new paired boards per seed, starting at 19,100,001 with stride 10,000. Compare scores on the same boards, retaining both colors together. Report rate effects at each horizon, stopping effects at each rate and data-size effects at each rate. These pointwise intervals condition on the fitted models. Use independent confirmation before changing the incumbent.

## Scaling the number of online games

After the schedule study, three learners independently start from Track 15 extended with its original ten exact public odds planes and the same 1,152-game initial replay. Each learner plays eight generations of 512 new games at P128/32, 4,096 per learner and 12,288 new games total. The learners never exchange new trajectories. The model generates the next games after training on all prior batches. Collection uses fresh board seeds and separate random streams for search, budget, sampling and move temperature. Only public states enter the model. The same .45 full-search probability and noise-free search as the first fresh dataset isolate scaling from extra exploration changes.

A 500,000-row rolling window carries replay across generations, excluding every previous tuning and test game's observations under board symmetries. Each generation performs 128 updates of 256 sampled positions, starting at learning rate 0.00001 with cosine decay toward 0.000005 over all eight generations. The draw counts and unique sampled row counts distinguish replay reuse from the number of independent games generated. Each final model faces the frozen parent at P64 on 128 new paired boards, with disjoint ranges starting at 21,200,001 and stride 10,000. This is a practical test of the online procedure. The preceding fixed-update contrast isolates the effect of increasing the game count.

## First direct match results

The [six comparisons](../experiments/track18_direct.json) finished all 4,608 games. The first player earns one point for a win and half a point for a draw. Percentages are scores with both colors averaged over 384 pairs per row. The 95% intervals resample complete boards within each seed. They are conditional on three fitted models and unadjusted for screening six contrasts. Each seed column contains 128 pairs.

| First model vs opponent | Score | 95% interval | Blue | Brown | Seed 1 | Seed 2 | Seed 3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base vs Track 15 | 43.23 | 40.30–46.16 | 36.07 | 50.39 | 43.16 | 41.41 | 45.12 |
| Surprise vs base | 50.46 | 47.85–53.06 | 42.19 | 58.72 | 45.70 | 52.34 | 53.32 |
| TD vs base | 51.17 | 48.44–53.84 | 44.14 | 58.20 | 52.34 | 48.44 | 52.73 |
| Carry vs reset | 48.70 | 45.96–51.43 | 45.96 | 51.43 | 51.37 | 48.24 | 46.48 |
| Refresh vs base | 53.39 | 50.39–56.38 | 45.57 | 61.20 | 50.39 | 54.69 | 55.08 |
| Odds vs counts | 48.83 | 46.22–51.37 | 44.53 | 53.12 | 48.44 | 50.00 | 48.05 |

Ordinary retraining lost to the incumbent across all three seeds. Refresh is a candidate for replication against a stronger baseline. It had a positive point estimate in each seed but its interval just excludes 50% before multiplicity adjustment. It has no direct win here against the incumbent. Keep Track 15 extended. The odds comparison concerns the matched Track 6 fits only. The results do not isolate the effect of removing probabilities from Track 15.

Matches used 7,631 seconds of elapsed play, roughly 5.79 CU at the quoted rate. Matches 14 and 15 overlapped small smoke tests. Their timings include contention.

## Schedule and independent-game scaling results (`rate18`)

The [schedule and data-size study](../experiments/track18_schedule_games.json) finished all 18 match blocks (4,608 paired-color games at P64, 7,292 s elapsed, ~5.53 CU) with exit code 0. Each row averages 384 pairs (128 per seed) against the frozen Track 15 extended parent. Intervals are 95% pointwise whole-board bootstraps conditional on the three fits.

| Model vs Track 15 | Games | LR | Steps | Policy CE | Agree | Brier | Margin MAE | Score | 95% interval | Blue | Brown | Seed 1 | Seed 2 | Seed 3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Track 15 (parent) | — | — | 0 | 1.7885 | 84.64% | 0.3114 | 14.45 | 50.00 | — | — | — | — | — | — |
| `high_early` | 384 | 4e-5 | 64 | 1.7705 | 81.67% | 0.3022 | 14.33 | 47.46 | 44.73–50.26 | 42.84 | 52.08 | 46.68 | 44.53 | 51.17 |
| `high_late` | 384 | 4e-5 | 512 | 1.7589 | 81.11% | 0.3586 | 15.09 | 44.27 | 41.28–47.27 | 35.94 | 52.60 | 46.09 | 44.73 | 41.99 |
| **`high_pooled`** | **1,152** | **4e-5** | **512** | **1.7531** | 81.85% | 0.2994 | 14.11 | **51.69** | **49.02–54.30** | 43.23 | **60.16** | **50.39** | **50.78** | **53.91** |
| `low_early` | 384 | 1e-5 | 64 | 1.7915 | 81.05% | 0.3052 | 14.36 | 45.51 | 42.64–48.50 | 40.23 | 50.78 | 43.95 | 43.16 | 49.41 |
| `low_late` | 384 | 1e-5 | 512 | 1.7657 | 81.72% | 0.3122 | 14.43 | 48.05 | 45.31–50.72 | 40.36 | 55.73 | 47.27 | 47.66 | 49.22 |
| `low_pooled` | 1,152 | 1e-5 | 512 | 1.7632 | 82.04% | **0.2930** | **14.04** | 49.02 | 46.22–51.82 | 44.01 | 54.04 | 50.59 | 46.48 | 50.00 |

Paired contrasts on identical boards:
- **`high_pooled - high_late`:** **+7.42 pp** `[+3.45, +11.39]` (tripling independent games at `4e-5`).
- **`low_late - high_late`:** +3.78 pp `[-0.20, +7.75]` (lower rate mitigates 384-game overfitting).
- **`high_early - high_late`:** +3.19 pp `[-0.91, +7.36]`.
- **`low_pooled - low_late`:** +0.98 pp `[-2.60, +4.69]`.
- **`low_early - low_late`:** -2.54 pp `[-6.38, +1.24]`.
- **`low_early - high_early`:** -1.95 pp `[-5.93, +1.89]`.

Key takeaways:
1. **Independent game count is the dominant lever.** At `4e-5`, tripling games from 384 to 1,152 (~1.8 passes vs ~5.5) flipped a -5.73 pp loss into a **+7.42 pp** gain (`high_pooled` beat Track 15 on all 3 seeds: 50.39%, 50.78%, 53.91%, overall 51.69% `[49.02, 54.30]`). No single fit is promoted without fresh confirmation.
2. **Held-out Brier again diverges from match strength.** `low_pooled` had the lowest held-out Brier (0.2930) and margin MAE (14.04), yet scored 49.02% vs `high_pooled`'s 51.69%. Once enough independent games prevent overfitting, `1e-5` was too conservative to move policy strength (`1.7632` vs `1.7531` policy CE).
3. **Early fresh-optimizer / BatchNorm shock.** Even 64 updates at `1e-5` (`low_early`) worsened policy CE vs the frozen parent (`1.7915` vs `1.7885`) and scored 45.51% `[42.64, 48.50]`, likely due to fresh AdamW (`m=v=0`, no warmup) plus rapid `BatchNorm2d` running-stat shift on a small 384-game batch. Future runs add linear LR warmup and restore Track 15's `fate_loss=0.25` and `batch_size=512`.

## Pooled replay refresh confirmation (`mix18`)

The [pooled replay mixture study](../experiments/track18_mix_games.json) tested substituting all 32,768 eligible refreshed Track 10 rows into the 1,152-game fresh pool (71,527 total training rows, retaining all 1,152 fresh games) at `lr=1e-5`, 512 updates, across three matched seeds. Both smoke checks and all 9 production match blocks (2,304 paired-color games at P64, 3,675 s elapsed, ~2.79 CU) finished with exit code 0.

On held-out test sets, `mix` reached the highest policy agreement (`83.00%` vs `low_pooled` `82.04%`), lowest margin MAE (`14.03` vs `14.04`), `policy_ce = 1.7592`, and `brier = 0.2941` (`low_pooled`: `0.2930`). In paired-color matches on fresh boards (seed 22,100,001, stride 10,000):

| Comparison | Score | 95% interval | Blue | Brown | Seed 1 | Seed 2 | Seed 3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mix` vs `low_pooled` | 51.04 | 48.37–53.71 | 45.05 | 57.03 | 51.37 | 52.54 | 49.22 |
| `mix` vs Track 15 | 49.74 | 46.81–52.60 | 43.62 | 55.86 | 47.27 | 51.95 | 50.00 |
| `low_pooled` vs Track 15 | 50.52 | 47.72–53.32 | 45.05 | 55.99 | 53.12 | 48.63 | 49.80 |
| `mix - low_pooled` (vs Track 15) | -0.78 pp | -4.49 to +2.86 | — | — | — | — | — |

Takeaway: once the fresh dataset scales to 1,152 independent games, substituting historical refreshed replay yields no meaningful gain over fresh games alone (`51.04% [48.37, 53.71]` direct; `-0.78 pp [-4.49, +2.86]` vs Track 15). Combined with `rate18` (`high_pooled` at `4e-5` = **51.69%**, all 3 seeds > 50%; `low_pooled` at `1e-5` = 49.02% / 50.52% across two board blocks), the primary ceiling-breaker is scaling **fresh diverse online games with sufficient learning rate and restored Track 15 regularization (`fate_loss=0.25`, `bs=512`, exploration)** rather than reusing historical Track 10 positions. Track 15 extended remains incumbent.

## Chance-node exploration and FPU audit on natural endings (`chance18`)

In `ChanceMode::Baseline` (`halali/fast_mcts.cpp`), `select_outcome_slot()` always expands the highest-probability unrevealed tile first (`TREE`), requiring ~8–10 visits on a single flip before rare high-impact tiles (`BEAR`, `LUMBERJACK`, specific `HUNTER` orientations) are simulated. Using [eval_chance_track18.py](../scripts/eval_chance_track18.py) (zero training, frozen Track 15 extended on both sides), we compared `HALALI_CHANCE_MODE=mixed`, `HALALI_CHANCE_MODE=randomized`, and `fpu_reduction=0.075` against `baseline` (`fpu=0.15`) on fresh paired boards with natural endings (128 pairs at P64 seed 23,100,001 and 128 pairs at P128 seed 23,200,001; 1,536 games total, 3,479 s elapsed, ~2.64 CU; [results](../experiments/track18_chance_games.json)).

| Comparison | Budget | Score | 95% interval | Blue | Brown | Margin | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mixed` vs `baseline` | P64 | 48.63 | 43.75–53.52 | 44.53 | 52.73 | -1.20 | 410 |
| `randomized` vs `baseline` | P64 | 54.10 | 48.83–59.18 | 48.05 | 60.16 | +0.18 | 359 |
| `fpu=0.075` vs `baseline` | P64 | 50.20 | 45.51–54.88 | 38.28 | 62.11 | +0.05 | 362 |
| **`mixed` vs `baseline`** | **P128** | **56.45** | **51.17–61.72** | **49.61** | **63.28** | **+1.54** | 906 |
| `randomized` vs `baseline` | P128 | 50.98 | 45.70–56.25 | 40.23 | 61.72 | +0.21 | 697 |
| `fpu=0.075` vs `baseline` | P128 | 48.83 | 44.34–53.32 | 37.89 | 59.77 | -0.10 | 745 |

Paired contrasts at P128: `mixed - fpu075 = +7.62 pp [+0.20, +15.04]`, `mixed - randomized = +5.47 pp [-1.76, +12.89]`.

Takeaway: lowering FPU to 0.075 gave no strength gain (`50.20%` P64, `48.83%` P128) — keep `fpu=0.15`. Removing the Tree-first blindspot via **`mixed` chance-node sampling scored 56.45% `[51.17, 61.72]` at P128** with zero training (note: single 128-pair block across 6 screening comparisons; requires fresh confirmation at P128+ before changing the default search mode, and note `mixed` ran ~20–25% slower wall-time than `randomized`/`fpu075` at P128). Adopted `--chance-mode mixed --fpu 0.15` for `online_track18_v2` self-play data generation at P256/48 while keeping evaluation gates at equal `baseline` search to isolate pure weight gains.

## Fixed online self-play RL (`online_track18_v2`, 12,288 new games across 3 seeds)

To fix the bottlenecks and recipe regressions identified in the Track 18 pipeline audit, [online_track18_v2.py](../scripts/online_track18_v2.py) ran three independent learners (`v2_0`, `v2_1`, `v2_2`) from frozen Track 15 extended for 8 generations × 512 games each (**4,096 new independent games per learner; 12,288 total**). Each learner used a rolling 384-game queue, `P256/48` search (`full_prob=0.45`, `--chance-mode mixed`), 93–97% eligible row retention (~49K rows/gen, `inv_sqrt` game weighting), restored `fate_loss_weight=0.25` (D4-equivariant 49×4 tile fates), consistent `draw_contempt=0.25`, `dirichlet_eps=0.14`, `rand_open_prob=0.15`, `policy_prune_eps=0.015`, `batch_size=512`, `updates_per_gen=256`, `capacity=220,000`, `recency_frac=0.35`, and cosine `lr=2.5e-5 → 5e-6` with 32-step warmup.

All three learners finished with exit code 0 ([rep 0](../experiments/track18_v2_0.json), [rep 1](../experiments/track18_v2_1.json), [rep 2](../experiments/track18_v2_2.json)) and faced frozen Track 15 extended at equal `baseline` search on 128 fresh paired boards per seed at both P64 and P128 (1,536 evaluation games total; [arena report](../experiments/track18_v2_games.json)).

| Budget | Score vs Track 15 | 95% interval | Blue | Brown | Margin | Seed 1 | Seed 2 | Seed 3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gen-7 tuning gates (P64, 64 pairs/seed) | 53.52 | — | — | — | +1.73 | 53.52 | 53.12 | 53.91 |
| **Final arena P64 (384 pairs)** | **52.73** | **49.67–55.66** | 44.53 | 60.94 | **+1.10** | 57.03 | 48.44 | 52.73 |
| **Final arena P128 (384 pairs)** | **49.02** | **46.09–51.95** | 39.32 | 58.72 | -0.25 | 43.95 | 54.49 | 48.63 |

### Held-out calibration and policy-noise diagnosis (`diag_track18_v2`)

Evaluating all Track 18 candidate families on the three identical held-out Track 18 test sets ([diagnostic report](../experiments/track18_diag.json)) pinpointed why `v2` did not break cleanly past Track 15 at P128:

| Model family (3-seed mean) | Policy CE | Agreement | Brier | Outcome CE | Root MSE | Margin MAE |
|---|---:|---:|---:|---:|---:|---:|
| Track 15 extended (parent) | 1.7885 | **84.64%** | 0.3114 | 0.5743 | **0.0256** | 14.45 |
| `high_pooled` (1,152 noise-free, `4e-5`) | **1.7532** | 81.81% | 0.2996 | 0.5327 | 0.0454 | 14.07 |
| `low_pooled` (1,152 noise-free, `1e-5`) | 1.7632 | 82.06% | **0.2935** | **0.5189** | 0.0297 | 14.03 |
| `mix` (1,152 + refresh, `1e-5`) | 1.7591 | 82.91% | 0.2943 | 0.5205 | 0.0307 | 14.03 |
| `v2` (4,096 noisy `dirichlet=0.14`, `P256`) | **1.8013** | **81.21%** | 0.2973 | 0.5370 | 0.0392 | **14.01** |

Key diagnosis:
1. **`v2` substantially improved value & margin calibration** over Track 15 across every seed (Brier `0.3114 → 0.2973`, outcome CE `0.5743 → 0.5370`, margin MAE `14.45 → 14.01`, with `v2_2` reaching 13.96).
2. **However, `v2` worsened held-out `policy_ce` (`1.7885 → 1.8013`) and agreement (`84.64% → 81.21%`)** compared to both Track 15 and noise-free `high_pooled` (`1.7532`). Injecting `dirichlet_eps=0.14` at the root without KataGo **forced playouts + policy target pruning** (Wu 2019) smeared the visit-distribution policy targets, while training at `P256` remained shallower than Track 15 extended's own `P512` self-play targets.
3. **Next algorithmic lever:** Implement KataGo **forced playouts + policy target pruning** (plus `alpha = 10/n_legal`) in `halali/fast_mcts.cpp` and scale self-play targets to **P512/64** (so exploration does not corrupt policy targets and search targets exceed the incumbent's training depth). Keep Track 15 extended as incumbent.

## Fresh-board confirmation of `mixed` chance search and outside opponents (`confirm18`)

To test whether `chance18`'s 128-pair screening spike (`56.45%` at P128) held on unseen confirmation boards and generalized against outside opponents, [confirm_track18.py](../scripts/confirm_track18.py) ran 1,536 paired-color games at P128 (natural endings, 4,631 s elapsed, ~3.51 CU; [results](../experiments/track18_confirm_games.json)). All 96 Track 18 artifacts matched remote SHA-256 hashes before `halali-study` was automatically released (`0 active assignments`, `0.00 CU/hr`, `107.94 CU` remaining).

| Comparison (P128, fresh confirmation boards) | Pairs | Score | 95% interval | Blue | Brown | Margin |
|---|---:|---:|---:|---:|---:|---:|
| Track 15 (`mixed`) vs Track 15 (`baseline`) | 256 | 50.20 | 46.58–53.81 | 41.60 | 58.79 | +1.13 |
| Track 15 (`mixed`) vs `PFSP-5A` | 128 | 58.20 | 53.12–63.48 | 45.70 | 70.70 | +4.76 |
| Track 15 (`baseline`) vs `PFSP-5A` | 128 | 60.16 | 55.08–65.23 | 49.61 | 70.70 | +3.91 |
| Track 15 (`mixed`) vs `depth-4` | 128 | 65.43 | 59.96–70.90 | 53.91 | 76.95 | +0.18 |
| Track 15 (`baseline`) vs `depth-4` | 128 | 61.72 | 57.03–66.60 | 57.42 | 66.02 | -1.86 |

Paired contrasts on identical boards:
- `mixed - baseline` vs `PFSP-5A`: **-1.95 pp** `[-8.59, +4.69]`
- `mixed - baseline` vs `depth-4`: **+3.71 pp** `[-2.93, +10.16]`

Takeaway: fresh confirmation refuted the 56.45% screening spike — `mixed` vs `baseline` is essentially neutral on unseen P128 boards (`50.20% [46.58, 53.81]`, with a modest positive margin trend `+1.13` and `+3.71 pp` vs `d4` offset by `-1.95 pp` vs `PFSP-5A`). Keep `baseline` as the default search mode and keep **Track 15 extended** as the incumbent (comfortably ahead of both outside baselines at P128: **60.16%** vs `PFSP-5A` and **61.72%** vs `depth-4`).

## Deep P512/64 self-play with KataGo forced playouts & pruning (`v3rep0`)

To test raising self-play search depth to `P512/64` alongside KataGo forced playouts (`k=2.0`), policy target pruning (`halali/fast_mcts.cpp`), and legal-move-scaled Dirichlet noise (`alpha = -10.83`), `online_track18_v2.py --tag v3` ran replicate 0 for 8 generations × 512 games (**4,096 new independent games**, `active_games=224`, `baseline` chance mode, `fate_loss=0.25`, `lr=2.5e-5 → 5e-6`, `bs=512`, `updates_per_gen=256`, `recency_frac=0.35`, with live per-generation held-out evaluation; [report](../experiments/track18_v3_0.json), [arena](../experiments/track18_v3_games.json)).

- **Held-out trajectory (gen 0 → gen 7):** `brier` improved steadily as the 220K window filled (`0.3294 → 0.2996`, beating Track 15's `0.3114`) and `margin_mae` improved `14.57 → 14.01` (vs Track 15's `14.45`). However, `train pi` (`2.2305 → 2.4108`) and held-out `policy_ce` (`1.8152 → 1.8994`, `agree` `82.99% → 79.90%`) drifted monotonically upward — in Halali's ~27-move positions with many near-equal flips, `forced_playout_k=2.0` + `dirichlet_eps=0.14` without `policy_prune_eps` kept ~17 moves active per root (`entropy=2.016`), producing a positive-feedback policy-flattening loop.
- **Periodic P64 tuning gates (64 pairs each vs Track 15):** all 4 gates were positive — gen 1 **54.30%** (`m=+2.71`), gen 3 **53.12%** (`m=+2.58`), gen 5 **50.39%** (`m=-0.85`), gen 7 **59.77%** (`m=+3.37`).
- **Final fresh arena (128 pairs each vs Track 15 extended, equal `baseline` search):**
  - **P64:** **50.98% `[45.70, 56.05]`** (Blue 37.89%, Brown 64.06%, margin -0.30).
  - **P128:** **51.56% `[46.29, 56.64]`** (Blue 45.70%, Brown 57.42%, margin +0.62) — first online run positive at both P64 and P128, though CIs still span 50%.

Follow-up (`v4rep0`, running now): identical `P512/64` setup with **zero root Dirichlet noise (`dirichlet_eps=0.0`, `forced_playout_k=0.0`)** and **`policy_prune_eps=0.02`** to eliminate the policy-flattening loop while relying on Halali's natural random deals, 15% random openings, and temperature for trajectory diversity. Track 15 extended remains incumbent.

## Noise-free P512/64 self-play (`v4rep0`) and Track 18 plateau synthesis

`online_track18_v2.py --tag v4` ran 8 generations × 512 games (**4,096 new independent games** @ `P512/64`, `dirichlet_eps=0.0`, `forced_playout_k=0.0`, `policy_prune_eps=0.02`, otherwise identical to `v3rep0`; [report](../experiments/track18_v4_0.json), [arena](../experiments/track18_v4_games.json)). All 24 artifacts (`v3_0` + `v4_0`) matched remote SHA-256 digests before automatic L4 shutdown (`0 active assignments`, `0.00 CU/hr`, `82.84 CU` remaining; `59.03 CU` usable above the `23.81 CU` reserve).

- **Held-out trajectory (gen 0 → gen 7):** Eliminating root noise immediately dropped `ho_ce` below Track 15 (`1.7885 → 1.7562` on gen 1) and improved `ho_brier` (`0.3197 → 0.2983`) and `ho_mae` (`14.75 → 14.24`). However, without root noise, `policy_prune_eps=0.02` triggered the **mirror-image policy-sharpening collapse**: `train pi` plunged monotonically every generation (`1.8233 → 1.5515`), `ho_agree` dropped `82.25% → 79.37%`, and `ho_ce` drifted back up to `1.7888`.
- **Periodic P64 tuning gates (64 pairs each vs Track 15):** gen 1 **46.48%** (`m=-2.20`), gen 3 **44.14%** (`m=-0.85`), gen 5 **47.66%** (`m=+0.55`), gen 7 **51.17%** (`m=+1.04`).
- **Final fresh arena (128 pairs each vs Track 15 extended, equal `baseline` search):**
  - **P64:** **53.71% `[48.63, 58.79]`** (Blue 46.88%, Brown 60.55%, margin **+2.12** `[-0.32, +4.60]`).
  - **P128:** **51.37% `[46.09, 56.45]`** (Blue 42.97%, Brown 59.77%, margin **+1.90** `[-0.93, +4.62]`).

**Track 18 synthesis:** Both `v3_0` (flattening, P128 **51.56%**) and `v4_0` (sharpening, P128 **51.37%**, P64 **53.71%**) confirmed that vanilla PUCT fine-tuning of the 176-channel Track 15 extended checkpoint plateaus at roughly **~51.4%–51.6%** at P128 (~+10 Elo) even with 4,096 P512/64 games and substantially improved Brier (~0.298). Track 15 extended remains incumbent. See [PLATEAU_RESEARCH.md](PLATEAU_RESEARCH.md) for the full cross-game literature analysis (Chinese Dark Chess / Banqi, Xiangqi, Suphx, DeepNash, KataGo, Gumbel AlphaZero) and the ranked Track 19 roadmap within the remaining ~59 CU budget.
