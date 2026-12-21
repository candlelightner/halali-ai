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
