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
