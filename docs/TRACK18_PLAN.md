# Track 18 research plan

Track 15 extended is the incumbent. Track 17 found that improving a supervised metric can leave playing strength unchanged. The central goal is additional playing strength per Colab compute unit. We will compare training changes against matched ordinary retraining, and assess deployment against the incumbent. Do not select candidates on the final confirmation boards.

## Resources and decision criteria

- L4 only. Start from the balance after the Track 17 shutdown. Plan up to 130 CU of work. Keep the remaining balance in reserve for confirmation or recovery. Log actual balance before each session, recheck after each stage and release idle runtimes. If capacity is unavailable check again about every 30 minutes.
- Training changes use three matched seeds. Share initialization, data splits, order, augmentation, optimizer schedule and training steps within a pair unless the intervention specifically changes one. Report the seed results. Do not present different shuffles of the same games as independent training corpora. Use public observations throughout.
- Use tuning data for method choices. In particular Track 17 diagnostics are known, so future final tests require new boards. Play to natural termination, swap colors on every board, and count a draw as half a win. Target 128 paired boards per seed at P64 for primary direct training comparisons, 384 pairs total. Use different board ranges for each seed and preserve pairs within comparisons. Report uncertainty conditional on fitted models, training seed variation, color results, elapsed time and costs. Flag exploratory analyses and multiple comparisons.
- Check higher budgets or matched latency for meaningful search changes. Compare promising models to the incumbent and outside opponents PFSP-5A and depth-4 on fresh boards. Require independent confirmation before changing the default. Do not promote for prediction metrics alone.
- Preserve checkpoints and restart data on this machine. Publish original sources and aggregate evaluation artifacts. Keep borrowed material out of the implementation. Record research references and distinguish hypotheses, implementation and observed effects.

## Six primary questions

These are resource estimates. A stage may use less and release its balance to a stronger candidate. The aim is one interpretable intervention per area, with important follow-ups tested separately.

| Area | Primary comparison | Planned CU |
|---|---|---:|
| Exploration and replay | Carry recent examples into a continuation versus resetting replay. Audit the unvisited-move penalty and noise, with controlled changes if the diagnostics warrant them. | 20 |
| Policy targets | Ordinary policy training versus extra weight for positions where deeper search changes the policy distribution. Test forced visits with corresponding pruning separately. | 25 |
| Value targets | Current outcome and search blend versus a multi-step value target on the same fresh, complete trajectories. Alternate perspectives correctly at every step. | 18 |
| Replay reanalysis | Reconstruct and verify a sample of Track 10, refresh it with the incumbent and compare against fresh games under a measured compute budget. Scale only if beneficial. | 20 |
| Search reuse | Measure per-tree exact public-state recurrence, then compare cached and uncached inference at fixed search effort. Use hit rates, numerical agreement and real timing before attempting shared tree statistics. | 12 |
| Public odds | Start from Track 6. Compare seven existing count planes plus three zeros with ten exact probability planes. Use identical input widths, warm start, training, selection and evaluation. | 15 |
| Confirmation | Fresh-board evaluation against outside opponents, seed replication and higher-budget checks of survivors. | 20 |

The quotas sum to 130 CU. The order can change to use existing data or keep a runtime productive. Keep the main 176-channel backbone fixed. A larger network, privileged tile access and a full search-graph rewrite are deferred pending evidence. There is no established universal noise threshold for Halali. Noisy root visits reflect deliberate exploration, so distinguish changes due to noise from corrections due to search. Compare policy targets on legal actions only. A stochastic flip is never a choice of its outcome.

## Sources and implementation boundaries

The shared Gemini report supplied a list of hypotheses. Its suggested numerical settings are not calibration results for Halali. Use independent implementations derived from the methods and this repository's own engine. No upstream implementation, datasets or weights accompany this plan.

- [KataGo methods](https://github.com/lightvector/KataGo/blob/master/docs/KataGoMethods.md) describes redistributing example weights by search surprise and auxiliary training targets. [Wu's paper](https://arxiv.org/abs/1902.10565) explains why forced exploration and policy-target pruning belong together. See the [upstream license and exclusions](https://github.com/lightvector/KataGo/blob/master/LICENSE).
- [Hsueh et al., Analyses of Tabular AlphaZero on Strongly-Solved Stochastic Games](https://dspace.jaist.ac.jp/dspace/bitstream/10119/18238/1/I-IKEDA-K0405-13.pdf#page=19) found limited differences over a range of noise weights in small games. The paper does not establish a harmful threshold of 0.15 for Halali.
- [Value targets in off-policy AlphaZero](https://ir.cwi.nl/pub/30870/30870.pdf) motivates evaluating alternative targets. In Halali, greedy move choice still requires expectations over unknown reveals.
- [Reanalyse](https://arxiv.org/abs/2104.06294) and [ReZero](https://arxiv.org/abs/2404.16364) motivate refreshing archived positions. A sampled refresh is a test of the underlying idea. ReZero also uses backward reuse, which needs separate evaluation.
- [KataGo graph search notes](https://github.com/lightvector/KataGo/blob/master/docs/GraphSearch.md) explain why sharing inference results and sharing search statistics are separate problems.
