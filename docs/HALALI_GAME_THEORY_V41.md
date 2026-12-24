# Critique: Game Theory, Search, Model, and Track 19 RL

## 1. Halali Game-Theory Blind Spots

### 1.1 The terminal utility is neither true WDL nor a consistent margin objective

The engine’s true payoff is terminal sign only:
\[
u(s)=\operatorname{sign}(\text{score}_{\text{Blue}}-\text{score}_{\text{Brown}})\in\{-1,0,+1\}.
\]
Yet `fast_mcts.cpp::terminal_value_for_player` optimizes
\[
u_w(s,p)=(1-w)\cdot \text{winner}_p+w\cdot\tanh\!\left(\frac{\text{score}_p-\text{score}_{1-p}}{30}\right).
\]

Two problems are mathematical, not cosmetic:

1. **No-progress “draw with unequal scores” is mispriced.**  
   In `finalize_ply`, `no_progress_plies >= 100` sets `winner=0` regardless of scores. For a normal endgame tie, `score_winner` can be zero only when scores are equal, so the margin term vanishes. For a no-progress draw, scores can be unequal, and the backup returns
   \[
   w\tanh\!\left(\frac{\Delta}{30}\right)\neq 0.
   \]
   A drawn game is therefore valued as a win for the player ahead  in the stalled position if $w>0$. This directly changes Chicken/war-of-attrition equilibria: a player leading in points gets a strictly positive outside option from forcing a 100-ply no-progress draw, whereas true WDL assigns zero value to any draw. This is especially dangerous because `gen_search` uses `score_weight=0.12` while gates use `0.08`, so the draw distortion differs between data generation and evaluation.

2. **Margin shaping inside decisive outcomes is a different zero-sum utility.**  
   If used, it must be consistent across: terminal backup, WDL targets, `score_out`, `st_score`, search settings, and evaluation. Currently:
   - `wdl_cls` supplies one-hot natural terminal WDL targets;
   - `td_v` is clipped and mixed in with TD values that may themselves be score-shaped by search;
   - search uses `score_weight=0.12` for data collection and `0.08` for gates;
   - `score_out` trains on `final_margin / 30` linearly, while terminal search uses `tanh(margin/30)`.
   
   These are three different objectives for the same score margin. The ordering “win > draw > loss” survives small $w$ for normal endgames, but the induced preference between “safe small win” and “risky large win”, and between “loss by 1” and “loss by 50”, is not the Halali objective.

3. **The TD-derived WDL soft targets have zero draw mass.**  
   In `sample_batch_from_buf`:
   ```python
   w_td[:, 2] = 0.5 * (1.0 + tv)
   w_td[:, 0] = 0.5 * (1.0 - tv)
   # w_td[:, 1] remains 0.0
   wdl_np = 0.45 * w_term + 0.55 * w_td
   ```
   A scalar TD value $v\in[-1,1]$ does not determine a three-way WDL distribution: $(1-v)/2$ and $(1+v)/2$ implicitly force draw probability to zero. For a terminal draw with $v\approx 0$, the target becomes
   \[
   0.45\,[0,1,0]+0.55\,[0.5,0,0.5]=[0.275,0.45,0.275],
   \]
   not $[0,1,0]$. The WDL head is therefore systematically under-trained on draws. The win-minus-loss difference may still approximate the intended scalar value when the softmax fits the soft target, but draw calibration, Brier/log-loss, and any draw-based analysis or bonus are corrupted. Train WDL from terminal categorical outcomes, train a separate scalar value from TD($\lambda$), or explicitly predict a draw probability and reconstruct WDL without zeroing the draw class.

### 1.2 Asymmetric Blue/Brown dynamics are more extreme than generic material features

The capture relation is highly asymmetric:

| Mover | Range | Captures |
|---|---:|---|
| Blue Bear (×2, 10 pts) | 1 | Brown Lumberjack, Hunter |
| Blue Fox (×6, 5 pts) | 7 | Pheasant, Duck only |
| Brown Lumberjack (×2, 5 pts) | 1 | Tree only |
| Brown Hunter (×8, 5 pts) | 7 | Bear, Fox, Pheasant, Duck, **only in fixed facing direction** |

Consequences often missed:

- **Brown has eight long-range attackers against Blue’s two short-range anti-Brown Bears.** Blue’s Foxes are range-7 but completely harmless to Brown pieces; they are 5-point prey for Hunters. Brown’s Lumberjacks are harmless to Blue pieces; they are 5-point prey for Bears, but they are the only way to remove Trees.
- **Hunter orientation is fixed for the tile’s lifetime**, not tied to movement direction. A `HUNTER_N` can move any direction but only captures north. The game is therefore a directional ray-control game: a Bear adjacent to a Hunter’s side/back is safe from that Hunter and can capture it; a Bear anywhere on the Hunter’s unobstructed facing ray can be sniped from distance 7. A generic symmetric “piece value + mobility” representation misses this.
- **Trees are 15/48 tiles and static blockers.** They block Hunter rays, Fox rays, exits, and gates. Lumberjack’s value is not 5 points plus a tree capture; it is the unique ability to alter line-of-sight and open/close exit gates. Conversely, a Lumberjack on an open Hunter lane is easy prey for a Bear and cannot fight back.
- **Neutral birds are shared tempo tokens**, not merely 2/3-point targets. Both players can move them. Moving a bird sets `frozen_bird_sq` for the opponent’s immediately following ply, so the mover effectively reserves that bird as a waiting move for one round unless the opponent captures it or resets the freeze by flipping/moving another bird. This is strategically central to stalling and Chicken positions.
- **Color asymmetry is not reported.** `run_gate_eval` reports overall paired score, CI, margin, blow50, losses, and mean plies, but no Blue-side vs Brown-side split and no per-seed results. A paired aggregate can hide a candidate that wins all Blue games and loses all Brown games, or vice versa. AGENTS explicitly requires color splits, per-seed scores, and 95% CI.

Also verify the official Hunter tile composition. The engine stores only one base count `unrevealed_counts[HUNTER]` and splits the next hunter reveal probability equally across four orientations:
\[
P(\text{Hunter}_d)=\frac{\text{unrevealed\_hunter}}{4N}.
\]
This is exact only if the eight Hunter orientations are generated i.i.d. uniform at setup (as `halali_reset` does). If the physical tile set has a fixed orientation mix, e.g. two of each direction, then the current 7-vector is not a sufficient public state: conditional orientation probabilities change after revealed oriented Hunters, and the engine would allow impossible observation histories with more than two of an orientation. In that case the exact public state must track four remaining Hunter-orientation counts, not one base count.

### 1.3 Hypergeometric flip risk and Chicken/waiting-game equilibria

The public posterior over face-down tiles is exchangeable:
\[
P(\text{tile at } s=t\mid\mathcal{H}_{\text{public}})
=\frac{r_t}{\sum_u r_u},
\qquad s\in\text{face-down squares}.
\]
The C++ chance nodes correctly update `unrevealed_counts` along a path, so the per-path marginal is exact under the i.i.d. shuffle assumption. However:

1. **The strategic risk of a flip is positional, not just marginal.**  
   The global 10 odds planes are broadcast constants, identical at every face-down square. The real action value is
   \[
   Q_{\text{flip}}(s)=\sum_t P(t)\,V\bigl(\text{state with }s\leftarrow t\bigr),
   \]
   and the individual terms differ wildly by geometry:
   - revealing `HUNTER_N/E/S/W` can immediately expose a Blue Bear/Fox on that unobstructed facing ray to the opponent’s next move;
   - revealing `BEAR`/`FOX`/`LUMBERJACK` may create an immediate capture or block a ray;
   - revealing `TREE` may permanently block a gate or a Hunter lane;
   - revealing a bird changes the frozen-bird/tempo state.
   
   Unless the `track17_features` tactical planes explicitly encode per-square, per-outcome counterfactual danger and benefit maps, the network only sees the marginal odds and must rediscover these interactions through attention and expensive chance-node enumeration. Add public-only maps such as: for each face-down square and each Hunter orientation, the value of own pieces that would become immediately capturable; whether revealing each tile opens/blocks a gate or a ray; and the probability-weighted expected flip risk. These are cheap CPU features and directly target the “suicidal flip” failure mode.

2. **Low-visit chance-node Q-values are biased.**  
   In baseline chance mode, a flip is selected by `argmax p_k(N+1)-v_k` and its action value is the visit-weighted average of visited outcome values. At low simulation counts, a risky outcome may be unvisited, so the flip looks safer than its exact expectation. This is severe under Gumbel-Top-m with small per-action visit allocations: top-m candidates may receive only a handful of simulations before halving. Stratified/grouped/systematic sampling reduces outcome imbalance, but still does not eliminate the unvisited-mass bias. A better estimator shrinks unvisited outcome probability mass toward the current value estimate, or for a small set of root flip candidates computes an exact one-step expectimax over all 10 outcomes before trusting Q.

3. **The waiting-game Chicken equilibrium is a draw-outside-option game.**  
   Every flip, capture, or exit resets `no_progress_plies` to zero. Waiting moves increment it; at 100 the game is declared drawn. If both players avoid resets, both contribute to the counter. A trailing player can threaten the 100-ply draw; a leading player may be forced to take a risky flip or capture to reset the counter. This is a war of attrition with a draw outside option whose value must be independent of score. The current `score_weight` draw bug makes the outside option payoff $w\tanh(\Delta/30)$—asymmetric and positive for the leader—which changes both the mixed strategy and MCTS preferences. In addition, a 192-simulation MCTS will rarely explore 100 plies to that terminal, so the value network must model it. The current pipeline has no explicit draw/stall auxiliary head and no reward signal for “progress reset” or “stall threat.” At minimum: fix draw utility to zero, add a draw-probability/value head, and audit no-progress states in replay.

4. **Frozen-bird and ping-pong subtleties create tempo traps.**
   - `frozen_bird_sq` is a single square overwritten by every action. This exactly implements “the bird just moved or revealed cannot be moved by the immediately following player,” but it means a player can use a bird as a protected shuttle on every own turn as long as the opponent does not capture it. That is a major waiting-move resource.
   - The ping-pong ban in `halali_step`/legal generation checks `sq == pp_dst[p] && nsq == pp_src[p]` unconditionally, even if `pp_src[p]` is now occupied by a capturable opponent/neutral tile. If the official rule only forbids reversing an own move into an empty square, this is a rules bug; if it forbids any move back to the previous square, it creates a protected “shadow square” that traps can exploit. This edge case must be verified against the official rules.
   - Flipping, moving a neutral bird, or exiting resets the current player’s ping-pong state. Those actions therefore have hidden tempo value beyond their immediate effect; the network/policy must learn “escape the reversal ban” as an action side effect.

### 1.4 Exact 10-ply clock and early elimination traps

The endgame is not simply “5 moves each.” After the last flip, `endgame_plies_left=10` is set and the opponent of the flipper moves first; alternating means both sides get five moves if no earlier termination, with the flipper moving last—provided no earlier elimination or no-legal-move trigger fires. Because every move/flip toggles the player, the parity of pre-last-flip actions controls who flips last and therefore who gets the final response. That parity is strategically manipulable.

More importantly, `finalize_ply` ends the game when `face_down_count==0` and any of:
\[
\text{endgame\_plies\_left}=0
\;\lor\;
\text{blue\_own\_count}=0
\;\lor\;
\text{brown\_own\_count}=0.
\]
Also `has_any_legal_move` can terminate the game after any ply if the next player has no legal move, even with endgame clock remaining.

This creates several traps that generic value/policy training likely underweights:

- **Immediate elimination at the last flip:** If either player has zero own tiles when the last face-down tile is revealed, the game ends immediately before any endgame ply, regardless of the ten-ply clock.
- **Last-own-tile exit as an early termination button:** During endgame, if a player exits their final own tile, `own_count` becomes zero and the game ends immediately after that move. This can deny the opponent all remaining turns and their pending exits/captures. It is a “cash-out” move, not merely a scoring move.
- **Premature opponent elimination is self-harming:** Conversely, if you capture the opponent’s last own tile, the game ends immediately and you never get to exit your own remaining tiles. A player with several valuable own tiles still on board may need to avoid eliminating the opponent until after cashing them out. This is a non-monotone material incentive absent from normal capture games.
- **Pre-endgame elimination does not end the game:** If Blue loses all own tiles while face-down tiles remain, Blue can still flip and recover `own_count` by revealing a Blue tile, or move neutral birds. A value head that collapses to −1 as soon as `blue_own_count=0` while `face_down_count>0` is mathematically wrong. The observation exposes `own_count` fractions, but no explicit `terminal_ready`/last-own-tile-threat feature.
- **Exit-clock geometry matters:** Bear/Lumberjack range 1 must stand on a gate square (or adjacent? it must be on `(0,3),(3,6),(6,3),(3,0)` to step off), while Fox/Hunter range 7 can exit along an unobstructed row/column to a gate, including the center moving distance 4 in any clear direction. Trees, face-down tiles, and own/opponent pieces block gates and rays. The current scalar `endgame_plies_left` plus raw board lets the transformer infer this, but a per-piece “minimum plies to exit assuming current blockers” tactical map and exact endgame solver would be much more sample-efficient.

## 2. Code-Level Bugs, Mismatches, and Overlooked Opportunities

### 2.1 `halali/fast_mcts.cpp`

1. **There is no Gumbel-Top-m or Sequential Halving implementation in the C++ file shown.**  
   `fast_mcts.cpp` exposes only PUCT selection, forced-playout urgency, budgeted PUCT selection, and forced-playout visit pruning. There is no Gumbel noise, no completed-$Q$ computation, no Sequential Halving phase logic, and no root improved-policy calculation. `track19_stage2.py` passes `gumbel_m=16`, `gumbel_c_visit`, and `gumbel_c_scale` into the Python wrapper; if the wrapper does not fully orchestrate Gumbel in Python, those arguments are inert. Worse, the exposed C++ API cannot cleanly support Sequential Halving:
   - `mcts_batch_select_leaves` accepts `forced_root_action_idx` but no per-tree budgets;
   - `mcts_batch_select_leaves_budgeted` accepts budgets but no forced root action index.
   
   Sequential Halving needs both per-tree forced candidates and per-tree varying simulation budgets. Verify the wrapper implementation; do not rely on the docstring claim that Stage 2 is “100% Gumbel-Top-m.”

2. **Terminal draw score-shaping bug** (`terminal_value_for_player`): already detailed above. For `winner==0` and `score_weight>0`, the function returns a nonzero margin value whenever scores differ. Fix by returning $0$ for any true draw, or separating margin as an auxiliary target with a documented utility.

3. **Forced baseline chance mode silently prevents controlled comparisons.**  
   `track19_stage2.py` sets `os.environ["HALALI_CHANCE_MODE"] = "baseline"` at import and asserts `mcts_chance_mode()==0`. Baseline chance selection is deterministic greedy visit-deficit allocation with first-slot tie-breaking. Grouped/systematic modes were added for a reason; Stage 2 should allow an environment-chosen mode and log which mode generated each dataset. The current assignment overwrites an external experiment setting and makes chance-mode ablations impossible in Stage 2.

4. **Chance-node selection is not probability-weighted for action values.**  
   The tree balances *visits* toward $p_k$, but `root.value_sums[action]` is divided by `root.visits[action]`, which is the average over sampled outcomes, not the exact expectation $\sum_k p_k Q_k$. At low visits this is biased. In addition, `CChanceNode::systematic_slot` assumes every `select_slot` call is followed by a backprop before the next call; if the API user selects twice without expanding/backpropagating, `pending_path`/`pending_leaf_id` can be overwritten. Add a guard or explicit pending-leaf assertion.

5. **No transposition table / public-state DAG.**  
   Flipping square A then B vs. B then A produces the same public state at the same ply count whenever neither reveal is a neutral bird with different frozen-bird state (and both reset the respective current player’s ping-pong state). Move-order transpositions are also common. The current tree duplicates these nodes and pays repeated GPU evaluations. A public-state hash (including public board, unrevealed counts, scores, pingpong, frozen bird, player, endgame/no-progress/ply parity; excluding `hidden_board`) with shared node statistics would save substantial GPU work in early/midgame. No cycles are possible if `ply_count` or `no_progress` is included in the key.

6. **`public_seed` omission of derived fields is harmless, but `ply_count` inclusion is consequential.**  
   It includes board, counts, scores, pingpong, player, ply count, frozen bird, endgame clock, and no-progress. It excludes `blue_own_count`/`brown_own_count` (derivable from board) and `face_down_count` (derivable from counts), so determinism is preserved. However including `ply_count` prevents chance-schedule sharing between identical public states reached at different depths; that is conservative for transpositions but reduces reuse. Document this tradeoff.

### 2.2 `models/halaliformer.py`

1. **Input contract inconsistency: 36/46 accepted, 56 rejected.**  
   `HALALIFORMER_IN_CHANNELS = OBS_CHANNELS + ODDS_CHANNELS + TACTICAL_CHANNELS = 56`, but `_prepare_planes` accepts only 36 raw or 46 = raw+tactical. If any caller passes the documented 56-plane pre-augmented tensor, it raises. Either support 56 (raw+odds+tactical) explicitly or rename the constant and enforce one canonical interface.

2. **Exact flip odds are recomputed from normalized raw planes, potentially after float16 quantization.**  
   `pack_rows_to_arrays` stores `obs46` as `float16`, including channels 25:32 (`unrevealed_counts / INITIAL_TILE_COUNTS`). `_prepare_planes` later recovers odds via `_odds(raw[:, 25:32, 0, 0], self.initial)`. If `_odds` multiplies by `initial`, float16 rounding can perturb counts/probabilities; if it rounds incorrectly, exact hypergeometric odds drift. Store raw public counts in an exact integer/float32 side channel, or compute the 10 odds planes before fp16 conversion and pass them as authoritative inputs.

3. **D4 invariance is not built into attention or the action head.**  
   `orbit_embed` is D4-invariant, but `RelPos2DQKNormAttention` has separate `rel_bias` parameters for every signed displacement `(dr,dc)`, and `SrcDstPolicyHead.dir_bias` has separate weights for every absolute direction-distance plane. The model is therefore only approximately symmetrized by data augmentation. More seriously, verify that the D4 transform applied to `obs46`, `pi`, `opp_action`, and `fate` does all of the following:
   - permutes Hunter orientation channels `5..8` according to `SYM_DIR_PERM` when spatially rotating a board;
   - permutes action plane directions for moves and flips correctly, preserving distance;
   - transforms each of the 10 tactical planes covariantly—if any tactical channel is direction-indexed rather than a spatial mask, naive plane rotation creates physically invalid states;
   - keeps broadcast scalar planes unchanged.
   
   Add an explicit unit test: for every symmetry $g$ and random public state, check
   \[
   f(g\cdot s)=g\cdot f(s)
   \]
   for policy logits and $V(g\cdot s)=V(s)$ for the value head (or at least for the policy action permutation). If `_apply_d4_batch_gpu` was written for 36 raw planes and now receives 46 channels, this is a likely silent data-poisoning bug.

4. **`SrcDstPolicyHead` under-specifies exit actions.**  
   All four off-board exit gates map to one shared `exit_key` token `49`. The bilinear term $Q(\text{src})\cdot K(\text{exit})$ is therefore identical for every exit direction and gate; only the source-conditioned plane bias `dir_bias(h)` distinguishes exits. Since a piece on row 3/column 3 or the center can have multiple legal exits, and gate blockers matter, give exits a per-gate or per-direction key, or add D4-orbit edge features (distance to gate, ray clearance, gate occupancy) to both source and exit representations.

5. **Auxiliary target scaling is inconsistent and potentially destabilizing.**  
   `final_margin` is divided by 30 in both `pack_rows_to_arrays` and `load_anchor_buffer`, matching `score_out` and the terminal `tanh(margin/30)` scale. `st_score` is **not** divided by 30 anywhere in `track19_stage2.py`, yet the head comment in `halaliformer.py` says `st_score_out` predicts “score-diff delta / 30.” If `collect_arm` stores raw score deltas, `l_sts = smooth_l1_loss(out["st_score"], sts_t, beta=0.3)` trains on values up to ~168, creating huge gradients into the shared `v_h` trunk and swamping value/policy losses. Verify and normalize all score auxiliaries consistently. Also verify whether `st_val` targets are in $[-1,1]$; `l_stv` applies `.tanh()` to the prediction and MSE against `stv_t`, so if `stv_t` is a win probability in $[0,1]$, the head is mismatched.

6. **Policy losses use full 1421-way softmax with top-$m$-truncated sparse targets.**  
   If Gumbel-Top-m policy targets assign zero to legal actions outside the sampled top-$m$, full-softmax cross-entropy actively suppresses those legal actions in the denominator. With `m=16` and root action spaces often containing ~48 flips plus many moves, this is a large fraction of legal actions. Either train on a full-support improved policy, mask the loss to the sampled support plus a principled prior term, or use the actual visit distribution over all selected/sampled actions.

7. **CPU fallback in `_prepare_planes` breaks CUDA-graph inference.**  
   If a 36-plane tensor is passed in inference, `_prepare_planes` calls `models.track17.features` on CPU, synchronizing the GPU and defeating batched/cuda-graph evaluation. Ensure `TacticalBucketedReplay`/evaluators always supply 46-plane tensors in production and remove/guard the fallback in hot paths.

### 2.3 `scripts/track19_stage2.py`

1. **Stage-1 anchor replay is disabled by default despite comments implying 15%.**  
   `--anchor-frac` defaults to `0.0`; `load_anchor_buffer` is only called if `anchor_frac > 0`. The batch comment says “newest gen 35%, older window 50%, Stage-1 anchor 15%,” but with defaults the actual split is newest 42%, older 58%, anchor 0%. The `ref_model` KL is toward the **current EMA at generation start** (a self-regularizer), not a fixed Stage-1 anchor. Either set `anchor_frac=0.15` by default or correct the description and R-NaD interpretation. Also audit `load_anchor_buffer`: it divides `d["final_margin"]` by 30; verify Stage-1 `.npz` stored raw margins rather than already-normalized margins, or this double-scales anchors.

2. **League mixing is cyclic/uniform, not PFSP-weighted.**
   - `pick = gen % 3` cycles deterministically through Track 15, PFSP-5A, and past snapshots; there is no per-game prioritization based on win probability/strength.
   - Past snapshots are uniformly sampled from only the last six snapshots, appended every two generations.
   - Classical decay is fixed: 25% early, 15% mid, 5% late; `use_adv=(gen<2)` removes the d4 advisor at generation 2 regardless of whether the candidate actually surpassed d4. Gate the advisor on measured win rate against d4, not a hardcoded generation index.
   - `snap_m`/`opp_s` are rebuilt for league-past arms without explicit deletion after collection; keep memory/CUDA graph caches under control.

3. **Gumbel `m`, `sigma_q`, and completed-$Q$ are not validated in Stage 2.**  
   Only `gumbel_c_visit=16` and `gumbel_c_scale=0.16` are passed. In Gumbel MuZero the improved-policy logits are typically
   \[
   \log\pi + \sigma(Q_{\text{completed}}),\qquad
   \sigma(q)=(c_{\text{visit}}+\max_v)c_{\text{scale}}\,q
   \]
   (or a closely related variant). With `m=16` and `sims=192`, Sequential Halving gives early candidates very few visits—often only 3–12—before elimination, while surviving candidates get roughly 45. If the wrapper uses max visit count ≈45, the scale is roughly $(16+45)\times0.16\approx 9.8$; Q noise of 0.1–0.3 from high-variance chance flips becomes logit noise of 1–3, producing overconfident improved-policy targets and entropy collapse. If the wrapper mistakenly uses total simulations 192 instead of max visits, the scale is ~33 and even sharper. `gen_pi_ent` is printed but never fed back to adapt `m`, `c_scale`, or temperature. Calibrate `sigma_q` by simulation budget, legal-action count, and generation; consider entropy floor/adaptive temperature early in RL.

4. **Gumbel top-$m=16$ truncates the legal action support.**  
   Root legal actions in Halali can easily exceed 50-100 early (up to 48 flips plus long-range Fox/Hunter moves and neutral-bird moves). Top-16 sampling excludes most legal flips/moves from search and, if the policy target is formed over only those 16, the policy learns zero probability for many legal actions. Scale $m$ with legal action count or phase (e.g., $m\approx\min(32, \text{legal})$, larger on flip-heavy early positions), and include unsampled legal actions via prior/completed-$Q$ mixture in the target.

5. **TD($\lambda$) is not implemented in Stage 2; it is inherited from stored rows.**  
   There is no `--td-lambda` or TD recomputation in `track19_stage2.py`; `td_v` is consumed from `buf` produced by `collect_arm`/Stage-1 anchor data. Verify that `collect_arm` actually uses $\lambda=0.85$ and the same `score_weight`, and that stored `td_v` is not stale relative to the evolving value network. Mixing `td_v` and `wdl_cls` at fixed 45/55 weights also mixes score-shaped TD targets with natural terminal one-hots; at minimum, mask or separate these semantics and log the actual target decomposition.

6. **Perspective and scaling audits are missing for training rows.**  
   Observations are side-to-move relative: scores channels 18/19/20, pingpong channels 13–16, and `is_blue_turn` channel 17. Therefore `final_margin`, `st_val`, `st_score`, `td_v`, `wdl_cls`, and `opp_action` must all be side-to-move relative at the row’s state. `pack_rows_to_arrays` and `sample_batch_from_buf` apply no sign conversion; they trust stored values. In the gate code, margins are explicitly converted to candidate perspective, which proves the codebase distinguishes perspectives—so add a row-level test to ensure `collect_arm` stored side-to-move perspective, not Blue perspective, for all targets.

7. **Evaluation and checkpoint selection are underpowered and incomplete relative to the docstring.**
   - The docstring promises a final fresh 256-pair P128 confirmation arena, but `main()` ends after the generation loop and never runs it.
   - Best checkpoint selection uses `pairs=64` every other generation with a changing seed and `comb=0.65*vs_t15+0.35*vs_d4`; no CI, SPRT, or confirmation-set separation. Selecting on noisy gates creates selection bias.
   - `run_gate_eval` reports no Blue/Brown color split and no per-seed scores.
   - Candidate gate uses `score_weight=0.08` while generation search uses `0.12`; align objectives or report both.
   - Shared `t15_search` is reused across gate calls; ensure search caches/graphs are fully reset between matches.

8. **Replay sampling underweights high-leverage states.**  
   `window_bufs` samples newest 42% and splits the rest uniformly across older generations. `max_rows=150` per game can discard endgame positions; endgame is only 10 plies out of up to 450, and one-tile own-count/elimination states are rarer still. Add stratified/importance sampling by `face_down_count`, `endgame_plies_left`, `own_count` near zero, flip-risk geometry, and last-own-tile triggers. These states have disproportionate outcome leverage.

## 3. Top 5 Highest-Leverage Improvements, Ranked by Elo per GPU-Hour

1. **Exact deterministic endgame / elimination solver (CPU-only oracle).**  
   Once `face_down_count==0`, the game is deterministic perfect information with at most 10 remaining plies and explicit early-terminal conditions (`own_count==0`, no legal moves, clock, last-own-tile exit/capture). Implement a C++ alpha-beta/minimax solver with transposition table and exact score/elimination/clock handling. Use it:
   - as the leaf evaluator deep in endgame;
   - as the actual move selector in arena gates and final confirmation;
   - to generate exact WDL/optimal-policy targets for endgame states.
   
   This is the highest Elo-per-GPU-hour item: it costs zero GPU compute, removes endgame blunders caused by 192-simulation horizon truncation, and teaches the model exact elimination/clock tactics. Even a depth-limited exact solver for the final 2–4 plies is cheap and safe.

2. **Fix the reward/target mathematics and prove data integrity before spending more GPU-hours.**  
   Highest-leverage zero-GPU bug fix:
   - make every true draw, including no-progress draws with unequal scores, have value $0$ (or 0.5 in probability space), independent of score;
   - eliminate zero-draw-mass TD WDL targets; train scalar value and WDL with mathematically consistent targets;
   - unify or explicitly separate `score_weight` across terminal backup, `score_out`, `st_score`, `td_v`, and gates;
   - audit side-to-move signs for all targets and auxiliary heads;
   - fix/verify `final_margin/30`, `st_score/30`, and anchor scaling;
   - add D4 equivariance tests for 46-channel observations, Hunter orientation channel permutations, action-plane direction permutations, tactical planes, `opp_action`, and `fate`.
   
   If any of these is wrong, it silently corrupts every GPU-hour spent collecting and training; if they are right, the tests prevent future regressions. This should be done before any large scaling run.

3. **Stratified/probability-weighted chance-node search plus per-square counterfactual flip-risk features.**  
   Replace forced baseline chance selection with an explicitly validated mode; better, implement a chance estimator that shrinks unvisited outcome mass toward the prior value and guarantees probability-balanced Hunter-orientation sampling. Add cheap public C++/tactical features for each face-down square: probability-weighted immediate loss after revealing each Hunter orientation, own-piece exposure value, ray/gate opening, and expected flip value. This directly attacks suicidal flips, low-visit chance bias, and Chicken/stalling decisions with negligible GPU overhead and large early/midgame Elo per GPU-hour.

4. **Legal-support Gumbel search: dynamic $m$, correct completed-$Q$, calibrated $\sigma_q$, and full-support policy targets.**  
   Scale `gumbel_m` with the number of legal actions and early-game flip count; verify the wrapper computes exact completed-$Q$ and $v_{\text{mix}}$ for unvisited actions; calibrate `c_visit`/`c_scale` so completed-$Q$ noise does not become overconfident logits; include unsampled legal actions in the improved policy (or use legal-masked losses). Monitor entropy, top-$m$ coverage, and Q uncertainty and feed them back into $m$/temperature. This is primarily fixed-search-cost data quality; it prevents top-16 support collapse and entropy collapse without requiring a proportional increase in GPU hours.

5. **Public-state transposition-table MCTS + subtree reuse.**  
   Hash public-only states (board, unrevealed counts, scores, pingpong, frozen bird, player, endgame/no-progress/ply parity; exclude `hidden_board`) and merge duplicate decision nodes, including flip-order and move-order transpositions. Reuse subtrees where legal across consecutive moves. This directly multiplies effective simulations per GPU evaluation in flip-rich early/midgame. Pair it with PFSP-weighted opponent scheduling and rare-state/endgame replay prioritization as cheap next-order improvements; the transposition table is the larger GPU-hour multiplier, while PFSP/stratified replay improves data quality at essentially unchanged GPU cost.
