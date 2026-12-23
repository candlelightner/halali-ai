# Halali AI Plateau Investigation & Track 19 Breakthrough Roadmap

**Incumbent:** `checkpoints/track15_extended.pt` (`hybrid_attn_se_large_probabilities`, 176-ch Hybrid Attn+SE-ResNet, 46 public-odds input planes, trained via 40 iters × 192 = 7,680 games at P512/64 PUCT).  
**Usable Track 19 Compute Budget:** ~58 CU on Colab L4 (~21.2 L4 GPU-hours above the 23.81 CU reserve, at ~2.73 CU/hr).  
**Evidence Base:** Full Track 18 empirical record (`study18`, `rate18`, `mix18`, `chance18`, `v2`, `diag`, `confirm18`, `v3`, `v4rep0`), codebase audit (`models/networks.py`, `halali/fast_mcts.cpp`, `halali/fast_search.cpp`, `halali/fast_halali.cpp`, `agents/fast_neural_mcts.py`, `scripts/online_track18_v2.py`), and literature across Chinese Dark Chess / Banqi (`暗棋`), Xiangqi (`中国象棋`), KataGo, Gumbel AlphaZero, Suphx (Mahjong), DeepNash (Stratego), Stochastic MuZero, and ReZero.

---

## 1. Exact Diagnosis of the Track 18 Plateau

Across Track 18, online self-play repeatedly improved supervised value and margin calibration over Track 15 extended—dropping held-out Brier from `0.3114 → 0.2930–0.3011` and Margin MAE from `14.45 → 13.96–14.04`—yet failed to break cleanly past Track 15 at P128 (`v2`: `49.02% [46.09, 51.95]`, `v3`: `51.56% [46.29, 56.64]`, `v4rep0`: lost gens 1/3/5 at `46.5% / 44.1% / 47.7%`). Six interlocking mechanisms explain this plateau.

### 1.1 The `v3` ↔ `v4` Mirror Trap: Vanilla PUCT Cannot Stabilize Policy Entropy in Halali

Track 18 uncovered an exact mirror-image instability in vanilla PUCT visit-count targets:

| Run | Root Exploration | Policy Pruning | Train `pi` Drift | Held-Out `policy_ce` / `agree` | Held-Out `brier` | Match vs Track 15 |
|---|---|---|---:|---:|---:|---:|
| Track 15 (parent) | — | — | — | `1.7885` / `84.64%` | `0.3114` | `50.00%` |
| `v2` (`P256/48`) | `dir_eps=0.14`, `k=0` | `eps=0.015` | flat/noisy | `1.8013` / `81.21%` | `0.2973` | P64 `52.73%`, P128 `49.02%` |
| `v3` (`P512/64`) | `dir_eps=0.14`, `k=2.0` | KataGo prune, `eps=0` | **`2.230 → 2.411` (flattening)** | `1.8994` / `79.90%` | `0.2996` | P64 `50.98%`, P128 `51.56%` |
| `v4rep0` (`P512/64`) | `dir_eps=0.0`, `k=0` | `eps=0.02` | **`1.823 → 1.617` (collapse)** | `1.7562` / `79.79%` | `0.3011` | Gates: `46.5% / 44.1% / 47.7%` |

**Exact code-level cause of `v3`'s flattening (`halali/fast_mcts.cpp:781–830`):**
1. Halali averages ~27 legal moves per position, of which **10–20 are face-down flips with nearly identical true Q-values** (within `±0.01`).
2. With `forced_playout_k=2.0` and `total_v=512`, a typical move with `prior=0.03` receives `floor(sqrt(2.0 * 0.03 * 512)) = 5` forced visits—forcing **>110 of 512 simulations** onto exploratory moves.
3. In `mcts_batch_get_pruned_results`, pruning compares `q_j + c_puct * prior_j * sqrt_n / (1 + cand) < puct_best` using the **noisy** `root.priors`. Whenever `q_j ≈ q_best` (near-equal flips), subtracting even 1–2 visits raises `u_cand` above `puct_best`, so **almost no forced visits get pruned**. This feeds an artificially flat target (`entropy=2.016`) back into the policy head, which flattens the next generation's priors and compounds into a positive-feedback flattening loop.

**Exact mathematical cause of `v4`'s sharpening collapse:**
1. Without root noise, PUCT concentrates visits super-linearly onto the top 1–2 prior moves (`N(s,a) / sum N` is strictly lower-entropy than `P(s,a)`).
2. `policy_prune_eps=0.02` then **zeroes out the entire tail** below 2% visits (`~10` visits at P512).
3. Training on that tail-chopped visit distribution monotonically sharpens the policy head (`train pi: 1.823 → 1.617`). Even though held-out `policy_ce` improves (`1.7885 → 1.7562`), **over-confident priors blind MCTS at P64–P128**: when the top prior climbs from `0.45 → 0.75` and the 2nd/3rd candidate drops from `0.15 → 0.04`, under `c_puct=1.5` and `fpu_reduction=0.15`, a 128-sim tree **starves tactical alternatives and refutations** unless the top move immediately drops by `>0.25`.

### 1.2 Why Improved Brier (`0.3114 → 0.293–0.299`) & Margin MAE (`14.45 → 13.96`) Failed to Produce +50 Elo at P128

1. **Global Brier measures unactionable midgame luck, not tactical move ranking:**
   - In `rate18`, `low_pooled` achieved the **best Brier (`0.2930`) and Margin MAE (`14.04`)** of any Track 18 model, yet scored `49.02% / 50.52%` against Track 15—while `high_pooled` (worse Brier `0.2994`) won all 3 seeds (`51.69%`).
   - With 48 hidden tiles, Halali's irreducible Bayes-optimal Brier over a full trajectory is high (~0.25–0.28). Shaving `0.015` off Brier reflects slightly better win-probability calibration on ply 10–40 states (`0.58` vs `0.54`), which rarely alters the argmax move in a 128-sim tree.
   - At P128, a single flip requires **~10–15 visits** just to sample all 10 chance outcomes (`Tree, Pheasant, Duck, Fox, 4×Hunter, Bear, Lumberjack`), leaving mean deterministic search depth at only **1.5–2.5 plies**. Playing strength at P128 is therefore dominated by **(a) top-3–5 policy prior calibration and (b) 1–4 ply tactical accuracy + 10-ply endgame exactness**, which contribute almost nothing to average game-wide Brier.

2. **Training-vs-Eval Value Mismatch (`scripts/online_track18_v2.py:1039–1055`):**
   - `compute_v2_loss` applies `draw_contempt=0.25` to both `wdl_soft` (`[0.25, 0.75, 0.0]` on draws) and `term_v` (`-0.25`), making the trained value function **non-zero-sum** (`V(s) + V(-s) < 0` on drawish states).
   - Meanwhile, `halali/fast_mcts.cpp` backpropagates with strict zero-sum negation (`val = -val`), evaluates terminal draws as `0.0`, and blends `0.92 * value_from_wdl + 0.08 * tanh(score_diff)` where `score_diff` has no draw contempt while `root_v` already contains the 8% score term.
   - Worse, `v2/v3/v4` reverted from `TD(λ=0.7)` back to `value_mode=blend` (**75% noisy terminal outcome** from 90–240 ply games with 30+ future random tile reveals!), despite `study18` showing `TD(λ=0.7)` beat Base (`51.17%`) and slashed Brier by `-0.025` even on 384 games.

3. **Zero-Improvement-Operator Ceiling:**
   - `scripts/extend_track15.py` already trained Track 15 extended for **7,680 games at P512/64 PUCT** (`lr=1e-5 → 5e-6`, `league_fraction=0.0`).
   - Re-running vanilla PUCT at `P256/48` (`v2`) uses a *weaker* teacher than the incumbent's own training depth; re-running at `P512/64` (`v3`/`v4`) merely matches the incumbent's teacher without any stronger search operator, better input representation, or variance-reduced targets.

4. **BatchNorm Shock + Zero SWA/EMA Weight Averaging (`models/networks.py`):**
   - `HalaliHybridAttnSEResNet` contains **22 `BatchNorm2d` layers**. In `rate18`, just **64 updates at `lr=1e-5` (`low_early`) dropped strength from `50.0% → 45.51% [42.64, 48.50]`**—a textbook fresh-AdamW + BN running-statistics shock.
   - `online_track18_v2.py` evaluates and saves the raw last SGD iterate with **no EMA/SWA averaging** and **no BN recalibration**, explaining the huge `11 pp` seed-to-seed swing in `v2` P128 arena (`43.95% / 54.49% / 48.63%`).

5. **Unsolved 10-Ply Deterministic Endgame & Missing Tactical Input Planes:**
   - Once `face_down_count == 0`, Halali transitions into a **100% deterministic, perfect-information ≤10-ply finite-horizon game** (`ENDGAME_TOTAL_PLIES = 10` in `halali/fast_halali.cpp:464`). Yet `fast_mcts.cpp` wastes 128 stochastic PUCT simulations on it instead of solving it **exactly** in <2 ms via C++ Alpha-Beta (`halali/fast_search.cpp` already has `expecti_negamax` + Zobrist TT!).
   - In `halali/fast_halali.cpp:629–684`, the 46 input planes contain **zero explicit tactical planes** (Hunter aimed lines-of-fire, crossfire squares, Bear/Fox threat zones, legal capture targets, or endgame gate reachability within `endgame_plies_left` moves).

### 1.3 Stochastic Luck Ceiling vs. Fixable Weakness (The Smoking Gun)

How much of the ~50% plateau is irreducible random-deal variance vs. fixable playing weakness?
- **Noise floor:** On paired color-swapped boards, Track 18's empirical 95% CIs are `±5.2 pp` at 128 pairs (SE ≈ `2.65 pp` ≈ `±18.5 Elo`) and `±2.9 pp` at 384 pairs (SE ≈ `1.48 pp` ≈ `±10.3 Elo`). True color asymmetry is large (~42% Blue / ~58% Brown in equal matches), and ~20–25% of boards are heavily deal-decided—so even a +200 Elo engine scores ~65–72% rather than 95%.
- **Smoking-gun proof that Track 15 extended is far from optimal (`confirm18`, `TRACK18_RESULTS.md`):**
  > **`Track 15 (baseline)` vs handcrafted `depth-4` Expecti-AB at P128:** Track 15 wins **61.72%** (`+83 Elo`), **yet LOSES on average score margin (`-1.86` points)!**
- A simple handcrafted C++ depth-4 tactical searcher out-scores Track 15's 176-ch neural MCTS in raw capture/exit material whenever games open up! That proves **massive fixable tactical and endgame weakness** remains well below any stochastic luck ceiling.

---

## 2. Concrete Literature Lessons for Halali

### 2.1 Chinese Dark Chess / Banqi (`暗棋`) — Halali's Closest Structural Twin
Banqi (4×8 board, 32 face-down tiles flipped randomly, public remaining tile counts, asymmetric capture hierarchy, draw/repetition dynamics) shares Halali's exact stochastic-Markov structure:
- **Exact Chance-Node AlphaZero (`CLAP_CDC`):** Hsueh, Chen, Tseng & Wu (*ICGA Journal* Vol. 46, No. 3/4, pp. 163–166; Computer Olympiad champion; [DBLP](https://dblp.org/rec/journals/icga/HsuehC24), [Tabular AlphaZero on Strongly-Solved Stochastic Games, JAIST](https://dspace.jaist.ac.jp/dspace/bitstream/10119/18238/1/I-IKEDA-K0405-13.pdf)) proved AlphaZero with explicit chance nodes dominates classical engines in the stochastic opening/midgame, **and** noted that Dirichlet noise weight has delicate game-dependent interactions when chance branching is high.
- **Hybrid MCTS + Minimax / Endgame Solving (`DarkKnight` & `Chimo`):** Hsueh, Wu, Tseng, Chen & Yen (*IEEE TCIAIG* / Computer Olympiad; [Lanctot et al. 2014, Implicit Minimax Backups, IEEE CIG](https://arxiv.org/abs/1406.0486); [Ballard 1983, Star1/Star2 Expectiminimax](https://www.sciencedirect.com/science/article/pii/0004370283900152)) established two enduring rules for Banqi-like games:
  1. **MCTS wins the face-down phase** (handling high-branching flips), whereas **Alpha-Beta / retrograde endgame solvers crush MCTS once face-down tiles vanish** (deterministic tactical endgames).
  2. **Implicit Minimax Backups (IMB)**—storing separate minimax-backed heuristic/neural values alongside Monte Carlo averages and mixing them during selection (`(1-α)Q_MC + α Q_mm`)—fix MCTS's tendency to average away sharp tactical refutations in capture-heavy games.

### 2.2 Gumbel AlphaZero (Danihelka et al., ICLR 2022 Spotlight)
- **Paper:** Danihelka, Guez, Schrittwieser & Silver, *"Policy Improvement by Planning with Gumbel"* ([OpenReview / ICLR 2022](https://openreview.net/forum?id=bERaNdoegnO)).
- **Core lesson for Halali:** Standard PUCT + Dirichlet noise **does not guarantee monotonic policy improvement**, and raw visit counts fail whenever budgets are modest relative to branching factor. Gumbel AlphaZero replaces PUCT+Dirichlet at the root with:
  1. **Gumbel-Top-$m$ sampling without replacement** (`g_a + logit_a`) + **Sequential Halving** (equal visit allocation per phase, guaranteeing stochastic flip candidates get enough visits to estimate expected value cleanly).
  2. **Completed-Q improved policy target:**
     $$\text{completedQ}(a) = \begin{cases} q(a) & N(a) > 0 \\ v_{\text{mix}} & N(a) = 0 \end{cases}, \qquad \pi_{\text{target}} = \text{softmax}\big(\text{logits} + \sigma(\text{completedQ})\big)$$
     where unvisited moves retain `v_mix` (zero relative advantage) so their prior logits are **preserved instead of zeroed out (eliminating `v4`'s collapse)**, while visited moves shift strictly by their search-proven advantage (eliminating `v3`'s flat-noise smearing).
- **Codebase discovery:** `agents/fast_neural_mcts.py` **already implements `search_gumbel_batch`** (lines 318–489), but it is unused in Track 18 and has a latent `NameError` bug on line 330 (`use_forced = bool(add_noise and ...)` where `add_noise` is not a parameter of `search_gumbel_batch`).

### 2.3 KataGo & Leela Chess Zero (Lc0) / Xiangqi (Pikafish)
- **KataGo** (Wu 2019, *"Accelerating Self-Play Learning in Go"*, [arXiv:1902.10565](https://arxiv.org/abs/1902.10565); [`KataGoMethods.md`](https://github.com/lightvector/KataGo/blob/master/docs/KataGoMethods.md)):
  - **Short-term value & score targets** (exponentially weighted horizons of ~6, 16, 50 plies) drastically cut gradient variance in long stochastic/tactical games.
  - **Auxiliary Soft Policy head (`T=4`)** preserves low-probability move ranking gradients and prevents tail collapse.
  - **Opponent Reply Policy head** forces the trunk to represent immediate tactical threats (Hunter shots, Bear traps, bird steals).
  - **Variance-scaled `c_puct`** (scaling exploration proportional to $\sqrt{\text{Var}(V) + \sigma_0^2}$ at each node) explores deeply in volatile capture battles while exploiting quickly in calm flip states.
  - **Fixup / BN Recalibration + SWA/EMA** (also standard across **Lc0** `-swa-` and `BT4` networks, [lczero.org](https://lczero.org/blog/)): eliminates BatchNorm train/eval drift and smooths noisy RL iterates for +15–40 free Elo.
- **Xiangqi / Chess / Shogi (`Pikafish`, `Stockfish NNUE`, `dlshogi`):** Distilling a large policy-value net into a compact **CPU NNUE** paired with deep **Alpha-Beta / Star2** search achieves orders-of-magnitude higher tactical node throughput (>500K nps CPU) when exact tactical chains dominate—an attractive Stage-2 hybrid once exact endgame solving is validated.

### 2.4 Imperfect-Information & Stochastic-Game RL: Suphx, DeepNash, Student of Games, ReZero
- **Suphx — Oracle Guiding** (Li et al. 2020, *"Suphx: Mastering Mahjong with Deep Reinforcement Learning"*, [arXiv:2003.13590](https://arxiv.org/abs/2003.13590)): Trains with privileged hidden tiles and anneals oracle feature dropout `0 → 1` so the public agent inherits deep tactical intuition.
  - **CRITICAL HALALI MATHEMATICAL CAVEAT:** In Mahjong, opponent discards leak private hand structure, so an oracle *policy* is partially inferable from public history. In **Halali** (and Banqi), face-down tiles are **symmetric i.i.d. permutations untouched until flipped**—no public history distinguishes which specific face-down square holds a Bear. An omniscient oracle *policy* would teach impossible flip-peeking!
  - **Correct adaptation for Halali:** Use privileged `hidden_board` (already stored in `HalaliState` during self-play!) **strictly for value variance reduction via Rao-Blackwellization**: train an auxiliary privileged critic $V_{\text{oracle}}(s_{\text{pub}}, H)$ and average it over $K=16$ resampled consistent hidden boards $H_1,\dots,H_K \sim P(\cdot|s_{\text{pub}})$ to create an **unbiased, ultra-low-variance, 100% public-realizable value target** $\hat{V}_{\text{RB}}(s_{\text{pub}}) = \frac{1}{K}\sum_k V_{\text{oracle}}(s_{\text{pub}}, H_k)$ (cf. Asymmetric Actor-Critic, Pinto et al. 2017, [arXiv:1710.06542](https://arxiv.org/abs/1710.06542)).
- **DeepNash / R-NaD** (Perolat et al. 2022, *Science*, [arXiv:2206.15378](https://arxiv.org/abs/2206.15378)): KL-regularizing policy updates toward a lagging reference/EMA policy prevents self-play cycling and policy collapse (`v4`!). Maintaining opponent diversity (PFSP / league mixing, which Track 15 extended set to `0.0`) prevents asymmetric Blue/Brown blindspots.
- **Student of Games / GT-CFR** (Schmid et al. 2023, *Science Advances*, [arXiv:2112.03178](https://arxiv.org/abs/2112.03178)): Confirms why Halali does *not* need full CFR: because Halali has **no private player hands** (all hidden info is symmetric public belief), exact Chance-Node MCTS and Expectiminimax are already game-theoretically sound!
- **Stochastic MuZero** (Antonoglou et al. 2022, ICLR, [OpenReview](https://openreview.net/forum?id=X6D9bAHhBQ1)) & **ReZero** (2024, [arXiv:2404.16364](https://arxiv.org/abs/2404.16364)): Validate explicit chance-afterstate separation (which our engine already has exactly) and periodic whole-buffer reanalysis once a *strictly stronger search/teacher operator* exists (recall `mix18` showed refreshing with the *same* Track 15 teacher gave zero gain at 1,152 games—reanalysis only pays off after the teacher itself improves!).

---

## 3. Top 6 Ranked Track 19 Interventions (Elo per CU, ~58 CU Usable Budget)

Total planned spend across Ranks 1–5 (plus Rank 6a): **~44–50 CU**, staying cleanly inside our **~58 CU usable budget** (above the `23.81 CU` reserve). Every intervention is sequenced so earlier wins compound into later training runs.

### Rank 1 — Exact Deterministic Endgame Alpha-Beta Solver (`fd == 0`) & Leaf Endgame Grafting
- **Expected Elo/CU:** **Highest** (immediate search Elo at zero training cost, plus exact zero-variance endgame labels for all future RL!).
- **Bottleneck Fixed:** Eliminates MCTS tactical/exit-race blunders in Halali's deterministic ≤10-ply endgame (directly attacking Track 15's `-1.86` margin deficit against handcrafted `depth-4`) and replaces noisy NN leaf values with exact terminal minimax scores whenever any tree reaches `face_down_count == 0`.
- **Exact Mechanism:**
  1. **Root exact solve:** When `root.state.face_down_count == 0` (`endgame_plies_left <= 10`), invoke exact C++ Alpha-Beta (`depth = endgame_plies_left`, Zobrist TT, zero GPU calls, terminal utility `(1-w)*win + w*tanh(margin/30)`) in <1–3 ms on CPU.
  2. **MCTS leaf grafting:** Inside `select_leaf_for_tree` (`halali/fast_mcts.cpp`), whenever a leaf reaches `face_down_count == 0` (or `endgame_plies_left <= 8`), solve it exactly via CPU Alpha-Beta and backprop the exact terminal utility immediately—skipping the GPU call and propagating exact endgame truth up into late-midgame flip decisions (`fd = 1..5`)!
  3. **Self-play training labels:** On `fd == 0` plies, record exact Alpha-Beta minimax values and softmax-over-exact-Q policy targets.
- **Files to Change:**
  - `halali/fast_mcts.cpp` (include/share compact deterministic `exact_endgame_ab` using existing `HalaliState` + Zobrist TT from `fast_search.cpp`; hook at root and leaf when `face_down_count == 0`).
  - `agents/fast_neural_mcts.py` (expose `exact_endgame_solver: bool = True` toggle & wall-time telemetry).
- **Estimated L4 Cost:** **~2.0–2.5 CU** (pure C++ search verification).
- **Clean Verification Gate:** 256 fresh paired boards (512 games) at **P128 matched wall-time** vs frozen Track 15 extended (`baseline`), plus 128 pairs each vs `depth-4` and `PFSP-5A`. Promote to default search if score CI beats 50% (or strongly positive with faster/equal wall-time and margin flip vs `depth-4`).

---

### Rank 2 — Gumbel Chance-Node AlphaZero (`completedQ` Targets, Zero Dirichlet) + EMA/SWA + BN Recalibration
- **Expected Elo/CU:** **Very High** (breaks the `v3`↔`v4` policy trap AND eliminates BN/last-iterate variance).
- **Bottleneck Fixed:** Replaces the broken PUCT + Dirichlet / `prune_eps` policy target operator with Danihelka et al.'s guaranteed monotonic policy improvement operator, fixes `low_early`'s `-4.5 pp` BN shock and `v2`'s `11 pp` seed variance, and makes **100% of plies** valid training targets at P128 (3× cheaper than P512/64!).
- **Exact Mechanism:**
  1. Fix the `add_noise` NameError bug in `agents/fast_neural_mcts.py:330` and wire `BucketedReplay` into `search_gumbel_batch`.
  2. Run **100% Gumbel-Top-$m$ (`m=16`) Sequential Halving at P128** (`gumbel_c_visit=50`, `gumbel_c_scale=1.0`, zero Dirichlet noise, zero `policy_prune_eps`), training the policy head on `completedQ` improved policy $\pi_{\text{target}} = \text{softmax}(\text{logits} + \sigma(\text{completedQ}))$ (retaining exact tail logits on unvisited moves!).
  3. Add **gentle R-NaD-style KL anchor** (`0.015 * KL(pi_ema || pi_theta)`) toward the EMA model so policy entropy can neither explode nor collapse.
  4. Maintain an **EMA weight shadow** (`decay=0.995` per optimizer step) and run a **256-batch BN running-stat recalibration pass** (`torch.optim.swa_utils.update_bn`) on replay data before every eval and generation handoff.
  5. Combine with Rank 1's exact endgame solver during self-play.
- **Files to Change:**
  - `agents/fast_neural_mcts.py` (fix line 330, wire `BucketedReplay`, optional C++ fast-path for Gumbel sequential halving phase loop).
  - `scripts/online_track18_v2.py` (or new `scripts/online_track19.py`: add `--search-mode gumbel`, EMA tracker + `update_bn`, KL-anchor term, log live policy entropy band).
- **Estimated L4 Cost:** **~9–11 CU** (2–3 matched seeds × 8 gens × 512 games = 4,096 games/seed at 100% P128 Gumbel + periodic tuning gates + 256-pair P128 fresh arena).
- **Clean Verification Gate:** Require (a) stable held-out `policy_ce` AND root policy entropy within `[1.70, 2.05]` across all 8 generations (no `v3` flattening or `v4` collapse), AND (b) ≥256 paired fresh boards at P128 (equal search) vs Track 15 extended across ≥2 independent seeds.

---

### Rank 3 — KataGo Multi-Horizon Value & Auxiliary Supervision + Zero-Sum `draw_contempt=0.0` Fix
- **Expected Elo/CU:** **High** (cuts value gradient noise across 100–240 ply stochastic trajectories and sharpens tactical trunk features at **zero inference cost**).
- **Bottleneck Fixed:** Fixes the 75% noisy terminal-value bottleneck, the non-zero-sum `draw_contempt=0.25` vs zero-sum MCTS contradiction, and weak tactical representation in the trunk.
- **Exact Mechanism:**
  1. **Zero-sum training target fix:** Set `draw_contempt=0.0` in WDL and value losses (consistent with zero-sum `fast_mcts.cpp` backprop and eval). Switch primary auxiliary value loss to **`TD(λ=0.7)`** (already logged in archives and validated in `study18`).
  2. **KataGo Short-Term Value & Score Heads (auxiliary, zero eval cost):** Add lightweight linear heads off `v_h` predicting exponentially weighted 6-ply (`λ=0.83`) and 16-ply (`λ=0.94`) future root values and score margins (computed directly from recorded trajectories!).
  3. **KataGo Auxiliary Soft Policy (`T=4`) + Opponent Reply Policy Heads:** Add 2 extra `1×1` conv output channels alongside `policy_head` trained on (a) `pi^(1/4) / Z` (loss weight `0.5`) to keep tail move gradients alive, and (b) the opponent's next-ply search policy `pi_{t+1}` (loss weight `0.25`) to force the trunk to encode immediate tactical refutations (Hunter shots, Bear chases).
  4. All new auxiliary heads are **discarded at inference time**—zero latency impact and 100% warm-start compatible from Track 15 / Rank 2 weights!
- **Files to Change:**
  - `models/networks.py` (add optional `st_value_head`, `soft_policy_head`, `opp_policy_head` in `SpatialPolicyValueHeads`, warm-start compatible via `strict=False`).
  - `scripts/online_track19.py` (compute 6/16-ply EMA targets and next-ply `opp_pi` in trajectory finalization; set `draw_contempt=0.0`, `value_mode=td`).
- **Estimated L4 Cost:** **~8–10 CU** (2 matched seeds × 8 gens × 512 games on top of Rank 2 Gumbel+EMA recipe + 256-pair P128 arena).
- **Clean Verification Gate:** Matched 2-seed ablation against Rank 2 baseline on identical seeds/budgets (4,096 games/seed, never dismissed on a 384-game fixed-data toy fit!), evaluated on 256 fresh paired boards at P128 + outside `depth-4` / `PFSP-5A` check.

---

### Rank 4 — Explicit Tactical Ray & Endgame Input Planes + Opponent-Diverse League (`PFSP 20%`)
- **Expected Elo/CU:** **Medium-High** (gives the neural trunk exact access to the Hunter/Bear/Gate geometry that let `depth-4` out-margin Track 15).
- **Bottleneck Fixed:** Compensates for the 176-ch net's tactical blindness along Hunter rifle lines, crossfire squares, Bear adjacency threats, and 10-ply gate reachability—while fixing Track 15's `league_fraction=0.0` self-play homogeneity.
- **Exact Mechanism:**
  1. **Zero-initialized tactical plane expansion** (same proven warm-start pattern as `PublicInput` in `models/flip_forecast.py`!): compute 8 fast, 100% public, D4-equivariant spatial planes in C++ (`halali/fast_halali.cpp`):
     - `ch 46`: Brown Hunter aimed line-of-fire count (`/ 2.0`)
     - `ch 47`: Squares threatened by Blue Bear (`1`-step adj)
     - `ch 48`: Squares along Blue Fox capture rays
     - `ch 49`: Legal immediate capture destinations for current player
     - `ch 50`: Legal immediate exit moves / own pieces that can reach a gate within `endgame_plies_left` moves
     - `ch 51`: Threatened own pieces (currently in enemy capture line)
     - `ch 52`: Adjacent neutral-tree shield count around Hunters/Lumberjacks
     - `ch 53`: Unrevealed-tile tactical relevance (adjacent to Bear/Lumberjack or on Hunter rifle line)
  2. **PFSP / Asymmetric Opponent Mixing (`league_fraction=0.20`):** Play 20% of self-play games against a prioritized pool of past checkpoints (Track 15 extended, earlier Track 19 gens, and `depth-4` Expecti-AB) so both Blue and Brown learn to punish diverse tactical styles rather than overfitting to symmetric self-play habits.
- **Files to Change:**
  - `halali/fast_halali.cpp` (add 8 D4-equivariant tactical planes or optional `halali_encode_tactical_planes`), `halali/engine.py` (extend `SYM_OBS_MAP` trivially—all 8 planes are purely spatial 7×7!).
  - `models/flip_forecast.py` / `models/networks.py` (zero-init conv expansion from 46 → 54 channels).
  - `scripts/online_track19.py` (add 20% PFSP opponent sampling in `RollingGameQueue`).
- **Estimated L4 Cost:** **~9–11 CU** (2 seeds × 8 gens × 512 games warm-started from Rank 3 champion + 256-pair P128 fresh confirmation).
- **Clean Verification Gate:** 256 fresh paired boards at P128 vs Rank 3 champion and Track 15 extended, plus explicit check on **Blue vs Brown split** and **margin vs `depth-4`**.

---

### Rank 5 — Rao-Blackwellized Privileged Value Critic ("Halali Oracle Guiding", Training-Time Only)
- **Expected Elo/CU:** **Medium-High** (unique structural advantage for hidden-tile board games; higher implementation effort, massive upside on midgame value accuracy).
- **Bottleneck Fixed:** Dramatically lowers value-target variance on ply 6–45 states (where 20–45 tiles remain face-down) without introducing impossible flip-peeking bias.
- **Exact Mechanism:**
  1. During self-play, `HalaliState` already holds the ground-truth `hidden_board[49]`. Archive `hidden_board` alongside public `obs` in training `.npz` files (only 49 bytes/row!).
  2. Train a lightweight auxiliary **Privileged Value Critic** $V_{\text{oracle}}(s_{\text{pub}}, H)$ (takes public 54 planes + 10 one-hot hidden-tile planes; small 96-ch SE-ResNet, trains in <10 min on GPU!) on recorded outcomes + TD returns.
  3. Before each learner phase, for every public replay state $s_{\text{pub}}$, randomly permute the remaining unrevealed tiles into **$K=16$ valid consistent hidden boards** $H_1,\dots,H_K \sim P(\cdot|s_{\text{pub}})$ on GPU and compute the **Rao-Blackwellized public value target**:
     $$\hat{V}_{\text{RB}}(s_{\text{pub}}) = \frac{1}{K}\sum_{k=1}^{16} V_{\text{oracle}}(s_{\text{pub}}, H_k)$$
  4. Train the **100% public-only deployment student** on `0.5 * TD(λ) + 0.5 * V_RB` (zero hidden inputs ever enter the deployment network!).
- **Files to Change:**
  - `models/oracle_critic.py` (new lightweight privileged critic + GPU batch deal-sampler).
  - `scripts/online_track19.py` (store `hidden_board` in training archives; compute `V_RB` targets during training step).
- **Estimated L4 Cost:** **~9–11 CU** (critic fit + 2 seeds × 8 gens × 512 games online RL + 256-pair P128 arena).
- **Clean Verification Gate:** First verify on held-out test games that `V_oracle` achieves substantially lower Brier than public Track 15 (`<0.22` vs `0.31`) AND that `V_RB` improves public-only Brier/TD MSE on held-out boards; then verify ≥256 paired P128 games vs Rank 3/4 champion.

---

### Rank 6 — Hybrid Search Upgrade: Variance-Scaled `c_puct` + Implicit Minimax Backups (6a) & Distilled CPU-NNUE Star2 Verifier (6b)
- **Expected Elo/CU:** **High on 6a (~2.5 CU pure search); High-Risk/High-Reward Moonshot on 6b (~6 CU)**.
- **Bottleneck Fixed:** Fixes MCTS's uniform exploration constant across calm vs. tactical positions and MCTS's averaging dilution of tactical refutations.
- **Exact Mechanism:**
  - **Stage 6a (~2.5 CU, zero training):** In `halali/fast_mcts.cpp`:
    1. **KataGo Variance-Scaled `c_puct`:** Track running `value_sq_sum` on every `CDecisionNode` (1 extra `double`!), compute empirical utility std $\hat{\sigma}_v$, and scale `c_puct_eff = c_puct * clip(sqrt(var_v + 0.04) / 0.35, 0.5, 2.0)`.
    2. **Implicit Minimax Backups (Lanctot 2014 / DarkKnight):** Maintain `mm_value` on each decision/chance node (updated via exact max/min over visited children and probability-weighted expectation over chance outcomes) and blend `(1 - α) * Q_MC + α * Q_mm` (`α ∈ {0.10, 0.20}`) in PUCT selection so sharp 2-ply tactical refutations propagate instantly.
  - **Stage 6b (~5–6 CU, optional moonshot if budget permits):** Distill our best Rank 2–5 neural value head into a quantized INT16 **Halali-NNUE** (`49×12 + global → 128 → 32 → 1`, ~10 µs/eval on CPU) inside `halali/fast_search.cpp` + add **Star1/Star2 chance-node pruning** (Ballard 1983) to `expecti_negamax`. Benchmark standalone depth-5/6 NNUE Star2 Expecti-AB AND hybrid root reranking against P128 MCTS at **matched wall-time**!
- **Files to Change:**
  - `halali/fast_mcts.cpp` (variance-scaled `c_puct` + `mm_value` backup).
  - `halali/fast_search.cpp` + `scripts/distill_nnue.py` (for Stage 6b only).
- **Estimated L4 Cost:** **~2.5 CU (Stage 6a)**; **~5–6 CU (Stage 6b optional)**.
- **Clean Verification Gate:** 256 fresh paired boards at P128 matched wall-time vs baseline search (and against `depth-4` / `PFSP-5A`).

---

### Recommended Track 19 Execution Budget Summary (~45–50 CU of ~58 CU Usable)

| Order | Intervention | Est. L4 CU | Cumulative CU | Key Go/No-Go Gate |
|---|---|---:|---:|---|
| 1 | **Rank 1:** Exact `fd==0` Endgame AB Solver + Leaf Grafting | 2.5 | 2.5 | 256-pair P128 matched-time vs Track 15 & `depth-4` |
| 2 | **Rank 6a:** Variance-Scaled `c_puct` + Implicit Minimax Backups | 2.5 | 5.0 | 256-pair P128 matched-time vs Rank 1 |
| 3 | **Rank 2:** Gumbel Chance-Node AZ (`completedQ`) + EMA/SWA + BN Recalib | 10.5 | 15.5 | Stable entropy + 2-seed 256-pair P128 > Track 15 |
| 4 | **Rank 3:** KataGo Short-Term Value + Soft/Opp Policy + `draw_contempt=0` | 9.5 | 25.0 | 2-seed 256-pair P128 > Rank 2 |
| 5 | **Rank 4:** 8 Tactical Ray/Gate Input Planes + 20% PFSP League | 10.5 | 35.5 | 2-seed 256-pair P128 > Rank 3 + positive margin vs `d4` |
| 6 | **Rank 5:** Rao-Blackwellized Privileged Value Critic (Training-Only) | 10.5 | 46.0 | `V_oracle` Brier `<0.22` + 2-seed 256-pair P128 > Rank 4 |
| *Reserve* | Final Grand Confirmation (512 pairs P128/P256 vs Track 15, `PFSP-5A`, `d4`) or Stage 6b NNUE | 8–12 | 54–58 | Unseen confirmation seeds only; `23.81 CU` reserve untouched |

---

## 4. Six Flawed Assumptions to Challenge Immediately

1. **"Keep vanilla PUCT + Dirichlet noise as the self-play policy operator."**  
   *Refuted by `v3` and `v4`.* In Halali's ~27-move space with many near-equal flips, PUCT+forced playouts flattens (`v3`), while zero-noise PUCT+pruning collapses (`v4`). **Gumbel AlphaZero (`completedQ`)** is mathematically immune to both failure modes and is already 90% implemented in `agents/fast_neural_mcts.py`.

2. **"Pure MCTS should play the entire game, including the deterministic 10-ply endgame."**  
   *Refuted by Banqi literature and `confirm18`.* Once `face_down_count == 0`, Halali is a 100% deterministic ≤10-ply game solvable **exactly** in <2 ms on CPU via our existing `fast_search.cpp` Alpha-Beta. Using stochastic GPU MCTS there wastes compute, bleeds tactical margin (`-1.86` vs `depth-4`), and injects avoidable noise into training leaves.

3. **"Held-out Brier and Policy CE are trustworthy selection proxies for P128 Elo."**  
   *Refuted twice in Track 18 (`low_pooled` best Brier `0.2930` scored `49.02%`; `v4` beat Track 15 on both CE and Brier while losing `44–47%`).* Replace Brier/CE selection with **(a) root policy entropy stability band**, **(b) exact-endgame & tactical-capture puzzle agreement**, and **(c) paired P128 matches**.

4. **"Training with `BatchNorm2d` + last-iterate checkpoints + fresh AdamW is benign during fine-tuning."**  
   *Refuted by `rate18` (`low_early` lost `-4.5 pp` in just 64 steps) and `v2` (`11 pp` seed spread).* **EMA/SWA weight averaging + BN stat recalibration** is mandatory for every future Track 19 run (and any future from-scratch architecture should replace `BatchNorm2d` with `GroupNorm`/`LayerNorm` or KataGo Fixup).

5. **"All privileged hidden-tile information must be excluded even at training time."**  
   *Half-true, half-flawed.* Deployment **must** remain 100% public-only (`belief_mode=1`), and naive Suphx oracle *policy* imitation on flips is mathematically invalid in Halali (symmetric i.i.d. tiles). **However**, training-time-only **Rao-Blackwellized privileged value critics** ($\frac{1}{K}\sum_k V_{\text{oracle}}(s_{\text{pub}}, H_k)$) are 100% mathematically sound, unbiased, and public-realizable—turning hidden-board logs we already generate into massive value variance reduction.

6. **"`draw_contempt=0.25` in training and `league_fraction=0.0` are safe defaults."**  
   *Challenged.* Non-zero-sum `draw_contempt=0.25` contradicts zero-sum MCTS negation (`val = -val`) and zero-sum draw evaluation, distorting value calibration near drawish endgames; meanwhile `league_fraction=0.0` breeds symmetric self-play blindspots against aggressive tactical searchers like `depth-4`. Restore zero-sum training targets (`draw_contempt=0.0`) and 20% PFSP/outside opponent mixing.
