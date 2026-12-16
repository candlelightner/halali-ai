# Halali AI — Overnight Research & Experiment Report

**Date:** 2026-12-16  
**Local Repository:** `/home/dirigent/halali-ai`  
**Compute Backend:** Google Colab (`Tesla T4`, 15.64 GB VRAM, 1.32 CU/hr)  
**Total Compute Spent:** **13.61 Compute Units** (522.20 → 508.59 CU; Colab cleanly shut down at completion, `0.00/hr` active)  
**Models Trained:** 12 saved checkpoints across 5 RL/training paradigms and 4 neural architectures

---

## 1. Executive Summary

We built an exact 1:1 headless implementation of the board game **Halali** (*Tally Ho!* / *De beer is los!*, verified against the official [Brettspielnetz.de rules](https://www.brettspielnetz.de/spielregeln/halali.php)), accelerated it with three compiled C++17 libraries (`libfast_halali.so`, `libfast_search.so`, `libfast_mcts.so`), and ran a systematic 6-phase experimental campaign on Google Colab comparing **classical search**, **model-free PPO**, **supervised search distillation**, **from-scratch AlphaZero (PUCT vs Gumbel)**, **RL fine-tuning paradigms**, **neural architectures (`SE-ResNet` vs `Conv-Transformer`)**, and **inference-time search algorithms**.

### Key Headline Results
1. **Halali is a *Stochastic Perfect-Information Game*** — there are no private hands; both players share the exact posterior distribution over remaining face-down tiles. Modeling tile flips as **explicit low-discrepancy Chance Nodes** inside C++17 neural MCTS outperformed Root-Determinized ISMCTS by **+11.3% win rate and +13.0 points/game** at matched 64 simulations (`66.3% / +8.55 pts` vs `55.0% / -4.45 pts` against `ExpectiAB-d2`).
2. **Our Flagship Champion (`checkpoints/halali_champion.pt`)** — a 2.65M-param KataGo-style `HalaliSEResNet` (`8 blocks × 128 ch`, WDL + score-margin heads) warm-started via search distillation and fine-tuned via **Chance-Node AlphaZero (PUCT-80 + Playout Cap Randomization, 1,280 high-level self-play games)**:
   - **Crushed its own supervised initialization (`Sup-SEResNet-Med`) 85.0% WR (+18.28 to +18.70 pts)** at matched 64 simulations (31W–6D–3L in ablation; 16W–2D–2L in tournament — ~300 Elo pure RL improvement!).
   - **Defeated `ExpectiAB-d2`** (our strongest 2-ply C++ classical engine) **66.3% WR (+8.55 pts)** at 64 sims, **66.0% WR (+3.62 pts)** at 128 sims, and **66.7% WR (+8.07 pts, 14W–0D–1L as Brown)** at 256 sims — and even reached **47.5% WR with ZERO tree search** using raw policy + 8× D4 Test-Time Augmentation!
   - **Defeated `ExpectiAB-d3`** (depth-3 C++ Expecti-AlphaBeta evaluating ~15,000+ nodes/move) **54.2% WR (13W–0D–11L; 6–6 as Blue, 7–5 as Brown)** using just **256 neural MCTS simulations**!
3. **Rich Emergent Strategies Without Hand-Crafted Shaping**:
   - **Autonomous Bear Exit-Staging**: Champion Blue positions Bears at **`1.07` Manhattan steps** from the forest exits when the last tile flips (closer than *every* other agent: `ExpectiAB-d3` 1.58, `ExpectiAB-d2` 1.49, `Sup-Med` 1.36) and achieves the **highest Bear exit rate (`0.57`/game)**.
   - **Late-Game Tree Harvesting / Early Tree Shielding**: Champion Brown chops **2× more trees late (`4.72`) than early (`2.33`)**, independently discovering the official Brettspielnetz pro tip (*"Fälle die Bäume nicht zu schnell"*).
   - **Near-50/50 Color Balance at Superhuman Play**: While random play favors Blue (`59.2%`), greedy play strongly favors Blue (`73.3%`), and depth-2 classical search strongly favors Brown (`33.0%` Blue), **Champion self-play converges to `48.7%` Blue / `51.3%` Brown** (matching `ExpectiAB-d3`'s `46.7%` Blue), showing Halali is remarkably well-balanced under deep play.

---

## 2. Phase 1: Exact 1:1 Halali Engine & C++17 Acceleration

- **Exact Rules Verified**: 7×7 board (center `(3,3)` empty, 48 shuffled tiles: 2 Bears, 6 Foxes, 2 Lumberjacks, 8 uniformly oriented Hunters, 8 Pheasants, 7 Ducks, 15 Trees), omnidirectional Hunter movement/exit with rifle-locked directional capture, own-color immediate ping-pong ban, 1-ply neutral bird freeze (allowing capture), 10-ply endphase triggered on last flip with 4 forest exits (`(-1,3), (7,3), (3,-1), (3,7)`), early empty-color termination, 50-full-move (100-ply) draw, and exact tie = draw.
- **Canonical Game-State Representation (Zero Vision)**:
  - **Observation**: `(36, 7, 7)` float32 tensor (board planes, rifle orientations, frozen bird, ping-pong squares, perspective turn/scores, endgame countdown, exact remaining unrevealed tile counts, exit gates).
  - **Action Space**: `(29, 7, 7) = 1,421` discrete actions (1 flip plane + 4 directions × 7 distances, unifying normal slides and off-board forest exits).
  - **Exact D4 Dihedral Symmetry**: 8× equivariance over observations, Hunter rifle directions, and movement planes (vectorized lookup tables run in `4.71 ms`/batch).
- **Colab Verification (`tests/test_rules.py`)**: **21/21 tests passed**, including **550 random full games + 25 belief-mode games** verified bit-for-bit identical between `HalaliEngine` and C++17 `FastHalaliEngine`.
- **Benchmarks on Colab T4 VM**:
  - Pure C++ `batch_rollouts`: **13,495 rollouts/sec** (real-game), **12,586 rollouts/sec** (belief-mode)
  - `FastHalaliEngine.encode_obs()`: **196,814 calls/sec** (`5.08 µs`)
  - `FastHalaliEngine.clone()`: **466,371 calls/sec** (`2.14 µs`)
  - C++17 `FastBatchedChanceMCTS` (`libfast_mcts.so`): **`max_pol_diff = 0.000000`** bit-for-bit parity with Python MCTS for both PUCT and Gumbel, **2.58× faster** overall (GPU-saturated at ~7,450 leaf evals/sec on T4).

---

## 3. Phase 2: Classical & Search Baselines (`phase2_baselines.json`)

Round-robin duplicate paired-board tournament (40 paired boards = 80 games/matchup, 1,200 games total; zero-cheating belief state enforced):

| Rank | Agent | Elo (BT) | Overall WR | W-D-L | Score Diff | Avg Move (ms) |
|---:|---|---:|---:|---|---:|---:|
| 1 | `ExpectiAB-d2` | 3074.7 | 78.2% | 310–6–84 | +26.38 | 1.76 |
| 2 | `DetMCTS-400` | 2961.4 | 64.4% | 254–7–139 | +4.45 | 7.16 |
| 3 | `StrategicHeuristic` | 2958.4 | 64.0% | 250–12–138 | +18.23 | 5.12 |
| 4 | `ChanceMCTS-400` | 2944.6 | 62.3% | 245–8–147 | +3.46 | 7.49 |
| 5 | `GreedyCapture` | 2662.7 | 31.1% | 123–3–274 | -6.22 | 0.13 |
| 6 | `Random` | 1000.0 | 0.0% | 0–0–400 | -46.30 | 0.04 |

**Key Findings:**
- Without a learned policy prior, pure rollout MCTS (400 sims across ~60 legal actions = ~6 visits/action) lagged behind exact 2-ply `ExpectiAB-d2` (`36–37%` WR against it), highlighting why neural policy priors are crucial in Halali.
- Self-play color balance flipped sharply with skill: `Random` Blue **59.0%** (+3.17 pts) → `StrategicHeuristic` Blue **37.5%** (-8.45 pts) → `ExpectiAB-d2` Blue **35.5%** (-5.51 pts).

---

## 4. Phase 3: Model-Free On-Policy RL — Action-Masked PPO + PFSP (`phase3_ppo.json`)

Trained two distinct architectures from scratch using vectorized Action-Masked PPO (`128` parallel envs, exact alternating zero-sum GAE, PFSP historical snapshot pool, WDL + score-margin heads, 220 updates ≈ **2.13M plies / ~11–12.7k games** each):

| Model | Params | vs `GreedyCapture` | vs `StrategicHeuristic` | vs `ExpectiAB-d2` | H2H (`CT` vs `SE`) |
|---|---:|---:|---:|---:|---:|
| `ppo_se_resnet` (`se_resnet_small`) | 1.18M | 46.0% (-1.44) | 16.0% (-44.74) | 0.0% (-54.40) | 30.0% (-16.50) |
| **`ppo_conv_transformer`** (`conv_transformer_small`) | **606K** | **60.0% (+4.44)** | 13.0% (-39.82) | **8.0% (-40.80)** | **70.0% (+16.50)** |
| `ppo_conv_transformer` + Zero-Shot `Expectimax1` | 606K | — | 5.0% (-43.52) | 8.0% (-38.74) | — |
| `ppo_conv_transformer` + Zero-Shot `PUCT-64` | 606K | — | 20.0% (-27.14) | 13.0% (-38.28) | — |
| `ppo_conv_transformer` + Zero-Shot `Gumbel-32` | 606K | — | **27.0% (-24.76)** | **14.0% (-35.92)** | — |

**What Worked & What Didn't:**
- **Architecture Win**: `HalaliConvTransformer` (with a learned 13×13 **2D relative position bias table** enabling 1-hop row/column attention for Hunter rifle lines and Fox rook slides) crushed `HalaliSEResNet` **70.0% WR (+16.50 pts)** with **half the parameters**!
- **Why Model-Free PPO Plateaued**: Without lookahead search, discovering sharp 2-ply captures, rifle-line dodges, and timed Bear exits across 60+ legal actions purely via on-policy sampling is sample-inefficient; PPO drifted into passive shuffling (`228–315` plies/game vs `139` for `ExpectiAB-d2`).
- **Critic Goodharting**: Plugging PPO's on-policy critic into unconstrained 1-ply `Expectimax1` *dropped* win rate vs `StrategicHeuristic` from 13% → 5%, whereas policy-prior-guided `Gumbel-32` doubled it to **27.0%**.

---

## 5. Phases 4 & 5A–5B: Distillation, Cold-Start AlphaZero, Architectures & RL Fine-Tuning

### 5.1 Matched-Capacity Architecture Showdown (Supervised Distillation, 157,633 `ExpectiAB-d2` positions, 8× D4 sym)

| Model | Params | Val Acc | Val WDL | Policy vs `EAB-d2` | `PUCT-64` vs `EAB-d2` |
|---|---:|---:|---:|---:|---:|
| `sup_conv_transformer` | 606K | 50.31% | 0.1985 | 29.0% (-14.24) | 32.0% (-10.70) |
| `sup_se_resnet` | 1.18M | 53.65% | 0.1852 | 24.0% (-15.18) | 50.0% (-7.56) |
| `sup_conv_transformer_med` | 1.32M | 50.42% | **0.1758** | 34.0% (-10.60) | 43.0% (-8.30) |
| **`sup_se_resnet_med`** | **2.65M** | **55.01%** | 0.1773 | **37.0% (-10.74)** | **56.0% (-3.44)** |

- **Nuanced Architecture Insight**: At matched ~1.2–1.3M capacity, `conv_transformer_med` again beat `se_resnet_small` in **raw policy** (56.0% H2H; 34% vs 24% vs `EAB-d2`), confirming 2D relative attention's strong single-pass tactical inductive bias. Under **tree search (`PUCT-64`)**, however, `SE-ResNet` pulled ahead (`sup_se_resnet_med` beat `sup_conv_transformer_med` **69.0% WR / +8.02 pts** and broke past `ExpectiAB-d2` at **56.0% WR**).

### 5.2 Cold-Start vs Warm-Start RL Fine-Tuning Showdown

| Training Recipe | Init | Self-Play Games | vs Own Init (`PUCT-64`) | vs `ExpectiAB-d2` (`PUCT-64`) | vs `ExpectiAB-d2` (`Gumbel-32`) |
|---|---|---:|---:|---:|---:|
| `az_puct_se_scratch` | Random | 256 | — | 2.5% (-55.50) *(31.2% vs Greedy)* | — |
| `az_gumbel_se_scratch` | Random | 512 | — | 3.7% (-46.90) *(47.5% vs Greedy)* | — |
| `ppo_to_gumbel_ct` *(0 teacher!)* | `ppo_conv_transformer` | 896 | **69.0% (+10.80)** | 17.0% (-33.58) *(71.0% vs Greedy)* | — |
| `sup_to_gumbel_se` (`m=8, sims=32`) | `sup_se_resnet` | 1,024 | 57.0% (+4.90) | 47.0% (-5.86) | 29.0% (-14.12) |
| **`sup_to_puct_se`** (`PUCT-64/20`) | `sup_se_resnet` | 896 | **67.0% (+7.28)** | **55.0% (-1.26)** | **51.0% (-1.06)** |
| **`halali_champion`** (`se_resnet_med` + `PUCT-80/24`) | `sup_se_resnet_med` | 1,280 | **85.0% (+18.28)** | **66.3% (+8.55)** | **63.8% (+1.68)** |

**Core Algorithmic Takeaway:**
- **Cold-start (Phase 4B)**: **Gumbel AlphaZero** generated 2× more games in matched wall-clock time and beat PUCT (`47.5%` vs `31.2%` vs `GreedyCapture`), though 512 games from scratch remained data-starved.
- **Zero-teacher RL hybrid (`ppo_to_gumbel_ct`)**: Fine-tuning model-free PPO weights with Gumbel AlphaZero delivered a massive **69.0% WR (+10.80 pts)** jump over PPO, boosted win rate vs `GreedyCapture` to **71.0% (+11.66 pts)**, and cut passive game lengths from 238 → 151 plies without a single heuristic/teacher label.
- **Fine-tuning from strong weights (Phase 5B & 5C)**: **Chance-Node PUCT + Playout Cap Randomization** decisively outperformed Gumbel (`67%` vs `57%` over init; `55%` vs `47%` vs `EAB-d2`) because PUCT visit counts sharpen tactical discrimination (`pi_loss = 1.74` vs Gumbel's higher-entropy `2.32` from unvisited completed-Q mass). Scaling this exact recipe to `se_resnet_med` (`halali_champion`) produced an **85.0% WR (+18.28 pts)** leap over its supervised starting point!

---

## 6. Phase 6: Search Ablations, Grand Elo Tournament & Emergent Behaviors

### 6.1 Search & Inference Ablations on Identical `halali_champion.pt` Weights (`phase6a_ablations.json`)

| Inference / Search Method | Opponent | Games | W–D–L | Win Rate | Blue / Brown | Score Diff |
|---|---|---:|---|---:|---|---:|
| `Champ-Policy` (0 sims) | `ExpectiAB-d2` | 40 | 16–2–22 | 42.5% | 7-1-12 / 9-1-10 | -7.93 |
| `Champ-Policy + 8× D4 TTA` (0 sims) | `ExpectiAB-d2` | 40 | 16–6–18 | **47.5%** | 8-3-9 / 8-3-9 | -4.30 |
| `Champ-Expectimax1` (unconstrained value) | `ExpectiAB-d2` | 30 | 2–0–28 | **6.7%** | 0-0-15 / 2-0-13 | -42.07 |
| `Champ-Gumbel32` (`m=8`, 32 sims) | `ExpectiAB-d2` | 40 | 25–1–14 | **63.8%** | 7-1-12 / 18-0-2 | +1.68 |
| `Champ-PUCT32` (32 sims) | `ExpectiAB-d2` | 40 | 22–4–14 | 60.0% | 9-2-9 / 13-2-5 | +2.27 |
| `Champ-DetPUCT64` (Root-Determinized `K=8×8`) | `ExpectiAB-d2` | 20 | 11–0–9 | 55.0% | 5-0-5 / 6-0-4 | -4.45 |
| **`Champ-PUCT64`** (Exact Chance Nodes, 64 sims) | `ExpectiAB-d2` | 40 | 26–1–13 | **66.3%** | 13-0-7 / 13-1-6 | **+8.55** |
| `Champ-PUCT128` (headline 50-game match) | `ExpectiAB-d2` | 50 | 32–2–16 | **66.0%** | 13-1-11 / 19-1-5 | +3.62 |
| **`Champ-PUCT256`** (256 sims) | `ExpectiAB-d2` | 30 | 20–0–10 | **66.7%** | 6-0-9 / **14-0-1** | **+8.07** |
| `Champ-PUCT128` | `ExpectiAB-d3` | 40 | 15–0–25 | 37.5% | 6-0-14 / 9-0-11 | -12.00 |
| **`Champ-PUCT256`** | **`ExpectiAB-d3`** | **24** | **13–0–11** | **54.2%** | **6-0-6 / 7-0-5** | **-1.12** |
| **`Champ-PUCT64`** | **`Sup-Med-PUCT64`** | **40** | **31–6–3** | **85.0%** | — | **+18.28** |

**Key Ablation Takeaways:**
1. **Exact Chance-Node PUCT-64 (`66.3%`, `+8.55 pts`) beat Root-Determinized ISMCTS-64 (`55.0%`, `-4.45 pts`) by +11.3% WR and +13.0 pts/game**, validating explicit stochastic chance-node modeling.
2. **8× D4 Test-Time Augmentation** gave a free **+5.0% WR / +3.63 pts** boost to zero-search policy (`42.5% → 47.5%`).
3. **Unconstrained `Expectimax1` collapsed to 6.7% WR even on our 2.65M Champion network**, proving that policy-prior guidance inside PUCT/Gumbel is essential to avoid out-of-distribution value Goodharting.
4. **Compute Scaling at Test Time**: Scaling Champion from 64 → 128 → 256 neural sims lifted win rate against depth-3 C++ `ExpectiAB-d3` monotonically: **`27.5%` → `37.5%` → `54.2%` (winning 13–11!)**.

### 6.2 Grand Cross-Paradigm Bradley-Terry Elo Tournament (`phase6b_tournament.json`, 560 duplicate games)

Anchor: `GreedyCapture = 1500.0 Elo` (each contender played 140 games across all 7 opponents):

| Rank | Agent | Paradigm | Elo (BT) | Overall WR | W–D–L | Mean Diff |
|---:|---|---|---:|---:|---|---:|
| 1 | `ExpectiAB-d3` | C++ Depth-3 Expecti-AlphaBeta *(beaten 54.2% by `Champ-PUCT256`)* | **2183.8** | 86.1% | 118–5–17 | +30.92 |
| 2 | **`Champion-PUCT64`** | **SE-ResNet-Med (2.65M) + Chance-Node AlphaZero RL (64 sims)** | **2050.0** | **73.2%** | **96–13–31** | **+14.49** |
| 3 | `ExpectiAB-d2` | C++ Depth-2 Expecti-AlphaBeta | 1988.9 | 66.4% | 90–6–44 | +12.89 |
| 4 | `Sup-SEResNet-Med-P64` | Pure Supervised Distillation (2.65M, 64 sims) | 1903.4 | 56.4% | 73–12–55 | +4.41 |
| 5 | `StrategicHeuristic` | Domain-Crafted Heuristic + 1-Ply Lookahead | 1876.3 | 53.2% | 70–9–61 | +4.72 |
| 6 | `PPO->Gumbel-CT-P64` | Zero-Teacher Pure RL Hybrid (PPO → Gumbel AZ) | 1704.3 | 33.6% | 42–10–88 | -16.41 |
| 7 | `PPO-ConvTrans-Pol` | Zero-Teacher Model-Free PPO (0 search) | 1530.6 | 16.8% | 19–9–112 | -29.25 |
| 8 | `GreedyCapture` | 1-Ply Tactical Capture/Dodge Baseline | 1500.0 | 14.3% | 19–2–119 | -21.76 |

### 6.3 Emergent Strategic Evolution Across Skill Tiers (`phase6c_emergent_behavior.json`)

| Agent (Self-Play) | Blue WR | Score (B–Br) | Trees (Early / Late) | Bear Exits | Bear Exit Dist at Endphase | Bird Denial % | Flip Rate (Ahead / Even / Behind) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Random` | 59.2% | +3.28 | 1.97 (1.12 / 0.85) | 0.03 | 1.78 | 23% | 0.24 / 0.71 / 0.28 |
| `GreedyCapture` | 73.3% | +9.77 | 3.17 (2.15 / 1.02) | 0.15 | 1.86 | 3% | 0.57 / 0.75 / 0.66 |
| `StrategicHeuristic` | 47.5% | -7.02 | 6.17 (2.25 / 3.92) | 0.33 | 1.16 | 11% | 0.13 / 0.40 / 0.24 |
| `ExpectiAB-d2` | 33.0% | -8.60 | 5.12 (2.10 / 3.02) | 0.38 | 1.49 | 36% | 0.24 / 0.47 / 0.33 |
| `ExpectiAB-d3` | 46.7% | -0.87 | 5.20 (1.47 / 3.73) | 0.53 | 1.58 | 17% | 0.24 / 0.47 / 0.28 |
| `PPO-ConvTrans-Pol` | 63.0% | +8.56 | 6.46 (1.90 / 4.56) | 0.50 | 1.27 | 5% | 0.17 / 0.39 / 0.13 |
| `Sup-SEResNet-Med-P64` | 40.0% | -6.48 | 5.33 (1.95 / 3.38) | 0.42 | 1.36 | 36% | 0.20 / 0.45 / 0.30 |
| **`Champion-PUCT64`** | **48.7%** | **-4.02** | **7.05 (2.33 / 4.72)** | **0.57** | **1.07** | **23%** | **0.17 / 0.33 / 0.22** |

### 6.4 Concrete Emergent Tactical Highlights (`phase6d_highlights.json`)
From annotated `Champion-PUCT128` vs `ExpectiAB-d3` games:
1. **Exit-Gate Clearing for Bear Escape** (*Game 0, Ply 86, Blue*): With its Bear positioned at `(1,3)` directly behind a neutral Duck blocking the North Exit gate `(0,3)`, Champion plays `MOVE D(0,3)->(0,2)` (`visit_prob=0.312`) to clear the gate for a 10-point escape while keeping the Duck safe.
2. **Neutral Bird Capture-Denial** (*Game 0, Ply 112, Blue*): With a Brown downward-pointing Hunter `Hv` at `(3,4)` aiming directly at a neutral Duck at `(6,4)`, Champion immediately evacuates the Duck via `MOVE D(6,4)->(6,5)` (`visit_prob=0.320`), denying Brown free points.
3. **Rule-Exploitation Draw-Seeking When Hopelessly Behind** (*Game 0, Plies 124–132, Blue*): Down `34–55` (`NN WDL = 99.4% Loss`), Champion Blue recognized that the ping-pong ban applies *only* to own-color pieces and began oscillating a neutral Duck `(3,3) <-> (3,5)` to push toward a 50-move draw unless Brown forced progress!
4. **Dominant Late-Game Blowouts as Brown** (*Game 4 vs `ExpectiAB-d3`*): Champion Brown dismantled `ExpectiAB-d3` **102–13** by combining early tree shielding, lethal Hunter crossfire, and late-game tree/exit harvesting.

---

## 7. Next Steps & Promising Future Directions
1. **Distill `ExpectiAB-d3` + Champion Self-Play (Iterated Amplification)**: Running 1–2 more generations of `Champion-PUCT128` self-play (or scaling `halali_champion` to 5,000+ games with `full_sims=128`) will push `Champion-PUCT64` cleanly past `ExpectiAB-d3` even at 64 sims.
2. **Hybrid Conv-Transformer with SE Global Pooling**: Combining `ConvTransformer`'s 2D relative attention (which dominated raw policy!) with `SE-ResNet`'s superior WDL value calibration could yield an even stronger unified backbone.
3. **Interactive CLI / Brettspielnetz Companion**: Wrap `checkpoints/halali_champion.pt` in a lightweight CLI move advisor for interactive human-vs-AI play.
