# Halali AI experiment report

Updated 19 December 2026. All training and gameplay tests ran on Google Colab. Sections 1–6 describe the original T4 experiments. Subsequent runs used L4 and A100 GPUs. Colab reported zero active assignments and 0.00 CU/hour after the final evaluation.

**Main finding.** More search gave the most convincing improvement. On the same 40 paired boards against depth-4, the Track 6 model scored 58.13% at 64 simulations and 74.38% at 512. The policy-only student did not recover that gain. Six more iterations of full-game training beat the previous iteration-6 model but tied the original Track 6 model within sampling uncertainty. Sections 12–15 cover the tournament and controlled comparisons.

## 1. Original experiments


We built an exact 1:1 headless implementation of the board game **Halali** (*Tally Ho!* / *De beer is los!*, verified against the official [Brettspielnetz.de rules](https://www.brettspielnetz.de/spielregeln/halali.php)), accelerated it with three compiled C++17 libraries (`libfast_halali.so`, `libfast_search.so`, `libfast_mcts.so`), and ran a systematic 6-phase experimental campaign on Google Colab comparing **classical search**, **model-free PPO**, **supervised search distillation**, **from-scratch AlphaZero (PUCT vs Gumbel)**, **RL fine-tuning paradigms**, **neural architectures (`SE-ResNet` vs `Conv-Transformer`)**, and **inference-time search algorithms**.

### Key Headline Results
1. **Halali is a *Stochastic Perfect-Information Game*** — there are no private hands; both players share the exact posterior distribution over remaining face-down tiles. Modeling tile flips as **explicit low-discrepancy Chance Nodes** inside C++17 neural MCTS outperformed Root-Determinized ISMCTS by **+11.3% win rate and +13.0 points/game** at matched 64 simulations (`66.3% / +8.55 pts` vs `55.0% / -4.45 pts` against `ExpectiAB-d2`).
2. **Generation 1 champion (`checkpoints/halali_champion.pt`)** — a 2.65M-param KataGo-style `HalaliSEResNet` (`8 blocks × 128 ch`, WDL + score-margin heads) warm-started via search distillation and fine-tuned via **Chance-Node AlphaZero (PUCT-80 + Playout Cap Randomization, 1,280 high-level self-play games)**:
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

## 7. Follow-up Training Tracks 1–5

The follow-up runs extended the original Gen-1 champion. Each headline matchup below uses a duplicate-board evaluation, with the checkpoint playing both colors on each starting board. **Match score** awards one point for a win and half a point for a draw, divided by games played. The engine JSON stores this metric as `a_win_rate`. The outright win rate is wins divided by games. **Mean margin** is the checkpoint's average in-game point differential. The track scripts use different evaluation seeds across tracks, and some search budgets use different board sets. Read the rates with their game counts and matchup settings.

| Track | Evaluated checkpoint | Training recipe and run budget | Saved evidence |
|---|---|---|---|
| 1 · Gen-2 | `champion_gen2_best.pt` | Continued Gen-1 SE-ResNet (2.65M) for 5,120 games with 128/32 full/fast PUCT simulations | [Track 1 results](experiments/track1_gen2_champion.json) |
| 2 · Hybrid | `hybrid_attn_se_best.pt` | Distilled Gen-2 self-play for 10 epochs with D4 augmentation, then trained for 5,120 games at 128/32 PUCT. The 2.73M model combines SE residual blocks, 2D relative-position attention, and a four-class tile-fate head per square. | [Track 2 results](experiments/track2_hybrid_arch.json) |
| 3 · Tabula Rasa | `tabula_rasa_best.pt` | Trained the 1.22M hybrid from random weights using 6,400 Gumbel AlphaZero games followed by 11,520 PUCT games. The 17,920-game run used self-play targets throughout. | [Track 3 results](experiments/track3_tabula_rasa.json) |
| 4 · Gen-3 | `champion_gen3_best.pt` | Continued Track 2 for 6,144 games at 160/40 PUCT, with `draw_contempt=0.35` and late sampling temperature 0.12. | [Track 4 results](experiments/track4_gen3_polish.json) |
| 5A · PFSP League | `pfsp_league_s5a_best.pt` | Continued Gen-3 for 6,144 games at 160/40 PUCT. Half the games used a league seeded with five frozen checkpoints and expanded with learner snapshots. Self-play used 4–8 random opening plies with 15% probability. | [Stage 5A results](experiments/track5_pfsp_league_s5a.json) |
| 5B · PFSP League | `pfsp_league_s5b_best.pt` | The handoff records 2,304 additional games from Stage 5A at 200/48 PUCT. | [Stage 5B handoff](HANDOFF.md) |

### 7.1 Saved headline evaluations

| Track | PUCT sims | Opponent | Games | W–D–L | Match score | Mean margin |
|---|---:|---|---:|---|---:|---:|
| Gen-2 | 64 | `Gen-1 PUCT-64` | 50 | 30–3–17 | 63.0% | +8.50 |
| Gen-2 | 64 | `ExpectiAB-d2` | 50 | 31–0–19 | 62.0% | +0.50 |
| Gen-2 | 64 | `ExpectiAB-d3` | 50 | 26–3–21 | 55.0% | -9.72 |
| Gen-2 | 128 | `ExpectiAB-d3` | 50 | 27–2–21 | 56.0% | -4.18 |
| Gen-2 | 128 | `ExpectiAB-d3-V2` | 40 | 16–2–22 | 42.5% | -12.62 |
| Gen-2 | 256 | `ExpectiAB-d3` | 40 | 25–2–13 | 65.0% | -2.10 |
| Gen-2 | 256 | `ExpectiAB-d4` | 30 | 15–0–15 | 50.0% | -0.23 |
| Hybrid | 64 | `Gen-2 PUCT-64` | 50 | 24–8–18 | 56.0% | +4.54 |
| Hybrid | 128 | `Gen-2 PUCT-128` | 50 | 29–2–19 | 60.0% | +3.06 |
| Hybrid | 64 | `ExpectiAB-d3` | 50 | 25–2–23 | 52.0% | -8.06 |
| Hybrid | 128 | `ExpectiAB-d3` | 50 | 30–4–16 | 64.0% | -1.56 |
| Hybrid | 128 | `ExpectiAB-d3-V2` | 40 | 17–0–23 | 42.5% | -13.17 |
| Hybrid | 256 | `ExpectiAB-d3` | 40 | 18–2–20 | 47.5% | -10.85 |
| Hybrid | 256 | `ExpectiAB-d4` | 30 | 19–1–10 | 65.0% | -2.97 |
| Tabula Rasa | 64 | `GreedyCapture` | 40 | 32–1–7 | 81.2% | +12.38 |
| Tabula Rasa | 64 | `StrategicHeuristic` | 40 | 13–13–14 | 48.8% | -5.35 |
| Tabula Rasa | 64 | `ExpectiAB-d2` | 50 | 10–5–35 | 25.0% | -19.46 |
| Tabula Rasa | 64 | `Gen-2 PUCT-64` | 40 | 8–6–26 | 27.5% | -25.92 |
| Tabula Rasa | 64 | `ExpectiAB-d3` | 50 | 6–2–42 | 14.0% | -36.54 |
| Tabula Rasa | 128 | `ExpectiAB-d3` | 50 | 9–3–38 | 21.0% | -34.80 |
| Tabula Rasa | 128 | `ExpectiAB-d3-V2` | 40 | 6–0–34 | 15.0% | -38.75 |
| Tabula Rasa | 256 | `ExpectiAB-d3` | 40 | 10–1–29 | 26.2% | -26.52 |
| Tabula Rasa | 256 | `ExpectiAB-d4` | 30 | 6–1–23 | 21.7% | -24.47 |
| Gen-3 | 64 | `Hybrid PUCT-64` | 50 | 19–2–29 | 40.0% | -2.98 |
| Gen-3 | 128 | `Hybrid PUCT-128` | 50 | 29–5–16 | 63.0% | +6.94 |
| Gen-3 | 64 | `ExpectiAB-d3` | 50 | 22–4–24 | 48.0% | -11.14 |
| Gen-3 | 128 | `ExpectiAB-d3` | 50 | 22–3–25 | 47.0% | -9.02 |
| Gen-3 | 128 | `ExpectiAB-d3-V2` | 40 | 23–1–16 | 58.8% | -3.48 |
| Gen-3 | 256 | `ExpectiAB-d3` | 40 | 23–0–17 | 57.5% | -4.30 |
| Gen-3 | 256 | `ExpectiAB-d4` | 40 | 23–5–12 | 63.7% | +3.20 |
| PFSP-5A | 64 | `Gen-3 PUCT-64` | 50 | 23–6–21 | 52.0% | +1.92 |
| PFSP-5A | 128 | `Gen-3 PUCT-128` | 50 | 28–2–20 | 58.0% | +4.04 |
| PFSP-5A | 64 | `ExpectiAB-d3` | 50 | 21–3–26 | 45.0% | -5.50 |
| PFSP-5A | 128 | `ExpectiAB-d3` | 50 | 29–0–21 | 58.0% | -1.94 |
| PFSP-5A | 128 | `ExpectiAB-d3-V2` | 40 | 17–3–20 | 46.2% | -7.17 |
| PFSP-5A | 256 | `ExpectiAB-d3` | 40 | 27–3–10 | 71.2% | +2.80 |
| PFSP-5A | 256 | `ExpectiAB-d4` | 40 | 29–1–10 | 73.8% | +7.00 |

- **Gen-2 and Hybrid.** Gen-2 scored 63.0% against Gen-1 at matched PUCT-64. Hybrid scored 60.0% against Gen-2 at matched PUCT-128. Hybrid won 19 of 30 games against depth-4 at PUCT-256 and averaged −2.97 points per game. Its Brown score was 90.0% (13–1–1), with a 40.0% Blue score (6–0–9).
- **Tabula Rasa.** Against `StrategicHeuristic`, 13 wins and 13 draws produced a 48.75% match score and a 32.5% outright win rate. Its 42.5% Blue score against Gen-2 came from 8–1–11 across 20 games. Its score across both colors was 27.5%.
- **Gen-3.** Against its Hybrid parent, Gen-3 scored 63.0% at matched PUCT-128 and 40.0% at matched PUCT-64. The 58.75% PUCT-128 score against depth-3 V2 came with a −3.48-point mean margin. The depth-4 matchup at PUCT-256 yielded a 63.75% match score and a +3.20-point margin.
- **PFSP-5A.** At PUCT-256 against depth-4, Stage 5A won 29 of 40 games for a 72.5% outright win rate and a 73.75% match score. Its score was 62.5% as Blue (12–1–7) and 85.0% as Brown (17–0–3). It scored 46.25% against depth-3 V2 at PUCT-128, compared with Gen-3's 58.75% on its own board set. The results show gains that depend on the opponent and search budget.
- **PFSP-5B.** The handoff and checkpoint commit `71ea331` record scores of 60.0% at PUCT-64 and 63.0% at PUCT-128 against depth-3, with a +0.42-point margin at PUCT-128. The handoff also records a 39.0% score against Stage 5A at matched PUCT-128. Its 75.0% against depth-3 V2 is an iteration-12 training check. The workspace has the Stage 5B checkpoint and these summaries, with no per-match JSON to verify counts and board sets.

---

## 8. Track 6 — Scaling to 6.55 million parameters

[Training history and final results](experiments/track6_hybrid_large_a100.json) · [Training script](scripts/run_track6_a100_large.py) · [Selected checkpoint](checkpoints/hybrid_large_a100_best.pt)

The A100 run used 1,024 PFSP-5A teacher games, a replay export capped at 220,000 positions and ten distillation epochs. The 6,549,185-parameter hybrid then trained for 18 iterations of 384 games. Of those 6,912 games, about 45% were against league opponents. The learner used 200 simulations on full-search turns and 48 on fast turns.

The composite score on the recurring validation boards rose from 40.62% at iteration 6 to 50.62% at iteration 12 and 58.02% at iteration 18. The final iteration was selected. The table below uses separate evaluation boards. Scores count a draw as half a win. Each board was played once per color.

| Opponent | Simulations | Boards | W–D–L | Score | Blue | Brown | Mean point margin |
|---|---:|---:|---:|---:|---:|---:|---:|
| PFSP5A-P64 | 64 | 25 | 21–6–23 | 48.0% | 36.0% | 60.0% | -3.70 |
| PFSP5A-P128 | 128 | 25 | 24–7–19 | 55.0% | 44.0% | 66.0% | +1.04 |
| ExpectiAB-d3 | 64 | 25 | 25–2–23 | 52.0% | 48.0% | 56.0% | -6.70 |
| ExpectiAB-d3 | 128 | 25 | 28–1–21 | 57.0% | 56.0% | 58.0% | -6.34 |
| ExpectiAB-d3-V2 | 128 | 20 | 25–4–11 | 67.5% | 57.5% | 77.5% | +2.75 |
| ExpectiAB-d3 | 256 | 25 | 36–0–14 | 72.0% | 72.0% | 72.0% | +5.46 |
| ExpectiAB-d4 | 256 | 25 | 27–1–22 | 55.0% | 56.0% | 54.0% | -8.14 |
| ExpectiAB-d4 | 512 | 20 | 27–2–11 | 70.0% | 57.5% | 82.5% | -3.65 |

Against PFSP-5A, Track 6 scored 48% at PUCT-64 and 55% at PUCT-128. The two samples provide limited evidence for an overall improvement. Blue trailed Brown in both direct tests, by 24 percentage points at PUCT-64 and 22 at PUCT-128.

Against depth-4, Track 6 scored 70% at PUCT-512 while averaging a loss of 3.65 points. A player can win more often while losing by larger margins. The 256- and 512-simulation evaluations used different boards, so the 15-point difference in match score cannot be attributed entirely to extra search. The earlier PFSP-5A depth-4 result also used different boards.

### Comparing online play with the evaluation games

[Brettspielnetz’s statistics](https://www.brettspielnetz.de/stats.php) listed 21,293 completed Halali games when checked on 18 December 2026. Its color table showed 54.1% Brown wins, 44.8% Blue wins and 1.0% draws (rounded). The site does not specify whether those percentages cover every listed game. Under [its rules](https://www.brettspielnetz.de/spielregeln/halali.php), Blue controls animals and moves first.

Pooling both players across the eight Track 6 tests gives 201 Brown wins, 156 Blue wins and 23 draws in 380 games. Brown scored 55.9% counting half a point for each draw, compared with about 54.6% online. The draw rate was 6.1% in these evaluations. The program awards a decision by points when it reaches the 350-ply safety cap. Player strength, matchmaking, adjudication and the mix of opponents can differ between these samples. Neither sample estimates the result under perfect play.

[Mindbridge’s review](https://mindbridge.org/2016/10/28/game-review-tally-ho/) and a [player comment on Angespielt](https://www.angespielt.de/kritiken/halali) describe an advantage for the hunters. A [Board & Card Games discussion](https://boardgames.stackexchange.com/questions/15322/how-exactly-is-tally-ho-imbalanced) suggests that eight ranged hunters give Brown more opportunities than Blue’s two short-range bears. The [BoardGameGeek description](https://boardgamegeek.com/boardgame/908) describes the sides as balanced. These opinions offer hypotheses, without controlling for skill or opening layout.

For model selection we compare both sides on matched boards. A model can improve Blue relative to its parent without reaching 50% against an equally capable opponent.

## 9. Track 7 — Extra Blue practice

[Training and per-board scores](experiments/track7_blue.json) · [Experiment script](scripts/run_track7_blue.py) · [Candidate weights](checkpoints/track7_blue.pt)

The candidate started from the selected Track 6 weights with a fresh optimizer and replay buffer. It trained for 2,304 additional games at a lower initial learning rate of 0.00004. Each iteration included 211 self-play games and 173 games against a frozen opponent, alternating Track 6 and PFSP-5A. Of the 173, the learner played Blue in 112. Across both kinds of games, Blue supplied 94,381 of 177,167 full-search policy targets (53.3%). Training stopped 630 games at the 320-ply cutoff.

| Entrant | Opponent | PUCT simulations | Boards | W–D–L | Score | Blue | Brown | Mean point margin |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Track 7 | Track 6 | 128 each | 100 | 90–12–98 | 48.0% | 45.0% | 51.0% | −1.55 |
| Track 6 | Depth-4 | 256 | 40 | 46–2–32 | 58.75% | 51.25% | 66.25% | −4.26 |
| Track 7 | Depth-4 | 256 | 40 | 39–3–38 | 50.63% | 45.0% | 56.25% | −8.46 |

The two depth-4 matches used identical boards in both colors. The candidate scored lower by 6.25 percentage points as Blue and 10 as Brown. Keep Track 6 as the large-model reference. These games do not establish that Blue practice hurts performance. The run also changed the learning rate, opponents and replay history. The 350-ply cutoff applied to 69 of 200 direct games and 23 and 25 of the 80 games against depth-4 respectively.

## 10. Hidden-tile sampling at equal search budgets

[Games and match summaries](experiments/chance_comparison.json) · [Comparison](scripts/run_chance_comparison.py) · [Sampler tests](tests/chance_modes.cpp)

Each alternative faced the unchanged search on the same 160 layouts, playing each side once. Both players used the frozen Track 6 checkpoint, the same search budget and no root noise. The baseline tracks the most underrepresented outcome, counting each hunter direction separately. Grouping chooses the tile type first and cycles through the four directions from a position-specific offset. Randomization varies the order of samples using a reproducible phase derived from public information. The combined method applies randomization to the grouped outcomes.

| Method | Simulations | W–D–L | Score | 95% interval | Mean point margin | Games at cap |
|---|---:|---:|---:|---:|---:|---:|
| Grouped | 64 | 143–18–159 | 47.5% | 42.7–52.5% | −0.64 | 107 |
| Randomized | 64 | 157–24–139 | 52.8% | 47.7–57.8% | +0.80 | 91 |
| Both | 64 | 155–24–141 | 52.2% | 48.4–55.9% | +0.43 | 104 |
| Grouped | 128 | 150–9–161 | 48.3% | 43.6–53.0% | −0.28 | 98 |
| Randomized | 128 | 147–22–151 | 49.4% | 44.7–54.1% | +1.08 | 99 |
| Both | 128 | 159–11–150 | 51.4% | 46.7–55.9% | +1.05 | 103 |

The percentile intervals resample paired boards 10,000 times per row. Every interval includes 50%. The six comparisons share boards and are exploratory. Keep the baseline as the default. The combined method warrants a replication on new layouts. The arena adjudicated 602 of 1,920 games by points at 350 plies.

### Blue tactics

Across the six comparisons the baseline played Blue in 960 games, with 388 wins, 57 draws and 515 losses. In Blue losses versus wins, Brown shot 1.06 versus 0.27 bears per game and chopped 6.76 versus 4.72 trees. Blue exited 0.32 versus 0.65 bears and captured 2.76 versus 4.14 humans. The corresponding cap rates were 29.5% in losses and 32.7% in wins. These counts suggest examining bear exposure and exit timing. They cannot distinguish an avoidable mistake from a difficult layout or a consequence of already losing.

## 11. How often does the move cutoff matter?

[Replay records](experiments/track6_cap_audit.json) · [Replay script](scripts/run_cap_audit.py)

The depth-4 replay used the original Track 6 boards. It recorded the score for each live game at ply 350, then continued to a terminal state under the engine rules, including a draw after 100 consecutive plies without progress. The 350-ply results reproduced both original W–D–L totals. Five of the 21 adjudicated games changed result.

| Search | W–D–L at 350 | Games at cap | Changed | Final W–D–L | Final score | Mean point margin |
|---|---:|---:|---:|---:|---:|---:|
| PUCT-256 | 27–1–22 | 15 | 3 | 29–0–21 | 58.0% | −5.80 |
| PUCT-512 | 27–2–11 | 6 | 2 | 27–1–12 | 68.75% | −3.90 |

On board 68514 the score was 14–14 at the cutoff. The game ended at ply 873 with Blue ahead 73–71. All five changed results occurred with Track 6 playing Brown. These small samples support using full games for close decisions. They provide no estimate of the theoretical limit of play.

## 12. Cross-generation tournament

[All 4,650 games summarized by matchup](experiments/grand_benchmark_gen3.json) · [Benchmark script](scripts/run_grand_benchmark_gen3.py)

Twenty entrants played a round robin with ten boards per pairing and both colors on each board. The 190 matchups produced 3,800 games. Each entrant played 380 games. Bradley–Terry ratings anchor GreedyCapture at 1500 and are relative to this field. Scores include half a point for a draw. The tournament retained the historical 350-ply cutoff for comparability.

| Rank | Entrant | Elo | Score | W–D–L | Mean point margin |
|---:|---|---:|---:|---:|---:|
| 1 | PFSP-5A P128 | 2052.8 | 64.9% | 225–43–112 | +5.40 |
| 2 | Gen-3 P128 | 2045.8 | 63.9% | 225–36–119 | +5.42 |
| 3 | Track 6 P128 | 2043.8 | 63.7% | 229–26–125 | +4.57 |
| 4 | PFSP-5B P128 | 2040.7 | 63.3% | 224–33–123 | +4.33 |
| 5 | Hybrid P128 | 2019.9 | 60.5% | 214–32–134 | +4.96 |
| 6 | Track 6 P64 | 2016.0 | 60.0% | 203–50–127 | +3.23 |
| 7 | Gen-3 P64 | 2002.4 | 58.2% | 200–42–138 | +3.36 |
| 8 | PFSP-5A P64 | 2000.4 | 57.9% | 201–38–141 | +3.91 |
| 9 | Depth-4 | 1988.8 | 56.3% | 206–16–158 | +11.81 |

PFSP-5A led by seven rating points over Gen-3. Track 6 ranked highest among the P64 entrants, although its larger network costs more per simulation. Small differences in this single tournament leave the exact ordering uncertain. Depth-4 had the largest mean point margin in the field despite ranking ninth by match results.

### Independent board sets for the selected model and an ensemble

Nine additional matches each used 25 new paired boards. PFSP-5A scored 70% against Gen-1 at P64. Its scores against depth-3 at P64, P128 and P256 were 57%, 64% and 66%. The ensemble combines Gen-2 and Track 6 equally at each inference.

| Opponent | Simulations | PFSP-5A score | Ensemble score | PFSP-5A margin | Ensemble margin |
|---|---:|---:|---:|---:|---:|
| Depth-3 | 128 | 64% | 74% | +0.62 | +2.42 |
| Depth-3 V2 | 128 | 59% | 61% | −3.10 | −4.00 |
| Depth-4 | 256 | 68% | 67% | −1.42 | +1.22 |

Each cell uses its own layouts. The ensemble’s extra inference cost and mixed results make it hard to justify as a general replacement.

### Self-play behavior

Eight P64 neural players and two classical players played 40 games each. Track 6 scored 37.5% as Blue (13–4–23). Its Brown side moved neutral birds 43.33 times per game versus 28.07 for Blue. Blue performed 92.6% of last flips in games where the board was fully revealed. Comparing the cost of revealing the final tile with waiting is a useful follow-up. The current counts describe behavior and do not establish which choice was better.

## 13. Track 8 — Training past the cutoff

[Capped history](experiments/track8_capped.json) · [Full history](experiments/track8_full.json) · [Paired evaluation](experiments/track8_eval.json)

Two runs started from Track 6 and used the same six sets of 384 starting boards, optimizer schedule and frozen opponents. Both played 519 league games on each side. Each run reset its optimizer and replay at the start. The experimental change was whether games still live at ply 320 stopped for score adjudication or continued under the game rules. The trajectories can diverge even on matching layouts.

| Training run | Games live at 320 | Stopped early | Training samples | Game generation | Weight updates |
|---|---:|---:|---:|---:|---:|
| Capped | 566 | 566 | 379,170 | 28.4 min | 2.0 min |
| Full | 569 | 0 | 485,410 | 72.2 min | 2.0 min |

In the full run 56 of 569 live games changed outcome after ply 320. A longer game also supplies more late positions. The experiment measures both effects together. The full run exceeded the 450,000-position replay capacity, so it displaced some early examples.

### Held-out games played to completion

Each direct match used the same 100 boards, both colors, PUCT-128. The depth-4 matches used 40 other boards, both colors, PUCT-256. The 95% score intervals use 10,000 bootstrap resamples of whole boards. These intervals reflect board sampling, with one training seed per condition.

| Match | W–D–L | Score | 95% interval | Blue | Brown | Mean margin |
|---|---:|---:|---:|---:|---:|---:|
| Full vs capped | 97–15–88 | 52.25% | 46.75–57.75% | 43.5% | 61.0% | +0.55 |
| Full vs Track 6 | 104–8–88 | 54.0% | 48.25–59.75% | 45.5% | 62.5% | +3.02 |
| Capped vs Track 6 | 86–18–96 | 47.5% | 41.75–53.0% | 36.5% | 58.5% | −1.49 |
| Full vs depth-4 | 47–2–31 | 60.0% | 48.75–70.63% | 58.75% | 61.25% | −0.06 |
| Capped vs depth-4 | 40–5–35 | 53.13% | 43.75–61.88% | 38.75% | 67.5% | −7.01 |
| Track 6 vs depth-4 | 46–3–31 | 59.38% | 51.25–68.13% | 40.0% | 78.75% | −4.53 |

Full training was the more promising continuation. Its mean point margin against Track 6 improved by 4.51 relative to capped training (paired 95% interval +0.38 to +8.73). Its match score improved by 6.5 percentage points (−1.5 to +14.5). The direct result remains too close to declare a clear winner. A useful next test would concentrate extra search on long games or evaluate a fixed compute budget per run.

### Efficiency on the A100

The capped run generated 2,304 games in 1,701 seconds, compared with 7,871 seconds on Track 7. Both ran 240 updates per iteration. The new path reuses exact-size CUDA graphs and pinned buffers, packs policy and value into one return transfer and refreshes frozen weights between iterations. The comparison also changes the league color mix, game trajectories and GPU load. A [repeatable search check](tests/check_search_replay.py) compares policies and values before and after a weight change. A separate 64-simulation timing sample with the tournament running reached 288, 467, 577 and 571 positions per second at batch sizes 86, 211, 422 and 844, respectively.

## 14. Can 64 simulations replace 512?

[Distillation history](experiments/track9_distill.json) · [Paired evaluation](experiments/track9_eval.json) · [Training script](scripts/run_track9_distill.py)

The teacher was Track 6 with 512 simulations. We sampled 39,932 public positions from 400 self-play games at 64 simulations and reanalyzed each with the teacher. We trained only the policy head on 35,944 positions, leaving the rest of the model frozen. The other 3,988 positions came from 40 separate games. The lowest validation cross-entropy occurred at epoch 10 (2.024 versus 2.041 initially). Top-move agreement dipped from 68.9% to 67.9%.

All three direct matches used the same 80 new boards in both colors. All three depth-4 matches used another 40 shared boards. We played to completion and resampled whole boards to estimate uncertainty.

| Entrant | Opponent | W–D–L | Score | 95% interval | Mean margin |
|---|---|---:|---:|---:|---:|
| Original P64 | Original P512 | 35–12–113 | 25.63% | 20.0–31.3% | −10.64 |
| Student P64 | Original P512 | 40–5–115 | 26.56% | 20.9–32.2% | −11.40 |
| Student P64 | Original P64 | 72–13–75 | 49.06% | 42.2–55.9% | +1.31 |
| Original P64 | Depth-4 | 46–1–33 | 58.13% | 49.4–66.9% | −3.33 |
| Original P512 | Depth-4 | 59–1–20 | 74.38% | 65.6–82.5% | +6.11 |
| Student P64 | Depth-4 | 38–4–38 | 50.0% | 40.6–59.4% | −5.89 |

Increasing search improved Track 6’s depth-4 score by 16.25 percentage points (paired 95% interval +4.38 to +27.5). Tuning the policy head improved the score against the teacher by only 0.94 points (−6.88 to +8.75). Keep the original weights for 64-simulation play. This pilot does not rule out learning a better position evaluation or adapting the entire network.

## 15. Does another six iterations improve the full-game model?

[Continuation history](experiments/track8_extended.json) · [Evaluation records](experiments/track10_eval.json) · [Continuation script](scripts/run_track10_extend.py)

We restored the weights, optimizer, random state and 450,000 replay positions from the six-iteration full-game run. Six more iterations added 2,304 games at a fixed learning rate of 0.00001. The resulting 12-iteration run generated 976,195 training samples from 4,608 games. The continuation used the same two frozen league opponents as the first six iterations.

All games ran to completion. The direct comparisons used 100 new paired boards at PUCT-128. The depth-4 comparisons used 40 other paired boards at PUCT-256. The first match finished on the A100 before Colab reclaimed it. After checking the saved files, we resumed on an L4 for the other five matches. Small hardware-dependent changes to numerical results are possible.

| Match | W–D–L | Score | 95% board bootstrap interval | Blue | Brown | Mean margin |
|---|---:|---:|---:|---:|---:|---:|
| Iteration 12 vs 6 | 111–14–75 | 59.0% | 53.0–65.0% | 43.5% | 74.5% | +2.41 |
| Iteration 12 vs Track 6 | 90–21–89 | 50.25% | 44.5–55.75% | 38.5% | 62.0% | +3.55 |
| Iteration 6 vs Track 6 | 89–18–93 | 49.0% | 43.25–55.0% | 34.0% | 64.0% | +0.55 |
| Iteration 12 vs depth-4 | 52–0–28 | 65.0% | 56.25–73.75% | 40.0% | 90.0% | −2.34 |
| Iteration 6 vs depth-4 | 51–1–28 | 64.38% | 56.88–72.5% | 60.0% | 68.75% | −3.78 |
| Track 6 vs depth-4 | 52–1–27 | 65.63% | 56.25–75.0% | 61.25% | 70.0% | −1.56 |

Iteration 12 beat its immediate predecessor. Against Track 6 the extended model scored 50.25% and gained 3.55 points per game (95% interval +0.64 to +6.54 points). Against depth-4 its match score changed by only +0.63 percentage points relative to iteration 6, with a large shift from Blue to Brown. The data support a matchup-specific gain. They do not establish an overall improvement or a theoretical ceiling.

**Recommendation.** Keep Track 6 as the large-model reference and PFSP-5A as the smaller tournament leader. Test future candidates against multiple opponents, using paired games played to completion. Prioritize improvements to Blue decision-making and the value estimate. Compare search budgets at matched latency as well as matched simulation counts.

## 16. Can a forecast of the final score margin improve decisions?

[Training](experiments/track11_training.json) · [Initial prediction test](experiments/track11_metrics.json) · [Calibration on fresh games](experiments/track11_calibration.json) · [Paired matches](experiments/track11_eval.json)

### What changed

We fine-tuned two copies of Track 6 on identical batches from the 450,000 positions retained after Track 10. Both saw 2,000 batches of 512 positions, sampled with replacement and transformed by the same board symmetries. Each position has the actual final score from the side to move. The samples come from many turns of the same games. The number of independent outcomes is much smaller than the number of positions.

The control retained the usual policy, outcome, scalar score and piece fate predictions. The second network added 136,017 parameters to forecast a probability for each integer margin from −168 to +168. All 48 tiles together are worth 168 points. The new head learns from both the probability of the exact result and errors in the cumulative probabilities across score thresholds. The training loss adds 0.25 × (negative log likelihood + CRPS / 30). The scalar head remains available in both networks.

During search, 92% of the value still comes from predicted wins minus losses. The remaining 8% uses either the usual scalar score transformed by tanh or the probability-weighted average of tanh(margin / 30) across possible margins. This keeps the same reward for a known score. It does not impose a separate penalty for falling 20 points behind. A no-progress draw can have unequal scores, so winning and finishing ahead are separate targets.

### How accurate were the forecasts?

Frozen Track 6 played itself at 64 simulations per move on 256 new boards. We sampled after moves 12–13, 60–61, 120–121 and 200–201 whenever a game was still live. The pooled figures weight the 1,805 positions equally. We separately sampled 234 positions immediately after the final reveal. Intervals use 10,000 paired resamples of entire games.

| Forecast | Mean absolute error in points | CRPS | Log loss | Brier score for deficit ≥20 | Coverage of 90% interval |
|---|---:|---:|---:|---:|---:|
| Original Track 6 scalar | 16.04 | — | — | — | — |
| Fine-tuned scalar control | 16.22 | — | — | — | — |
| New network's scalar | 16.44 | — | — | — | — |
| New margin distribution | 16.47 | 12.24 | 5.92 | 0.1343 | 78.1% |
| Control plus its training error distribution | 16.22 | 11.94 | 4.55 | 0.1320 | 79.7% |
| Same training histogram in every position | 22.93 | 16.67 | 4.89 | 0.1914 | 95.3% |

Lower errors are better. CRPS measures how far the predicted cumulative distribution is from the observed result. Log loss penalizes assigning very little probability to the exact result. The Brier score measures squared probability error for the specified event. The two histogram comparisons use 16,384 random training positions. The control comparison adds the same smoothed distribution of training errors to each scalar prediction.

The raw head was too confident. Its CRPS exceeded the control with training errors by 0.30 points (95% interval +0.01 to +0.61). Its average forecast of a deficit of at least 20 was 26.7%, close to the observed 25.5%, yet its Brier score showed no clear advantage (difference +0.0023, interval −0.0035 to +0.0081). The event occurred in 35.2% of Blue positions and 15.7% of Brown positions.

The new head did better than the control with training errors early (CRPS 14.37 vs 15.25 at move 12) and at the last reveal (4.15 vs 4.62). At move 200 its 90% interval covered only 66.2% of outcomes. Later samples include only games that lasted that long.

### Recalibration on independent boards

After seeing the overconfidence, we used those first 256 boards to fit a correction. For each of four counts of hidden tiles (0, 1–9, 10–29, 30–48), we fitted a temperature for each forecast by log loss. We also fitted the weight of the two adjusted forecasts in a mixture by minimizing CRPS. The learned distribution contributed 21–46% depending on the number of hidden tiles. We froze these settings before scoring another 256 independent Track 6 games. The new set provided 1,776 fixed-ply positions and 237 last reveals.

| Forecast on second set | CRPS | Log loss | Brier score for deficit ≥20 | Coverage of 90% interval | Mean width in points |
|---|---:|---:|---:|---:|---:|
| Raw margin head | 12.110 | 5.769 | 0.1297 | 80.1% | 57.8 |
| Adjusted margin head | 12.000 | 4.708 | 0.1310 | 95.8% | 95.3 |
| Control plus training errors | 11.977 | 4.549 | 0.1361 | 78.4% | 50.1 |
| Adjusted control plus training errors | 11.576 | 4.439 | 0.1309 | 93.2% | 73.5 |
| Mixture | 11.490 | 4.449 | 0.1286 | 95.8% | 82.2 |

The mixture reduced CRPS by 0.086 relative to the adjusted control (paired 95% interval 0.020–0.154) and reduced Brier error by 0.0023 (0.0008–0.0040). The improvement was small and came with wider intervals. The mixture forecast a 29.8% average chance of finishing at least 20 behind, above the 25.0% observed. The adjusted control had slightly better log loss. The raw head already did well at the final reveal (CRPS 3.725 vs 3.733 for the mixture). The mixture needs two network evaluations and was tested for forecasts only. All intervals are exploratory and unadjusted for multiple comparisons.

### Did it win more games?

All four neural players searched 64 simulations per move on the same 100 boards, playing both colors to a natural finish. Three of them also played at 128 simulations against depth-4 on another 50 paired boards. All 1,500 games ran on the L4. Draws count for half a point. Intervals resample paired boards. “Distribution” and “Scalar” use the very same new checkpoint with different search utilities. “Control” trained without the new head. Track 6 is the unchanged parent.

| Match | W–D–L | Score | 95% interval | Blue | Brown | Mean margin | Losses by ≥20 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Distribution vs Scalar | 86–26–88 | 49.5% | 45.25–53.75% | 35% | 64% | +1.56 | 35 |
| Distribution vs Control | 87–32–81 | 51.5% | 46–57.25% | 45% | 58% | −0.09 | 49 |
| Distribution vs Track 6 | 86–27–87 | 49.75% | 44.25–55.25% | 38% | 61.5% | +0.22 | 39 |
| Scalar vs Control | 84–27–89 | 48.75% | 42.49–55.25% | 43% | 54.5% | −1.77 | 50 |
| Scalar vs Track 6 | 85–23–92 | 48.25% | 42.75–54% | 38% | 58.5% | −0.77 | 39 |
| Control vs Track 6 | 82–19–99 | 45.75% | 39.75–51.75% | 37% | 54.5% | −0.61 | 37 |
| Distribution vs depth-4 | 61–5–34 | 63.5% | 56–71.5% | 52% | 75% | −1.83 | 24 |
| Scalar vs depth-4 | 55–5–40 | 57.5% | 48.5–66% | 52% | 63% | −3.29 | 22 |
| Control vs depth-4 | 51–2–47 | 52% | 42.5–61.5% | 42% | 62% | −7.25 | 29 |

Changing only the search utility shifted match score by +1.5 percentage points against Track 6 (paired 95% interval −3.75 to +6.75), +2.75 against Control (−3 to +8.25) and +6 against depth-4 (−0.5 to +12.5). Against depth-4, Distribution beat Control’s score by 11.5 percentage points (+0.5 to +22.5), an exploratory result specific to that opponent. The difference between the two search modes against depth-4 was entirely on Brown.

In their direct match Distribution lost by 20 or more 35 times and Scalar 45 times. Across the 500 games each played against the same three opponents, those counts were 112 and 111. There is no consistent evidence for fewer large defeats. These are counts of actual defeats, excluding no-progress draws.

**Decision.** Keep Track 6 as the large-model reference. The mixture can help analyze how uncertain a position is. The raw distribution gave no clear advantage in equal-budget play. A follow-up should test a cheaper estimate of uncertainty from a single network and measure Blue separately on unfamiliar opponents.

### Reproducing the study

Run the following on a configured Colab GPU with the C++ libraries built and the local Track 10 restart file restored. Training and scoring use the retained replay and require that file. The paired evaluation resumes from its JSON if the inputs match.

```bash
python3 -m pytest -q tests/test_score_distribution.py
python3 scripts/score_holdout.py
python3 scripts/run_track11_score.py
python3 scripts/score_metrics.py
python3 scripts/score_holdout.py --confirm
python3 scripts/calibrate_track11.py
python3 scripts/eval_track11_score.py
```

With the two frozen checkpoints loaded in evaluation mode, `models.networks.margin_forecast(distribution(obs)["margin_logits"])` returns the raw mean, 10th and 90th percentiles, probability of a deficit of at least 20 and all 337 probabilities. For the mixture, pass the parsed calibration JSON to `models.score_forecast.mixed_forecast(obs, distribution, control, calibration)`. It includes the fitted training error distribution so this analysis needs no replay. Both APIs take the perspective of the player to move.

## 17. Which search disagreements cost games?

[First screen and retest](experiments/track12_summary.json) · [Independent repeat](experiments/track12_replication/track12_summary.json) · [Combined estimates and final checks](experiments/track12_evidence.json) · [Final paired games](experiments/track12_verify.json)

Track 9 already established that Track 6 playing at 512 simulations per move beat the same network at 64 simulations, scoring 74.4% on 80 paired boards. Its student learned to imitate the deeper search's visit counts without a clear gain in play. Track 12 asks a narrower question. If we change a **single decision** and then play both continuations with the same P64 policy, how often does the result improve?

### Experimental design

Two sets of 256 new boards were played to completion with frozen Track 6 on an L4. We took up to two uniformly sampled non-forced decisions per side, phase and game. Phases correspond to 30–48, 10–29, 1–9 or zero hidden tiles. This deliberately samples different stages of play. A long game cannot fill the dataset with repeated late moves.

The compiled search recorded its most visited move after 32, 64, 128, 256, 512 and 1,024 simulations of the same tree. A separate 64-simulation run on the first batch of each set checked the snapshot method. P64 reproduced the actual played action at 7,788 of 7,799 positions. Changes in batch size can affect close choices in half precision. Four screened positions differed from the action in the source game. The comparisons use the new P64 and P512 choices from the common tree.

| Sample | First 256 games | Next 256 games |
|---|---:|---:|
| Positions | 3,898 | 3,901 |
| P64 and P512 chose different actions | 791 | 796 |
| Disagreements tested | 321 | 319 |
| Paired layouts in the screen | 1,966 | 1,964 |
| Decisions selected for independent confirmation | 32 | 32 |
| Paired layouts in confirmation | 1,024 | 1,024 |

For each side we randomly drew 40 disagreements in each phase with tiles still hidden. We also included every sampled disagreement after the final reveal. Starting with public information only, we shuffled the remaining tile counts and sampled hunter orientations uniformly. Both choices faced the same hidden board. Both players used noise-free P64 and saw only public positions on all subsequent turns. We sampled eight layouts per decision, or one when the public state determined the entire layout. No move limit decided the winner.

Each pair measures the change in the original mover's result. Match score gives a win one point and a draw half a point. Outright wins and final material margin are separate measures. We averaged layout differences per decision, then weighted each sampled decision equally. The 95% intervals resample whole source games, preserving related positions. Subgroup comparisons are exploratory. The estimates concern disputed moves under this continuation policy. They cannot detect mistakes that both searches make or establish optimal play.

### Why independent retesting matters

We selected up to one decision per game with a positive screening result and at least ten hidden tiles. We ranked these by apparent score gain, then by margin. This favors unusually lucky outcomes, so each selected move faced 32 new paired layouts. The second set of 256 games repeated the same procedure with new seeds.

| Estimated gain in match score, percentage points | First set | Second set |
|---|---:|---:|
| All tested disagreements | +3.37 | +2.68 |
| Top 32 on their original screen | +27.93 | +29.30 |
| Same 32 on fresh layouts | +8.06 | +6.15 |
| Opening subset of those 32 on fresh layouts | −0.22 | −0.20 |
| Middle subset of those 32 on fresh layouts | +14.50 | +12.50 |

The initial ranking exaggerated the size of the advantage in both sets. The middle-game candidates retained a sizable benefit on fresh layouts. The opening candidates did not. The 1–9 tile phase and fully revealed phase were outside this particular retest. They were sampled independently on the second set of source boards.

### Where does more search help?

Across the 640 sampled disagreements, the P512 alternative improved the average match score by 3.03 percentage points (95% interval +1.44 to +4.64). The outright win rate rose by 3.71 points and the mean material margin rose by 0.67 game points. These are single-decision effects with P64 play afterwards. They cannot be added up across moves to predict a match result.

| Phase | Positions | Paired layouts | Change in match score | 95% interval |
|---|---:|---:|---:|---:|
| Opening, 30–48 hidden | 160 | 1,280 | −1.05 pp | −4.13 to +1.94 |
| Middle, 10–29 hidden | 160 | 1,280 | +3.12 pp | +0.04 to +6.09 |
| Late, 1–9 hidden | 160 | 1,210 | +5.98 pp | +2.71 to +9.43 |
| Fully revealed | 160 | 160 | +4.06 pp | +1.55 to +7.01 |

The first sample suggested a larger late benefit than in the opening. The contrast was +9.06 percentage points (interval +2.98 to +15.15). On the second sample the difference was +5.00 (−1.39 to +11.40). The direction repeated, with considerable uncertainty about its size. Once fully revealed, only nine of the 160 disagreements changed the win, draw or loss outcome under the continuation policy.

- **Side.** Blue gained 1.97 percentage points across 339 disagreements (−0.19 to +4.27) and Brown gained 4.22 across 301 (+2.17 to +6.37). These data do not establish that the sides benefit differently.
- **Type of move.** Switching from one flip to another showed little benefit across 120 cases (−1.35 points, −4.75 to +2.07). Replacing a capture with a quiet move gained 9.66 points in 22 cases (+3.12 to +17.05). Delaying an exit for a move gained 21.88 in 16 cases (+5.56 to +43.33). These small subgroups suggest tactics to examine. They do not justify a general rule against captures or exits.
- **Search stability.** In 485 screened disagreements, P1024 kept the P512 choice. The mean gain for those was +3.93 points. There were 55 reversions to P64 and 100 other choices. This is correlated evidence from the same tree. Agreement with a larger search is an imperfect training label.
- **Independent confirmation.** The 64 shortlisted moves gained 7.10 points on 2,048 new paired layouts (+3.20 to +11.11). The 34 middle-game cases gained 13.56 (+7.54 to +19.85). The 30 opening cases gained −0.21 (−3.75 to +3.12). That difference concerns the shortlist, which was deliberately selected for strong initial results.

### Examples worth keeping

We ranked the retested cases by 32-layout score gain, then by margin gain and position ID. The top four from each cohort received another 128 fresh paired layouts apiece. All eight had positive point estimates. Two retained positive lower bounds with conservative simultaneous 95% Hoeffding intervals across all eight. Both involve a neutral duck. This is a reason to test neutral-piece tactics more broadly. Eight deliberately selected examples cannot measure their frequency. Coordinates below use columns A–G from left to right and rows 1–7 from top to bottom.

| Cohort and position | Change from P64 to P512 | Better / worse / unchanged | Match score gain | Simultaneous 95% interval |
|---|---|---:|---:|---:|
| First 1139, Brown | Move the duck D6–F6 instead of D6–D7 | 98 / 1 / 29 | +60.94 pp | +30.92 to +90.96 |
| Repeat 1511, Brown | Move the duck E3–E2 instead of chopping a tree | 64 / 9 / 55 | +39.45 pp | +9.43 to +69.47 |
| First 1586, Blue | Move the bear E4–E5 instead of taking a lumberjack | 57 / 21 / 50 | +22.27 pp | −7.76 to +52.29 |

In 1139 Brown was 20 points behind. The alternative exposed the duck to immediate capture and increased match score from 1.17% to 62.11%. In 1511 the 1,024-simulation search chose a third move. In 1586 the apparent advantage on 32 layouts was +43.75 points and fell to +22.27 on 128 new ones. The comparison identifies a difference under a specific continuation policy. It does not isolate a unique tactical explanation or prove the best move against every opponent.

### Decision and reproduction

Keep Track 6 as the reference. Reserve the [first review cases](experiments/track12_review.json) and [repeat cases](experiments/track12_replication/track12_review.json) as regression tests. The strongest training candidates are **new** middle and late positions with outcome-sensitive choices, including quiet moves, neutral birds and delayed exits. Generate independent labels with paired rollouts and keep the original boards out of future training. Compare a whole-network fine-tune against random positions matched for phase, side and compute. Track 9 changed only the policy head. These results leave open whether the main limitation is policy, value estimation, search, or their interaction.

Before expensive retraining, compare phase-dependent search against fixed search with equal total inference budgets. The six search snapshots here measured choice agreement. A direct tournament across budgets on color-swapped boards would measure playing strength and diminishing returns. No weights changed during this study.

On a configured Colab L4 with the three C++ libraries compiled, run the following in order. The smoke run uses separate files. The first two full runs restore saved inputs and completed stages, and resume unfinished paired tests from their last saved complete pairs. Resumption can change batch shape and therefore close FP16 decisions. The two full collections and their raw public state bytes remain on the experiment machine. Recollect them on a new machine using the same seeds or restore them alongside the matching result files. Preexisting results require matching input hashes.

```bash
python3 scripts/run_track12.py --smoke
python3 scripts/run_track12.py
python3 scripts/run_track12.py --replicate
python3 scripts/verify_track12.py
```

The public snapshots in the review files can be opened via `scripts.track12_states.unpack(case["public_state"])` with the matching engine ABI. The scripts reject private layouts. The study used 7,002 paired continuations, or 14,004 games after the initial decisions, in addition to the 512 source games. Local and remote hashes matched for 23 code and result files before shutdown.

## 18. How should we spend the search budget?

[Paired games](experiments/track13_eval.json) · [Search snapshots](experiments/track13/track12_search.json) · [Initial screen](experiments/track13_screen.json) · [Independent labels](experiments/track13_labels.json)

Track 13 let frozen Track 6 bank unused opening simulations for later decisions, with a cumulative limit of 64 simulations per move for each player. On 80 boards played from both sides the adaptive policy scored 74 wins, 15 draws and 71 losses against fixed P64. Its score was 50.94% (paired 95% interval 44.38–57.50%). It averaged 63.69 simulations per move. The result gives little reason to change the default. Only the adaptive comparison in the larger match plan ran.

Separately, 256 new games supplied 3,892 positions. We screened 373 middle and late decisions with eight pairs of continuations per decision. The targeted and control groups each selected 128 decisions, with 46 in common. Sixteen fresh paired continuations per distinct decision supplied 3,360 additional pairs. We saved these labels for the targeted training comparison. They did not train Track 15.

## 19. Do explicit reveal odds help a frozen network?

[Forecast results and individual choices](experiments/track14_forecasts.json)

Every hidden square has the same distribution of tile identities given public counts. The consequences of each identity depend on the square. Track 14 fit small prediction heads on frozen Track 6 features to evaluate those consequences. It used 59,048 candidate flips at 2,936 positions and three training seeds. The computed probabilities matched the engine exactly.

On 284 disputed choices from 220 held-out games the estimated change in score compared with a head given counts was −0.11 percentage points for explicit probabilities and +0.18 points for a head weighting conditional forecasts. Both intervals included zero. This test estimated the effect of choosing between two actions using paired continuations. The full-game head comparison remains open.

## 20. Can a fully trainable network with reveal odds beat Track 6?

[Training curve](experiments/track15_training.json) · [Teacher match](experiments/track15_gate.json) · [First self-play rounds](experiments/track15_selfplay.json) · [Extension](experiments/track15_extended.json) · [Fresh evaluation](experiments/track15_extended_eval.json)

**Both candidates beat Track 6 in separate matches.** Each match used 80 previously unused boards with colors swapped, natural game endings and equal searches per move. Scores count a draw as half a win. The intervals resample paired boards. The matches used different boards and different budgets.

| Candidate against Track 6 | Simulations each | W–D–L | Score | 95% interval | Blue score | Brown score | Mean margin |
|---|---:|---:|---:|---:|---:|---:|---:|
| Distilled, epoch 8 | 512 | 94–2–64 | 59.38% | 51.88–66.25% | 45.00% | 73.75% | +3.59 |
| After 12 self-play rounds | 128 | 94–3–63 | 59.69% | 52.19–66.88% | 56.25% | 63.13% | +4.16 |

**Distillation.** We copied Track 6 and expanded its first convolution from 36 to 46 inputs. The ten new weights per input location started at zero. The new planes encode reveal probabilities derived from the remaining public counts, including four hunter orientations. No private board is needed. The engine check on 3,892 public states had zero maximum absolute error.

All 6,565,025 parameters were trainable. We used Track 9's P512 visits for 35,944 training positions and 3,988 validation positions split by game. Each teacher batch was paired with an equal number of samples from Track 10's 450,000-position replay. The loss combined teacher policy cross-entropy with half the usual replay loss across policy, outcome, value, score and tile fate. Ten epochs took 1,880 updates. Epoch 8 minimized validation cross-entropy (2.0266 versus 2.0405 initially). Top-move agreement fell from 68.86% to 67.33%. The game result illustrates why move agreement alone is an unreliable selection criterion.

**Self-play.** We required the lower bound of the paired 95% score interval to exceed 50% against the teacher at P512. The distilled checkpoint passed. Four rounds of 192 completed games used 128 simulations for full searches and 32 for fast searches, with 128 updates per round. The two-hour extension started from those weights with a fresh optimizer and replay buffer. Eight more rounds used 512 and 64 simulations respectively, with 160 updates per round. Both phases used full searches on about 45% of turns and trained policy only on full searches. The total was 2,304 games and 1,792 self-play updates. The final match budget was selected by remaining time before results were observed.

**What remains uncertain.** Full-network training, replay and odds changed together. A paired counts-only training control is needed to attribute the gains to explicit odds. A direct match between the distilled and final checkpoints on fresh paired boards at identical search budgets is needed to estimate the benefit of self-play. Check another opponent before promotion. The score margins and color splits describe these matchups only.

### Reproduction and restart

Use the updated C++ search library and the original Track 6 and PFSP-5A reference files. Restore the local Track 9 teacher archive, Track 10 replay checkpoint and Track 13 position collection to the paths in the training report and scripts. Run in a separate working copy to preserve earlier outputs.

- `python3 scripts/train_track15.py` runs distillation, the teacher test and conditional self-play. The smoke mode uses temporary outputs in `logs/`.
- `python3 scripts/extend_track15.py --until UNIX_TIMESTAMP` reads the passed gate and completed initial self-play, restores a matching extension checkpoint if present and schedules rounds according to time left. Use a fresh evaluation path for any new candidate after a completed match.
- `scripts/collect_track15.py` is an optional fresh teacher data collector. Only its smoke test ran. After the gate passed we devoted the extension to deeper self-play.

## 21. Does the Track 15 gain carry over to other opponents?

[Tournament records and paired estimates](experiments/track16_eval.json) · [Evaluation script](scripts/eval_track16.py)

The self-play model scored **57.97%** against two outside opponents, compared with **52.50%** for Track 6. The primary comparison was the equally weighted difference against PFSP-5A and depth-4, defined before the tournament. The improvement was **5.47 percentage points** (paired 95% interval +0.70 to +10.16). Most of the improvement came against PFSP-5A. These two opponents represent specific playing styles, so the estimate does not describe the entire field.

| Player | Against PFSP-5A | Against depth-4 | Equal-weight mean | Difference from Track 6, 95% interval |
|---|---:|---:|---:|---:|
| Track 6 | 47.03% | 57.97% | 52.50% | Reference |
| Distilled, epoch 8 | 48.59% | 61.88% | 55.23% | +2.73 pp [−1.33, +6.88] |
| After self-play | 56.41% | 59.53% | 57.97% | +5.47 pp [+0.70, +10.16] |

Compared with Track 6, the self-play model gained 9.38 points against PFSP-5A [+3.28, +15.47] and 1.56 points against depth-4 [−5.16, +7.97]. Its score against the two opponents averaged 47.03% as Blue and 68.91% as Brown, gains of 5.00 and 5.94 points over Track 6 respectively. Color strength depends on the rules and opponent. These splits alone cannot establish a learning deficiency.

| Head-to-head, first player's perspective | W–D–L | Score | Paired 95% interval |
|---|---:|---:|---:|
| Self-play vs distilled | 154–15–151 | 50.47% | 45.94–55.00% |
| Self-play vs Track 6 | 167–18–135 | 55.00% | 50.63–59.38% |
| Distilled vs Track 6 | 157–19–144 | 52.03% | 47.50–56.56% |

**How much did self-play add?** Against the outside opponents the improvement over the distilled checkpoint was 2.73 points [−1.41, +6.72]. Its direct match was also inconclusive. The self-play checkpoint is the leading candidate for further evaluation. Keep the distilled checkpoint and Track 6 for comparison.

**Design.** The nine matches reused the same 160 fresh board seeds starting at 16,100,001. Both colors were played on each board in each match, yielding 2,880 completed games. All neural models used 128 PUCT simulations per move. The classical player used depth-4 expectiminimax with alpha-beta pruning and its default five root flip candidates. Its tie-breaking seed was keyed to the board, side and ply so unrelated games finishing could not affect it. This compares equal neural search counts. Latency can differ.

Wins count one point and draws half. Intervals use 10,000 bootstrap resamples of whole boards. We formed all contrasts within each board, preserving both colors and shared opponents. Individual intervals are pointwise. Treat the secondary comparisons as exploratory. The results are conditional on these checkpoints and do not measure variation across training runs.

**Next experiment.** Repeat the full-network training with ten additional inputs containing the original seven normalized counts padded with three zeros. Match the optimizer, initialization, replay batches, teacher examples, seeds and checkpoint selection to the odds version. Evaluate both before self-play on fresh paired boards. This would isolate the effect of replacing counts with explicit probabilities while holding model size fixed. If a further feature test is warranted, evaluate per-square chances of immediate capture after a flip. These can differ across squares even when tile identity probabilities are identical.

Run `python3 scripts/eval_track16.py --smoke` to exercise all pairings on a small budget and `python3 scripts/eval_track16.py` for the tournament. Restore the four checkpoint files specified by the script. Existing results resume only with matching settings and weights. Move the result to a separate path before a new independent run and choose a new board range.

## 22. Track 17. Can tactical maps and action values improve the Track 15 model?

[Matched training](experiments/track17_training.json) · [Paired tournament](experiments/track17_eval.json) · [Map implementation](halali/track17_features.cpp) · [Independent transition checks](tests/check_track17.py)

**Keep Track 15 extended as the incumbent.** The primary combination scored exactly 50% against the matched control. The action-value predictions improved on held-out positions. There is no clear playing-strength improvement from the four interventions at 64 simulations per move. The largest model added 29,117 parameters (0.44%) and took about 6% longer per evaluator batch at 128 inputs. This is weak motivation to increase the backbone solely to accommodate the extra features. The study did not compare different backbone sizes.

### Test design

The incumbent generated 512 fresh, naturally completed games using P64 with exploration. A reservoir retained 64 distinct non-forced public states per game after the first six plies. We ran noise-free P512 on all 32,768 positions. Each visited action received its mean backed-up utility for the mover. Search combines the win-minus-loss value with a small score adjustment. These targets are estimates from the incumbent's search and can inherit its errors.

The split was 384 training games, 64 tuning games and 64 test games. Seven full-network runs used the same starting weights, data order and eight-way board augmentations, with 768 updates each. We chose the lowest tuning policy cross-entropy from epochs 4–8 so that the delayed weighting intervention was active in eligible checkpoints. There was one training seed per method. New game results include sampling uncertainty over boards, not training seeds.

The map implementation passed 192 state checks against individual engine transitions. They covered 2,987 moves and 23,613 possible reveals including hunter orientations and a game-ending reveal. The greatest absolute map error was below 0.00000003. All eight rotations and reflections agreed. Sampling two private deals per position left the public observations and maps unchanged.

### Prediction and inference cost

| Variant | Parameters | Policy cross-entropy | Action MSE | Batch of 128, ms | P64 vs control | P64 vs incumbent |
|---|---:|---:|---:|---:|---:|---:|
| Incumbent | 6,565,025 | 1.88483 | 0.02679 | 4.82 | — | — |
| Ordinary retraining | 6,565,025 | 1.86992 | 0.02026 | 4.85 | — | 48.44% |
| Mobility and threats | 6,576,113 | 1.86985 | 0.02023 | 5.01 | 48.24% | 49.02% |
| Action value | 6,578,302 | 1.86979 | 0.01962 | 4.94 | 49.61% | 50.00% |
| Flip risk | 6,569,777 | 1.86991 | 0.02026 | 4.99 | 51.37% | 50.78% |
| All three | 6,594,142 | 1.86972 | 0.01959 | 5.15 | 50.00% | 50.78% |
| Predicted-error weighting | 6,565,025 | 1.87042 | 0.02038 | 4.86 | 45.51% | — |
| Delayed successor comparison | 6,565,025 | 1.87031 | 0.02033 | 4.86 | 48.83% | — |

The seven tactical planes count mobility from each square, accessibility of destinations and legal captures for each side, plus safe moves for the mover. Three risk planes integrate the exact public flip distribution to measure immediate capture of the newly revealed tile, its exposed points and threats from a newly revealed opponent piece. Immediate availability is distinct from the opponent's choice to take the capture.

The additional head learns utility differences between each move and the state's baseline, with a bounded adjustment to policy logits. Action mean squared error (MSE) weights visited actions by square root of visit count within each position. The fallback predicts the same state value for each move. Only visited actions were supervised. The combined arm reduced action MSE by about 3.3% relative to control. Its 95% interval for the absolute change was −0.00116 to −0.00019. Timing is median search evaluator wall time after warm-up, including maps, graph padding and transfers. It excludes the remaining tree operations.

### How informative is the network's confidence?

On 4,096 test positions, deeper search changed the network's choice only 10 times in 342 cases with a top legal probability of at least 75%. This measures agreement with the same model searching deeper. It does not measure optimality. For estimating the absolute difference between the network's position utility and P512, policy statistics alone reduced mean squared error from 0.01570 to 0.01548. Outcome statistics reduced it to 0.01266. Combining both achieved 0.01262. Strong move preferences can coexist with uncertainty about who will win.

The first weighting test used four folds of training games to predict the incumbent's absolute evaluation error. Training weights ranged from 0.75 to 1.25. It scored 45.51% [41.41, 49.61] against the control. Treat this exploratory result cautiously given the number of comparisons.

The second test used the same network to evaluate its two leading moves after epochs 3 and 6. Flips were averaged over all possible reveals. We emphasized strong reversals and close policy choices with a large successor value gap. We reduced the weight of close choices between similar positions, keeping the deeper search targets unchanged. It scored 48.83% [44.34, 53.52]. On the reserved games, the mean absolute difference in half-scaled P512 utility between the two moves was 0.0103 for 1,708 apparent near-ties and 0.0542 for 150 close choices with separated successor ratings. Deeper search preferred the policy runner-up in 68.6% of 118 strong reversals. The signal was informative even though emphasizing it failed to establish stronger play.

### Dynamic search and uncertainty

The tournament used 128 new boards played from both sides in each of 13 matchups (3,328 games). The four direct feature comparisons used P64 for both players. Bonferroni-adjusted intervals for these four scores were 44.53–55.47% for the combination, 43.75–52.54% for mobility, 44.53–54.69% for action value and 47.66–55.08% for risk. All include 50%. Other intervals in this section are pointwise 95% bootstrap intervals over whole boards.

Among the 4,096 reserved positions, P512 retained the P32 choice in 94.32% of clear cases (lead of at least 16 visits) and 61.28% of close cases (lead of at most four). Of the close cases, P64 agreed with P512 in 68.99%. These are checkpoints in a shared tree, so the results measure stability and do not independently certify a move.

Two extra trials used the unmodified Track 15 network on both sides. A lead of at least 50 percentage points stopped search at P32. A gap of at most 12.5 points allowed P128 if the player had saved enough simulations earlier. Other decisions received P64. The cumulative limit was 64 per own move in every game.

| Signal | Actual simulations per move | Score vs fixed P64 | 95% interval |
|---|---:|---:|---:|
| P32 visit gap | 63.16 | 53.52% | 48.83–58.20% |
| Initial legal policy gap | 63.47 | 51.17% | 47.46–54.88% |

The visit-based rule warrants replication. Neither result is conclusive. Equal simulation allowances do not imply equal latency, particularly when only a few trees continue in a batch.

### Reproduction

Restore the Track 15 extended checkpoint and build the usual three C++ libraries. Also build the map library. Use a separate working copy to preserve a completed run. The scripts support `--smoke` with temporary outputs in `logs/`. The checkpoints use `models.track17.load_candidate` and the search evaluator `MapReplay` to append maps before upload.

```bash
g++ -O3 -std=c++17 -fopenmp -shared -fPIC halali/track17_features.cpp -o halali/libtrack17_features.so
python3 tests/check_track17.py
python3 scripts/collect_track17.py
python3 scripts/train_track17.py
python3 scripts/eval_track17.py
```

The L4 run consumed 5.56 CU. All 18 code, target, weight and result files verified against local SHA-256 checks before release.
