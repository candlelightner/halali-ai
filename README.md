# Halali AI — Multi-Paradigm Reinforcement Learning & Search Research

An exact 1:1 headless implementation of the board game **Halali** (*Tally Ho!* / *De beer is los!*, following the official [Brettspielnetz.de rules](https://www.brettspielnetz.de/spielregeln/halali.php)) paired with a fast C++17 core, batched GPU Chance-Node MCTS engine, and a comprehensive experimental study comparing classical search, model-free RL, supervised search distillation, Chance-Node AlphaZero, Gumbel AlphaZero, and neural architecture designs.

## Choosing a checkpoint

In the [20-player tournament](experiments/grand_benchmark_gen3.json), [PFSP-5A](checkpoints/pfsp_league_s5a_best.pt) led at 128 simulations with a 64.9% match score. [Track 6](checkpoints/hybrid_large_a100_best.pt) led the 64-simulation field with 60.0%. Each entrant played 380 games. Draws count as half a win. The top three finished within nine rating points.

See [the report](EXPERIMENT_REPORT.md) for paired-board comparisons, color splits and the impact of the 350-ply evaluation cutoff. The [Blue-focused candidate](checkpoints/track7_blue.pt) scored 48% in direct play against Track 6, so we retained the parent.

## Latest paired tests

[Track 12](experiments/track12_evidence.json) tested 640 disputed decisions from 512 games. Playing the deeper search's move once improved match score by 3.03 percentage points on average. In two independent samples, shortlisted middle-game moves retained an advantage on fresh hidden boards while opening moves did not. Section 17 of the [report](EXPERIMENT_REPORT.md) gives examples and limitations.

[Track 11](experiments/track11_eval.json) predicts a distribution over final margins. It scored 49.75% against Track 6 at the same search budget. [Combining forecasts](experiments/track11_calibration.json) improved prediction accuracy slightly on 256 new boards. Large losses remained just as frequent against shared opponents. See section 16 of the [report](EXPERIMENT_REPORT.md) for all 1,500 games, calibration results and reproduction commands.

[Deeper search](experiments/track9_eval.json) improved Track 6 against depth-4 from 58.1% to 74.4% on the same 40 paired boards when increasing the budget from 64 to 512 simulations. The [full-game continuation](experiments/track10_eval.json) scored 59% against its immediate predecessor but 50.25% against Track 6. The original Track 6 remains the large-model reference. Sections 13–15 of the report describe the training, validation and uncertainty.

## Original experiments
- **Exact 1:1 Brettspielnetz Halali Engine**: Pure Python reference (`halali/engine.py`) + `-O3` C++17 core (`halali/fast_halali.cpp`, **13,495 rollouts/s**, 550+ random games verified bit-for-bit identical) + exact **D4 dihedral symmetry** (8× equivariance over board, Hunter rifle orientations, and 1,421-action policy planes).
- **Exact Chance-Node MCTS in C++17** (`halali/fast_mcts.cpp` + `agents/fast_neural_mcts.py`): Exploits Halali's structure as a *Stochastic Perfect-Information Game* via explicit low-discrepancy proportional-deficit Chance Nodes over exact remaining unrevealed tile posteriors (outperforming root-determinized ISMCTS by **+11.3% WR / +13.0 pts/game** at matched 64 simulations).
- **Generation 1 (`checkpoints/halali_champion.pt`)**: `HalaliSEResNet` (8 KataGo Global-Pooling SE blocks × 128 ch, 2.65M params, WDL + score-margin heads) fine-tuned via Chance-Node AlphaZero (PUCT-80 + Playout Cap Randomization):
  - **85.0% WR (+18.28 pts)** vs its own supervised initialization (`Sup-SEResNet-Med`) at matched 64 sims
  - **66.7% WR (+8.07 pts)** vs C++ `ExpectiAB-d2` (66.3% WR / +8.55 pts even at 64 sims; 63.8% WR at just 32 Gumbel sims)
  - **54.2% WR (13W–0D–11L)** vs C++ `ExpectiAB-d3` (depth-3 Expecti-AlphaBeta) using only 256 neural MCTS simulations
  - **47.5% WR** vs `ExpectiAB-d2` with **zero tree search** (raw policy + 8× D4 Test-Time Augmentation)
- **Rich Emergent Strategies Discovered**: Autonomous Bear exit-staging (`dist = 1.07` Manhattan steps from forest exits at endphase trigger vs `1.58` for `ExpectiAB-d3`), late-game tree harvesting / early tree shielding (2× more trees chopped late vs early), neutral bird capture-denial, risk-aware flip timing when trailing vs leading, and near-50/50 Blue/Brown parity (`48.7%` Blue WR vs `33.0%` under `ExpectiAB-d2`).

See [`EXPERIMENT_REPORT.md`](EXPERIMENT_REPORT.md) for the complete research writeup, tables, ablations, and annotated tactical game positions.

## Repository Layout
```
halali-ai/
├── halali/
│   ├── constants.py          # Board, tile, action (29x7x7=1421), obs (36x7x7), D4 tables
│   ├── engine.py             # Pure Python 1:1 Brettspielnetz rules & belief-state API
│   ├── fast_halali.cpp       # C++17 fast game core & obs encoder (libfast_halali.so)
│   ├── fast_engine.py        # ctypes wrapper (100% parity with engine.py)
│   ├── fast_search.cpp       # C++17 Expecti-AlphaBeta, ChanceMCTS, DeterminizedMCTS
│   └── fast_mcts.cpp         # C++17 Batched Neural Chance-Node MCTS (PUCT + Gumbel)
├── models/
│   └── networks.py           # HalaliSEResNet (KataGo SE) & HalaliConvTransformer (2D RelPos Attn)
├── agents/
│   ├── base.py               # Zero-cheating Agent interface (belief state only)
│   ├── baselines.py          # Random, GreedyCapture, StrategicHeuristic
│   ├── search_agents.py      # C++ ExpectiAlphaBeta, PureChanceMCTS, DeterminizedMCTS
│   ├── neural_mcts.py        # NeuralMCTSAgent (Policy, TTA8, Expectimax1, PUCT, Gumbel, DetPUCT)
│   └── fast_neural_mcts.py   # C++17 FastBatchedChanceMCTS wrapper
├── training/
│   ├── ppo_trainer.py        # Action-Masked PPO + PFSP historical league & zero-sum GAE
│   ├── supervised_pretrain.py# Search distillation with vectorized 8x D4 symmetry
│   └── az_trainer.py         # Unified Chance-Node AlphaZero & Gumbel AlphaZero trainer
├── eval/
│   ├── arena.py              # Duplicate paired-board arena, behavioral telemetry, BT Elo
│   └── batched_arena.py      # GPU-batched parallel duplicate arena (25-30x faster)
├── scripts/                  # Phase 2–6 reproducible experiment & Colab sync scripts
├── tests/                    # Rule, symmetry, parity, and zero-cheating pytest suites
├── experiments/              # Raw JSON results, training histories, and game highlights
├── checkpoints/              # Saved PyTorch checkpoints for all 12 trained models
└── EXPERIMENT_REPORT.md      # Full experimental analysis & findings
```

## Building the C++ Extensions
```bash
g++ -O3 -std=c++17 -shared -fPIC halali/fast_halali.cpp -o halali/libfast_halali.so
g++ -O3 -std=c++17 -shared -fPIC halali/fast_search.cpp -o halali/libfast_search.so
g++ -O3 -std=c++17 -shared -fPIC halali/fast_mcts.cpp   -o halali/libfast_mcts.so
```

## Running Tests
```bash
pytest -v tests/
```

## License
MIT — see [`LICENSE`](LICENSE).
