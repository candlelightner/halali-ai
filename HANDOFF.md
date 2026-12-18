# Halali AI — Autonomous Handoff & Takeover Guide

*Last updated: 2026-12-18T01:44Z (`main` branch of `candlelightner/halali-ai`)*

This file allows any agent or fresh session to seamlessly take over, verify, or continue scaling with **zero lost state**.

---

## 1. Current Hardware & Safety Status
- **Colab VMs**: `0 active assignments`, **`0.00 CU/hr`**, **`418.83 CU` remaining**.
- **Colab CLI**: `/home/dirigent/.local/bin/colab` (v0.8.1).
- **Phone Push Notifications**: `/home/dirigent/halali-ai/scripts/notify.py` reads the private topic from `/home/dirigent/.config/halali-ntfy-topic` (NEVER commit that file!). Pass `--env "HALALI_NTFY_TOPIC=$(cat ~/.config/halali-ntfy-topic)"` when running scripts on Colab.
- **Strict Rules**:
  1. Execute **ALL** compilation, tests, benchmarks, and training on **Google Colab** (never locally).
  2. Structured `(36, 7, 7)` state tensors only — **no vision/pixel models**.
  3. **Always shut down Colab (`colab stop -s halali-gpu`)** when done or idle ≥ 30 min, and verify `colab usage` shows `0 active assignments` & `0.00/hr`.
  4. Always use `scripts/colab_run_resilient.py` for long Colab jobs (detached `setsid` + SSH polling + 10-min kernel keepalive + 20-min automatic local checkpoint backup).

---

## 2. Completed Tracks & Saved Checkpoints (All Local + Pushed to GitHub)

| Track | Checkpoint | Arch / Params | Recipe | Headline Verified Results (100% Unseen Held-Out Verifiers) |
|---|---|---|---|---|
| **Gen-1** | `checkpoints/halali_champion.pt` | `se_resnet_med` (2.65M) | Sup + 1,280 PUCT games | 85.0% vs Sup · 66.7% vs `EAB-d2` · 54.2% vs `EAB-d3` (`P256`) |
| **Track 1** | `checkpoints/champion_gen2_best.pt` | `se_resnet_med` (2.65M) | Gen-1 + 5,120 games (`128/32`) | 63.0% (+8.5) vs Gen-1 · 65.0% vs `EAB-d3` (`P256`) · 50.0% vs `EAB-d4` · 42.5% vs `EAB-d3-V2` |
| **Track 2** | `checkpoints/hybrid_attn_se_best.pt` | `hybrid_attn_se_med` (2.73M + 2D Attn + 49×4 Tile-Fate) | Pure self-play distill + 5,120 games (`128/32`) | 60.0% (+3.1) vs Gen-2 (`P128`) · 64.0% vs `EAB-d3` (`P128`) · 65.0% vs `EAB-d4` (`P256`, 90% Brown!) · 42.5% vs `EAB-d3-V2` |
| **Track 3** | `checkpoints/tabula_rasa_best.pt` | `hybrid_attn_se_small` (1.22M) | **17,920 zero-teacher games** from 100% random weights (6.4k Gumbel → 11.5k PUCT) | 81.2% vs `Greedy` (95% Blue!) · 48.7% vs `Strategic` (60% Blue!) · 42.5% as Blue vs Gen-2! |
| **Track 4** | `checkpoints/champion_gen3_best.pt` | `hybrid_attn_se_med` (2.73M) | Track 2 + 6,144 games (`160/40`, `draw_contempt=0.35`, `temp_late=0.12`) | 63.0% (+6.9) vs Track 2 (`P128`) · **58.8% vs `EAB-d3-V2`** (+16.3% jump!) · **63.7% (+3.20) vs `EAB-d4`** (`P256`) |
| **Track 5A ★ (#1)** | `checkpoints/pfsp_league_s5a_best.pt` *(also `pfsp_league_best.pt`)* | `hybrid_attn_se_med` (2.73M) | Track 4 + 6,144 **AlphaStar PFSP League** games (5 frozen champions + 15% rand openings) | **73.8% (+7.00 pts!) vs Depth-4 `EAB-d4`** (`P256`: **62.5% Blue / 85.0% Brown!**) · **71.3% (+2.80) vs `EAB-d3`** (`P256`) · **58.0% (+4.04) vs Gen-3** (`P128`) |
| **Track 5B** | `checkpoints/pfsp_league_s5b_best.pt` | `hybrid_attn_se_med` (2.73M) | Stage 5A + 2,304 games (`200/48` sims) | 60.0% vs `EAB-d3` (`P64`, 62.5% Blue!) · 63.0% (+0.42) vs `EAB-d3` (`P128`) · 75.0% vs `EAB-d3-V2` i12 · 39% vs 5A (`P128`) — **confirms diminishing returns on 2.73M arch** |

---

## 3. Exact Next Steps for Any Takeover Agent

### Step A: Probe Top-2 GPUs (`G4` → `A100`)
*(User requested probing ONLY `G4` and `A100` every ~30 min until one allocates; note `googlecolab/colabtools#6417` causes frequent 503s on CLI high-tier GPUs. If user later approves `L4` for quick final benchmark, `L4` takes ~45 min.)*
```bash
COLAB=/home/dirigent/.local/bin/colab
for spec in "G4:" "A100:--high-mem" "A100:"; do
  accel="${spec%%:*}"; extra="${spec#*:}"
  timeout 40 $COLAB new -s halali-gpu --gpu "$accel" $extra && break
done
```

### Step B: Fast Setup on Fresh Colab VM (20s via GitHub clone!)
```bash
/home/dirigent/.local/bin/colab ssh -s halali-gpu -- "
set -e
rm -rf /content/halali-ai
git clone --depth 1 https://github.com/candlelightner/halali-ai.git /content/halali-ai
cd /content/halali-ai
g++ -O3 -std=c++17 -Wall -Wextra -shared -fPIC halali/fast_halali.cpp -o halali/libfast_halali.so
g++ -O3 -std=c++17 -fopenmp -Wall -Wextra -shared -fPIC halali/fast_search.cpp -o halali/libfast_search.so
g++ -O3 -std=c++17 -fopenmp -Wall -Wextra -shared -fPIC halali/fast_mcts.cpp -o halali/libfast_mcts.so
"
```

### Step C: Run Unified Grand Benchmark + Architectural Ensemble (~12 min on G4/A100, ~45 min on L4)
```bash
TOPIC=$(cat /home/dirigent/.config/halali-ntfy-topic)
python3 -u /home/dirigent/halali-ai/scripts/colab_run_resilient.py \
  -s halali-gpu --job grand_bench \
  --script /content/halali-ai/scripts/run_grand_benchmark_gen3.py \
  --env "HALALI_NTFY_TOPIC=$TOPIC" --env "OMP_NUM_THREADS=8" \
  --backup experiments/grand_benchmark_gen3.json \
  --script-args --rr-pairs 10 --headline-pairs 25 --emergent-games 40
```

### Step D (If `G4` or `A100` Allocated!): Break Past 2.73M Plateau with `hybrid_attn_se_large` (~6.5M)
`models/networks.py` already defines `"hybrid_attn_se_large"` (`channels=176, pre_se=4, attn=3, post_se=5`).
1. Export a 250k self-play dataset from `pfsp_league_s5a_best.pt` (200 sims), distill into `hybrid_attn_se_large` (10 epochs, 8× D4 + Tile-Fate), then run `scripts/run_track5_pfsp_league.py --parallel-games 384 --games-per-iter 384 --batch-size 512 --full-sims 200 --fast-sims 48`!
2. Also test `PUCT-512` & an **Exact 10-ply C++ Open-Board Endgame Solver** (`face_down_count == 0`).

### Step E: Final Report, GitHub Push & Clean Colab Shutdown
1. Update `EXPERIMENT_REPORT.md` and `README.md` with all Tracks 1–5 + Grand Benchmark + Ensemble + Emergent findings.
2. Commit & push to `candlelightner/halali-ai`.
3. **CRITICAL**: `colab stop -s halali-gpu && colab usage` (verify `0 active assignments`, `0.00/hr`) and send final `ntfy` push!

### Future Research (Usage Reset in 4–5 Days)
See [`TODO.md`](TODO.md) and [`docs/FUTURE_RESEARCH_OPENINGS_THEORY.md`](docs/FUTURE_RESEARCH_OPENINGS_THEORY.md) for the opening classification & emergent Halali game theory monograph plan.
