# Halali AI — Research & Engineering TODO

## Planned Next (When Usage Resets in ~4–5 Days, After Gen-3 / PFSP Scaling)

### 1. Opening Classification & Emergent Halali Game Theory
*Detailed spec in [docs/FUTURE_RESEARCH_OPENINGS_THEORY.md](docs/FUTURE_RESEARCH_OPENINGS_THEORY.md).*
- [ ] **Open GitHub Issue** on `candlelightner/halali-ai` tracking opening classification & emergent game theory.
- [ ] **D4-Canonical Opening Classifier** (`analysis/opening_classifier.py`): Mine 5,000+ high-Elo self-play games (`PFSP-Champ`, `Gen-3`, `Hybrid-Attn-SE`, `Tabula-Rasa`, `ExpectiAB-d4`), canonicalize first 4–10 plies modulo 8× D4 dihedral symmetry, and compute empirical Blue/Brown win rates & margins per canonical opening motif (ply-1/2 flip zones + conditional responses by revealed tile).
- [ ] **Quantitative Emergent Theory Suite** (`analysis/emergent_theory.py`):
  - [ ] Measure true Blue vs Brown equilibrium balance (warm-started vs PFSP League vs zero-teacher Tabula-Rasa).
  - [ ] Bear survival & exit-staging curves (`manhattan_nearest_gate` by `face_down_count` phase + Tree-shielding value).
  - [ ] Brown **Shield-Before-Chop** theorem (early vs late tree harvesting + Hunter crossfire & gate-watching value).
  - [ ] Bayesian flip-timing risk curves as a function of `(score_diff, unrevealed_bears, unrevealed_hunters)`.
  - [ ] Neutral bird tempo, freeze, and denial analysis.
- [ ] **Cross-Paradigm Style Fingerprints & Annotated Tactical Brilliancies**: Compare Classical (`ExpectiAB-d4`, `d3-V2`), CNN (`Gen-2`), Attention+Tile-Fate (`Hybrid`/`Gen-3`/`PFSP`), and Zero-Teacher (`Tabula-Rasa`), with ASCII diagrams & 7×7 Tile-Fate heatmaps.
- [ ] **Write `HALALI_THEORY.md`**: Human-readable opening book & strategic monograph backed by empirical data.

### 2. Next-Level Strength & Search Upgrades
- [ ] **Exact C++ Open-Board Endgame Solver**: Switch to exact Alpha-Beta once `face_down_count == 0` (final 10 deterministic plies) to solve Halali endgames mathematically perfectly.
- [ ] **MCTS Tree Reuse Across Plies**: Reuse the surviving subtree after each move/reveal (~1.5–2× effective sims at zero extra GPU cost).
- [ ] **Larger Architecture (`hybrid_attn_se_large`, ~6–10M params) + Opponent-Reply Auxiliary Head**: Scale past 50k–100k PFSP League games when `A100`/`G4` or multi-day `L4` budget is available.
