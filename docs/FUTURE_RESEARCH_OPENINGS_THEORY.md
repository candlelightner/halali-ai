# Research Issue: Opening Classification & Emergent Halali Game Theory

> **Planned Follow-Up** (after usage resets in 4–5 days and Gen-3 / Track-5 PFSP League models finish scaling)

## Objective
Systematically mine high-Elo self-play games (`Gen-3`, `PFSP-League`, `Hybrid-Attn-SE`, `Tabula-Rasa`, and `ExpectiAB-d4`) to build the first **data-driven opening book, strategic taxonomy, and emergent game-theory monograph** for *Halali / Tally Ho!* (Brettspielnetz 1:1 rules).

## Proposed Research Agenda

### 1. Opening Classification & First-10-Ply Taxonomy (Modulo D4 Symmetry)
- Canonicalize all opening sequences under Halali's **8× D4 dihedral symmetry** (e.g., canonical first flip zones: *center-adjacent*, *exit-gate*, *inner-ring*, *outer-edge*, *corner*).
- Cluster the most frequent high-Elo opening motifs (first 4–10 plies) across:
  - **Initial flip geometry**: Where do top neural nets flip on ply 1 (`Blue`) and ply 2 (`Brown`), and how does flip choice shift conditionally on what ply 1 revealed (Bear / Fox / Hunter / Lumberjack / Tree / Bird)?
  - **First-piece deployment**: Immediate aggression vs delayed reveal (tempo preservation vs information gathering).
  - Measure exact **Blue/Brown win rate, mean score margin, and game length** for each canonical opening family over 5,000+ high-Elo games!

### 2. Quantitative Emergent Theory & Strategic Principles
Test concrete, falsifiable hypotheses grounded in our existing telemetry from Phases 1–6 & Tracks 1–5:
- **Opening Symmetry & First-Mover Advantage**: Is Halali truly balanced (~50/50) under optimal play, or does Brown hold a structural edge (e.g., 8 Hunters + 2 Lumberjacks + 15 Trees = 80 pts vs Blue's 2 Bears + 6 Foxes)? Compare our Brown-dominant warm-started Champions vs our fiercely Blue-aggressive zero-teacher `Tabula-Rasa` + `PFSP-League`!
- **Bear Survival & Exit-Staging Theory**: Quantify the optimal Manhattan distance from exit gates by `face_down_count` phase (`48→32`, `32→16`, `16→0`), plus the exact point value of *Tree-shielding* a Bear vs *early aggression*.
- **Brown Tree-Harvesting & Crossfire Timing**: Formalize the **Shield-Before-Chop** theorem (already observed: Champion chops `2.33` early vs `4.72` late Trees) and measure Hunter crossfire / gate-watching value.
- **Bayesian Flip Risk Management**: Map the exact threshold where leading players stop flipping (variance reduction) vs trailing players accelerate flipping (variance seeking) as a function of `(score_diff, unrevealed_bears, unrevealed_hunters)`.
- **Neutral Bird Tempo & Denial Theory**: Quantify when moving a Pheasant/Duck to deny an opponent capture (or trigger the 1-ply neutral freeze / stall toward a draw) outperforms developing an own piece.
- **Endphase Exact Theory (`face_down_count == 0`)**: Pair an exact 10-ply C++ Alpha-Beta endgame solver with our top neural models to characterize optimal exit-vs-capture trade-offs in the final 10 plies.

### 3. Cross-Paradigm Style Comparison ("Alien" vs Warm-Started Theory)
- Compare strategic fingerprints of:
  1. Classical `ExpectiAB-d4` & `ExpectiAB-d3-V2`
  2. Warm-started CNN (`Gen-2 SE-ResNet`)
  3. Warm-started Attention + Tile-Fate (`Track 2 Hybrid`, `Track 4 Gen-3`, `Track 5 PFSP`)
  4. **100% Zero-Teacher `Tabula-Rasa`** (which independently discovered a hyper-aggressive Blue style!)
- Extract annotated **tactical brilliance positions** (high KL divergence between `PUCT-512` / `PFSP-Champ` and `ExpectiAB-d4`, verified by exact rollout/search win-rate delta) with ASCII board diagrams & Tile-Fate heatmaps.

## Deliverables
- [ ] `analysis/opening_classifier.py`: D4-canonical opening tree builder & win-rate tables from 5,000+ high-Elo games
- [ ] `analysis/emergent_theory.py`: Statistical hypothesis tests for Bear staging, Tree-shield timing, Bayesian flip curves, Bird denial, and Endgame exact play
- [ ] `HALALI_THEORY.md`: Human-readable strategic guide & opening taxonomy backed by hard empirical numbers and annotated diagrams
