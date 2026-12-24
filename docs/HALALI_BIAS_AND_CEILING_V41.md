# Halali V41 Analysis: Intrinsic Blue/Brown Bias and Achievable Skill Ceiling

**Date:** 2026-12-24 (Europe/Vienna)
**Scope:** Quantitative game-theoretic analysis of (1) the Blue/Human vs Brown/Animal bias in Halali and (2) the legal and omniscient skill ceilings against strong opponents. No source code was modified.

## Source / rule audit note

The requested path `halali/game.py` does **not exist** in this repository at the time of writing. The exact rules were therefore audited in the two authoritative implementations:

- `halali/engine.py` — pure-Python reference rules (`_can_capture`, `_max_range`, `get_legal_mask`, `step`, `_finalize_ply`).
- `halali/fast_halali.cpp` — the C++17 engine actually used by the benchmark (`can_capture`, `halali_step`, `finalize_ply`, `halali_get_flip_outcomes`), wrapped by `halali/fast_engine.py`.
- `halali/fast_search.cpp` — classical search/evaluators (`evaluate_state`, `evaluate_state_v2`, `expecti_negamax`, `halali_expecti_ab_pro_search`).
- `docs/HALALI_GAME_THEORY_V41.md`, `experiments/track19_s2_confirm.json`, `experiments/track19_s3_p256.json`, plus the new 0-CU paired-deal benchmark numbers supplied in the prompt.

**Snapshot discrepancy:** the local `experiments/track19_s3_p256.json` contains 5 completed generations (indices 0–4; 2,560 games) with gates at gen 1 and gen 3, and no gen-5 gate. The gen-3 gate in the file matches the supplied numbers exactly (`vs_T15 = 61.33%`, `B 48.44% / R 74.22%`, `m=+6.51`; `vs_d4 = 71.88%`, `B 64.84% / R 78.91%`, `m=+6.45`). The supplied “gen 5” gate (`vs_T15 59.8%`, B47%/R73%, `m=+8.9`; `vs_d4 68.4%`, B52%/R84%, `m=+3.5`) is treated below as the latest reported S3 checkpoint, with the caveat that it is not in the local JSON snapshot.

---

# 1. GAME-THEORETIC BLUE vs BROWN BIAS

## 1.1 Exact rules, deck, and scoring summary

### 1.1.1 Board and deck

7×7 board, center `(3,3)` permanently empty at setup, 48 face-down squares (`INITIAL_TILE_COUNTS = (2,6,2,8,8,7,15)`).

| Tile | Count | Points each | Owner | Total points | Setup notes |
|---|---:|---:|---|---:|---|
| Bear | 2 | 10 | Blue | 20 | 2 shortest-range high-value own pieces |
| Fox | 6 | 5 | Blue | 30 | 6 range-7 own pieces; capture birds only |
| Lumberjack (LJ) | 2 | 5 | Brown | 10 | range-1; only tree capturer |
| Hunter | 8 | 5 | Brown | 40 | 8 range-7 pieces; orientation i.i.d. uniform N/E/S/W at reset |
| Pheasant | 8 | 3 | Neutral | 24 | movable by both sides; capturable by Fox/Hunter |
| Duck | 7 | 2 | Neutral | 14 | movable by both sides; capturable by Fox/Hunter |
| Tree | 15 | 2 | Neutral | 30 | static blocker; capturable only by Lumberjack |
| **Total** | **48** | — | — | **168** | Center empty; 48 tiles total |

- Blue owns **8 pieces / 50 points**; Brown owns **10 pieces / 50 points**. Own-point totals are exactly equal.
- Neutral birds total **38 points** (15 tiles). Trees total **30 points** (15 tiles).
- Hunter orientations: 8 independent uniform draws from 4 directions, then all tiles are shuffled. Exact initial hidden-board entropy is
  \[
  \log_2\!\left(4^8\cdot\frac{48!}{2!\,6!\,2!\,8!\,8!\,7!\,15!}\right)\approx 124.31\text{ bits}.
  \]
  The engine's public belief state stores only one `unrevealed_counts[HUNTER]` count and assumes each remaining Hunter orientation is uniform 1/4 — exact under this i.i.d. setup, but not if a physical tile set ever fixed orientations (see V41 §1.2).

Initial flip probabilities (before any reveals): Tree 15/48 = **31.25%**, Pheasant 16.67%, Duck 14.58%, Hunter 16.67% split 4.17% per orientation, Fox 12.50%, Bear 4.17%, Lumberjack 4.17%. Blue-owned 16.67%, Brown-owned 20.83%, neutral birds 31.25%, Tree 31.25%.

### 1.1.2 Actions, movement, capture

Every turn: either flip one face-down square (reveals the tile, does not move it) or move one own piece or one neutral bird. No extra turns. Actions alternate strictly.

Movement range (`max_range`): Bear/LJ = **1** orthogonally; Fox/Hunter = **7** orthogonally. A moving piece cannot jump over any occupied square; the first occupied square on a ray blocks movement and is the only possible capture target on that ray.

| Mover | Count | Move range | Captures | Direction constraint | Capturable pool |
|---|---:|---:|---|---|---|
| Blue Bear | 2 | 1 | Lumberjack, Hunter | omnidirectional | **50 pts** (2×5 + 8×5) |
| Blue Fox | 6 | 7 | Pheasant, Duck | omnidirectional | **38 pts** (birds only) |
| Brown Lumberjack | 2 | 1 | Tree | omnidirectional | **30 pts** (exclusive) |
| Brown Hunter | 8 | 7 | Bear, Fox, Pheasant, Duck | **facing direction only** | **50 + 38 = 88 pts** (Blue own + birds) |

Key capture facts:
- **Blue can capture all 50 points of Brown own pieces, but only with 2 range-1 Bears** (8 orthogonal adjacent attack cells total).
- **Brown can capture all 50 points of Blue own pieces with 8 range-7 Hunters**, but only along each Hunter's fixed facing ray. A Hunter can move any of 4 directions while retaining its fixed capture facing. A Bear adjacent to a Hunter's side/back is safe from that Hunter and can capture it; a Bear on the facing ray is shot at distance 1..7 if the path is clear.
- **Foxes cannot threaten any Brown piece.** Their 6 range-7 rays are only bird-capture rays.
- **Lumberjacks cannot threaten any Blue piece.** They are 5-point prey for Bears and the only way to remove trees (and hence open/close rays and gates).
- Neutral birds are movable by both sides; after a bird is moved/revealed it is frozen for the immediately following opponent ply only (`frozen_bird_sq` overwritten by every action). They are also shared capture targets for Fox/Hunter.

### 1.1.3 Exit, scoring, endgame, draw

- Capture scores the **target's** points to the capturer and decrements the target owner's `own_count`.
- Only during endgame (`face_down_count == 0` and `endgame_plies_left > 0`) can a player exit an **own** piece through one of four gates `(0,3),(3,6),(6,3),(3,0)` along a clear straight orthogonal ray (range 1 or 7 depending on piece). Exit scores the **moving tile's** points and decrements its owner's `own_count`. Neutral birds and Trees cannot exit.
- After the last face-down tile is flipped, `endgame_plies_left = 10` and the player to move is the **opponent of the last flipper**. If no earlier termination, 10 plies follow: both players get 5 moves, the opponent of the last flipper moves first and the flipper moves last.
- Termination (`finalize_ply`): the game ends immediately when `face_down_count == 0` and any of
  `endgame_plies_left == 0` **or** `blue_own_count == 0` **or** `brown_own_count == 0`; or after any ply if the next player has no legal move. Winner is `sign(score_Blue - score_Brown)`.
- `no_progress_plies >= 100` (incremented on non-capture moves, reset by flip/capture/exit) declares a **draw with `winner=0` regardless of scores**. Stage 3 fixed the MCTS terminal draw-value bug so this draw is scored 0, not as a score-shaped win for the leader.
- Ping-pong rule: an own piece cannot immediately reverse its owner's previous move (`sq == pp_dst[p] && nsq == pp_src[p]`), including captures into that square; flips/bird moves/exits reset that player's ping-pong state.

## 1.2 Exact structural asymmetries

### 1.2.1 Point-pool accounting (exact)

| Pool | Blue access | Brown access | Net / comment |
|---|---:|---:|---|
| Own-tile exit points (full game) | 50 (8 pieces: 2×10 + 6×5) | 50 (10 pieces: 2×5 + 8×5) | **0** total; Blue has higher point density (6.25 vs 5.0 pts/tile) |
| Max exit value in 5 endgame moves (top 5 own tiles) | **35** (2 Bears + 3 Foxes) | **25** (5×5) | **Blue +10** if all exit slots used on own tiles |
| Opponent own-tile capture pool | 50 (capturable by Bears) | 50 (capturable by Hunters) | 0 total, but very different range/direction/attack-unit geometry |
| Neutral bird capture pool | 38 (6 Foxes, omni range 7) | 38 (8 Hunters, directed range 7) | contested; Blue has ~3× raw omni ray area |
| Tree capture pool | **0** | **30** (15×2, exclusive to 2 LJs) | **Brown +30 exclusive points** = 17.86% of all 168 points |
| **Total potential capture access** | **88** (50 + 38) | **118** (50 + 38 + 30) | **Brown +30 (+34.1% vs Blue)** |

Two easy-to-miss consequences:
1. **Every point of Brown's tree pool is unavailable to Blue.** Blue can only deny it by capturing the 2 Lumberjacks before they harvest trees. If both LJs die early, 30 tree points become permanently dead; if LJs survive, every tree capture is a pure +2 swing for Brown.
2. **The raw structural point ceiling is Brown +30 (trees), partially offset by Blue's up to +10 endgame cash-out density, for a net raw ceiling of about Brown +20 if all trees are chopped and all 5 exit moves are used.** Realized bias is smaller because optimal Blue denies trees and because not every tree/exit is reached.

### 1.2.2 Mobility and threat geometry (quantified)

- **Piece count / legal-action count:** Brown has 10 movable own pieces vs Blue 8 (+25%). Both have 2 short-range pieces (Bear/LJ) and 6 vs 8 long-range pieces (Fox/Hunter): Brown has **33% more range-7 pieces**. More own pieces means more legal move branches, more blockers/waiting moves, and more tactical options each turn (and, under uniform random play, more dilution of action probability — see §1.3).
- **Expected open ray length per directional piece:** from a uniformly random square, the average number of squares to the edge in any fixed orthogonal direction is exactly **3.0** (sum of row/column distances / 49). Therefore, ignoring blockers:
  - Blue Foxes: 6 pieces × 4 directions × 3 = **72 open ray-squares** for bird captures (omnidirectional).
  - Brown Hunters: 8 pieces × 1 facing direction × 3 = **24 open ray-squares** for Blue own pieces and birds.
  - Brown Lumberjacks: 2 × 4 adjacent = **8 adjacent squares** for tree captures.
  - Blue Bears: 2 × 4 adjacent = **8 adjacent squares** for Brown own-piece captures.
- **Directional Hunter vs omni Bear:** A Hunter's facing is fixed for its lifetime and uniform 1/4 per direction. For any specific aligned target on the Hunter's unobstructed line, only 1 of 4 orientations points toward it; the other 3 orientations make that Hunter harmless to that target (and vulnerable to a Bear approaching from the side/back). Averaged over the i.i.d. orientation roll, an unobstructed Hunter has only a **25% chance to face a given aligned target**; however, once oriented correctly it projects a 1..7 range snipe ray that can cover multiple squares and gate approaches. The 8 Hunters also create crossfire squares: a square can lie on at most two perpendicular axes; multiple facing Hunters can cover gates/center/exit lines. The hand evaluator `evaluate_state_v2` explicitly scores Hunter line-of-fire length, gate-watching, and crossfire squares — an admission that this geometry is central.
- **Capture asymmetry in threats:**
  - Blue's own 50 points (including 20 points concentrated in only 2 Bears) are exposed to 8 long-range Hunters (up to 24 expected facing-ray squares).
  - Brown's own 50 points (10 pieces, 5 each) are exposed to only 2 range-1 Bears (8 adjacent cells total).
  - Blue's 38 bird points are exposed with 6 omni Fox rays (72 ray-squares); Brown contests birds with 8 directional Hunters (24 ray-squares). Thus Blue has ~**3× bird-capture coverage** if left unblocked, but those Foxes are themselves 5-point prey for Hunters and cannot fight back against Brown pieces.
- **Blockers:** 15 static Trees (31.25% of tiles) block all rays/gates and are removable only by 2 LJs. A single tree can neutralize a Hunter's facing ray or an exit lane; LJs therefore have positional value far above their 5 points. Face-down tiles also block movement/rays until revealed.

### 1.2.3 Endgame cash-out / elimination asymmetry

- **Blue needs fewer exits to eliminate its own color:** `blue_own_count` starts at 0 and grows only as Blue tiles are revealed; maximum 8 own tiles vs Brown's 10. At the last flip, if `own_count == 0` for either side, the game ends immediately before endgame plies. During endgame, exiting the final own tile ends the game **immediately**, denying the opponent all remaining turns and any pending exits/captures.
- **5-move cash-out cap:** Even with full 10 endgame plies, each player acts at most 5 times. Blue can exit at most 5 own tiles worth up to **35 points** (2×10 + 3×5); Brown can exit at most 5×5 = **25 points**. Brown cannot exit all 10 surviving own tiles within the clock; Blue can exit all 8 only if captures/earlier exits reduced `own_count`, or in at most 8 moves (impossible within 5 if all survive). Blue's higher value density is a genuine partial compensation for Brown's larger piece count.
- **Last-flip parity control:** The 48th flip is not forced to be Brown's if players intersperse moves (each action toggles turn). The last flipper's opponent moves first in the 10-ply endgame, and the last flipper moves last. Because exiting the last own tile terminates the game immediately, the first endgame mover can sometimes pre-empt the other side's exits, while the last mover has the final response. This makes flip timing/parity a real strategic variable, not just score accumulation.
- **Premature elimination trap:** If a player captures the opponent's last own tile during endgame, the game ends immediately and the capturer may lose the chance to exit its own remaining valuable tiles. Conversely, pre-endgame (with face-down tiles left) `own_count == 0` does not terminate the game and the player can still reveal/own pieces or move birds. This non-monotone material incentive is symmetric but interacts with Blue's 2 high-value Bears vs Brown's 10 low-value pieces.

### 1.2.4 Turn order, flip tempo, information asymmetry

- **Blue moves first.** At ply 1 the board is all face-down except the empty center, so Blue's only legal actions are flips. Thus Blue must **commit to a random reveal before seeing any board geometry**, and turn passes to Brown.
- **Whoever flips a tile gives the next turn to the opponent.** If Blue flips a Brown Hunter/LJ, Brown gets the immediate next move with that new piece already on the board (can reposition/aim it before Blue can react). If Brown flips a Blue Bear/Fox, Blue gets the immediate next move. If a player flips their own tile, the opponent gets first opportunity to react/capture before the owner can move it. Revealing a neutral bird freezes it for the opponent's immediately following ply only, giving a one-ply denial/tempo token.
- **Second-player Bayesian/tempo advantage:** Brown observes Blue's first flip and each Blue reveal before choosing its own flips/moves; Blue makes the first uninformed random commitment. The expected first-flip distribution is highly informative/lumpy: 31.25% Tree (blocker), 31.25% bird (neutral tempo), 20.83% Brown own (immediately usable by Brown next turn), 16.67% Blue own (left for Brown to react to first). This first-mover information disadvantage is small compared with Brown's piece/tree structural edge but contributes to the classical/strong-player Brown bias.
- **Endgame parity:** With strictly alternating turns, if both players simply flip on every turn, Blue flips odd plies, Brown flips even plies, so Brown makes the 48th (last) flip; Blue moves first in endgame and Brown moves last. Non-flip moves shift whose turn flips next, so both can manipulate last-flipper parity. The frozen-bird rule and ping-pong bans create tempo/waiting traps that interact with parity.

### 1.2.5 Structural scorecard

| Structural factor | Favors | Magnitude / evidence |
|---|---|---|
| Exclusive tree point pool | **Brown** | 30 pts = 17.9% of board, 0 for Blue |
| Own-piece capture attack geometry | **Brown** | 8 range-7 Hunters (≈24 facing-ray squares) vs 2 range-1 Bears (8 adjacent cells) against equal 50-pt own pools |
| Own piece count / long-range count / action breadth | **Brown** | 10 vs 8 pieces (+25%); 8 vs 6 range-7 pieces (+33%) |
| Bird-capture geometry | **Blue** | 6 omni Foxes (≈72 ray-squares) vs 8 directional Hunters (≈24), ~3× raw coverage |
| Endgame top-5 cash-out density | **Blue** | 35 vs 25 max (+10); 6.25 vs 5.0 pts/tile; 8 vs 10 own tiles to eliminate |
| First move / endgame parity | Mixed / slightly Blue under noisy play | Blue flips first (information cost), Brown can respond; parity manipulable |
| **Net static point ceiling** | **Brown** | +30 trees − up to 10 Blue cash-out ≈ **Brown +20 raw**, before denial/geometry |

**Important evaluator caveat:** `fast_search.cpp` V1 (`evaluate_state`) is not color-symmetric. It assigns leaf values Blue Bear `+6.2`, Fox `+3.2` (sum initial own = `2×6.2 + 6×3.2 = 31.6`) versus Brown Lumberjack `-2.8`, Hunter `-3.6` (sum Brown own = `2×2.8 + 8×3.6 = 34.4`), already a Brown-favoring `-2.8` static bias before threats/rays. Its threat coefficients also differ by piece and side. V2 changes weights again. Therefore classical `d4`/`d2` mirror results reflect both true game structure **and** hand-evaluator color asymmetry and deterministic tie-breaking; they are not pure game value.

## 1.3 Why the bias flips sign: Random → d2/d4 → strong neural

### 1.3.1 Empirical summary

Mirror matches (same agent both colors, paired duplicate boards; `ALL_Blue` = Blue score including half draws; margin = Blue − Brown):

| Match | Games | ALL_Blue score | Margin (Blue − Brown) | Margin std | Draws | Deal corr |
|---|---:|---:|---:|---:|---:|---:|
| `rnd vs rnd` mirror | 512 | **63.0%** | **+3.63** | 12.5 | 19 (3.7%) | +0.144 |
| `d2 vs d2` mirror | 256 | **34.0%** | **−9.16** | 22.5 | 14 (5.5%) | +0.334 |
| `d4 vs d4` mirror | 96 | **38.0%** | **−10.73** | 29.4 | 1 (1.0%) | +0.673 |
| `d4 vs d2` (mixed) | 96 | 34.9% (ALL_Blue) | −6.92 | 25.1 | — | +0.307 |
| `d4 vs d1` (mixed) | 96 | 46.4% (ALL_Blue) | −1.72 | 20.6 | — | +0.194 |
| `d4 vs rnd` (mixed) | 96 | 50.0% (ALL_Blue) | −5.47 | 19.4 | — | — |

Mixed-result decomposition:
- `d4 vs d2`: d4 score 66.1% (+10.67 margin); d4 as Blue 51.0% (+3.75), as Brown 81.2% (+17.58). Blue wins 51.0% when d4 is Blue (d2 Brown), and Blue wins 1−0.812 = 18.8% when d2 is Blue (d4 Brown) → ALL_Blue = (0.510 + 0.188)/2 = **34.9%**, margin = (+3.75 − 17.58)/2 = **−6.92**.
- `d4 vs d1`: d4 as Blue 81.2% (+22.27), as Brown 88.5% (+25.71); ALL_Blue = (0.812 + 0.115)/2 = 46.4%, margin −1.72.
- `d4 vs rnd`: d4 wins 100% both colors; d4 Blue margin +49.77, d4 Brown margin +60.71; ALL_Blue = 50.0%, margin −5.47. Note that Brown scores ~11 points more than Blue even when both sides are 100% winners, showing Brown's margin-scoring capacity is larger against weak opposition.

Neural confirmations (`track19_s2_confirm.json`, equal P128, fresh seeds):

| Match | Games | T19 score | T19 as Blue | T19 as Brown | ALL_Blue score | ALL_Blue margin |
|---|---:|---:|---:|---:|---:|---:|
| T19-S2 vs Track 15 | 512 (256 pairs) | 61.04% (+7.12) | 53.13% (+1.14) | 68.95% (+13.10) | **42.09%** | **−5.98** |
| T19-S2 vs PFSP-5A | 256 (128 pairs) | 63.48% (+8.93) | 60.55% (+2.41) | 66.41% (+15.46) | **47.07%** | **−6.53** |
| T19-S2 vs d4 | 256 (128 pairs) | 68.55% (+4.89) | 55.86% (−4.93) | 81.25% (+14.71) | **37.30%** | **−9.82** |
| T19-S2 vs Pro-d5-q2 | 256 (128 pairs) | 68.16% (+4.28) | 62.11% (−1.74) | 74.22% (+10.30) | **43.95%** | **−6.02** |

S3 P256 gates (64 pairs = 128 games per opponent, noisy):
- Gen 3: vs T15 61.33% (B48.44%/R74.22%, m=+6.51); vs d4 71.88% (B64.84%/R78.91%, m=+6.45).
- Supplied gen 5: vs T15 59.8% (B47%/R73%, m=+8.9); vs d4 68.4% (B52%/R84%, m=+3.5).

### 1.3.2 Mechanism of the sign flip

**Under Random play → Blue +3.63 (63% Blue):**
1. **Uniform random action selection realizes Blue's single-step edges, not Brown's planning edges.** Blue's 6 Foxes have 4-direction range-7 bird rays: random Fox moves frequently capture nearby Pheasants/Ducks (2–3 pts) because birds are static targets scattered across 31% of tiles. Brown's Hunters only capture along 1 of 4 fixed directions, so 75% of their possible rays are inert for captures. Brown's LJ tree captures require first being orthogonally adjacent to a Tree and then choosing capture; under random walk that is rare.
2. **Brown's extra 2 pieces dilute uniform random legal moves.** Brown has 10 movable own pieces vs Blue 8 (and 8 range-7 movers vs 6), creating more non-flip legal actions; choosing uniformly over all legal actions reduces the probability of hitting any specific capture/exit/development move. Brown's structural plan (harvest trees, position Hunters for crossfire/gates, protect LJs) is multi-step and requires search; random play actively wastes it.
3. **Blue's endgame density and easier elimination help noisy play.** Blue's top-5 cash-out is 35 vs 25 and Blue has fewer own tiles to clear; random games frequently reach endgame/elimination with small margins (std only 12.5), where Blue's higher-value pieces and first-move/fewer-target geometry help.
4. Random draws are 3.7% (19/512) vs d4 1.0% (1/96); random scoring is low variance (std 12.5 vs 29.4) because neither side systematically converts the tree/tactical pool.

**Under d2/d4 classical search → Brown −9.2 to −10.7 (62–66% Brown score):**
1. **Search immediately starts converting the latent Brown +30 tree pool.** Lumberjacks are intentionally moved next to Trees and capture them for 2 pts each (planned multi-step), while Blue has no equivalent exclusive point source. Blue Bears can try to hunt LJs, but only 2 range-1 pieces must cross Hunter-covered lines.
2. **Hunters are positioned and oriented rationally.** Search values Hunter lines, gate-watching, crossfire, and shooting Bears/Foxes; it avoids moving Blue pieces into Hunter facing rays and uses Hunters at range 1..7. Brown's 8 long-range attackers then realize their anti-Blue-piece potential (50-pt pool) much more than directional random Hunters do. Blue's Foxes cannot retaliate against Brown pieces at all.
3. **Brown's 10 vs 8 pieces give more search options** (blockers, sacrifices, waiting moves, multi-threat), and deterministic search exploits tempo/endgame parity traps.
4. **Evaluator bias amplifies the classical mirror result.** In `d4 vs d4` mirror, non-zero `deal_corr=0.673` despite deterministic depth-4 search reflects uniform tie-breaking among equal-Q actions (`best_actions[next_u64(rng) % size]`), while the V1 leaf evaluator systematically values Brown pieces higher (`-2.8` LJ, `-3.6` Hunter) than Blue Foxes (`+3.2`) and has asymmetric threat weights. Thus `-10.73` is an upper-biased estimate of the true game color bias. Consistent with this: `d4 vs d1` (large skill gap 300 Elo equivalent) nearly equalizes color margin (`-1.72`), and `d4 vs d2` shows color × skill interaction: d4 as Brown wins 81.2% (+17.58) while d4 as Blue only 51.0% (+3.75), because the intrinsic Brown edge plus d2's weakness lets Brown d4 dominate, while Blue d4 must overcome both d2 Brown and the structural bias.

**Under strong neural play → narrows to Brown −6.0 to −6.5 (53–58% Brown score):**
1. **Neural Blue learns defensive mitigation:** avoid Hunter facing rays, use Trees/blockers and bird tempo, trade/deny Lumberjacks before tree harvest, protect Foxes/Bears, and exploit Blue's top-5 endgame cash-out and omni Fox bird capture. Strong Blue play cuts Brown's realized tree pool below the raw 30 points (e.g., Track 15 telemetry averaged ≈6 trees chopped/game ≈12 pts, not 30; note telemetry sample from `track15_extended_eval.json`).
2. **Neural Brown still retains the first-order structural edge:** 10 pieces/8 long-range Hunters, tree scavenging, and pressure on Blue's 2 Bears; hence at equal neural strength Brown still wins ~53–58% and ~+6 margin. Pro-d5-q2 (deeper search + exact deterministic d10 endgame, though still V1 eval) also yields −6.02, showing the bias is not purely a d4 evaluator artifact.
3. **What looks like “Blue weakness” in raw splits is largely the intrinsic color baseline.** Using the measured equal-strength color baseline (~42% Blue / 58% Brown from V41/PLATEAU equal neural matches), S2 vs T15 splits are almost exactly a symmetric skill shift on top of the color bias:
   - Blue: 53.1% − 42% baseline ≈ **+11.1 pp**;
   - Brown: 68.9% − 58% baseline ≈ **+10.9 pp**.
   Similarly, against d4 whose mirror baseline is ~38% Blue / 62% Brown, S2’s splits (55.9% Blue, 81.2% Brown) correspond to **+17.9 pp** and **+19.2 pp** symmetric shifts. Therefore S2 is *not* specifically failing to improve Blue relative to Brown; it is improving both colors symmetrically while the game itself tilts ~42/58. This is important for diagnosing S3 gen-3’s noisy B48%/R74% split: at only 128 games (SE roughly ±6 pp per color split) that 9.8 pp asymmetry is ~1 σ-level noise, not proof of Blue-specific collapse. **Use color-baseline-adjusted residuals, not raw 50/50 comparison.**
4. **Why neural margin is −6 while d4 mirror is −10.7:** d4's shallow hand eval + deterministic tie-breaking inflates color asymmetry; stronger/deeper neural valuations and Pro's exact endgame reduce it to a narrower true game edge. A substantial part of the gap between d4 mirror and neural peers is therefore evaluator/policy artifact, not pure Nash value.

## 1.4 Estimate of the true Nash / Bayes-optimal game value

### 1.4.1 Game-theoretic form

Halali is a finite two-player, alternating, zero-sum stochastic game with **symmetric public hidden information**: the only hidden object is the shuffled tile layout, and both players share the identical public posterior over remaining unrevealed counts. There are no private cards/hands. Therefore (under the engine rules) it can be viewed as a perfect-information stochastic game on the public belief state (plus chance nodes); pure optimal public-belief strategies exist for the WDL payoff `sign(score_Blue − score_Brown)`, and the game has a well-defined value. Exact computation is infeasible (state space + 48-tile chance tree + up to 100+ plies), so we triangulate from structure and empirical convergence.

### 1.4.2 Structural triangulation

- Raw exclusive pool: Brown +30 tree points vs Blue +10 max top-5 exit density → **+20 net raw points Brown** before denial/geometry, plus Brown's capture threat geometry (8 Hunters vs 2 Bears) and 10 vs 8 pieces, partially offset by Blue's ~3× raw Fox bird-ray coverage and first-move/endgame density.
- Strong neural and Pro equal-ish matches consistently show **Brown +6.0 to +6.5 points** and **Blue ~42–47% WDL score** (Brown ~53–58%). d4 mirror shows −10.7 / Blue 38% but is contaminated by the asymmetric V1 hand evaluator and deterministic tie-breaking; Pro-d5-q2 with stronger search/exact d10 endgame giving −6.0 is more credible.
- Trend with strength: random gives Blue +3.63 (Brown structural points unrealized); d2/d4 search realizes Brown's planning edge to −9..−11; stronger neural/Pro mitigates to −6. As both players approach optimal, Brown likely retains a real positive margin edge but less extreme than d4's evaluator-inflated number. Could Nash bias be slightly smaller or larger than −6? Blue optimal defense can further deny trees/avoid Hunter rays (arguing smaller), while Brown optimal play can better preserve LJs and convert 8 Hunter rays/crossfire plus force Blue errors (arguing larger). These partially cancel; −6 is the best central anchor.

### 1.4.3 Best estimate and uncertainty

**Estimated true Nash / Bayes-optimal value (legal public-belief play):**

| Quantity | Point estimate | Plausible range (subjective ~80–90% interval) |
|---|---:|---:|
| Blue WDL score (win=1, draw=0.5) | **~44%** | **40–47%** |
| Blue win probability | **~42%** | **38–45%** |
| Brown win probability | **~54%** | **50–57%** |
| Draw probability | **~4%** | **1–7%** |
| Expected point margin (Blue − Brown) | **~−6.0** | **−3 to −10** |

**Is Blue intrinsically disadvantaged at Nash, or merely harder to play?**
- **Intrinsically disadvantaged: yes, with high confidence.** The game has no color-swap symmetry: Brown has a 30-point exclusive tree pool (nobody can score those points but Brown), 8 long-range Hunters vs Blue's 2 short-range Bears as the only ways to capture opposing own pieces, 10 vs 8 own pieces, and directional/geometry advantages that survive optimal Blue defense. Blue's compensation (top-5 exit 35 vs 25, 3× Fox bird-ray coverage, first move) is real but does not appear to fully cancel the Brown edge. All equal-strength strong-neural and Pro matches show Brown ahead in both expected score and margin.
- **Also harder to play / higher variance to learn:** Blue's compensation is more fragile/geometric (Fox bird rays require keeping Foxes alive against Hunters; Bear exits require careful staging with only range-1 movement and just 2 high-value pieces). Under random play Blue looks ahead; under medium search Brown's latent +30 tree/Hunter edge gets realized; strong neural play partially restores fairness. Thus an observed raw Blue deficit for a given checkpoint mixes (a) intrinsic Brown game value (~+6 pts / ~56–58% Brown WDL) and (b) remaining learnable Blue defensive/endgame skill gap. Both are real; neither explains the entire raw 42/58 split alone.

**What would refine this estimate:** exact solve or very strong public-belief search on a fixed stratified board set at high sims/P512+; separate color-specialist training/eval with color-baseline residual; V2/eval-symmetric classical evals or exact endgame re-scoring; report paired color-adjusted scores and boards where the paired outcome splits vs sweeps. Do **not** treat `d4 vs d4` −10.7 as the game value.

## 1.5 Actionable implications for Track 19 RL, value targets, Gumbel calibration, evaluation

### 1.5.1 Keep true game rewards; do not distort them (important warnings)
1. **Do NOT add a Blue bonus, color handicap, piece/point rewrites, or asymmetric rewards** to “cancel” the ~42/58 color baseline. Halali's true payoff is `sign(final_score_Blue − final_score_Brown)` (win=1, draw=0, loss=−1). Altering rewards changes the game, makes the objective non-zero-sum/asymmetric, corrupts value calibration and Q comparisons against fixed true-game opponents, and can inflate proxy scores while reducing true-game strength. If a shaping term is used, it must be zero-sum, small, documented, and evaluated against the true terminal WDL; never let margin shaping override win/draw/loss. Stage 3's true-draw=0 fix and draw-preserving WDL/TD separation are correct and should stay.
2. **Do NOT use hidden `hidden_board` in observation, policy, training policy targets, or root action selection** (omniscient policy peeking is impossible for legal play in Halali because face-down squares are i.i.d. symmetric). An oracle critic for variance reduction is only acceptable if Rao-Blackwellized and the deployed policy/value remains strictly public-only.
3. **Do NOT require 50/50 Blue/Brown outcome equality as a target.** The intrinsic value is Brown-favored; training to force 50% would push away from optimal WDL. Target **color-baseline-adjusted** improvement and paired overall score instead.

### 1.5.2 Training / targets / Gumbel Q calibration
- **Value targets:** Train WDL from true terminal categorical outcomes (preserve draw mass; no zero-draw TD mixing); train scalar TD/margin separately; keep `score_out`/`st_score` scaled consistently (`/30` vs raw delta audit — V41 §2.2 flagged raw `st_score` risk). Ensure all targets are side-to-move relative and color-balanced in replay; report calibration (Brier/log-loss/ECE) separately by **color, phase (opening/mid/endgame), and score sign**, not just global Brier (Track 18 proved global Brier/CE can improve while P128 Elo stagnates).
- **Gumbel Q calibration:** Because the game value differs by color and margin is non-monotone in WDL utility (a +4.9 mean margin can coexist with 68.5% wins due to asymmetric loss blowouts), calibrate Gumbel `completedQ` and σ_q on **WDL-scaled values**, not raw margin/score shaping. Check `σ_q` does not turn chance-flip Q noise into overconfident policy logits; use full legal support/dynamic top-m (early positions have 30–50+ legal flips/moves; fixed m=16 truncates support) and preserve unvisited-action prior mass. For root flips, the action value is the exact 10-outcome expectation `Σ_t P(t) V(s←t)`; exact one-step expectation or probability-balanced/stratified chance sampling should be preferred to low-visit visit-deficit baselines that under-sample rare Bears/LJs/Hunters (V41 §1.3, §2.1). Add cheap per-square flip-risk/counterfactual features (own piece exposure per Hunter orientation, gate/ray open/block, bird freeze value) and monitor probe risk share by color/phase.
- **Color-asymmetric diagnostics and sampling:** Keep a single color-relative network (the observation already has `is_blue_turn` and side-to-move channels), but stratify/oversample critical states by color and phase: Blue Bear gate staging/trapped-Bear flips, Brown LJ tree harvest timing, own_count≤1/last-flip elimination traps, endgame cash-out, Hunter long-range escape/capture. Add Blue-specific tactical probe suites (e.g., Bear trapped with only risky/safe flips; long-range Hunter escape distances 4–6). Stage 3C/next stage should include **color-balanced gates ≥256 pairs**, color-baseline-adjusted residual reporting, and exact-endgame solver validation — not reward warping.

### 1.5.3 Evaluation protocol
- Always use paired color-swapped duplicate boards. Report: overall paired score/margin + CI; Blue-side and Brown-side splits; **color-baseline-adjusted residuals** vs the opponent's equal-strength color baseline (~42/58 for strong neural peers, ~38/62 for d4); per-seed scores; deal correlation; per-board paired sweep/split statistics.
- Sample-size reality: 64-pair gates (128 games) have score 95% CI roughly **±6–7 pp** (as seen in `track19_s3_p256.json` gen-3 vs T15 CI [0.551,0.676] and vs d4 [0.652,0.785]); 128-pair confirmations have **±4.6–5.4 pp**; 256-pair (512g) confirmations have **±3.5 pp** (S2 vs T15 CI [0.575,0.645]). Do not select best checkpoints or declare color-policy regressions on 64-pair single-seed gates; use larger fresh confirmation sets.
- Do not compare candidate vs incumbent at different search budgets/score_weight; keep `score_weight` identical (Stage 3 uses 0.08 generation+eval; older V41 noted 0.12 vs 0.08 mismatch — audit).

---

# 2. SKILL CEILING AGAINST REASONABLY STRONG OPPONENTS

## 2.1 Irreducible stochastic floor in Halali

### 2.1.1 Sources and magnitude

- **Initial hidden board:** ~124.3 bits of shuffle/orientation uncertainty; exact hypergeometric tile probabilities change after every reveal. 15/48 = 31.25% Trees, 15/48 = 31.25% neutral birds, 10/48 = 20.83% Brown own, 8/48 = 16.67% Blue own, with Hunter orientation 1/4 each.
- **Early ambush / cluster / gate geometry luck:** A single early reveal can be a Tree blocking a gate (31.25%), a Hunter (16.67% with a 25% chance facing an exposed piece line), or a Bird (31.25% tempo token). Spatial clustering of Trees around gates/center, Blue Bears far from gates, or Lumberjacks already adjacent to Trees creates board-specific offsets of many points (deal variance).
- **Chance-node variance during play:** Every flip has up to 10 outcomes (weighted by remaining counts); likely critical flips are mid/late-game near Tempo 30–50 where remaining Bears/Hunters/Trees are few and outcome impacts are large. Strong play also enlarges margin swings (uses tactical conversion) — empirical single-game margin std grows from **12.5** (random) to **22.5** (d2) to **29.4** (d4), with neural confirm mean plies 246–345 and draw rates falling from ~3.7% (random) to ~1% (d4 mirror).
- **Empirical deal correlation:** For paired duplicate games sharing the same hidden board and same agents/colors, `deal_corr` estimates the fraction of margin variance attributable to shared board/deal:

| Match | Margin std | deal_corr ρ | Implied deal sd | Implied residual sd | Paired-mean variance factor vs independent (1+ρ) |
|---|---:|---:|---:|---:|---:|
| rnd mirror | 12.5 | +0.144 | 4.7 | 11.6 | 1.14× |
| d2 mirror | 22.5 | +0.334 | 13.0 | 18.4 | 1.33× |
| d4 mirror | 29.4 | +0.673 | 24.1 | 16.8 | 1.67× |
| d4 vs d2 | 25.1 | +0.307 | 13.9 | 20.9 | 1.31× |
| d4 vs d1 | 20.6 | +0.194 | 9.1 | 18.5 | 1.19× |

At strong deterministic classical play, roughly **67% of single-game margin variance is board/deal-driven** (sd ≈24 pts), on top of ~17 pts residual tie/action noise. Neural strong-play likely lies in a similar or higher deal-correlation regime (not directly reported in confirm JSON). Even an optimal legal agent cannot remove this: some boards are heavily color/deal-decided; on paired color-swapped boards such boards tend to split 1–1 (contributing 0.5 pair score rather than a sweep), and flip luck can upset otherwise optimal play.
- **Consequences for confidence / ceilings:** Paired board bootstrap is mandatory; per-board outcomes are correlated across colors; 95% CIs shrink ~1/√pairs but still ∼±3.5 pp at 256 pairs even for strong neural matches. Absolute winrate of a single game has huge outcome noise (~std 25 points / ~20–30 pp win probability per board); only paired averages reveal skill. **Do not expect any legal agent to reach 95–100% against strong opponents**, and do not interpret a 68% score vs d4 as “only 32% weak” — it is ~135 Elo in a noisy game.

### 2.1.2 Empirical skill ladder (Elo implied by observed scores)

Using standard logistic Elo mapping `ΔElo = 400 log10(p/(1−p))` (draws half; all matches paired color-swapped):

| Agent / matchup | Observed score | Implied Elo relative to d4 |
|---|---:|---:|
| d4 vs rnd | 100% (96g) | ≥ +500–700 (small sample saturation; p≈1) |
| d4 vs d1 | 84.9% | d1 = d4 − **300 Elo** |
| d4 vs d2 | 66.1% | d2 = d4 − **116 Elo** |
| d4 vs d4 | 50% (mirror) | 0 (by definition) |
| Track 15 vs d4 (from Track 16 eval, 160 pairs) | 59.5–61.7% | T15 ≈ d4 + **75–83 Elo** |
| Track 15 vs PFSP-5A | 56.4–60.2% | PFSP near T15−? (≈60–75 below T15) |
| T19-S2 vs d4 | 68.55% (+4.89 margin) | **S2 = d4 + 135 Elo** |
| T19-S2 vs Pro-d5-q2 | 68.16% (+4.28) | Pro ≈ d4 + **3–15 Elo** (indistinguishable win% from d4 in this sample, slightly better margin style) |
| T19-S2 vs Track 15 | 61.04% (+7.12) | S2 ≈ T15 + **78 Elo** |
| T19-S2 vs PFSP-5A | 63.48% (+8.93) | S2 ≈ PFSP + **96 Elo** |
| S3 gen 3 vs T15 / d4 | 61.33% / 71.88% (64p) | S3 ≈ S2 ± ~20 Elo (noisy gate) |
| Supplied S3 gen 5 vs T15 / d4 | 59.8% / 68.4% | S3 ≈ S2 ± ~20 Elo (noisy gate) |

The ladder is internally consistent: d2→d4 = +116 Elo; T15→S2 ≈ +78 Elo; S2→d4 ≈ +135 Elo; S2 vs Pro ≈ same win score (Pro’s deeper quiescence/exact d10 improves margin against d4 by +5.9 per stage3 doc but does not translate to a large win-score gap vs S2 at equal P128). Note that **mean point margin is not Elo**: S2 beats d4 68.6% with only +4.89 average margin because its losses are blowouts (loss margin mean −32.09, 17 losses ≤ −50) while wins are ~+20.9; WDL is the true objective.

## 2.2 Omniscient ceiling vs legal Bayes-optimal ceiling

1. **Omniscient perfect-information ceiling (cheating; illegal):** If an agent saw `hidden_board` (all 124 bits), it could choose flips with known outcomes, never step onto a hidden Hunter facing ray, know when a Bear/LJ reveal is coming, time last-flip parity/own-count elimination exactly, and deny trees. Against legal opponents that do not see hidden tiles, this is an enormous information edge; plausible win score **≥95–99% vs d4/Pro/T15** (leaving only extreme deal-luck/edge cases where the opponent wins as Brown/Blue), and an even larger expected margin. This is **not** an achievable legal ceiling and must not leak into observations, policy targets, or eval; any oracle critic must be Rao-Blackwellized value-only with a strictly public student. If both sides were omniscient, it becomes a perfect-information deterministic game after the shuffle; value could still be color-biased by board, but that is a different game.
2. **Legal Bayes-optimal ceiling (public belief only):** An agent must maximize expected WDL over exact hypergeometric posteriors and opponent responses, with no knowledge of unrevealed locations. It still faces ~124 bits of initial board uncertainty + ongoing chance flips + deal-locked boards. Its maximum achievable win rate against any fixed opponent is therefore well below 100%; quantitative estimates below use the empirical Elo/logistic mapping with explicit assumptions.

### 2.2.1 Ceiling assumptions and quantitative estimates

Calibrate an “effective strength relative to d4” parameter `E*` for a near-optimal legal Halali AI. Observed strong-system curve:
- d4 = 0; Pro ≈ +0–15; Track 15 ≈ +75–83; Track 19 S2 ≈ +135; S3 gen3/gen5 ≈ +135–163 (gate noise, no clear gain yet).
- Depth scaling: d1→d2 +184 Elo; d2→d4 +116 Elo; d4→Pro (deeper search + exact d10 + quiescence) only ~+0–30 Elo win-score; neural Track15→S2 +60–78 Elo. This shows diminishing search-depth returns under handcrafted eval/horizon, but large gains from stronger policy/value/chance/endgame learning.
- Structural ceiling reasoning: against d4, a near-optimal legal agent should reduce losses/blunders (currently S2 still has 34% risky flip mass, long-range escape probe errors, and no MCTS exact endgame solver) and can plausibly gain roughly **+100–250 Elo over S2**; an ultimate theoretical legal Bayes-optimal ceiling is plausibly **+250–420 Elo over d4** (point ~+320). We model:
  - **Practical near-term ceiling:** `E ≈ +220` over d4 (≈ +85 over S2; achievable implementing known fixes + scaling per Track 19 roadmap; diminishing returns begin around here or +80–150 over S2).
  - **Central legal Bayes-optimal ceiling:** `E ≈ +320` over d4 (≈ +185 over S2; near-perfect belief/value/searcher, not cheating).
  - **Optimistic legal ceiling:** `E ≈ +420` over d4 (≈ +285 over S2); still noisy game limits.

Using logistic mapping `p = 1 / (1 + 10^{-(E − E_opp)/400})`:

| Opponent | Current confirmed (and gate note) | Practical near-term achievable (E≈+220 vs d4) | **Legal Bayes-optimal ceiling (central E≈+320; range ±100 Elo)** | Optimistic legal (E≈+420) | Omniscient cheating bound (illegal) |
|---|---:|---:|---:|---:|---:|
| **d4** | **68.6%** S2 confirm; 71.9% S3 gen3 gate (64p, ±6.7pp) | **~74–78%** | **~82–90% (central ~86%)** | ~92% | ≥97–99% |
| **ExpectiAB-Pro-d5-q2** | **68.2%** S2 confirm | **~73–77%** | **~80–89% (central ~85%)** | ~91% | ≥97–99% |
| **Track 15 at equal P128** | **61.0%** S2 confirm | **~67–72%** | **~75–85% (central ~80%)** | ~88–90% | ≥96–98% |
| **Track 19 Stage 2 itself at equal P128** | 50.0% (same agent) | **~58–64%** (if +60–110 Elo better) | **~68–80% (central ~74%; ≈+185 Elo)** | ~84% | ≥96% |

**Explicit assumptions/caveats for these ceilings:**
- They assume equal P128 search for neural opponents (or equal wall-time conventions), paired fresh boards, true WDL objective, and no hidden-tile leakage. A “near-optimal legal AI” is defined as exact public-belief posterior handling + near-exact endgame/elimination solver + accurate value/policy covering both colors; it is not an exact solved game (which remains computationally infeasible).
- The logistic mapping is empirically calibrated across d4/d2/d1/T15/S2/Pro matches; color asymmetry/deal variance alters the *slope* and makes single-color scores misleading, but paired overall scores follow logistic Elo closely over 50–85%. Ranges reflect uncertainty in `E*` (±~80–100 Elo) and opponent ratings (Pro/T15 ±10–20 Elo), plus gate/confirm sampling error.
- **Why ceilings are not ~95–100%:** (a) deal/color-locked boards split paired games ~1–1; (b) ~17–29 pt single-game margin noise and flip chance allow upsets even against optimal play; (c) strong opponents also improve; (d) Brown's intrinsic ~+6 margin edge means Blue games vs a strong Brown opponent have a lower win ceiling even for optimal legal Blue.
- The **practical** column is the realistic target for the next Track 19 stages before diminishing returns; the **legal Bayes-optimal** column is a theoretical upper envelope requiring much larger search/training/possibly exact endgame upgrades; the **omniscient** column is an illegal information ceiling and should never be an engineering target.

## 2.3 Remaining headroom from Track 19 S2 and skill decomposition

### 2.3.1 How much Elo / winrate headroom?

- S2 currently sits at ~**+135 Elo over d4**, **+78 Elo over Track 15**; S3 gen3 ~+163 vs d4 / +80 vs T15 on a 64-pair gate, gen5 ~+134/+69; within gate noise S3 has **not yet clearly surpassed S2** at equal P128. This is consistent with Track 18/Stage 2 plateau lessons: more games alone without a stronger search/value/chance operator yields small gains.
- **Practical remaining headroom before diminishing returns:** roughly **+60 to +130 Elo over S2** (S2→E≈+195–265 vs d4), i.e. **~58–68% score vs S2 itself**, **~67–74% vs T15**, **~74–81% vs d4/Pro**. Gains in this range are plausible by implementing already-diagnosed gaps (exact endgame solver + leaf grafting, chance estimator/flip-risk handling, Gumbel support/calibration, color-balanced rare-state replay, modest independent-game scaling). Beyond ~+130–150 Elo over S2, returns likely require substantial new search/architecture breakthroughs or many multiples of compute.
- **Theoretical legal Bayes-optimal headroom:** roughly **+150 to +285 Elo over S2** (`E*≈+285–420` vs d4), i.e. **~68–84% vs S2** (central ~74%), **~75–90% vs d4/Pro**, **~72–88% vs T15**. Exact game solving is out of reach; treat >80% vs S2 as an optimistic asymptotic bound, not a short-term target.
- S3 gen 3/gen 5 gates: gen3 vs T15 61.3% (B48/R74), vs d4 71.9% (B65/R79); gen5 vs T15 59.8% (B47/R73, m+8.9), vs d4 68.4% (B52/R84, m+3.5). The 64-pair gate SE is ~±6–7 pp; gen3→gen5 changes are inside noise. The apparent Blue-side dip in vs-T15 gate (48→47) while Brown stays 73–74 does **not** by itself prove Blue policy regression given color-baseline ~42/58 and 64-pair noise, but Blue-side diagnostics remain valuable (see §2.3.2).

### 2.3.2 Where the remaining gap actually is (evidence-based decomposition)

| Skill / bottleneck | Evidence in data/code | Estimated remaining Elo (practical, overlapping) | Action / note |
|---|---|---:|---|
| **Exact deterministic endgame + elimination/cash-out solver** (`face_down_count==0`, ≤10 plies) | V41 Rank 1; `fast_mcts.cpp` has no exact endgame solver (only `fast_search.cpp` Pro solves deterministic endgame via iterative depth up to `endgame_plies_left`). S2 vs d4 loss margin mean −32.09 with 17/75 losses ≤−50 (losses are blowouts even though S2 wins 68.6%). Stage 3 P256 still uses P128 MCTS noise in endgame; own_count/elimination traps high leverage. | **+20–45** | Highest Elo/CU: root solve + leaf grafting in MCTS; exact WDL/score labels; test cash-out/elimination puzzles on both colors. Zero GPU training cost. |
| **Chance-node / flip-risk / belief estimation** | S2 `open_ray_flip_risk`: risk share of flips 34.3% (incumbent 43.45%; top flip risky 0% vs 10%) — still ~1/3 of conditional flip mass on pure-downside risky squares in probe. S2 hunter escape d5/d6 top1 only 50% (mass 57–59%; incumbent top1 72/57% but lower mass). P128 chance nodes have only ~10–15 visits to sample 10 outcomes; chance modes baseline visit-deficit can under-sample rare Bears/LJs/Hunters; root flip Q average over visited outcomes not exact expectation. | **+20–35** | Exact one-step 10-outcome expectation at root flips; probability-balanced/stratified chance sampling or unvisited-mass shrinkage; per-square counterfactual risk tactical planes; eval probes by color/phase. |
| **Belief/value/policy calibration & Gumbel Q** | V41/HANDOFF: Stage 3 fixed draw-preserving WDL/true zero draws; Track 18 showed Brier/CE gains alone didn't yield Elo; Gumbel m=16 truncates 30–50+ legal early actions; σ_q/Q noise on high-variance flips; score heads scaling/indexing audits. | **+20–40** | Keep true WDL terminal targets; side-to-move/color-balanced; full-support policy loss/dynamic m; calibrate completed-Q per color/phase; no reward distortion; monitor entropy + top-m coverage + calibration by color/phase. |
| **Blue-side defensive/endgame skill (color-balanced conditioning)** | Raw S2 splits vs T15 (53.1/68.9) are symmetric vs 42/58 baseline (+11.1/+10.9 pp), so no gross Blue-specific pathology; however Blue has the harder defensive job (protect 2 Bears/6 Foxes vs 8 Hunter rays; deny LJs; stage range-1 Bears to gates), and S3 gen3 gate vs T15 showed B48/R74 on 64p noise. Blue probes (long-range Bear escape, trapped-Bear flip risk) are disproportionately Blue-critical. | **+15–35** (partly overlapping above) | Color-stratified replay oversampling Blue critical states, Blue defensive probes, color-balanced gates ≥256p, report color-baseline-adjusted residual; do NOT distort rewards or force 50/50. |
| **Search depth vs network strength / scaling** | d2→d4 +116 Elo; d4→Pro (depth5+quiescence+exact d10) only ~+0–30 win-score (margin +5.9); T15→S2 +~78 Elo from Gumbel/chance/endgame/draw fixes; S2→S3 P256 no clear gate gain. Raw P128 remains shallow after chance branching; deeper search with same eval/policy has diminishing returns; network value/policy + exact endgame matter more than raw sims. | **+25–60** from scaling/architecture after operator fixes (diminishing) | Increase independent games/PFSP league after teacher/search improves; stronger architecture/features; P256 training vs P128 eval alignment; don't just run more games with same operator (Track 18 showed plateau). |
| **Total practical achievable** | Sum with overlaps ≈ +80–180 Elo; central ~+100–140 over S2 | **~+60–130 realistic near-term; ~+150–250 theoretical legal** | Prioritize exact endgame, chance/flip-risk, then calibration/Blue defense; keep strong evaluation guardrails. |

**Key nuance on “Blue play” vs “Brown play”:** In S2 confirmation, the apparent Blue/Brown split is **fully explained by the intrinsic color baseline** (42/58) plus a symmetric skill edge (~+11 pp both colors vs T15). Thus the biggest available win-rate gains are not “fix Blue only” but raising both colors' absolute strength, with Blue-specific tactics (Bear staging/range-1 exits, anti-Hunter ray defense, LJ denial) as a high-leverage subset because Blue is the structurally constrained side. Against S3 gen-5 T15 gate the Blue split (47%) vs Brown (73%) has ±~6 pp noise per side and is not evidence to add asymmetric rewards.

### 2.3.3 Bottom-line guidance and “bad ideas” checklist
- **Good:** true WDL + corrected draws; exact deterministic endgame solver/leaf grafting; exact/stratified chance and root-flip expectation; per-square flip-risk tactical features; full-support/dynamic-m Gumbel with color/phase-calibrated completed-Q; color-stratified rare-state replay and Blue defensive probes; paired ≥256-board fresh confirmations with color-baseline-adjusted splits; separate tuning/gate/confirmation seeds; scale independent games only after strengthening the operator.
- **Bad / push back on:**
  1. **Reward distortion to equalize Blue/Brown** (Blue point bonus, Brown penalty, asymmetric terminal payoff, forced 50/50 target) — changes the game, breaks zero-sumness/true WDL objective, misleads Elo/proxy metrics, and sacrifices true strength.
  2. **Peeking at hidden tiles / oracle policy guiding** — illegal in Halali (face-down squares i.i.d. symmetric); only Rao-Blackwellized public-student value targets are acceptable.
  3. **Using d4/d4 mirror −10.7 as the true game value** — evaluator color asymmetry + deterministic tie-breaking inflate it; use Pro/neural and exact-endgame/symmetric eval checks.
  4. **Single-color 50% comparisons / selecting on 64-pair gates** — color baseline is ~42/58; 64-pair gate CIs are ±6–7 pp, causing selection noise (as in S3 gate fluctuations). Report paired overall + color-baseline-adjusted residuals with CIs.
  5. **Optimizing global Brier/policy CE or mean margin alone** — Track 18 proved these can improve while P128 Elo stagnates; margin utility is not WDL utility (S2 vs d4 68.6% win with +4.89 margin).
  6. **Globally suppressing flips to reduce `open_ray_flip_risk` probe score** — risk share is conditional on flips; stalling risks 100-ply draws (value 0) and forfeits progress/win chances; evaluate flip-vs-move tradeoff in full games.
  7. **Assuming stochastic floor makes skill irrelevant** — paired color-swapped scores still scale strongly with Elo (d1→d2→d4→T15→S2), and S2 still has clear fixable tactical/endgame errors; the ceiling is ~80–90% vs d4/Pro, not ~65%.

---

# Appendix: Key formulas and quick checks

- **Paired duplicate color bias identity:** For candidate margin `m_Blue` (candidate as Blue) and `m_Brown` (candidate as Brown, from candidate perspective = Brown−Blue), overall candidate margin = `(m_Blue + m_Brown)/2`; `ALL_Blue` margin = `(m_Blue − m_Brown)/2`. Example S2 vs T15: `(1.145 − 13.098)/2 = −5.977`.
- **Elo conversion:** `ΔElo = 400 log10(p/(1−p))`; `p=0.6104 → 78 Elo`, `p=0.6855 → 135 Elo`, `p=0.6816 → 132 Elo`, `p=0.7188 → 163 Elo`.
- **Deal-correlation variance identity:** with shared-board covariance `ρ` and equal per-game variance `σ²`, `Var((X1+X2)/2) = σ²(1+ρ)/2`, i.e. paired duplicate boards need `1+ρ` times as many pairs as independent games for the same precision (1.67× at d4 mirror `ρ=0.673`).
- **Point-pool checks:** Blue own 50 = 2×10+6×5; Brown own 50 = 2×5+8×5; birds 38 = 8×3+7×2; trees 30 = 15×2; total 168. Brown exclusive 30 = 17.86% of total; Blue top-5 exit 35 vs Brown 25 (+10).
- **Chance entropy:** ~124.31 bits initial hidden-board uncertainty; first flip 31.25% Tree, 31.25% bird, 20.83% Brown own, 16.67% Blue own, 4.17% Bear/LJ each.
