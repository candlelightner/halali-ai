// Fast C++17 search algorithms for Brettspielnetz Halali:
//   1. Expecti-AlphaBeta (with exact Chance Nodes, Zobrist TT, Killer Heuristic & V1/V2 Evals)
//   2. Pure Chance-Node MCTS (exact posterior probability Chance Nodes)
//   3. Root-Determinized ISMCTS (K determinizations, visit-count aggregation)
//
// Compile on Linux:
//   g++ -O3 -std=c++17 -fopenmp -Wall -Wextra -shared -fPIC halali/fast_search.cpp -o halali/libfast_search.so

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

constexpr int BOARD_SIZE = 7;
constexpr int NUM_SQUARES = 49;
constexpr int CENTER_SQ = 24;

constexpr int PLAYER_BLUE = 0;
constexpr int PLAYER_BROWN = 1;

constexpr int ENDGAME_TOTAL_PLIES = 10;
constexpr int MAX_NO_PROGRESS_PLIES = 100;
constexpr int TOTAL_TILES = 48;
constexpr int NUM_BASE_TILES = 7;
constexpr int ACTION_SPACE_SIZE = 1421;

enum TileType : uint8_t {
    EMPTY = 0,
    BEAR = 1,
    FOX = 2,
    LUMBERJACK = 3,
    HUNTER_N = 4,
    HUNTER_E = 5,
    HUNTER_S = 6,
    HUNTER_W = 7,
    PHEASANT = 8,
    DUCK = 9,
    TREE = 10,
    FACE_DOWN = 11,
};

enum BaseTile : int {
    BASE_BEAR = 0,
    BASE_FOX = 1,
    BASE_LUMBERJACK = 2,
    BASE_HUNTER = 3,
    BASE_PHEASANT = 4,
    BASE_DUCK = 5,
    BASE_TREE = 6,
};

constexpr int DR[4] = {-1, 0, 1, 0};
constexpr int DC[4] = {0, 1, 0, -1};

constexpr int16_t TILE_POINTS[12] = {
    0,   // EMPTY
    10,  // BEAR
    5,   // FOX
    5,   // LUMBERJACK
    5,   // HUNTER_N
    5,   // HUNTER_E
    5,   // HUNTER_S
    5,   // HUNTER_W
    3,   // PHEASANT
    2,   // DUCK
    2,   // TREE
    0,   // FACE_DOWN
};

constexpr int8_t OWNER_NONE = -1;
constexpr int8_t OWNER_BLUE = 0;
constexpr int8_t OWNER_BROWN = 1;
constexpr int8_t OWNER_NEUTRAL = 2;

constexpr int8_t TILE_OWNER[12] = {
    OWNER_NONE,     // EMPTY
    OWNER_BLUE,     // BEAR
    OWNER_BLUE,     // FOX
    OWNER_BROWN,    // LUMBERJACK
    OWNER_BROWN,    // HUNTER_N
    OWNER_BROWN,    // HUNTER_E
    OWNER_BROWN,    // HUNTER_S
    OWNER_BROWN,    // HUNTER_W
    OWNER_NEUTRAL,  // PHEASANT
    OWNER_NEUTRAL,  // DUCK
    OWNER_NEUTRAL,  // TREE
    OWNER_NONE,     // FACE_DOWN
};

constexpr int8_t TILE_TO_BASE[12] = {
    -1,               // EMPTY
    BASE_BEAR,        // BEAR
    BASE_FOX,         // FOX
    BASE_LUMBERJACK,  // LUMBERJACK
    BASE_HUNTER,      // HUNTER_N
    BASE_HUNTER,      // HUNTER_E
    BASE_HUNTER,      // HUNTER_S
    BASE_HUNTER,      // HUNTER_W
    BASE_PHEASANT,    // PHEASANT
    BASE_DUCK,        // DUCK
    BASE_TREE,        // TREE
    -1,               // FACE_DOWN
};

constexpr int EXIT_GATE_SQUARES[4] = {3, 27, 45, 21};
constexpr int EXIT_GATE_R[4] = {0, 3, 6, 3};
constexpr int EXIT_GATE_C[4] = {3, 6, 3, 0};

inline bool is_hunter(uint8_t tile) {
    return tile >= HUNTER_N && tile <= HUNTER_W;
}

inline int hunter_dir(uint8_t tile) {
    return static_cast<int>(tile - HUNTER_N);
}

inline bool is_neutral_bird(uint8_t tile) {
    return tile == PHEASANT || tile == DUCK;
}

inline bool is_moveable_by(uint8_t tile, int player) {
    if (tile == EMPTY || tile == FACE_DOWN || tile == TREE) return false;
    return TILE_OWNER[tile] == player || is_neutral_bird(tile);
}

inline int max_range(uint8_t tile) {
    return (tile == BEAR || tile == LUMBERJACK) ? 1 : 7;
}

inline bool is_exit_dest(int nr, int nc) {
    return (nr == -1 && nc == 3) || (nr == 3 && nc == 7) ||
           (nr == 7 && nc == 3) || (nr == 3 && nc == -1);
}

inline bool can_capture(uint8_t mover, uint8_t target, int dir) {
    if (mover == BEAR) {
        return target == LUMBERJACK || is_hunter(target);
    }
    if (mover == FOX) {
        return target == PHEASANT || target == DUCK;
    }
    if (mover == LUMBERJACK) {
        return target == TREE;
    }
    if (is_hunter(mover)) {
        if (dir != hunter_dir(mover)) return false;
        return target == BEAR || target == FOX || target == PHEASANT || target == DUCK;
    }
    return false;
}

inline int encode_move(int r, int c, int dir, int dist) {
    int plane = 1 + dir * 7 + (dist - 1);
    return plane * NUM_SQUARES + (r * BOARD_SIZE + c);
}

inline uint64_t next_u64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline int manhattan_nearest_gate(int r, int c) {
    int best = 99;
    for (int i = 0; i < 4; ++i) {
        int d = std::abs(r - EXIT_GATE_R[i]) + std::abs(c - EXIT_GATE_C[i]);
        if (d < best) best = d;
    }
    return best;
}

}  // namespace

extern "C" {

struct HalaliState {
    uint8_t board[49];
    uint8_t hidden_board[49];
    int8_t current_player;
    int8_t done;
    int8_t winner;
    int8_t belief_mode;
    int16_t scores[2];
    int8_t face_down_count;
    int8_t unrevealed_counts[7];
    int8_t endgame_plies_left;
    int8_t no_progress_plies;
    int8_t frozen_bird_sq;
    int8_t pingpong_src[2];
    int8_t pingpong_dst[2];
    int8_t blue_own_count;
    int8_t brown_own_count;
    uint16_t ply_count;
};

int halali_search_state_size() {
    return static_cast<int>(sizeof(HalaliState));
}

}  // extern "C"

namespace {

inline int8_t score_winner(const HalaliState& s) {
    if (s.scores[PLAYER_BLUE] > s.scores[PLAYER_BROWN]) return 1;
    if (s.scores[PLAYER_BROWN] > s.scores[PLAYER_BLUE]) return -1;
    return 0;
}

bool has_any_legal_move(const HalaliState& s) {
    if (s.done) return false;
    if (s.face_down_count > 0) return true;

    const int p = s.current_player;
    const int pp_src = s.pingpong_src[p];
    const int pp_dst = s.pingpong_dst[p];
    const bool in_endphase = (s.face_down_count == 0 && s.endgame_plies_left > 0);

    for (int sq = 0; sq < NUM_SQUARES; ++sq) {
        const uint8_t tile = s.board[sq];
        if (!is_moveable_by(tile, p)) continue;
        if (sq == s.frozen_bird_sq) continue;

        const int r = sq / BOARD_SIZE;
        const int c = sq % BOARD_SIZE;
        const int md = max_range(tile);
        const bool is_own = (TILE_OWNER[tile] == p);

        for (int d = 0; d < 4; ++d) {
            const int dr = DR[d];
            const int dc = DC[d];
            for (int dist = 1; dist <= md; ++dist) {
                const int nr = r + dr * dist;
                const int nc = c + dc * dist;
                if (nr >= 0 && nr < BOARD_SIZE && nc >= 0 && nc < BOARD_SIZE) {
                    const int nsq = nr * BOARD_SIZE + nc;
                    const uint8_t target = s.board[nsq];
                    if (target == EMPTY) {
                        if (!(sq == pp_dst && nsq == pp_src)) return true;
                    } else {
                        if (can_capture(tile, target, d) && !(sq == pp_dst && nsq == pp_src)) {
                            return true;
                        }
                        break;
                    }
                } else {
                    if (in_endphase && is_own && is_exit_dest(nr, nc)) return true;
                    break;
                }
            }
        }
    }
    return false;
}

int get_legal_actions(const HalaliState& s, int32_t* actions_out) {
    if (s.done) return 0;
    int count = 0;

    const int p = s.current_player;
    const int pp_src = s.pingpong_src[p];
    const int pp_dst = s.pingpong_dst[p];
    const bool in_endphase = (s.face_down_count == 0 && s.endgame_plies_left > 0);

    for (int sq = 0; sq < NUM_SQUARES; ++sq) {
        const uint8_t tile = s.board[sq];
        if (tile == FACE_DOWN) {
            actions_out[count++] = sq;
            continue;
        }
        if (!is_moveable_by(tile, p)) continue;
        if (sq == s.frozen_bird_sq) continue;

        const int r = sq / BOARD_SIZE;
        const int c = sq % BOARD_SIZE;
        const int md = max_range(tile);
        const bool is_own = (TILE_OWNER[tile] == p);

        for (int d = 0; d < 4; ++d) {
            const int dr = DR[d];
            const int dc = DC[d];
            for (int dist = 1; dist <= md; ++dist) {
                const int nr = r + dr * dist;
                const int nc = c + dc * dist;
                if (nr >= 0 && nr < BOARD_SIZE && nc >= 0 && nc < BOARD_SIZE) {
                    const int nsq = nr * BOARD_SIZE + nc;
                    const uint8_t target = s.board[nsq];
                    if (target == EMPTY) {
                        if (!(sq == pp_dst && nsq == pp_src)) {
                            actions_out[count++] = encode_move(r, c, d, dist);
                        }
                    } else {
                        if (can_capture(tile, target, d) && !(sq == pp_dst && nsq == pp_src)) {
                            actions_out[count++] = encode_move(r, c, d, dist);
                        }
                        break;
                    }
                } else {
                    if (in_endphase && is_own && is_exit_dest(nr, nc)) {
                        actions_out[count++] = encode_move(r, c, d, dist);
                    }
                    break;
                }
            }
        }
    }
    return count;
}

void finalize_ply(HalaliState& s, bool was_in_endphase) {
    if (was_in_endphase) {
        s.endgame_plies_left -= 1;
    } else if (s.face_down_count == 0) {
        s.endgame_plies_left = ENDGAME_TOTAL_PLIES;
    }

    s.current_player = 1 - s.current_player;
    s.ply_count += 1;

    if (s.no_progress_plies >= MAX_NO_PROGRESS_PLIES) {
        s.done = 1;
        s.winner = 0;
        return;
    }

    if (s.face_down_count == 0 &&
        (s.endgame_plies_left == 0 || s.blue_own_count == 0 || s.brown_own_count == 0)) {
        s.done = 1;
        s.winner = score_winner(s);
        return;
    }

    if (!has_any_legal_move(s)) {
        s.done = 1;
        s.winner = score_winner(s);
    }
}

void apply_flip_transition(HalaliState& s, int sq, uint8_t tile_type) {
    const int8_t base = TILE_TO_BASE[tile_type];
    const bool was_in_endphase = (s.face_down_count == 0);
    s.board[sq] = tile_type;
    s.hidden_board[sq] = EMPTY;
    s.face_down_count -= 1;
    s.unrevealed_counts[base] -= 1;

    const int8_t owner = TILE_OWNER[tile_type];
    if (owner == OWNER_BLUE) {
        s.blue_own_count += 1;
    } else if (owner == OWNER_BROWN) {
        s.brown_own_count += 1;
    }

    const int p = s.current_player;
    s.pingpong_src[p] = -1;
    s.pingpong_dst[p] = -1;
    s.frozen_bird_sq = is_neutral_bird(tile_type) ? static_cast<int8_t>(sq) : -1;
    s.no_progress_plies = 0;

    finalize_ply(s, was_in_endphase);
}

void apply_step(HalaliState& s, int32_t action_id) {
    const int plane = action_id / NUM_SQUARES;
    const int sq = action_id % NUM_SQUARES;
    if (plane == 0) {
        apply_flip_transition(s, sq, s.hidden_board[sq]);
        return;
    }

    const int idx = plane - 1;
    const int dir = idx / 7;
    const int dist = (idx % 7) + 1;
    const int r = sq / BOARD_SIZE;
    const int c = sq % BOARD_SIZE;

    const int p = s.current_player;
    const uint8_t tile = s.board[sq];
    const int nr = r + DR[dir] * dist;
    const int nc = c + DC[dir] * dist;
    const bool was_in_endphase = (s.face_down_count == 0);
    const bool is_own = (TILE_OWNER[tile] == p);

    if (nr < 0 || nr >= BOARD_SIZE || nc < 0 || nc >= BOARD_SIZE) {
        s.board[sq] = EMPTY;
        s.scores[p] += TILE_POINTS[tile];
        if (p == PLAYER_BLUE) {
            s.blue_own_count -= 1;
        } else {
            s.brown_own_count -= 1;
        }
        s.pingpong_src[p] = -1;
        s.pingpong_dst[p] = -1;
        s.frozen_bird_sq = -1;
        s.no_progress_plies = 0;
        finalize_ply(s, was_in_endphase);
        return;
    }

    const int nsq = nr * BOARD_SIZE + nc;
    const uint8_t target = s.board[nsq];
    bool captured = false;
    if (target != EMPTY) {
        captured = true;
        s.scores[p] += TILE_POINTS[target];
        const int8_t target_owner = TILE_OWNER[target];
        if (target_owner == OWNER_BLUE) {
            s.blue_own_count -= 1;
        } else if (target_owner == OWNER_BROWN) {
            s.brown_own_count -= 1;
        }
        const int opp = 1 - p;
        if (nsq == s.pingpong_dst[opp]) {
            s.pingpong_src[opp] = -1;
            s.pingpong_dst[opp] = -1;
        }
    }

    s.board[nsq] = tile;
    s.board[sq] = EMPTY;

    if (is_own) {
        s.pingpong_src[p] = static_cast<int8_t>(sq);
        s.pingpong_dst[p] = static_cast<int8_t>(nsq);
    } else {
        s.pingpong_src[p] = -1;
        s.pingpong_dst[p] = -1;
    }

    s.frozen_bird_sq = is_neutral_bird(tile) ? static_cast<int8_t>(nsq) : -1;
    if (captured) {
        s.no_progress_plies = 0;
    } else {
        s.no_progress_plies += 1;
    }

    finalize_ply(s, was_in_endphase);
}

int get_flip_outcomes(const HalaliState& s, uint8_t* tiles_out, float* probs_out) {
    if (s.face_down_count <= 0) return 0;
    const float total = static_cast<float>(s.face_down_count);
    int n = 0;

    // Ordered from highest to lowest probability for better cache/branch locality
    if (s.unrevealed_counts[BASE_TREE] > 0) {
        tiles_out[n] = TREE;
        probs_out[n++] = s.unrevealed_counts[BASE_TREE] / total;
    }
    if (s.unrevealed_counts[BASE_PHEASANT] > 0) {
        tiles_out[n] = PHEASANT;
        probs_out[n++] = s.unrevealed_counts[BASE_PHEASANT] / total;
    }
    if (s.unrevealed_counts[BASE_DUCK] > 0) {
        tiles_out[n] = DUCK;
        probs_out[n++] = s.unrevealed_counts[BASE_DUCK] / total;
    }
    if (s.unrevealed_counts[BASE_FOX] > 0) {
        tiles_out[n] = FOX;
        probs_out[n++] = s.unrevealed_counts[BASE_FOX] / total;
    }
    if (s.unrevealed_counts[BASE_HUNTER] > 0) {
        const float p_h = (s.unrevealed_counts[BASE_HUNTER] / total) * 0.25f;
        for (int d = 0; d < 4; ++d) {
            tiles_out[n] = static_cast<uint8_t>(HUNTER_N + d);
            probs_out[n++] = p_h;
        }
    }
    if (s.unrevealed_counts[BASE_BEAR] > 0) {
        tiles_out[n] = BEAR;
        probs_out[n++] = s.unrevealed_counts[BASE_BEAR] / total;
    }
    if (s.unrevealed_counts[BASE_LUMBERJACK] > 0) {
        tiles_out[n] = LUMBERJACK;
        probs_out[n++] = s.unrevealed_counts[BASE_LUMBERJACK] / total;
    }
    return n;
}

uint8_t sample_belief_tile(const HalaliState& s, uint64_t& rng) {
    const int total = s.face_down_count;
    int r = static_cast<int>(next_u64(rng) % static_cast<uint64_t>(total));
    for (int b = 0; b < NUM_BASE_TILES; ++b) {
        const int cnt = s.unrevealed_counts[b];
        if (r < cnt) {
            switch (b) {
                case BASE_BEAR: return BEAR;
                case BASE_FOX: return FOX;
                case BASE_LUMBERJACK: return LUMBERJACK;
                case BASE_HUNTER: return static_cast<uint8_t>(HUNTER_N + (next_u64(rng) & 3ULL));
                case BASE_PHEASANT: return PHEASANT;
                case BASE_DUCK: return DUCK;
                case BASE_TREE: return TREE;
            }
        }
        r -= cnt;
    }
    return TREE;
}

bool is_threatened_by(const HalaliState& s, int sq, int attacker) {
    const int r = sq / BOARD_SIZE;
    const int c = sq % BOARD_SIZE;
    if (attacker == PLAYER_BROWN) {
        for (int d = 0; d < 4; ++d) {
            const int opp_dir = (d + 2) & 3;
            const int dr = DR[d], dc = DC[d];
            for (int dist = 1; dist < BOARD_SIZE; ++dist) {
                const int nr = r + dr * dist;
                const int nc = c + dc * dist;
                if (nr < 0 || nr >= BOARD_SIZE || nc < 0 || nc >= BOARD_SIZE) break;
                const uint8_t t = s.board[nr * BOARD_SIZE + nc];
                if (t == EMPTY) continue;
                if (is_hunter(t) && hunter_dir(t) == opp_dir) return true;
                break;
            }
        }
        return false;
    } else {
        for (int d = 0; d < 4; ++d) {
            const int nr = r + DR[d];
            const int nc = c + DC[d];
            if (nr >= 0 && nr < BOARD_SIZE && nc >= 0 && nc < BOARD_SIZE) {
                if (s.board[nr * BOARD_SIZE + nc] == BEAR) return true;
            }
        }
        return false;
    }
}

// Fast tactical leaf evaluator from `perspective`'s point of view.
float evaluate_state(const HalaliState& s, int perspective) {
    if (s.done) {
        if (s.winner == 0) return 0.0f;
        const float win_sign = ((s.winner == 1 && perspective == PLAYER_BLUE) ||
                                (s.winner == -1 && perspective == PLAYER_BROWN))
                                   ? 1.0f
                                   : -1.0f;
        const float margin = static_cast<float>(s.scores[perspective] - s.scores[1 - perspective]);
        return win_sign * 10000.0f + margin * 0.5f;
    }

    const int next_p = s.current_player;
    const int fd = s.face_down_count;
    const bool in_endphase = (fd == 0 && s.endgame_plies_left > 0);
    const float reveal_progress = 1.0f - (fd / 48.0f);

    float val_blue = static_cast<float>(s.scores[PLAYER_BLUE] - s.scores[PLAYER_BROWN]) * 1.15f;

    int blue_moves_left = 99;
    int brown_moves_left = 99;
    if (in_endphase) {
        blue_moves_left = (s.endgame_plies_left + (next_p == PLAYER_BLUE ? 1 : 0)) / 2;
        brown_moves_left = (s.endgame_plies_left + (next_p == PLAYER_BROWN ? 1 : 0)) / 2;
    }

    int blue_mobility = 0;
    int brown_mobility = 0;
    int blue_foxes = 0;
    int brown_ljs = 0;
    int brown_hunters = 0;

    for (int sq = 0; sq < NUM_SQUARES; ++sq) {
        const uint8_t t = s.board[sq];
        if (t == EMPTY || t == FACE_DOWN || t == TREE || t == PHEASANT || t == DUCK) {
            continue;
        }
        const int r = sq / BOARD_SIZE;
        const int c = sq % BOARD_SIZE;

        if (t == BEAR) {
            val_blue += 6.2f;
            const int d_gate = manhattan_nearest_gate(r, c);
            if (in_endphase) {
                if (d_gate + 1 <= blue_moves_left) {
                    val_blue += 5.2f - 0.85f * d_gate;
                } else {
                    val_blue -= 1.5f;
                }
            } else {
                val_blue += reveal_progress * (3.2f - 0.55f * d_gate);
            }

            if (is_threatened_by(s, sq, PLAYER_BROWN)) {
                val_blue -= (next_p == PLAYER_BROWN) ? 7.8f : 2.6f;
            }

            for (int d = 0; d < 4; ++d) {
                const int nr = r + DR[d];
                const int nc = c + DC[d];
                if (nr >= 0 && nr < BOARD_SIZE && nc >= 0 && nc < BOARD_SIZE) {
                    const uint8_t nt = s.board[nr * BOARD_SIZE + nc];
                    if (nt == EMPTY) {
                        ++blue_mobility;
                    } else if (nt == LUMBERJACK || is_hunter(nt)) {
                        val_blue += (next_p == PLAYER_BLUE) ? 3.8f : 1.4f;
                    }
                }
            }
        } else if (t == FOX) {
            ++blue_foxes;
            val_blue += 3.2f;
            if (r == 3 || c == 3) {
                val_blue += 0.6f + 0.8f * reveal_progress;
            }
            if (is_threatened_by(s, sq, PLAYER_BROWN)) {
                val_blue -= (next_p == PLAYER_BROWN) ? 4.0f : 1.3f;
            }
            for (int d = 0; d < 4; ++d) {
                const int dr = DR[d], dc = DC[d];
                for (int dist = 1; dist < BOARD_SIZE; ++dist) {
                    const int nr = r + dr * dist;
                    const int nc = c + dc * dist;
                    if (nr < 0 || nr >= BOARD_SIZE || nc < 0 || nc >= BOARD_SIZE) break;
                    const uint8_t nt = s.board[nr * BOARD_SIZE + nc];
                    if (nt == EMPTY) {
                        ++blue_mobility;
                    } else {
                        if (nt == PHEASANT) {
                            val_blue += (next_p == PLAYER_BLUE) ? 2.1f : 0.7f;
                        } else if (nt == DUCK) {
                            val_blue += (next_p == PLAYER_BLUE) ? 1.4f : 0.5f;
                        }
                        break;
                    }
                }
            }
        } else if (t == LUMBERJACK) {
            ++brown_ljs;
            val_blue -= 2.8f;
            const int d_gate = manhattan_nearest_gate(r, c);
            if (in_endphase) {
                if (d_gate + 1 <= brown_moves_left) {
                    val_blue -= (2.8f - 0.45f * d_gate);
                } else {
                    val_blue += 0.8f;
                }
            } else {
                val_blue -= reveal_progress * (1.4f - 0.25f * d_gate);
            }

            if (is_threatened_by(s, sq, PLAYER_BLUE)) {
                val_blue += (next_p == PLAYER_BLUE) ? 4.0f : 1.4f;
            }
            for (int d = 0; d < 4; ++d) {
                const int nr = r + DR[d];
                const int nc = c + DC[d];
                if (nr >= 0 && nr < BOARD_SIZE && nc >= 0 && nc < BOARD_SIZE) {
                    const uint8_t nt = s.board[nr * BOARD_SIZE + nc];
                    if (nt == EMPTY) {
                        ++brown_mobility;
                    } else if (nt == TREE) {
                        val_blue -= (next_p == PLAYER_BROWN) ? 1.5f : 0.6f;
                    }
                }
            }
        } else if (is_hunter(t)) {
            ++brown_hunters;
            val_blue -= 3.6f;
            const int hd = hunter_dir(t);
            if (r == 3 || c == 3) {
                val_blue -= (0.6f + 0.8f * reveal_progress);
            }
            if (is_threatened_by(s, sq, PLAYER_BLUE)) {
                val_blue += (next_p == PLAYER_BLUE) ? 4.2f : 1.4f;
            }
            for (int d = 0; d < 4; ++d) {
                const int dr = DR[d], dc = DC[d];
                for (int dist = 1; dist < BOARD_SIZE; ++dist) {
                    const int nr = r + dr * dist;
                    const int nc = c + dc * dist;
                    if (nr < 0 || nr >= BOARD_SIZE || nc < 0 || nc >= BOARD_SIZE) break;
                    const uint8_t nt = s.board[nr * BOARD_SIZE + nc];
                    if (nt == EMPTY) {
                        ++brown_mobility;
                    } else {
                        if (d == hd) {
                            if (nt == BEAR) {
                                val_blue -= (next_p == PLAYER_BROWN) ? 6.8f : 2.3f;
                            } else if (nt == FOX) {
                                val_blue -= (next_p == PLAYER_BROWN) ? 3.5f : 1.2f;
                            } else if (nt == PHEASANT) {
                                val_blue -= (next_p == PLAYER_BROWN) ? 2.1f : 0.7f;
                            } else if (nt == DUCK) {
                                val_blue -= (next_p == PLAYER_BROWN) ? 1.4f : 0.5f;
                            }
                        }
                        break;
                    }
                }
            }
        }
    }

    val_blue += 0.06f * static_cast<float>(blue_mobility - brown_mobility);
    if (fd > 0) {
        const int trees = s.unrevealed_counts[BASE_TREE];
        const int birds = s.unrevealed_counts[BASE_PHEASANT] + s.unrevealed_counts[BASE_DUCK];
        val_blue -= 0.12f * static_cast<float>(std::min(brown_ljs, trees));
        val_blue += 0.08f * static_cast<float>(std::min(blue_foxes, birds));
        val_blue -= 0.08f * static_cast<float>(std::min(brown_hunters, birds));
    }

    return (perspective == PLAYER_BLUE) ? val_blue : -val_blue;
}

// Independent Strategy-Tuned Evaluator V2 (100% belief-only, zero-cheating):
// Stronger Bear exit-staging bonus, Hunter crossfire/line-of-fire coverage,
// early tree-shielding bonus for Brown, and neutral-bird denial bonus.
float evaluate_state_v2(const HalaliState& s, int perspective) {
    if (s.done) {
        if (s.winner == 0) return 0.0f;
        const float win_sign = ((s.winner == 1 && perspective == PLAYER_BLUE) ||
                                (s.winner == -1 && perspective == PLAYER_BROWN))
                                   ? 1.0f
                                   : -1.0f;
        const float margin = static_cast<float>(s.scores[perspective] - s.scores[1 - perspective]);
        return win_sign * 10000.0f + margin * 0.5f;
    }

    const int next_p = s.current_player;
    const int fd = s.face_down_count;
    const bool in_endphase = (fd == 0 && s.endgame_plies_left > 0);
    const float reveal_progress = 1.0f - (fd / 48.0f);

    float val_blue = static_cast<float>(s.scores[PLAYER_BLUE] - s.scores[PLAYER_BROWN]) * 1.25f;

    int blue_moves_left = 99;
    int brown_moves_left = 99;
    if (in_endphase) {
        blue_moves_left = (s.endgame_plies_left + (next_p == PLAYER_BLUE ? 1 : 0)) / 2;
        brown_moves_left = (s.endgame_plies_left + (next_p == PLAYER_BROWN ? 1 : 0)) / 2;
    }

    // Precompute Hunter aimed lines-of-fire and Fox capture rays for crossfire & bird denial
    uint8_t hunter_lof[NUM_SQUARES];
    uint8_t fox_lof[NUM_SQUARES];
    std::memset(hunter_lof, 0, sizeof(hunter_lof));
    std::memset(fox_lof, 0, sizeof(fox_lof));

    int blue_mobility = 0;
    int brown_mobility = 0;
    int blue_foxes = 0;
    int brown_ljs = 0;
    int brown_hunters = 0;

    for (int sq = 0; sq < NUM_SQUARES; ++sq) {
        const uint8_t t = s.board[sq];
        if (t == FOX) {
            const int r = sq / BOARD_SIZE;
            const int c = sq % BOARD_SIZE;
            for (int d = 0; d < 4; ++d) {
                const int dr = DR[d], dc = DC[d];
                for (int dist = 1; dist < BOARD_SIZE; ++dist) {
                    const int nr = r + dr * dist;
                    const int nc = c + dc * dist;
                    if (nr < 0 || nr >= BOARD_SIZE || nc < 0 || nc >= BOARD_SIZE) break;
                    const int nsq = nr * BOARD_SIZE + nc;
                    fox_lof[nsq] = 1;
                    if (s.board[nsq] != EMPTY) break;
                }
            }
        } else if (is_hunter(t)) {
            const int r = sq / BOARD_SIZE;
            const int c = sq % BOARD_SIZE;
            const int hd = hunter_dir(t);
            const int dr = DR[hd], dc = DC[hd];
            int lof_len = 0;
            bool watches_gate = false;
            for (int dist = 1; dist < BOARD_SIZE; ++dist) {
                const int nr = r + dr * dist;
                const int nc = c + dc * dist;
                if (nr < 0 || nr >= BOARD_SIZE || nc < 0 || nc >= BOARD_SIZE) break;
                const int nsq = nr * BOARD_SIZE + nc;
                if (hunter_lof[nsq] < 255) hunter_lof[nsq] += 1;
                if (nsq == 3 || nsq == 27 || nsq == 45 || nsq == 21) watches_gate = true;
                if (s.board[nsq] != EMPTY) break;
                ++lof_len;
            }
            val_blue -= 0.14f * static_cast<float>(lof_len);
            if (watches_gate) val_blue -= 0.55f;
        }
    }

    int crossfire_squares = 0;
    for (int sq = 0; sq < NUM_SQUARES; ++sq) {
        if (hunter_lof[sq] >= 2) ++crossfire_squares;
    }
    val_blue -= 0.25f * static_cast<float>(crossfire_squares);

    for (int sq = 0; sq < NUM_SQUARES; ++sq) {
        const uint8_t t = s.board[sq];
        if (t == EMPTY || t == FACE_DOWN || t == TREE) continue;

        const int r = sq / BOARD_SIZE;
        const int c = sq % BOARD_SIZE;

        if (t == BEAR) {
            val_blue += 6.8f;
            const int d_gate = manhattan_nearest_gate(r, c);
            if (in_endphase) {
                if (d_gate + 1 <= blue_moves_left) {
                    val_blue += 6.8f - 1.05f * static_cast<float>(d_gate);
                } else {
                    val_blue -= 2.4f;
                }
            } else {
                const float bear_stage = (fd <= 24)
                                             ? (0.45f + 0.55f * (1.0f - static_cast<float>(fd) / 24.0f))
                                             : (0.35f * reveal_progress);
                val_blue += bear_stage * (4.6f - 0.80f * static_cast<float>(d_gate));
                if (d_gate == 0 && fd <= 20) {
                    val_blue += 1.2f;
                } else if (d_gate == 1 && fd <= 16) {
                    val_blue += 0.60f;
                }
                // Encourage Bear to pressure nearby Hunters/Lumberjacks when not under fire
                if (hunter_lof[sq] == 0) {
                    for (int dr2 = -2; dr2 <= 2; ++dr2) {
                        for (int dc2 = -2; dc2 <= 2; ++dc2) {
                            const int md = std::abs(dr2) + std::abs(dc2);
                            if (md == 0 || md > 2) continue;
                            const int nr = r + dr2, nc = c + dc2;
                            if (nr >= 0 && nr < BOARD_SIZE && nc >= 0 && nc < BOARD_SIZE) {
                                const uint8_t nt = s.board[nr * BOARD_SIZE + nc];
                                if (nt == LUMBERJACK || is_hunter(nt)) {
                                    val_blue += (md == 1) ? 0.5f : 0.35f;
                                }
                            }
                        }
                    }
                }
            }

            if (hunter_lof[sq] > 0) {
                val_blue -= (next_p == PLAYER_BROWN) ? 8.5f : 2.9f;
                if (hunter_lof[sq] >= 2) val_blue -= 2.2f;
            }

            int safe_adj = 0;
            for (int d = 0; d < 4; ++d) {
                const int nr = r + DR[d];
                const int nc = c + DC[d];
                if (nr >= 0 && nr < BOARD_SIZE && nc >= 0 && nc < BOARD_SIZE) {
                    const int nsq = nr * BOARD_SIZE + nc;
                    const uint8_t nt = s.board[nsq];
                    if (nt == EMPTY) {
                        ++blue_mobility;
                        if (hunter_lof[nsq] == 0) ++safe_adj;
                    } else if (nt == LUMBERJACK || is_hunter(nt)) {
                        val_blue += (next_p == PLAYER_BLUE) ? 4.0f : 1.5f;
                        if (hunter_lof[nsq] == 0) ++safe_adj;
                    }
                }
            }
            if (hunter_lof[sq] > 0 && safe_adj == 0) {
                val_blue -= 2.5f;
            }
        } else if (t == FOX) {
            ++blue_foxes;
            val_blue += 3.4f;
            if (r == 3 || c == 3) {
                val_blue += 0.7f + 0.85f * reveal_progress;
            }
            if (hunter_lof[sq] > 0) {
                val_blue -= (next_p == PLAYER_BROWN) ? 4.3f : 1.4f;
                if (hunter_lof[sq] >= 2) val_blue -= 0.9f;
            }
            for (int d = 0; d < 4; ++d) {
                const int dr = DR[d], dc = DC[d];
                for (int dist = 1; dist < BOARD_SIZE; ++dist) {
                    const int nr = r + dr * dist;
                    const int nc = c + dc * dist;
                    if (nr < 0 || nr >= BOARD_SIZE || nc < 0 || nc >= BOARD_SIZE) break;
                    const uint8_t nt = s.board[nr * BOARD_SIZE + nc];
                    if (nt == EMPTY) {
                        ++blue_mobility;
                    } else {
                        if (nt == PHEASANT) {
                            val_blue += (next_p == PLAYER_BLUE) ? 2.3f : 0.8f;
                        } else if (nt == DUCK) {
                            val_blue += (next_p == PLAYER_BLUE) ? 1.5f : 0.55f;
                        }
                        break;
                    }
                }
            }
        } else if (t == LUMBERJACK) {
            ++brown_ljs;
            val_blue -= 3.0f;
            const int d_gate = manhattan_nearest_gate(r, c);
            if (in_endphase) {
                if (d_gate + 1 <= brown_moves_left) {
                    val_blue -= (3.1f - 0.50f * static_cast<float>(d_gate));
                } else {
                    val_blue += 0.9f;
                }
            } else {
                val_blue -= reveal_progress * (1.5f - 0.25f * static_cast<float>(d_gate));
            }

            if (is_threatened_by(s, sq, PLAYER_BLUE)) {
                val_blue += (next_p == PLAYER_BLUE) ? 4.2f : 1.5f;
            }
            bool adj_tree = false;
            for (int d = 0; d < 4; ++d) {
                const int nr = r + DR[d];
                const int nc = c + DC[d];
                if (nr >= 0 && nr < BOARD_SIZE && nc >= 0 && nc < BOARD_SIZE) {
                    const uint8_t nt = s.board[nr * BOARD_SIZE + nc];
                    if (nt == EMPTY) {
                        ++brown_mobility;
                    } else if (nt == TREE) {
                        adj_tree = true;
                        val_blue -= (next_p == PLAYER_BROWN) ? 2.0f : 0.75f;
                    }
                }
            }
            if (!adj_tree && fd > 8) {
                // Early tree-staging bonus if a Tree is within 2 steps
                for (int dr2 = -2; dr2 <= 2; ++dr2) {
                    for (int dc2 = -2; dc2 <= 2; ++dc2) {
                        if (std::abs(dr2) + std::abs(dc2) != 2) continue;
                        const int nr = r + dr2, nc = c + dc2;
                        if (nr >= 0 && nr < BOARD_SIZE && nc >= 0 && nc < BOARD_SIZE) {
                            if (s.board[nr * BOARD_SIZE + nc] == TREE) {
                                val_blue -= 0.30f;
                                dr2 = 3;
                                break;
                            }
                        }
                    }
                }
            }
        } else if (is_hunter(t)) {
            ++brown_hunters;
            val_blue -= 3.9f;
            const int hd = hunter_dir(t);
            if (r == 3 || c == 3) {
                val_blue -= (0.7f + 0.85f * reveal_progress);
            }
            if (is_threatened_by(s, sq, PLAYER_BLUE)) {
                val_blue += (next_p == PLAYER_BLUE) ? 4.5f : 1.5f;
            }
            // Early tree-shielding bonus on Hunter's non-aimed flanks
            if (fd > 12) {
                for (int d = 0; d < 4; ++d) {
                    if (d == hd) continue;
                    const int nr = r + DR[d], nc = c + DC[d];
                    if (nr >= 0 && nr < BOARD_SIZE && nc >= 0 && nc < BOARD_SIZE) {
                        const uint8_t nt = s.board[nr * BOARD_SIZE + nc];
                        if (nt == TREE) val_blue -= 0.50f;
                        else if (nt == FACE_DOWN) val_blue -= 0.16f;
                    }
                }
            }
            for (int d = 0; d < 4; ++d) {
                const int dr = DR[d], dc = DC[d];
                for (int dist = 1; dist < BOARD_SIZE; ++dist) {
                    const int nr = r + dr * dist;
                    const int nc = c + dc * dist;
                    if (nr < 0 || nr >= BOARD_SIZE || nc < 0 || nc >= BOARD_SIZE) break;
                    const uint8_t nt = s.board[nr * BOARD_SIZE + nc];
                    if (nt == EMPTY) {
                        ++brown_mobility;
                    } else {
                        if (d == hd) {
                            if (nt == BEAR) {
                                val_blue -= (next_p == PLAYER_BROWN) ? 7.2f : 2.5f;
                            } else if (nt == FOX) {
                                val_blue -= (next_p == PLAYER_BROWN) ? 3.7f : 1.3f;
                            } else if (nt == PHEASANT) {
                                val_blue -= (next_p == PLAYER_BROWN) ? 2.2f : 0.75f;
                            } else if (nt == DUCK) {
                                val_blue -= (next_p == PLAYER_BROWN) ? 1.5f : 0.55f;
                            }
                        }
                        break;
                    }
                }
            }
        } else if (t == PHEASANT || t == DUCK) {
            const float bird_w = (t == PHEASANT) ? 0.65f : 0.45f;
            const bool in_fox = (fox_lof[sq] != 0);
            const bool in_hun = (hunter_lof[sq] != 0);
            if (in_fox && !in_hun) {
                // Frozen bird on Blue's turn means Brown can deny it on the next reply
                val_blue += (sq == s.frozen_bird_sq && next_p == PLAYER_BLUE) ? (bird_w * 0.45f) : bird_w;
            } else if (in_hun && !in_fox) {
                val_blue -= (sq == s.frozen_bird_sq && next_p == PLAYER_BROWN) ? (bird_w * 0.45f) : bird_w;
            }
        }
    }

    // Neutral-bird denial bonus when one side lacks capturers
    if (fd <= 24) {
        if (blue_foxes == 0 && brown_hunters > 0) {
            for (int sq = 0; sq < NUM_SQUARES; ++sq) {
                const uint8_t t = s.board[sq];
                if ((t == PHEASANT || t == DUCK) && hunter_lof[sq] == 0) {
                    val_blue += (t == PHEASANT) ? 0.40f : 0.25f;
                }
            }
        } else if (brown_hunters == 0 && blue_foxes > 0) {
            for (int sq = 0; sq < NUM_SQUARES; ++sq) {
                const uint8_t t = s.board[sq];
                if ((t == PHEASANT || t == DUCK) && fox_lof[sq] == 0) {
                    val_blue -= (t == PHEASANT) ? 0.40f : 0.25f;
                }
            }
        }
    }

    val_blue += 0.07f * static_cast<float>(blue_mobility - brown_mobility);
    if (fd > 0) {
        const int trees = s.unrevealed_counts[BASE_TREE];
        const int birds = s.unrevealed_counts[BASE_PHEASANT] + s.unrevealed_counts[BASE_DUCK];
        val_blue -= 0.14f * static_cast<float>(std::min(brown_ljs, trees));
        val_blue += 0.09f * static_cast<float>(std::min(blue_foxes, birds));
        val_blue -= 0.09f * static_cast<float>(std::min(brown_hunters, birds));
    }

    return (perspective == PLAYER_BLUE) ? val_blue : -val_blue;
}

inline float evaluate_state_with_mode(const HalaliState& s, int perspective, int32_t eval_mode) {
    return (eval_mode == 1) ? evaluate_state_v2(s, perspective) : evaluate_state(s, perspective);
}

// ============================================================================
// 1. Expecti-AlphaBeta with Zobrist TT, Killer Heuristic & Tactical Flip Pruning
// ============================================================================

struct ScoredAction {
    int32_t action;
    int32_t order_score;
};

constexpr size_t TT_SIZE = 1u << 15;
constexpr size_t TT_MASK = TT_SIZE - 1;
constexpr int MAX_SEARCH_PLY = 16;

constexpr uint8_t TT_EMPTY = 0;
constexpr uint8_t TT_EXACT = 1;
constexpr uint8_t TT_LOWER = 2;
constexpr uint8_t TT_UPPER = 3;

struct TTEntry {
    uint64_t key;
    float value;
    int16_t best_action;
    int8_t depth;
    uint8_t flag;
    uint16_t gen;
    uint16_t pad;
};

struct ZobristTables {
    uint64_t board[NUM_SQUARES][12];
    uint64_t player;
    ZobristTables() {
        uint64_t seed = 0x517cc1b727220a95ULL;
        for (int sq = 0; sq < NUM_SQUARES; ++sq) {
            for (int t = 0; t < 12; ++t) {
                board[sq][t] = next_u64(seed);
            }
        }
        player = next_u64(seed);
    }
};

inline uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

uint64_t compute_zobrist(const HalaliState& s) {
    static const ZobristTables Z;
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (int sq = 0; sq < NUM_SQUARES; ++sq) {
        h ^= Z.board[sq][s.board[sq]];
    }
    if (s.current_player) h ^= Z.player;
    const uint64_t score_pack =
        static_cast<uint64_t>(static_cast<uint16_t>(s.scores[0])) |
        (static_cast<uint64_t>(static_cast<uint16_t>(s.scores[1])) << 16) |
        (static_cast<uint64_t>(static_cast<uint8_t>(s.face_down_count)) << 32) |
        (static_cast<uint64_t>(static_cast<uint8_t>(s.endgame_plies_left)) << 40) |
        (static_cast<uint64_t>(static_cast<uint8_t>(s.frozen_bird_sq)) << 48) |
        (static_cast<uint64_t>(static_cast<uint8_t>(s.no_progress_plies)) << 56);
    h ^= mix64(score_pack);

    uint64_t unrev_pack = 0;
    for (int i = 0; i < NUM_BASE_TILES; ++i) {
        unrev_pack |= static_cast<uint64_t>(static_cast<uint8_t>(s.unrevealed_counts[i])) << (i * 8);
    }
    unrev_pack |= static_cast<uint64_t>(static_cast<uint8_t>(s.done)) << 56;
    h ^= mix64(unrev_pack);

    const uint64_t pp_pack =
        static_cast<uint64_t>(static_cast<uint8_t>(s.pingpong_src[0])) |
        (static_cast<uint64_t>(static_cast<uint8_t>(s.pingpong_dst[0])) << 8) |
        (static_cast<uint64_t>(static_cast<uint8_t>(s.pingpong_src[1])) << 16) |
        (static_cast<uint64_t>(static_cast<uint8_t>(s.pingpong_dst[1])) << 24) |
        (static_cast<uint64_t>(static_cast<uint8_t>(s.winner)) << 32);
    h ^= mix64(pp_pack);
    return h;
}

struct SearchCtx {
    std::vector<TTEntry> tt;
    int32_t killers[MAX_SEARCH_PLY][2];
    uint16_t gen = 0;
    int32_t eval_mode = 0;

    SearchCtx() : tt(TT_SIZE) {
        std::memset(tt.data(), 0, TT_SIZE * sizeof(TTEntry));
        std::memset(killers, -1, sizeof(killers));
    }

    void begin_search(int32_t mode) {
        eval_mode = mode;
        ++gen;
        if (gen == 0) {
            std::memset(tt.data(), 0, TT_SIZE * sizeof(TTEntry));
            gen = 1;
        }
        std::memset(killers, -1, sizeof(killers));
    }

    inline void add_killer(int ply, int32_t act) {
        if (ply >= 0 && ply < MAX_SEARCH_PLY && act >= NUM_SQUARES) {
            if (killers[ply][0] != act) {
                killers[ply][1] = killers[ply][0];
                killers[ply][0] = act;
            }
        }
    }
};

thread_local SearchCtx t_ab_ctx;

int flip_relevance_score(const HalaliState& s, int sq, int& zone_out) {
    const int r = sq / BOARD_SIZE;
    const int c = sq % BOARD_SIZE;
    int rel = 0;

    for (int d = 0; d < 4; ++d) {
        const int opp_dir = (d + 2) & 3;
        const int dr = DR[d], dc = DC[d];
        for (int dist = 1; dist < BOARD_SIZE; ++dist) {
            const int nr = r + dr * dist;
            const int nc = c + dc * dist;
            if (nr < 0 || nr >= BOARD_SIZE || nc < 0 || nc >= BOARD_SIZE) break;
            const uint8_t t = s.board[nr * BOARD_SIZE + nc];
            if (t == EMPTY) continue;
            if (dist == 1 && (t == BEAR || t == LUMBERJACK || t == TREE)) {
                rel += 4;
            }
            if (is_hunter(t) && hunter_dir(t) == opp_dir) {
                rel += 6;
            } else if (t == FOX) {
                rel += 2;
            }
            break;
        }
    }

    if (sq == 3 || sq == 27 || sq == 45 || sq == 21) {
        zone_out = 0;
        rel += 2;
    } else if ((r == 0 || r == 6) && (c == 0 || c == 6)) {
        zone_out = 1;
    } else if (r == 0 || r == 6 || c == 0 || c == 6) {
        zone_out = 2;
    } else if (std::abs(r - 3) + std::abs(c - 3) == 1) {
        zone_out = 3;
        rel += 1;
    } else {
        zone_out = 4;
    }
    return rel;
}

void build_ordered_actions_fast(
    const HalaliState& s,
    int max_flips,
    int32_t eval_mode,
    int32_t tt_move,
    int32_t killer0,
    int32_t killer1,
    ScoredAction* moves_out,
    int& n_moves_out,
    ScoredAction* flips_out,
    int& n_flips_out
) {
    n_moves_out = 0;
    n_flips_out = 0;
    int32_t raw[ACTION_SPACE_SIZE];
    const int n = get_legal_actions(s, raw);

    struct FlipCand {
        int32_t sq;
        int rel;
        int zone;
    };
    FlipCand all_flips[NUM_SQUARES];
    int n_all_flips = 0;

    const int p = s.current_player;
    const int opp = 1 - p;

    for (int i = 0; i < n; ++i) {
        const int32_t act = raw[i];
        if (act < NUM_SQUARES) {
            int zone = 0;
            const int rel = flip_relevance_score(s, act, zone);
            all_flips[n_all_flips++] = {act, rel, zone};
        } else {
            const int plane = act / NUM_SQUARES;
            const int sq = act % NUM_SQUARES;
            const int idx = plane - 1;
            const int dir = idx / 7;
            const int dist = (idx % 7) + 1;
            const int r = sq / BOARD_SIZE;
            const int c = sq % BOARD_SIZE;
            const int nr = r + DR[dir] * dist;
            const int nc = c + DC[dir] * dist;
            const uint8_t tile = s.board[sq];

            int oscore = 0;
            if (act == tt_move) oscore += 50000;
            if (nr < 0 || nr >= BOARD_SIZE || nc < 0 || nc >= BOARD_SIZE) {
                oscore += 2000 + TILE_POINTS[tile] * 20;
            } else {
                const int nsq = nr * BOARD_SIZE + nc;
                const uint8_t target = s.board[nsq];
                if (target != EMPTY) {
                    oscore += 1000 + TILE_POINTS[target] * 20 - TILE_POINTS[tile];
                } else {
                    if (act == killer0) oscore += 500;
                    else if (act == killer1) oscore += 400;
                    if (TILE_OWNER[tile] == p && is_threatened_by(s, sq, opp)) {
                        oscore += 200;
                    }
                    if (tile == BEAR || tile == LUMBERJACK) {
                        const int d_before = manhattan_nearest_gate(r, c);
                        const int d_after = manhattan_nearest_gate(nr, nc);
                        if (d_after < d_before) oscore += (eval_mode == 1 && tile == BEAR) ? 45 : 20;
                    } else if (eval_mode == 1 && is_neutral_bird(tile)) {
                        if (is_threatened_by(s, sq, opp)) oscore += 30;
                    }
                }
            }
            moves_out[n_moves_out++] = {act, oscore};
        }
    }

    std::sort(moves_out, moves_out + n_moves_out, [](const ScoredAction& a, const ScoredAction& b) {
        return a.order_score > b.order_score;
    });

    const int eff_max_flips = (n_moves_out == 0 && n_all_flips > 0) ? std::max(1, max_flips) : max_flips;
    if (eff_max_flips <= 0 || n_all_flips == 0) {
        return;
    }

    if (n_all_flips <= eff_max_flips) {
        for (int i = 0; i < n_all_flips; ++i) {
            int oscore = all_flips[i].rel;
            if (all_flips[i].sq == tt_move) oscore += 50000;
            flips_out[n_flips_out++] = {all_flips[i].sq, oscore};
        }
        std::sort(flips_out, flips_out + n_flips_out, [](const ScoredAction& a, const ScoredAction& b) {
            return a.order_score > b.order_score;
        });
    } else {
        std::sort(all_flips, all_flips + n_all_flips, [](const FlipCand& a, const FlipCand& b) {
            if (a.rel != b.rel) return a.rel > b.rel;
            if (a.zone != b.zone) return a.zone < b.zone;
            return a.sq < b.sq;
        });
        bool seen_zone[5] = {false, false, false, false, false};
        bool picked[NUM_SQUARES]{};
        for (int i = 0; i < n_all_flips && n_flips_out < eff_max_flips; ++i) {
            if (all_flips[i].rel > 0 || !seen_zone[all_flips[i].zone]) {
                seen_zone[all_flips[i].zone] = true;
                picked[i] = true;
                flips_out[n_flips_out++] = {all_flips[i].sq, all_flips[i].rel};
            }
        }
        for (int i = 0; i < n_all_flips && n_flips_out < eff_max_flips; ++i) {
            if (!picked[i]) {
                flips_out[n_flips_out++] = {all_flips[i].sq, all_flips[i].rel};
            }
        }
    }
}

inline int max_flips_for_depth(int rem_depth, int root_depth, int max_flips_root) {
    if (rem_depth == root_depth) return max_flips_root;
    if (root_depth >= 4) {
        if (rem_depth >= 3) return 3;
        if (rem_depth == 2) return 1;
        return 0;  // clamped to 1 automatically if n_moves == 0
    }
    if (rem_depth >= 2) return 4;
    return 2;
}

float expecti_negamax(
    const HalaliState& s,
    int depth,
    int ply,
    int root_depth,
    int max_flips_root,
    float alpha,
    float beta,
    SearchCtx& ctx
) {
    if (s.done || depth <= 0) {
        return evaluate_state_with_mode(s, s.current_player, ctx.eval_mode);
    }

    const float orig_alpha = alpha;
    const uint64_t key = compute_zobrist(s);
    TTEntry& tte = ctx.tt[key & TT_MASK];
    int32_t tt_move = -1;
    if (tte.gen == ctx.gen && tte.key == key) {
        tt_move = tte.best_action;
        if (tte.depth >= depth) {
            if (tte.flag == TT_EXACT) return tte.value;
            if (tte.flag == TT_LOWER && tte.value > alpha) alpha = tte.value;
            else if (tte.flag == TT_UPPER && tte.value < beta) beta = tte.value;
            if (alpha >= beta) return tte.value;
        }
    }

    ScoredAction moves[512];
    ScoredAction flips[NUM_SQUARES];
    int n_moves = 0;
    int n_flips = 0;
    const int mf = max_flips_for_depth(depth, root_depth, max_flips_root);
    const int32_t k0 = (ply < MAX_SEARCH_PLY) ? ctx.killers[ply][0] : -1;
    const int32_t k1 = (ply < MAX_SEARCH_PLY) ? ctx.killers[ply][1] : -1;
    build_ordered_actions_fast(s, mf, ctx.eval_mode, tt_move, k0, k1, moves, n_moves, flips, n_flips);

    if (n_moves == 0 && n_flips == 0) {
        return evaluate_state_with_mode(s, s.current_player, ctx.eval_mode);
    }

    float best = -1e18f;
    int32_t best_act = -1;
    const float INF = 1e18f;

    // 1. Deterministic moves/exits with full Alpha-Beta pruning
    for (int i = 0; i < n_moves; ++i) {
        const int32_t act = moves[i].action;
        HalaliState child = s;
        apply_step(child, act);
        const float val = (depth - 1 <= 0 || child.done)
                              ? ((child.current_player == s.current_player)
                                     ? evaluate_state_with_mode(child, s.current_player, ctx.eval_mode)
                                     : -evaluate_state_with_mode(child, child.current_player, ctx.eval_mode))
                              : ((child.current_player == s.current_player)
                                     ? expecti_negamax(child, depth - 1, ply + 1, root_depth, max_flips_root, alpha, beta, ctx)
                                     : -expecti_negamax(child, depth - 1, ply + 1, root_depth, max_flips_root, -beta, -alpha, ctx));
        if (val > best) {
            best = val;
            best_act = act;
        }
        if (val > alpha) alpha = val;
        if (alpha >= beta) {
            ctx.add_killer(ply, act);
            if (tte.gen != ctx.gen || tte.key != key || depth >= tte.depth) {
                tte.key = key;
                tte.value = best;
                tte.best_action = static_cast<int16_t>(best_act);
                tte.depth = static_cast<int8_t>(depth);
                tte.flag = TT_LOWER;
                tte.gen = ctx.gen;
            }
            return best;
        }
    }

    // 2. Flip actions -> Exact Chance Nodes weighted by posterior tile probabilities
    if (n_flips > 0) {
        uint8_t tiles[10];
        float probs[10];
        const int n_out = get_flip_outcomes(s, tiles, probs);
        for (int i = 0; i < n_flips; ++i) {
            const int32_t act = flips[i].action;
            float exp_val = 0.0f;
            for (int k = 0; k < n_out; ++k) {
                HalaliState child = s;
                apply_flip_transition(child, act, tiles[k]);
                const float cval = (depth - 1 <= 0 || child.done)
                                       ? evaluate_state_with_mode(child, child.current_player, ctx.eval_mode)
                                       : expecti_negamax(child, depth - 1, ply + 1, root_depth, max_flips_root, -INF, INF, ctx);
                exp_val += probs[k] * (-cval);
            }
            if (exp_val > best) {
                best = exp_val;
                best_act = act;
            }
            if (exp_val > alpha) alpha = exp_val;
            if (alpha >= beta) {
                if (tte.gen != ctx.gen || tte.key != key || depth >= tte.depth) {
                    tte.key = key;
                    tte.value = best;
                    tte.best_action = static_cast<int16_t>(best_act);
                    tte.depth = static_cast<int8_t>(depth);
                    tte.flag = TT_LOWER;
                    tte.gen = ctx.gen;
                }
                return best;
            }
        }
    }

    if (tte.gen != ctx.gen || tte.key != key || depth >= tte.depth) {
        tte.key = key;
        tte.value = best;
        tte.best_action = static_cast<int16_t>(best_act);
        tte.depth = static_cast<int8_t>(depth);
        tte.flag = (best <= orig_alpha) ? TT_UPPER : TT_EXACT;
        tte.gen = ctx.gen;
    }

    return best;
}

// ============================================================================
// 1b. ExpectiAB-Pro: Capture/Exit Quiescence + Star1 Chance Cutoffs + PVS
//     + Iterative Deepening + Exact d10 Endgame Extension (separate from d4!)
// ============================================================================

constexpr float PRO_STAR_L = -10200.0f;
constexpr float PRO_STAR_U = 10200.0f;

float quiesce_ab(
    const HalaliState& s,
    int q_rem,
    float alpha,
    float beta,
    SearchCtx& ctx,
    int64_t& nodes_left
) {
    if (nodes_left > 0) --nodes_left;
    const float stand_pat = evaluate_state_with_mode(s, s.current_player, ctx.eval_mode);
    if (s.done || q_rem <= 0 || nodes_left <= 0) {
        return stand_pat;
    }
    if (stand_pat >= beta) return stand_pat;
    if (stand_pat > alpha) alpha = stand_pat;

    int32_t raw[ACTION_SPACE_SIZE];
    const int n = get_legal_actions(s, raw);
    ScoredAction tacts[256];
    int n_tact = 0;

    for (int i = 0; i < n; ++i) {
        const int32_t act = raw[i];
        if (act < NUM_SQUARES) continue;  // no flips in quiescence
        const int plane = act / NUM_SQUARES;
        const int sq = act % NUM_SQUARES;
        const int idx = plane - 1;
        const int dir = idx / 7;
        const int dist = (idx % 7) + 1;
        const int nr = (sq / BOARD_SIZE) + DR[dir] * dist;
        const int nc = (sq % BOARD_SIZE) + DC[dir] * dist;
        const uint8_t tile = s.board[sq];
        int oscore = 0;
        if (nr < 0 || nr >= BOARD_SIZE || nc < 0 || nc >= BOARD_SIZE) {
            oscore = 2000 + TILE_POINTS[tile] * 20;
        } else {
            const uint8_t target = s.board[nr * BOARD_SIZE + nc];
            if (target == EMPTY || TILE_POINTS[target] < 5) continue;  // major captures (>=5pt) & exits only!
            oscore = 1000 + TILE_POINTS[target] * 20 - TILE_POINTS[tile];
        }
        if (n_tact < 256) tacts[n_tact++] = {act, oscore};
    }

    if (n_tact == 0) return stand_pat;
    if (n_tact > 1) {
        std::sort(tacts, tacts + n_tact, [](const ScoredAction& a, const ScoredAction& b) {
            return a.order_score > b.order_score;
        });
    }

    float best = stand_pat;
    for (int i = 0; i < n_tact; ++i) {
        if (nodes_left <= 0) break;
        HalaliState child = s;
        apply_step(child, tacts[i].action);
        const float val = (child.current_player == s.current_player)
                              ? quiesce_ab(child, q_rem - 1, alpha, beta, ctx, nodes_left)
                              : -quiesce_ab(child, q_rem - 1, -beta, -alpha, ctx, nodes_left);
        if (val > best) best = val;
        if (val > alpha) alpha = val;
        if (alpha >= beta) return best;
    }
    return best;
}

inline int max_flips_for_depth_pro(int rem_depth, int root_depth, int max_flips_root) {
    if (rem_depth == root_depth) return max_flips_root;
    if (root_depth >= 5) {
        if (rem_depth >= 4) return 2;
        if (rem_depth == 3) return 1;
        return 0;  // deterministic moves get full d5..d6 + quiescence without nested flip blowup
    }
    return max_flips_for_depth(rem_depth, root_depth, max_flips_root);
}

float expecti_negamax_pro(
    const HalaliState& s,
    int depth,
    int ply,
    int root_depth,
    int max_flips_root,
    int q_depth,
    float alpha,
    float beta,
    SearchCtx& ctx,
    int64_t& nodes_left
) {
    if (nodes_left > 0) --nodes_left;
    if (s.done) {
        return evaluate_state_with_mode(s, s.current_player, ctx.eval_mode);
    }
    if (depth <= 0 || nodes_left <= 0) {
        if (q_depth > 0 && nodes_left > 0) {
            return quiesce_ab(s, q_depth, alpha, beta, ctx, nodes_left);
        }
        return evaluate_state_with_mode(s, s.current_player, ctx.eval_mode);
    }

    const float orig_alpha = alpha;
    const uint64_t key = compute_zobrist(s);
    TTEntry& tte = ctx.tt[key & TT_MASK];
    int32_t tt_move = -1;
    if (tte.gen == ctx.gen && tte.key == key) {
        tt_move = tte.best_action;
        if (tte.depth >= depth) {
            if (tte.flag == TT_EXACT) return tte.value;
            if (tte.flag == TT_LOWER && tte.value > alpha) alpha = tte.value;
            else if (tte.flag == TT_UPPER && tte.value < beta) beta = tte.value;
            if (alpha >= beta) return tte.value;
        }
    }

    ScoredAction moves[512];
    ScoredAction flips[NUM_SQUARES];
    int n_moves = 0;
    int n_flips = 0;
    const int mf = max_flips_for_depth_pro(depth, root_depth, max_flips_root);
    const int32_t k0 = (ply < MAX_SEARCH_PLY) ? ctx.killers[ply][0] : -1;
    const int32_t k1 = (ply < MAX_SEARCH_PLY) ? ctx.killers[ply][1] : -1;
    build_ordered_actions_fast(s, mf, ctx.eval_mode, tt_move, k0, k1, moves, n_moves, flips, n_flips);

    if (n_moves == 0 && n_flips == 0) {
        return evaluate_state_with_mode(s, s.current_player, ctx.eval_mode);
    }

    float best = -1e18f;
    int32_t best_act = -1;

    // 1. Deterministic moves/exits with PVS (zero-window scout after first move)
    for (int i = 0; i < n_moves; ++i) {
        if (nodes_left <= 0) break;
        const int32_t act = moves[i].action;
        HalaliState child = s;
        apply_step(child, act);
        float val;
        if (child.current_player == s.current_player) {
            val = expecti_negamax_pro(child, depth - 1, ply + 1, root_depth, max_flips_root, q_depth, alpha, beta, ctx, nodes_left);
        } else if (i == 0 || depth <= 2) {
            val = -expecti_negamax_pro(child, depth - 1, ply + 1, root_depth, max_flips_root, q_depth, -beta, -alpha, ctx, nodes_left);
        } else {
            // PVS zero-window scout
            val = -expecti_negamax_pro(child, depth - 1, ply + 1, root_depth, max_flips_root, q_depth, -alpha - 1e-3f, -alpha, ctx, nodes_left);
            if (val > alpha && val < beta && nodes_left > 0) {
                val = -expecti_negamax_pro(child, depth - 1, ply + 1, root_depth, max_flips_root, q_depth, -beta, -alpha, ctx, nodes_left);
            }
        }
        if (val > best) {
            best = val;
            best_act = act;
        }
        if (val > alpha) alpha = val;
        if (alpha >= beta) {
            ctx.add_killer(ply, act);
            if (nodes_left > 0 && (tte.gen != ctx.gen || tte.key != key || depth >= tte.depth)) {
                tte.key = key;
                tte.value = best;
                tte.best_action = static_cast<int16_t>(best_act);
                tte.depth = static_cast<int8_t>(depth);
                tte.flag = TT_LOWER;
                tte.gen = ctx.gen;
            }
            return best;
        }
    }

    // 2. Flip actions -> Exact Chance Nodes with Star1 bounds + chance LMR
    if (n_flips > 0 && nodes_left > 0) {
        uint8_t tiles[10];
        float probs[10];
        const int n_out = get_flip_outcomes(s, tiles, probs);
        // Sort outcomes by descending probability so Star1 bounds tighten fastest
        int order[10];
        for (int k = 0; k < n_out; ++k) order[k] = k;
        std::sort(order, order + n_out, [&probs](int a, int b) { return probs[a] > probs[b]; });

        const int flip_child_depth = depth - 1;
        for (int i = 0; i < n_flips; ++i) {
            if (nodes_left <= 0) break;
            const int32_t act = flips[i].action;
            float acc = 0.0f;
            float rem_p = 1.0f;
            bool pruned = false;
            for (int oi = 0; oi < n_out; ++oi) {
                const int k = order[oi];
                const float pk = probs[k];
                rem_p = std::max(0.0f, rem_p - pk);

                const float a_k = std::max(PRO_STAR_L, (alpha - acc - rem_p * PRO_STAR_U) / pk);
                const float b_k = std::min(PRO_STAR_U, (beta - acc - rem_p * PRO_STAR_L) / pk);

                HalaliState child = s;
                apply_flip_transition(child, act, tiles[k]);
                const float cval = expecti_negamax_pro(
                    child, flip_child_depth, ply + 1, root_depth, max_flips_root, q_depth, -b_k, -a_k, ctx, nodes_left
                );
                acc += pk * (-cval);

                if (acc + rem_p * PRO_STAR_U <= alpha) {
                    acc = acc + rem_p * PRO_STAR_U;
                    pruned = true;
                    break;
                }
                if (acc + rem_p * PRO_STAR_L >= beta) {
                    acc = acc + rem_p * PRO_STAR_L;
                    pruned = true;
                    break;
                }
            }
            (void)pruned;
            if (acc > best) {
                best = acc;
                best_act = act;
            }
            if (acc > alpha) alpha = acc;
            if (alpha >= beta) {
                if (nodes_left > 0 && (tte.gen != ctx.gen || tte.key != key || depth >= tte.depth)) {
                    tte.key = key;
                    tte.value = best;
                    tte.best_action = static_cast<int16_t>(best_act);
                    tte.depth = static_cast<int8_t>(depth);
                    tte.flag = TT_LOWER;
                    tte.gen = ctx.gen;
                }
                return best;
            }
        }
    }

    if (nodes_left > 0 && (tte.gen != ctx.gen || tte.key != key || depth >= tte.depth)) {
        tte.key = key;
        tte.value = best;
        tte.best_action = static_cast<int16_t>(best_act);
        tte.depth = static_cast<int8_t>(depth);
        tte.flag = (best <= orig_alpha) ? TT_UPPER : TT_EXACT;
        tte.gen = ctx.gen;
    }

    return best;
}

// ============================================================================
// 2. MCTS Shared Helpers & Rollout Policy (Zero-Cheating!)
// ============================================================================

inline float terminal_value_blue(const HalaliState& s) {
    if (s.winner == 1) return 1.0f;
    if (s.winner == -1) return -1.0f;
    return 0.0f;
}

float tactical_rollout_blue(const HalaliState& start_state, uint64_t& rng, int max_plies) {
    if (start_state.done) {
        return terminal_value_blue(start_state);
    }

    HalaliState sim = start_state;
    int32_t actions[ACTION_SPACE_SIZE];
    int plies = 0;

    while (!sim.done && plies < max_plies) {
        const int n = get_legal_actions(sim, actions);
        if (n <= 0) break;

        int32_t chosen = -1;
        // 80% of the time take highest immediate capture/exit if available
        if ((next_u64(rng) % 10ULL) < 8ULL) {
            int best_pts = 0;
            int ties = 0;
            for (int i = 0; i < n; ++i) {
                const int32_t act = actions[i];
                if (act < NUM_SQUARES) continue;
                const int plane = act / NUM_SQUARES;
                const int sq = act % NUM_SQUARES;
                const int idx = plane - 1;
                const int dir = idx / 7;
                const int dist = (idx % 7) + 1;
                const int nr = (sq / BOARD_SIZE) + DR[dir] * dist;
                const int nc = (sq % BOARD_SIZE) + DC[dir] * dist;
                int pts = 0;
                if (nr < 0 || nr >= BOARD_SIZE || nc < 0 || nc >= BOARD_SIZE) {
                    pts = TILE_POINTS[sim.board[sq]] + 1;
                } else {
                    const uint8_t target = sim.board[nr * BOARD_SIZE + nc];
                    if (target != EMPTY) pts = TILE_POINTS[target];
                }
                if (pts > best_pts) {
                    best_pts = pts;
                    chosen = act;
                    ties = 1;
                } else if (pts > 0 && pts == best_pts) {
                    ++ties;
                    if ((next_u64(rng) % static_cast<uint64_t>(ties)) == 0) {
                        chosen = act;
                    }
                }
            }
        }

        if (chosen < 0) {
            chosen = actions[next_u64(rng) % static_cast<uint64_t>(n)];
        }

        if (sim.belief_mode && chosen < NUM_SQUARES) {
            const uint8_t tile = sample_belief_tile(sim, rng);
            apply_flip_transition(sim, chosen, tile);
        } else {
            apply_step(sim, chosen);
        }
        ++plies;
    }

    if (sim.done) {
        return terminal_value_blue(sim);
    }
    const float heur = evaluate_state(sim, PLAYER_BLUE);
    return std::tanh(heur / 22.0f);
}

struct MCTSNode {
    bool is_chance = false;
    HalaliState state{};
    int32_t flip_sq = -1;
    int32_t visits = 0;
    double value_sum = 0.0;  // Always from PLAYER_BLUE perspective!

    // Decision node edges
    std::vector<int32_t> actions;
    std::vector<int32_t> children;
    int32_t next_unexpanded = 0;

    // Chance node edges (up to 10 outcomes)
    int n_outcomes = 0;
    uint8_t outcome_tiles[10]{};
    float outcome_probs[10]{};
    int32_t outcome_children[10]{};
};

void init_decision_node(MCTSNode& node, const HalaliState& s, uint64_t& rng) {
    node.is_chance = false;
    node.state = s;
    node.visits = 0;
    node.value_sum = 0.0;
    node.next_unexpanded = 0;

    if (s.done) return;

    int32_t raw[ACTION_SPACE_SIZE];
    const int n = get_legal_actions(s, raw);

    // Put captures/exits first, then shuffle remaining actions so early expansions cover tactics + random flips
    std::vector<int32_t> tactical;
    std::vector<int32_t> others;
    tactical.reserve(n);
    others.reserve(n);
    for (int i = 0; i < n; ++i) {
        const int32_t act = raw[i];
        if (act >= NUM_SQUARES) {
            const int plane = act / NUM_SQUARES;
            const int sq = act % NUM_SQUARES;
            const int idx = plane - 1;
            const int dir = idx / 7;
            const int dist = (idx % 7) + 1;
            const int nr = (sq / BOARD_SIZE) + DR[dir] * dist;
            const int nc = (sq % BOARD_SIZE) + DC[dir] * dist;
            if (nr < 0 || nr >= BOARD_SIZE || nc < 0 || nc >= BOARD_SIZE ||
                s.board[nr * BOARD_SIZE + nc] != EMPTY) {
                tactical.push_back(act);
                continue;
            }
        }
        others.push_back(act);
    }
    // Fisher-Yates shuffle on others
    for (int i = static_cast<int>(others.size()) - 1; i > 0; --i) {
        const int j = static_cast<int>(next_u64(rng) % static_cast<uint64_t>(i + 1));
        std::swap(others[i], others[j]);
    }

    node.actions.reserve(n);
    for (int32_t a : tactical) node.actions.push_back(a);
    for (int32_t a : others) node.actions.push_back(a);
    node.children.assign(n, -1);
}

void init_chance_node(MCTSNode& node, const HalaliState& parent_state, int32_t sq) {
    node.is_chance = true;
    node.state = parent_state;
    node.flip_sq = sq;
    node.visits = 0;
    node.value_sum = 0.0;
    node.n_outcomes = get_flip_outcomes(parent_state, node.outcome_tiles, node.outcome_probs);
    for (int i = 0; i < 10; ++i) node.outcome_children[i] = -1;
}

int sample_chance_outcome(const MCTSNode& cnode, uint64_t& rng) {
    const float u = static_cast<float>(next_u64(rng) & 0xFFFFFFULL) / static_cast<float>(0x1000000ULL);
    float acc = 0.0f;
    for (int k = 0; k < cnode.n_outcomes - 1; ++k) {
        acc += cnode.outcome_probs[k];
        if (u < acc) return k;
    }
    return cnode.n_outcomes - 1;
}

int select_ucb1_child(const std::vector<MCTSNode>& pool, int node_idx, float c_ucb) {
    const MCTSNode& node = pool[node_idx];
    const int p = node.state.current_player;
    const double log_n = std::log(static_cast<double>(std::max(1, node.visits)));

    int best_edge = 0;
    double best_score = -1e18;
    const int m = static_cast<int>(node.children.size());
    for (int i = 0; i < m; ++i) {
        const MCTSNode& ch = pool[node.children[i]];
        const double mean_blue = ch.value_sum / static_cast<double>(ch.visits);
        const double q = (p == PLAYER_BLUE) ? mean_blue : -mean_blue;
        const double u = c_ucb * std::sqrt(log_n / static_cast<double>(ch.visits));
        const double s = q + u;
        if (s > best_score) {
            best_score = s;
            best_edge = i;
        }
    }
    return best_edge;
}

void run_mcts_tree(
    const HalaliState& root_state,
    int num_sims,
    float c_ucb,
    int rollout_plies,
    uint64_t& rng,
    std::vector<MCTSNode>& pool
) {
    pool.clear();
    pool.reserve(static_cast<size_t>(num_sims) * 2 + 16);
    pool.emplace_back();
    init_decision_node(pool[0], root_state, rng);

    std::vector<int> path;
    path.reserve(128);

    for (int sim = 0; sim < num_sims; ++sim) {
        path.clear();
        int cur = 0;
        path.push_back(cur);

        while (true) {
            if (pool[cur].is_chance) {
                const int k = sample_chance_outcome(pool[cur], rng);
                int child_idx = pool[cur].outcome_children[k];
                if (child_idx < 0) {
                    HalaliState next_s = pool[cur].state;
                    apply_flip_transition(next_s, pool[cur].flip_sq, pool[cur].outcome_tiles[k]);
                    child_idx = static_cast<int>(pool.size());
                    pool[cur].outcome_children[k] = child_idx;
                    pool.emplace_back();
                    init_decision_node(pool[child_idx], next_s, rng);
                    path.push_back(child_idx);
                    cur = child_idx;
                    break;
                }
                path.push_back(child_idx);
                cur = child_idx;
                continue;
            }

            if (pool[cur].state.done || pool[cur].actions.empty()) {
                break;
            }

            if (pool[cur].next_unexpanded < static_cast<int>(pool[cur].actions.size())) {
                const int edge = pool[cur].next_unexpanded++;
                const int32_t act = pool[cur].actions[edge];

                if (pool[cur].state.belief_mode && act < NUM_SQUARES) {
                    const int chance_idx = static_cast<int>(pool.size());
                    pool[cur].children[edge] = chance_idx;
                    const HalaliState parent_copy = pool[cur].state;
                    pool.emplace_back();
                    init_chance_node(pool[chance_idx], parent_copy, act);
                    path.push_back(chance_idx);

                    const int k = sample_chance_outcome(pool[chance_idx], rng);
                    const int dec_idx = static_cast<int>(pool.size());
                    pool[chance_idx].outcome_children[k] = dec_idx;
                    HalaliState next_s = pool[chance_idx].state;
                    apply_flip_transition(next_s, act, pool[chance_idx].outcome_tiles[k]);
                    pool.emplace_back();
                    init_decision_node(pool[dec_idx], next_s, rng);
                    path.push_back(dec_idx);
                    cur = dec_idx;
                    break;
                } else {
                    HalaliState next_s = pool[cur].state;
                    apply_step(next_s, act);
                    const int child_idx = static_cast<int>(pool.size());
                    pool[cur].children[edge] = child_idx;
                    pool.emplace_back();
                    init_decision_node(pool[child_idx], next_s, rng);
                    path.push_back(child_idx);
                    cur = child_idx;
                    break;
                }
            }

            const int edge = select_ucb1_child(pool, cur, c_ucb);
            cur = pool[cur].children[edge];
            path.push_back(cur);
        }

        const float heur_leaf = evaluate_state(pool[cur].state, PLAYER_BLUE);
        float val_blue;
        if (pool[cur].state.done) {
            val_blue = terminal_value_blue(pool[cur].state);
        } else {
            const float r_val = tactical_rollout_blue(pool[cur].state, rng, rollout_plies);
            const float h_val = std::tanh(heur_leaf / 22.0f);
            val_blue = 0.55f * r_val + 0.45f * h_val;
        }

        for (int idx : path) {
            pool[idx].visits += 1;
            pool[idx].value_sum += static_cast<double>(val_blue);
        }
    }
}

}  // namespace

extern "C" {

// 1. Expecti-AlphaBeta search (returns best legal action_id).
// eval_mode: 0 = V1 evaluator, 1 = V2 independent strategy-tuned evaluator.
int32_t halali_expecti_ab_search_ex(
    const HalaliState* root_state,
    int32_t depth,
    int32_t max_flips_root,
    int32_t eval_mode,
    uint64_t seed
) {
    HalaliState clean = *root_state;
    clean.belief_mode = 1;
    std::memset(clean.hidden_board, EMPTY, NUM_SQUARES);

    t_ab_ctx.begin_search(eval_mode);

    ScoredAction moves[512];
    ScoredAction flips[NUM_SQUARES];
    int n_moves = 0;
    int n_flips = 0;
    build_ordered_actions_fast(clean, max_flips_root, eval_mode, -1, -1, -1, moves, n_moves, flips, n_flips);

    const int32_t fallback = (n_moves > 0) ? moves[0].action : ((n_flips > 0) ? flips[0].action : -1);
    if (fallback < 0) return -1;
    if (n_moves + n_flips == 1) return fallback;

    float alpha = -1e18f;
    const float beta = 1e18f;
    const float INF = 1e18f;
    float best_val = -1e18f;
    std::vector<int32_t> best_actions;

    for (int i = 0; i < n_moves; ++i) {
        const int32_t act = moves[i].action;
        HalaliState child = clean;
        apply_step(child, act);
        const float val = (depth - 1 <= 0 || child.done)
                              ? ((child.current_player == clean.current_player)
                                     ? evaluate_state_with_mode(child, clean.current_player, eval_mode)
                                     : -evaluate_state_with_mode(child, child.current_player, eval_mode))
                              : ((child.current_player == clean.current_player)
                                     ? expecti_negamax(child, depth - 1, 1, depth, max_flips_root, alpha, beta, t_ab_ctx)
                                     : -expecti_negamax(child, depth - 1, 1, depth, max_flips_root, -beta, -alpha, t_ab_ctx));
        if (val > best_val + 1e-4f) {
            best_val = val;
            best_actions = {act};
        } else if (std::abs(val - best_val) <= 1e-4f) {
            best_actions.push_back(act);
        }
        if (val > alpha) alpha = val;
    }

    if (n_flips > 0) {
        uint8_t tiles[10];
        float probs[10];
        const int n_out = get_flip_outcomes(clean, tiles, probs);
        for (int i = 0; i < n_flips; ++i) {
            const int32_t act = flips[i].action;
            float exp_val = 0.0f;
            for (int k = 0; k < n_out; ++k) {
                HalaliState child = clean;
                apply_flip_transition(child, act, tiles[k]);
                const float cval = (depth - 1 <= 0 || child.done)
                                       ? evaluate_state_with_mode(child, child.current_player, eval_mode)
                                       : expecti_negamax(child, depth - 1, 1, depth, max_flips_root, -INF, INF, t_ab_ctx);
                exp_val += probs[k] * (-cval);
            }
            if (exp_val > best_val + 1e-4f) {
                best_val = exp_val;
                best_actions = {act};
            } else if (std::abs(exp_val - best_val) <= 1e-4f) {
                best_actions.push_back(act);
            }
            if (exp_val > alpha) alpha = exp_val;
        }
    }

    uint64_t rng = seed ? seed : 0x9e3779b97f4a7c15ULL;
    return best_actions[next_u64(rng) % best_actions.size()];
}

int32_t halali_expecti_ab_search(
    const HalaliState* root_state,
    int32_t depth,
    int32_t max_flips_root,
    uint64_t seed
) {
    return halali_expecti_ab_search_ex(root_state, depth, max_flips_root, 0, seed);
}

void halali_expecti_ab_batch(
    const HalaliState* states,
    int32_t batch_size,
    int32_t depth,
    int32_t max_flips_root,
    int32_t eval_mode,
    uint64_t seed,
    int32_t* actions_out
) {
    const uint64_t base_seed = seed ? seed : 0x9e3779b97f4a7c15ULL;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic) if (batch_size >= 4)
#endif
    for (int32_t i = 0; i < batch_size; ++i) {
        const uint64_t s_i = base_seed ^ (static_cast<uint64_t>(i + 1) * 0xbf58476d1ce4e5b9ULL);
        actions_out[i] = halali_expecti_ab_search_ex(
            &states[i], depth, max_flips_root, eval_mode, s_i
        );
    }
}

// 2. Pure Chance-Node MCTS (returns best legal action_id).
int32_t halali_chance_mcts_search(
    const HalaliState* root_state,
    int32_t num_sims,
    float c_ucb,
    int32_t rollout_plies,
    uint64_t seed
) {
    HalaliState clean = *root_state;
    clean.belief_mode = 1;
    std::memset(clean.hidden_board, EMPTY, NUM_SQUARES);

    uint64_t rng = seed ? seed : 0x243f6a8885a308d3ULL;
    std::vector<MCTSNode> pool;
    run_mcts_tree(clean, num_sims, c_ucb, rollout_plies, rng, pool);

    const MCTSNode& root = pool[0];
    if (root.actions.empty()) return -1;
    if (root.actions.size() == 1) return root.actions[0];

    const int p = clean.current_player;
    int32_t best_visits = -1;
    double best_q = -1e18;
    int32_t best_action = root.actions[0];

    for (size_t i = 0; i < root.actions.size(); ++i) {
        const int cidx = root.children[i];
        if (cidx < 0) continue;
        const MCTSNode& ch = pool[cidx];
        const double mean_blue = ch.value_sum / static_cast<double>(std::max(1, ch.visits));
        const double q = (p == PLAYER_BLUE) ? mean_blue : -mean_blue;
        if (ch.visits > best_visits || (ch.visits == best_visits && q > best_q)) {
            best_visits = ch.visits;
            best_q = q;
            best_action = root.actions[i];
        }
    }
    return best_action;
}

// 3. Root-Determinized ISMCTS (returns best legal action_id).
int32_t halali_det_mcts_search(
    const HalaliState* root_state,
    int32_t num_sims,
    int32_t num_determinizations,
    float c_ucb,
    int32_t rollout_plies,
    uint64_t seed
) {
    HalaliState clean = *root_state;
    clean.belief_mode = 1;
    std::memset(clean.hidden_board, EMPTY, NUM_SQUARES);

    int32_t legal[ACTION_SPACE_SIZE];
    const int n_legal = get_legal_actions(clean, legal);
    if (n_legal <= 0) return -1;
    if (n_legal == 1) return legal[0];

    uint64_t rng = seed ? seed : 0x13198a2e03707344ULL;

    const int effective_k = (clean.face_down_count == 0) ? 1 : std::max(1, num_determinizations);
    const int base_sims = num_sims / effective_k;
    const int rem_sims = num_sims % effective_k;

    int32_t agg_visits[ACTION_SPACE_SIZE];
    double agg_vsum[ACTION_SPACE_SIZE];
    std::memset(agg_visits, 0, sizeof(agg_visits));
    std::memset(agg_vsum, 0, sizeof(agg_vsum));

    // Collect face-down squares once
    int fd_sqs[49];
    int n_fd = 0;
    for (int sq = 0; sq < NUM_SQUARES; ++sq) {
        if (clean.board[sq] == FACE_DOWN) {
            fd_sqs[n_fd++] = sq;
        }
    }

    uint8_t tile_pool[49];
    std::vector<MCTSNode> pool;

    for (int d = 0; d < effective_k; ++d) {
        const int sims_d = base_sims + (d < rem_sims ? 1 : 0);
        if (sims_d <= 0) continue;

        HalaliState det = clean;
        if (n_fd > 0) {
            det.belief_mode = 0;
            int idx = 0;
            for (int i = 0; i < det.unrevealed_counts[BASE_BEAR]; ++i) tile_pool[idx++] = BEAR;
            for (int i = 0; i < det.unrevealed_counts[BASE_FOX]; ++i) tile_pool[idx++] = FOX;
            for (int i = 0; i < det.unrevealed_counts[BASE_LUMBERJACK]; ++i) tile_pool[idx++] = LUMBERJACK;
            for (int i = 0; i < det.unrevealed_counts[BASE_HUNTER]; ++i) {
                tile_pool[idx++] = static_cast<uint8_t>(HUNTER_N + (next_u64(rng) & 3ULL));
            }
            for (int i = 0; i < det.unrevealed_counts[BASE_PHEASANT]; ++i) tile_pool[idx++] = PHEASANT;
            for (int i = 0; i < det.unrevealed_counts[BASE_DUCK]; ++i) tile_pool[idx++] = DUCK;
            for (int i = 0; i < det.unrevealed_counts[BASE_TREE]; ++i) tile_pool[idx++] = TREE;

            for (int i = n_fd - 1; i > 0; --i) {
                const int j = static_cast<int>(next_u64(rng) % static_cast<uint64_t>(i + 1));
                std::swap(tile_pool[i], tile_pool[j]);
            }
            for (int i = 0; i < n_fd; ++i) {
                det.hidden_board[fd_sqs[i]] = tile_pool[i];
            }
        }

        run_mcts_tree(det, sims_d, c_ucb, rollout_plies, rng, pool);
        const MCTSNode& root = pool[0];
        for (size_t i = 0; i < root.actions.size(); ++i) {
            const int cidx = root.children[i];
            if (cidx < 0) continue;
            const int32_t act = root.actions[i];
            agg_visits[act] += pool[cidx].visits;
            agg_vsum[act] += pool[cidx].value_sum;
        }
    }

    const int p = clean.current_player;
    int32_t best_visits = -1;
    double best_q = -1e18;
    int32_t best_action = legal[0];

    for (int i = 0; i < n_legal; ++i) {
        const int32_t act = legal[i];
        const int32_t v = agg_visits[act];
        if (v <= 0) continue;
        const double mean_blue = agg_vsum[act] / static_cast<double>(v);
        const double q = (p == PLAYER_BLUE) ? mean_blue : -mean_blue;
        if (v > best_visits || (v == best_visits && q > best_q)) {
            best_visits = v;
            best_q = q;
            best_action = act;
        }
    }
    return best_action;
}

// 4. ExpectiAB-Pro: Iterative Deepening + PVS + Star1 Chance Pruning + Quiescence + Exact d10 Endgame.
int32_t halali_expecti_ab_pro_search(
    const HalaliState* root_state,
    int32_t depth,
    int32_t max_flips_root,
    int32_t eval_mode,
    int32_t q_depth,
    int32_t node_limit,
    uint64_t seed
) {
    HalaliState clean = *root_state;
    clean.belief_mode = 1;
    std::memset(clean.hidden_board, EMPTY, NUM_SQUARES);

    t_ab_ctx.begin_search(eval_mode);

    int32_t eff_depth = depth;
    if (clean.face_down_count == 0 && clean.endgame_plies_left > 0) {
        eff_depth = std::min<int32_t>(ENDGAME_TOTAL_PLIES, static_cast<int32_t>(clean.endgame_plies_left));
    }
    int64_t nodes_left = (node_limit > 0) ? static_cast<int64_t>(node_limit) : 2000000LL;

    ScoredAction moves[512];
    ScoredAction flips[NUM_SQUARES];
    int n_moves = 0;
    int n_flips = 0;
    build_ordered_actions_fast(clean, max_flips_root, eval_mode, -1, -1, -1, moves, n_moves, flips, n_flips);
    const int32_t fallback = (n_moves > 0) ? moves[0].action : ((n_flips > 0) ? flips[0].action : -1);
    if (fallback < 0) return -1;
    if (n_moves + n_flips == 1) return fallback;

    int32_t best_overall = fallback;
    uint64_t rng = seed ? seed : 0x9e3779b97f4a7c15ULL;

    // Use Iterative Deepening only on deterministic endgames (fd == 0); in stochastic midgame,
    // search directly at eff_depth to avoid redundant chance-node passes.
    const int start_d = (clean.face_down_count == 0 && eff_depth >= 3) ? 2 : eff_depth;
    for (int d = start_d; d <= eff_depth; ++d) {
        if (nodes_left <= 0) break;
        const int32_t prev_best = (d > start_d) ? best_overall : -1;
        build_ordered_actions_fast(clean, max_flips_root, eval_mode, prev_best, -1, -1, moves, n_moves, flips, n_flips);

        float alpha = -1e18f;
        const float beta = 1e18f;
        float best_val = -1e18f;
        std::vector<int32_t> best_actions;
        bool aborted = false;

        for (int i = 0; i < n_moves; ++i) {
            if (nodes_left <= 0) { aborted = true; break; }
            const int32_t act = moves[i].action;
            HalaliState child = clean;
            apply_step(child, act);
            float val;
            if (child.current_player == clean.current_player) {
                val = expecti_negamax_pro(child, d - 1, 1, d, max_flips_root, q_depth, alpha, beta, t_ab_ctx, nodes_left);
            } else if (i == 0 || d <= 2) {
                val = -expecti_negamax_pro(child, d - 1, 1, d, max_flips_root, q_depth, -beta, -alpha, t_ab_ctx, nodes_left);
            } else {
                val = -expecti_negamax_pro(child, d - 1, 1, d, max_flips_root, q_depth, -alpha - 1e-3f, -alpha, t_ab_ctx, nodes_left);
                if (val > alpha && val < beta && nodes_left > 0) {
                    val = -expecti_negamax_pro(child, d - 1, 1, d, max_flips_root, q_depth, -beta, -alpha, t_ab_ctx, nodes_left);
                }
            }
            if (nodes_left <= 0 && i > 0) { aborted = true; break; }
            if (val > best_val + 1e-4f) {
                best_val = val;
                best_actions = {act};
            } else if (std::abs(val - best_val) <= 1e-4f) {
                best_actions.push_back(act);
            }
            if (val > alpha) alpha = val;
        }

        if (!aborted && n_flips > 0) {
            uint8_t tiles[10];
            float probs[10];
            const int n_out = get_flip_outcomes(clean, tiles, probs);
            int order[10];
            for (int k = 0; k < n_out; ++k) order[k] = k;
            std::sort(order, order + n_out, [&probs](int a, int b) { return probs[a] > probs[b]; });

            // At root, top 3 flips get full depth-1, remaining flips get depth-2 if d>=5
            for (int i = 0; i < n_flips; ++i) {
                if (nodes_left <= 0) { aborted = true; break; }
                const int32_t act = flips[i].action;
                const int f_depth = d - 1;
                float acc = 0.0f;
                float rem_p = 1.0f;
                for (int oi = 0; oi < n_out; ++oi) {
                    const int k = order[oi];
                    const float pk = probs[k];
                    rem_p = std::max(0.0f, rem_p - pk);
                    const float a_k = std::max(PRO_STAR_L, (alpha - acc - rem_p * PRO_STAR_U) / pk);
                    const float b_k = std::min(PRO_STAR_U, (beta - acc - rem_p * PRO_STAR_L) / pk);
                    HalaliState child = clean;
                    apply_flip_transition(child, act, tiles[k]);
                    const float cval = expecti_negamax_pro(
                        child, f_depth, 1, d, max_flips_root, q_depth, -b_k, -a_k, t_ab_ctx, nodes_left
                    );
                    acc += pk * (-cval);
                    if (acc + rem_p * PRO_STAR_U <= alpha) {
                        acc = acc + rem_p * PRO_STAR_U;
                        break;
                    }
                    if (nodes_left <= 0) { aborted = true; break; }
                }
                if (aborted) break;
                if (acc > best_val + 1e-4f) {
                    best_val = acc;
                    best_actions = {act};
                } else if (std::abs(acc - best_val) <= 1e-4f) {
                    best_actions.push_back(act);
                }
                if (acc > alpha) alpha = acc;
            }
        }

        if (!aborted && !best_actions.empty()) {
            best_overall = best_actions[next_u64(rng) % best_actions.size()];
        }
    }
    return best_overall;
}

void halali_expecti_ab_pro_batch(
    const HalaliState* states,
    int32_t batch_size,
    int32_t depth,
    int32_t max_flips_root,
    int32_t eval_mode,
    int32_t q_depth,
    int32_t node_limit,
    uint64_t seed,
    int32_t* actions_out
) {
    const uint64_t base_seed = seed ? seed : 0x9e3779b97f4a7c15ULL;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic) if (batch_size >= 4)
#endif
    for (int32_t i = 0; i < batch_size; ++i) {
        const uint64_t s_i = base_seed ^ (static_cast<uint64_t>(i + 1) * 0xbf58476d1ce4e5b9ULL);
        actions_out[i] = halali_expecti_ab_pro_search(
            &states[i], depth, max_flips_root, eval_mode, q_depth, node_limit, s_i
        );
    }
}

}  // extern "C"
