// Fast C++17 core engine for Brettspielnetz Halali (exact 1:1 with halali/engine.py).
// Compile on Linux: g++ -O3 -std=c++17 -shared -fPIC halali/fast_halali.cpp -o halali/libfast_halali.so

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <random>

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
constexpr int OBS_CHANNELS = 36;

constexpr float SCORE_NORM = 100.0f;
constexpr float BLUE_INITIAL_OWN = 8.0f;
constexpr float BROWN_INITIAL_OWN = 10.0f;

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

constexpr int8_t INITIAL_TILE_COUNTS[NUM_BASE_TILES] = {2, 6, 2, 8, 8, 7, 15};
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

constexpr int TILE_TO_OBS_CHANNEL[12] = {
    0,   // EMPTY
    2,   // BEAR
    3,   // FOX
    4,   // LUMBERJACK
    5,   // HUNTER_N
    6,   // HUNTER_E
    7,   // HUNTER_S
    8,   // HUNTER_W
    9,   // PHEASANT
    10,  // DUCK
    11,  // TREE
    1,   // FACE_DOWN
};

constexpr int EXIT_GATE_SQUARES[4] = {3, 27, 45, 21};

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

// Fast splitmix64 PRNG for rollouts
inline uint64_t next_u64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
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

int halali_state_size() {
    return static_cast<int>(sizeof(HalaliState));
}

void halali_copy(const HalaliState* src, HalaliState* dst) {
    std::memcpy(dst, src, sizeof(HalaliState));
}

static void init_common(HalaliState* s, int8_t belief_mode) {
    std::memset(s->board, FACE_DOWN, NUM_SQUARES);
    s->board[CENTER_SQ] = EMPTY;
    s->current_player = PLAYER_BLUE;
    s->done = 0;
    s->winner = 0;
    s->belief_mode = belief_mode;
    s->scores[0] = 0;
    s->scores[1] = 0;
    s->face_down_count = TOTAL_TILES;
    std::memcpy(s->unrevealed_counts, INITIAL_TILE_COUNTS, NUM_BASE_TILES);
    s->endgame_plies_left = 0;
    s->no_progress_plies = 0;
    s->frozen_bird_sq = -1;
    s->pingpong_src[0] = -1;
    s->pingpong_src[1] = -1;
    s->pingpong_dst[0] = -1;
    s->pingpong_dst[1] = -1;
    s->blue_own_count = 0;
    s->brown_own_count = 0;
    s->ply_count = 0;
}

void halali_reset(HalaliState* s, uint64_t seed) {
    init_common(s, 0);
    uint8_t tiles[TOTAL_TILES];
    int idx = 0;
    for (int i = 0; i < INITIAL_TILE_COUNTS[BASE_BEAR]; ++i) tiles[idx++] = BEAR;
    for (int i = 0; i < INITIAL_TILE_COUNTS[BASE_FOX]; ++i) tiles[idx++] = FOX;
    for (int i = 0; i < INITIAL_TILE_COUNTS[BASE_LUMBERJACK]; ++i) tiles[idx++] = LUMBERJACK;
    std::mt19937_64 rng(seed);
    for (int i = 0; i < INITIAL_TILE_COUNTS[BASE_HUNTER]; ++i) {
        tiles[idx++] = static_cast<uint8_t>(HUNTER_N + (rng() & 3ULL));
    }
    for (int i = 0; i < INITIAL_TILE_COUNTS[BASE_PHEASANT]; ++i) tiles[idx++] = PHEASANT;
    for (int i = 0; i < INITIAL_TILE_COUNTS[BASE_DUCK]; ++i) tiles[idx++] = DUCK;
    for (int i = 0; i < INITIAL_TILE_COUNTS[BASE_TREE]; ++i) tiles[idx++] = TREE;

    std::shuffle(tiles, tiles + TOTAL_TILES, rng);
    idx = 0;
    for (int sq = 0; sq < NUM_SQUARES; ++sq) {
        if (sq == CENTER_SQ) {
            s->hidden_board[sq] = EMPTY;
        } else {
            s->hidden_board[sq] = tiles[idx++];
        }
    }
}

void halali_reset_from_hidden(HalaliState* s, const uint8_t* hidden_board) {
    init_common(s, 0);
    std::memcpy(s->hidden_board, hidden_board, NUM_SQUARES);
}

void halali_reset_belief(HalaliState* s) {
    init_common(s, 1);
    std::memset(s->hidden_board, EMPTY, NUM_SQUARES);
}

static bool has_any_legal_move(const HalaliState* s) {
    if (s->done) return false;
    if (s->face_down_count > 0) return true;

    const int p = s->current_player;
    const int pp_src = s->pingpong_src[p];
    const int pp_dst = s->pingpong_dst[p];
    const bool in_endphase = (s->face_down_count == 0 && s->endgame_plies_left > 0);

    for (int sq = 0; sq < NUM_SQUARES; ++sq) {
        const uint8_t tile = s->board[sq];
        if (!is_moveable_by(tile, p)) continue;
        if (sq == s->frozen_bird_sq) continue;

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
                    const uint8_t target = s->board[nsq];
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

static int get_legal_actions_unsorted(const HalaliState* s, int32_t* actions_out) {
    if (s->done) return 0;
    int count = 0;

    const int p = s->current_player;
    const int pp_src = s->pingpong_src[p];
    const int pp_dst = s->pingpong_dst[p];
    const bool in_endphase = (s->face_down_count == 0 && s->endgame_plies_left > 0);

    for (int sq = 0; sq < NUM_SQUARES; ++sq) {
        const uint8_t tile = s->board[sq];
        if (tile == FACE_DOWN) {
            actions_out[count++] = sq;
            continue;
        }
        if (!is_moveable_by(tile, p)) continue;
        if (sq == s->frozen_bird_sq) continue;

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
                    const uint8_t target = s->board[nsq];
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

int halali_get_legal_actions(const HalaliState* s, int32_t* actions_out) {
    int count = get_legal_actions_unsorted(s, actions_out);
    if (count > 1) {
        std::sort(actions_out, actions_out + count);
    }
    return count;
}

int halali_get_legal_mask(const HalaliState* s, uint8_t* mask_out) {
    std::memset(mask_out, 0, ACTION_SPACE_SIZE);
    if (s->done) return 0;

    int count = 0;
    const int p = s->current_player;
    const int pp_src = s->pingpong_src[p];
    const int pp_dst = s->pingpong_dst[p];
    const bool in_endphase = (s->face_down_count == 0 && s->endgame_plies_left > 0);

    for (int sq = 0; sq < NUM_SQUARES; ++sq) {
        const uint8_t tile = s->board[sq];
        if (tile == FACE_DOWN) {
            mask_out[sq] = 1;
            ++count;
            continue;
        }
        if (!is_moveable_by(tile, p)) continue;
        if (sq == s->frozen_bird_sq) continue;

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
                    const uint8_t target = s->board[nsq];
                    if (target == EMPTY) {
                        if (!(sq == pp_dst && nsq == pp_src)) {
                            mask_out[encode_move(r, c, d, dist)] = 1;
                            ++count;
                        }
                    } else {
                        if (can_capture(tile, target, d) && !(sq == pp_dst && nsq == pp_src)) {
                            mask_out[encode_move(r, c, d, dist)] = 1;
                            ++count;
                        }
                        break;
                    }
                } else {
                    if (in_endphase && is_own && is_exit_dest(nr, nc)) {
                        mask_out[encode_move(r, c, d, dist)] = 1;
                        ++count;
                    }
                    break;
                }
            }
        }
    }
    return count;
}

static inline int8_t score_winner(const HalaliState* s) {
    if (s->scores[PLAYER_BLUE] > s->scores[PLAYER_BROWN]) return 1;
    if (s->scores[PLAYER_BROWN] > s->scores[PLAYER_BLUE]) return -1;
    return 0;
}

static void finalize_ply(HalaliState* s, bool was_in_endphase) {
    if (was_in_endphase) {
        s->endgame_plies_left -= 1;
    } else if (s->face_down_count == 0) {
        s->endgame_plies_left = ENDGAME_TOTAL_PLIES;
    }

    s->current_player = 1 - s->current_player;
    s->ply_count += 1;

    if (s->no_progress_plies >= MAX_NO_PROGRESS_PLIES) {
        s->done = 1;
        s->winner = 0;
        return;
    }

    if (s->face_down_count == 0 &&
        (s->endgame_plies_left == 0 || s->blue_own_count == 0 || s->brown_own_count == 0)) {
        s->done = 1;
        s->winner = score_winner(s);
        return;
    }

    if (!has_any_legal_move(s)) {
        s->done = 1;
        s->winner = score_winner(s);
    }
}

static int apply_flip_transition(HalaliState* s, int sq, uint8_t tile_type) {
    const int8_t base = TILE_TO_BASE[tile_type];
    if (base < 0 || s->unrevealed_counts[base] <= 0) return -1;

    const bool was_in_endphase = (s->face_down_count == 0);
    s->board[sq] = tile_type;
    s->hidden_board[sq] = EMPTY;
    s->face_down_count -= 1;
    s->unrevealed_counts[base] -= 1;

    const int8_t owner = TILE_OWNER[tile_type];
    if (owner == OWNER_BLUE) {
        s->blue_own_count += 1;
    } else if (owner == OWNER_BROWN) {
        s->brown_own_count += 1;
    }

    const int p = s->current_player;
    s->pingpong_src[p] = -1;
    s->pingpong_dst[p] = -1;
    s->frozen_bird_sq = is_neutral_bird(tile_type) ? static_cast<int8_t>(sq) : -1;
    s->no_progress_plies = 0;

    finalize_ply(s, was_in_endphase);
    return 0;
}

int halali_apply_flip_outcome(HalaliState* s, int32_t sq, uint8_t tile_type) {
    if (s->done) return -1;
    if (sq < 0 || sq >= NUM_SQUARES || s->board[sq] != FACE_DOWN) return -1;
    if (tile_type < BEAR || tile_type > TREE) return -1;

    if (!s->belief_mode && s->hidden_board[sq] != tile_type) {
        s->belief_mode = 1;
        std::memset(s->hidden_board, EMPTY, NUM_SQUARES);
    }
    return apply_flip_transition(s, sq, tile_type);
}

int halali_get_flip_outcomes(const HalaliState* s, uint8_t* tiles_out, float* probs_out) {
    if (s->face_down_count <= 0) return 0;
    const float total = static_cast<float>(s->face_down_count);
    int n = 0;

    if (s->unrevealed_counts[BASE_BEAR] > 0) {
        tiles_out[n] = BEAR;
        probs_out[n++] = s->unrevealed_counts[BASE_BEAR] / total;
    }
    if (s->unrevealed_counts[BASE_FOX] > 0) {
        tiles_out[n] = FOX;
        probs_out[n++] = s->unrevealed_counts[BASE_FOX] / total;
    }
    if (s->unrevealed_counts[BASE_LUMBERJACK] > 0) {
        tiles_out[n] = LUMBERJACK;
        probs_out[n++] = s->unrevealed_counts[BASE_LUMBERJACK] / total;
    }
    if (s->unrevealed_counts[BASE_HUNTER] > 0) {
        const float p_h = (s->unrevealed_counts[BASE_HUNTER] / total) * 0.25f;
        for (int d = 0; d < 4; ++d) {
            tiles_out[n] = static_cast<uint8_t>(HUNTER_N + d);
            probs_out[n++] = p_h;
        }
    }
    if (s->unrevealed_counts[BASE_PHEASANT] > 0) {
        tiles_out[n] = PHEASANT;
        probs_out[n++] = s->unrevealed_counts[BASE_PHEASANT] / total;
    }
    if (s->unrevealed_counts[BASE_DUCK] > 0) {
        tiles_out[n] = DUCK;
        probs_out[n++] = s->unrevealed_counts[BASE_DUCK] / total;
    }
    if (s->unrevealed_counts[BASE_TREE] > 0) {
        tiles_out[n] = TREE;
        probs_out[n++] = s->unrevealed_counts[BASE_TREE] / total;
    }
    return n;
}

int halali_step(HalaliState* s, int32_t action_id) {
    if (s->done || action_id < 0 || action_id >= ACTION_SPACE_SIZE) return -1;

    const int plane = action_id / NUM_SQUARES;
    const int sq = action_id % NUM_SQUARES;

    if (plane == 0) {
        if (s->board[sq] != FACE_DOWN || s->belief_mode) return -1;
        return apply_flip_transition(s, sq, s->hidden_board[sq]);
    }

    const int idx = plane - 1;
    const int dir = idx / 7;
    const int dist = (idx % 7) + 1;
    const int r = sq / BOARD_SIZE;
    const int c = sq % BOARD_SIZE;

    const int p = s->current_player;
    const uint8_t tile = s->board[sq];
    if (!is_moveable_by(tile, p)) return -1;
    if (sq == s->frozen_bird_sq) return -1;
    if (dist > max_range(tile)) return -1;

    const int dr = DR[dir];
    const int dc = DC[dir];
    for (int k = 1; k < dist; ++k) {
        const int kr = r + dr * k;
        const int kc = c + dc * k;
        if (kr < 0 || kr >= BOARD_SIZE || kc < 0 || kc >= BOARD_SIZE) return -1;
        if (s->board[kr * BOARD_SIZE + kc] != EMPTY) return -1;
    }

    const int nr = r + dr * dist;
    const int nc = c + dc * dist;
    const bool was_in_endphase = (s->face_down_count == 0);
    const bool in_endphase = (s->face_down_count == 0 && s->endgame_plies_left > 0);
    const bool is_own = (TILE_OWNER[tile] == p);

    if (nr < 0 || nr >= BOARD_SIZE || nc < 0 || nc >= BOARD_SIZE) {
        if (!(in_endphase && is_own && is_exit_dest(nr, nc))) return -1;

        s->board[sq] = EMPTY;
        s->scores[p] += TILE_POINTS[tile];
        if (p == PLAYER_BLUE) {
            s->blue_own_count -= 1;
        } else {
            s->brown_own_count -= 1;
        }
        s->pingpong_src[p] = -1;
        s->pingpong_dst[p] = -1;
        s->frozen_bird_sq = -1;
        s->no_progress_plies = 0;
        finalize_ply(s, was_in_endphase);
        return 0;
    }

    const int nsq = nr * BOARD_SIZE + nc;
    if (sq == s->pingpong_dst[p] && nsq == s->pingpong_src[p]) return -1;

    const uint8_t target = s->board[nsq];
    bool captured = false;
    if (target != EMPTY) {
        if (!can_capture(tile, target, dir)) return -1;
        captured = true;
        s->scores[p] += TILE_POINTS[target];
        const int8_t target_owner = TILE_OWNER[target];
        if (target_owner == OWNER_BLUE) {
            s->blue_own_count -= 1;
        } else if (target_owner == OWNER_BROWN) {
            s->brown_own_count -= 1;
        }
        const int opp = 1 - p;
        if (nsq == s->pingpong_dst[opp]) {
            s->pingpong_src[opp] = -1;
            s->pingpong_dst[opp] = -1;
        }
    }

    s->board[nsq] = tile;
    s->board[sq] = EMPTY;

    if (is_own) {
        s->pingpong_src[p] = static_cast<int8_t>(sq);
        s->pingpong_dst[p] = static_cast<int8_t>(nsq);
    } else {
        s->pingpong_src[p] = -1;
        s->pingpong_dst[p] = -1;
    }

    s->frozen_bird_sq = is_neutral_bird(tile) ? static_cast<int8_t>(nsq) : -1;
    if (captured) {
        s->no_progress_plies = 0;
    } else {
        s->no_progress_plies += 1;
    }

    finalize_ply(s, was_in_endphase);
    return 0;
}

void halali_encode_obs(const HalaliState* s, float* obs_out) {
    std::memset(obs_out, 0, OBS_CHANNELS * NUM_SQUARES * sizeof(float));

    // Channels 0..11: board tile one-hot planes
    for (int sq = 0; sq < NUM_SQUARES; ++sq) {
        const int ch = TILE_TO_OBS_CHANNEL[s->board[sq]];
        obs_out[ch * NUM_SQUARES + sq] = 1.0f;
    }

    // Channel 12: frozen neutral bird
    if (s->frozen_bird_sq >= 0) {
        obs_out[12 * NUM_SQUARES + s->frozen_bird_sq] = 1.0f;
    }

    // Channels 13..16: ping-pong squares relative to current player
    const int me = s->current_player;
    const int opp = 1 - me;
    if (s->pingpong_src[me] >= 0) obs_out[13 * NUM_SQUARES + s->pingpong_src[me]] = 1.0f;
    if (s->pingpong_dst[me] >= 0) obs_out[14 * NUM_SQUARES + s->pingpong_dst[me]] = 1.0f;
    if (s->pingpong_src[opp] >= 0) obs_out[15 * NUM_SQUARES + s->pingpong_src[opp]] = 1.0f;
    if (s->pingpong_dst[opp] >= 0) obs_out[16 * NUM_SQUARES + s->pingpong_dst[opp]] = 1.0f;

    // Channels 17..33: scalar broadcast planes
    auto fill_plane = [obs_out](int ch, float val) {
        if (val != 0.0f) {
            float* dst = obs_out + ch * NUM_SQUARES;
            std::fill(dst, dst + NUM_SQUARES, val);
        }
    };

    if (me == PLAYER_BLUE) fill_plane(17, 1.0f);
    fill_plane(18, s->scores[me] / SCORE_NORM);
    fill_plane(19, s->scores[opp] / SCORE_NORM);
    fill_plane(20, (s->scores[me] - s->scores[opp]) / SCORE_NORM);
    fill_plane(21, s->face_down_count / static_cast<float>(TOTAL_TILES));
    if (s->face_down_count == 0 && s->endgame_plies_left > 0) fill_plane(22, 1.0f);
    fill_plane(23, s->endgame_plies_left / static_cast<float>(ENDGAME_TOTAL_PLIES));
    fill_plane(24, s->no_progress_plies / static_cast<float>(MAX_NO_PROGRESS_PLIES));

    for (int i = 0; i < NUM_BASE_TILES; ++i) {
        fill_plane(25 + i, s->unrevealed_counts[i] / static_cast<float>(INITIAL_TILE_COUNTS[i]));
    }

    fill_plane(32, s->blue_own_count / BLUE_INITIAL_OWN);
    fill_plane(33, s->brown_own_count / BROWN_INITIAL_OWN);

    // Channel 34: exit gate squares, Channel 35: center square
    for (int i = 0; i < 4; ++i) {
        obs_out[34 * NUM_SQUARES + EXIT_GATE_SQUARES[i]] = 1.0f;
    }
    obs_out[35 * NUM_SQUARES + CENTER_SQ] = 1.0f;
}

static uint8_t sample_belief_tile(const HalaliState* s, uint64_t& rng) {
    const int total = s->face_down_count;
    int r = static_cast<int>(next_u64(rng) % static_cast<uint64_t>(total));
    for (int b = 0; b < NUM_BASE_TILES; ++b) {
        const int cnt = s->unrevealed_counts[b];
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

int halali_random_rollout(const HalaliState* s, uint64_t seed, int32_t max_plies) {
    HalaliState sim = *s;
    uint64_t rng = seed ? seed : 0x123456789abcdef0ULL;
    int32_t actions[ACTION_SPACE_SIZE];
    int32_t plies = 0;

    while (!sim.done) {
        if (max_plies > 0 && plies >= max_plies) {
            return score_winner(&sim);
        }
        const int n = get_legal_actions_unsorted(&sim, actions);
        if (n <= 0) {
            return score_winner(&sim);
        }
        const int32_t action = actions[next_u64(rng) % static_cast<uint64_t>(n)];
        if (sim.belief_mode && action < NUM_SQUARES) {
            const uint8_t tile = sample_belief_tile(&sim, rng);
            apply_flip_transition(&sim, action, tile);
        } else {
            halali_step(&sim, action);
        }
        ++plies;
    }
    return sim.winner;
}

void halali_batch_rollouts(const HalaliState* s, int32_t n_rollouts, uint64_t seed, int32_t* results_out) {
    uint64_t base = seed ? seed : 0xabcdef0123456789ULL;
    for (int32_t i = 0; i < n_rollouts; ++i) {
        const uint64_t rseed = base ^ (static_cast<uint64_t>(i + 1) * 0x9e3779b97f4a7c15ULL);
        results_out[i] = halali_random_rollout(s, rseed, 0);
    }
}

}  // extern "C"
