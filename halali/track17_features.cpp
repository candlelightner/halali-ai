// Public tactical and flip-risk planes for Track 17.
// g++ -O3 -std=c++17 -fopenmp -shared -fPIC halali/track17_features.cpp -o halali/libtrack17_features.so

#include "fast_halali.cpp"

namespace {

constexpr int MAPS = 10;

// Decode only public fields used by legality, transitions and flip odds.
// The observation does not encode the absolute ply or an explicit done flag.
HalaliState decode_public(const float* obs) {
    auto scalar = [obs](int channel, float scale) {
        return static_cast<int>(obs[channel * NUM_SQUARES] * scale + 0.5f);
    };
    auto marker = [obs](int channel) {
        const float* plane = obs + channel * NUM_SQUARES;
        for (int sq = 0; sq < NUM_SQUARES; ++sq)
            if (plane[sq] > 0.5f) return sq;
        return -1;
    };

    HalaliState s{};
    s.belief_mode = 1;
    for (int sq = 0; sq < NUM_SQUARES; ++sq) {
        for (int ch = 1; ch < 12; ++ch) {
            if (obs[ch * NUM_SQUARES + sq] > 0.5f) {
                s.board[sq] = ch == 1 ? FACE_DOWN : ch - 1;
                break;
            }
        }
    }
    const int me = obs[17 * NUM_SQUARES] > 0.5f ? PLAYER_BLUE : PLAYER_BROWN;
    s.current_player = me;
    s.frozen_bird_sq = marker(12);
    for (int i = 0; i < 2; ++i) {
        s.pingpong_src[me ^ i] = marker(13 + 2 * i);
        s.pingpong_dst[me ^ i] = marker(14 + 2 * i);
        s.scores[me ^ i] = scalar(18 + i, SCORE_NORM);
    }
    s.face_down_count = scalar(21, TOTAL_TILES);
    s.endgame_plies_left = scalar(23, ENDGAME_TOTAL_PLIES);
    s.no_progress_plies = scalar(24, MAX_NO_PROGRESS_PLIES);
    for (int i = 0; i < NUM_BASE_TILES; ++i)
        s.unrevealed_counts[i] = scalar(25 + i, INITIAL_TILE_COUNTS[i]);
    s.blue_own_count = scalar(32, BLUE_INITIAL_OWN);
    s.brown_own_count = scalar(33, BROWN_INITIAL_OWN);
    s.done = s.no_progress_plies >= MAX_NO_PROGRESS_PLIES ||
             (!s.face_down_count && (!s.endgame_plies_left || !s.blue_own_count || !s.brown_own_count));
    return s;
}

// From a candidate square, only the first occupied square along each ray
// matters. Precompute which tile IDs can be taken or attack along that ray.
struct CaptureTable {
    int8_t next[NUM_SQUARES][4];
    uint16_t targets[2][4][12]{};    // [adjacent][outward direction][visible attacker]
    uint16_t attackers[2][4][12]{};  // [adjacent][outward direction][visible target]

    CaptureTable() {
        for (int d = 0; d < 4; ++d) {
            for (int sq = 0; sq < NUM_SQUARES; ++sq) {
                const int r = sq / BOARD_SIZE + DR[d], c = sq % BOARD_SIZE + DC[d];
                next[sq][d] = r >= 0 && r < BOARD_SIZE && c >= 0 && c < BOARD_SIZE
                               ? r * BOARD_SIZE + c : -1;
            }
            for (int near = 0; near <= 1; ++near) {
                for (int a = BEAR; a <= TREE; ++a) {
                    if (!near && max_range(a) == 1) continue;
                    for (int t = BEAR; t <= TREE; ++t) {
                        if (can_capture(a, t, d ^ 2)) targets[near][d][a] |= 1u << t;
                        if (can_capture(a, t, d)) attackers[near][d][t] |= 1u << a;
                    }
                }
            }
        }
    }

    int first(const HalaliState& s, int sq, int d) const {
        int p = next[sq][d];
        while (p >= 0 && s.board[p] == EMPTY) p = next[p][d];
        return p;
    }
};

const CaptureTable rays;

inline bool forbidden_return(const HalaliState& s, int player, int src, int dst) {
    return src == s.pingpong_dst[player] && dst == s.pingpong_src[player];
}

bool safe_move(const HalaliState& s, int action, int dst) {
    HalaliState after = s;
    halali_step(&after, action);  // Includes final ply, no-progress and elimination checks.
    if (after.done) return true;
    const int other = after.current_player;
    for (int d = 0; d < 4; ++d) {
        const int from = rays.first(after, dst, d);
        if (from < 0 || TILE_OWNER[after.board[from]] != other ||
            forbidden_return(after, other, from, dst)) continue;
        const bool near = from == rays.next[dst][d];
        if (rays.targets[near][d][after.board[from]] & (1u << after.board[dst])) return false;
    }
    return true;
}

void tactical(HalaliState s, float* out) {
    int32_t actions[ACTION_SPACE_SIZE];
    for (int side = 0; side < 2; ++side) {
        const int n = get_legal_actions_unsorted(&s, actions);
        if (!n) return;  // A mover without a legal action has already lost the turn to game end.
        for (int i = 0; i < n; ++i) {
            const int a = actions[i];
            if (a < NUM_SQUARES) continue;
            const int src = a % NUM_SQUARES;
            const int plane = a / NUM_SQUARES - 1;
            const int d = plane / BOARD_SIZE, dist = plane % BOARD_SIZE + 1;
            const int r = src / BOARD_SIZE + DR[d] * dist;
            const int c = src % BOARD_SIZE + DC[d] * dist;
            out[side * NUM_SQUARES + src] += 1.0f / 16;
            if (r < 0 || r >= BOARD_SIZE || c < 0 || c >= BOARD_SIZE) {
                if (!side) out[6 * NUM_SQUARES + src] += 1.0f / 16;
                continue;
            }
            const int dst = r * BOARD_SIZE + c;
            out[(2 + side) * NUM_SQUARES + dst] += 1.0f / 8;
            if (s.board[dst] != EMPTY) out[(4 + side) * NUM_SQUARES + dst] += 1.0f / 4;
            if (!side && safe_move(s, a, dst)) out[6 * NUM_SQUARES + src] += 1.0f / 16;
        }
        // Keep both players' ping-pong restrictions and the frozen bird unchanged.
        s.current_player ^= 1;
    }
}

void flip_risk(const HalaliState& s, float* out) {
    uint8_t tiles[10];
    float probs[10];
    const int n = halali_get_flip_outcomes(&s, tiles, probs);
    const int me = s.current_player, other = 1 - me;
    for (int sq = 0; sq < NUM_SQUARES; ++sq) {
        if (s.board[sq] != FACE_DOWN) continue;
        // A flip leaves the opponent's ping-pong restriction intact. A frozen
        // bird can be captured, and only colored pieces can make captures.
        uint16_t taken = 0, attacks = 0;
        for (int d = 0; d < 4; ++d) {
            const int p = rays.first(s, sq, d);
            if (p < 0) continue;
            const int visible = s.board[p];
            const bool near = p == rays.next[sq][d];
            if (TILE_OWNER[visible] == other && !forbidden_return(s, other, p, sq))
                taken |= rays.targets[near][d][visible];
            if (TILE_OWNER[visible] == me && !forbidden_return(s, other, sq, p))
                attacks |= rays.attackers[near][d][visible];
        }
        if (!(taken | attacks)) continue;
        for (int j = 0; j < n; ++j) {
            const int tile = tiles[j];
            const unsigned bit = 1u << tile;
            if (!((taken | attacks) & bit)) continue;
            if (s.face_down_count == 1) {
                HalaliState after = s;
                apply_flip_transition(&after, sq, tile);
                if (after.done) continue;
            }
            // Union over legal captures so multiple attackers count only once.
            if (taken & bit) {
                out[7 * NUM_SQUARES + sq] += probs[j];
                out[8 * NUM_SQUARES + sq] += probs[j] * TILE_POINTS[tile] / 10.0f;
            }
            if ((attacks & bit) && TILE_OWNER[tile] == other)
                out[9 * NUM_SQUARES + sq] += probs[j];
        }
    }
}

}  // namespace

extern "C" void track17_features(const float* obs, int n, int mode, float* out) {
    #pragma omp parallel for schedule(static) if (n >= 16)
    for (int i = 0; i < n; ++i) {
        float* maps = out + i * MAPS * NUM_SQUARES;
        std::fill_n(maps, MAPS * NUM_SQUARES, 0.0f);
        if (!(mode & 3)) continue;
        const HalaliState s = decode_public(obs + i * OBS_CHANNELS * NUM_SQUARES);
        if (s.done) continue;
        if (mode & 1) tactical(s, maps);
        if ((mode & 2) && s.face_down_count) flip_risk(s, maps);
    }
}
