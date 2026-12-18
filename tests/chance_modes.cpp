// g++ -O3 -std=c++17 -fopenmp -Wall -Wextra tests/chance_modes.cpp -o /tmp/chance_modes
#include "../halali/fast_mcts.cpp"

#include <array>
#include <cstdio>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #expr); \
    std::exit(1); \
} } while (false)

using mcts::ChanceMode;

static HalaliState remaining(std::array<int, 7> counts) {
    HalaliState state{};
    halali_reset_belief(&state);
    constexpr uint8_t tiles[] = {BEAR, FOX, LUMBERJACK, HUNTER_N, PHEASANT, DUCK, TREE};
    int sq = 1;  // Keep the first square available for a flip.
    for (int i = 0; i < NUM_BASE_TILES; ++i) {
        while (state.unrevealed_counts[i] > counts[i]) {
            if (sq == CENTER_SQ) ++sq;
            CHECK(halali_apply_flip_outcome(&state, sq++, tiles[i]) == 0);
        }
    }
    return state;
}

static void check_cycle(const HalaliState& state, ChanceMode mode) {
    mcts::MCTSTree tree;
    tree.init(state, mode);
    mcts::CChanceNode node(state, 0, mode, tree.root_seed);
    const int cycle = 4 * state.face_down_count;
    int counts[12] = {};
    for (int n = 1; n <= 2 * cycle; ++n) {
        const int slot = node.select_slot(mode, state);
        CHECK(slot >= 0 && slot < node.num_outcomes);
        const int tile = node.outcome_tiles[slot];
        CHECK(state.unrevealed_counts[TILE_TO_BASE[tile]] > 0);
        ++counts[tile];
        ++node.outcome_visits[slot];
        ++node.total_visits;
        if (mode == ChanceMode::Grouped || mode == ChanceMode::Mixed) {
            auto range = std::minmax_element(counts + HUNTER_N, counts + HUNTER_W + 1);
            CHECK(*range.second - *range.first <= 1);
        }
        for (int t = BEAR; t <= TREE; ++t) {
            const int weight = state.unrevealed_counts[TILE_TO_BASE[t]] * (is_hunter(t) ? 1 : 4);
            const int diff = std::abs(counts[t] * cycle - n * weight);
            CHECK(diff < 4 * cycle);
            if (n % cycle == 0) CHECK(diff == 0);
        }
    }
}

// Force one root edge in the production search, with a uniform mock network.
// The mode captured during creation must survive subsequent environment changes.
static std::vector<int> root_sequence(int id, const char* name, int size) {
    std::vector<HalaliState> states(size);
    for (int i = 0; i < size; ++i) halali_reset(&states[i], 1000 + size + i);
    CHECK(setenv("HALALI_CHANCE_MODE", name, 1) == 0);
    CHECK(mcts_chance_mode() == id);
    auto* batch = mcts_batch_create(states.data(), size, 1.5f, 0.15f, 0.08f);
    CHECK(setenv("HALALI_CHANCE_MODE", id == 0 ? "mixed" : "baseline", 1) == 0);
    std::vector<int32_t> ids(size), forced(size, 0);
    std::vector<float> obs(size * OBS_CHANNELS * NUM_SQUARES);
    std::vector<float> logits(size * ACTION_SPACE_SIZE, 0), values(size, 0);
    CHECK(mcts_batch_get_root_obs(batch, obs.data(), ids.data()) == size);
    mcts_batch_expand_roots(batch, ids.data(), size, logits.data(), values.data(), 0, 0, 0, 42);
    std::vector<int> sequence;
    for (int i = 0; i < 48; ++i) {
        CHECK(mcts_batch_select_leaves(batch, forced.data(), obs.data(), ids.data()) == size);
        for (int j = 0; j < size; ++j) {
            const auto& tree = batch->trees[j];
            CHECK(static_cast<int>(tree.chance_mode) == id);
            const auto& step = tree.pending_path.front();
            const int tile = tree.chance_nodes.at(step.chance_id).outcome_tiles[step.outcome_slot];
            if (j == 0) sequence.push_back(tile);
            CHECK(sequence.back() == tile);
        }
        mcts_batch_expand_and_backprop(batch, logits.data(), values.data());
    }
    mcts_batch_destroy(batch);
    return sequence;
}

// Across distinct public positions and actions, randomized first visits
// should sample the posterior (47 tiles left after a single tree reveal).
static void check_first_visits(ChanceMode mode) {
    int counts[12] = {};
    for (int reveal = 0; reveal < NUM_SQUARES; ++reveal) {
        if (reveal == CENTER_SQ) continue;
        HalaliState state{};
        halali_reset_belief(&state);
        CHECK(halali_apply_flip_outcome(&state, reveal, TREE) == 0);
        mcts::MCTSTree tree;
        tree.init(state, mode);
        for (int action = 0; action < NUM_SQUARES; ++action) {
            if (state.board[action] != FACE_DOWN) continue;
            mcts::CChanceNode node(state, action, mode, tree.root_seed);
            ++counts[node.outcome_tiles[node.select_slot(mode, state)]];
        }
    }
    for (int t = BEAR; t <= TREE; ++t) {
        const int remaining_count = INITIAL_TILE_COUNTS[TILE_TO_BASE[t]] - (t == TREE);
        const int expected = 48 * remaining_count / (is_hunter(t) ? 4 : 1);
        CHECK(std::abs(counts[t] - expected) < 6 * std::sqrt(expected));
    }
}

int main() {
    CHECK(unsetenv("HALALI_CHANCE_MODE") == 0);
    CHECK(mcts_chance_mode() == 0);
    const char* names[] = {"baseline", "grouped", "randomized", "mixed"};
    for (int id = 0; id < 4; ++id) {
        const auto mode = static_cast<ChanceMode>(id);
        const auto seq = root_sequence(id, names[id], 1);
        CHECK(seq == root_sequence(id, names[id], 16));
        const int first = std::find_if(seq.begin(), seq.end(), is_hunter) - seq.begin() + 1;
        CHECK(first <= 48);
        if (id == 0) CHECK(first == 11);
        if (id == 1) CHECK(first == 2);
        check_cycle(remaining({2, 6, 2, 8, 8, 7, 15}), mode);
        check_cycle(remaining({0, 3, 0, 1, 0, 0, 9}), mode);
        check_cycle(remaining({1, 0, 2, 0, 3, 0, 0}), mode);
        check_cycle(remaining({0, 0, 0, 1, 0, 0, 0}), mode);
        check_cycle(remaining({0, 0, 0, 0, 0, 0, 1}), mode);
        if (id >= 2) check_first_visits(mode);
        std::printf("%s passed, first hunter on visit %d\n", names[id], first);
    }
}
