// Ultra-fast C++17 Batched Chance-Node MCTS for Neural AlphaZero & Gumbel AlphaZero.
// Directly #includes fast_halali.cpp so game rules & obs encoding are 100% identical.
//
// Compile on Linux:
//   g++ -O3 -std=c++17 -fopenmp -Wall -Wextra -shared -fPIC halali/fast_mcts.cpp -o halali/libfast_mcts.so

#include "fast_halali.cpp"

#ifdef _OPENMP
#include <omp.h>
#endif

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace mcts {

struct CChanceNode {
    int32_t sq = -1;
    int32_t num_outcomes = 0;
    uint8_t outcome_tiles[10];
    float outcome_probs[10];
    int32_t outcome_visits[10];
    int32_t child_dec_id[10];  // -1 if not yet created
    int32_t total_visits = 0;
    double value_sum = 0.0;

    int select_outcome_slot() const {
        const float target_n = static_cast<float>(total_visits + 1);
        int best_slot = 0;
        float best_def = -1e30f;
        for (int k = 0; k < num_outcomes; ++k) {
            const float def = outcome_probs[k] * target_n - static_cast<float>(outcome_visits[k]);
            if (def > best_def) {
                best_def = def;
                best_slot = k;
            }
        }
        return best_slot;
    }
};

struct CDecisionNode {
    HalaliState state;
    int8_t player = 0;
    bool is_expanded = false;
    int32_t total_visits = 0;
    double value_sum = 0.0;
    float raw_value = 0.0f;

    std::vector<int32_t> legal_actions;
    std::vector<float> logits;
    std::vector<float> priors;
    std::vector<int32_t> visits;
    std::vector<double> value_sums;
    // child_ids[i] >= 0: DecisionNode index (if move) or ChanceNode index (if flip < 49); -1 if uncreated
    std::vector<int32_t> child_ids;

    inline double mean_value() const {
        return (total_visits == 0) ? static_cast<double>(raw_value)
                                   : (value_sum / static_cast<double>(total_visits));
    }

    int select_action_idx_puct(float c_puct, float fpu_reduction) const {
        const int n = static_cast<int>(legal_actions.size());
        const double parent_v = mean_value();
        const double fpu = parent_v - static_cast<double>(fpu_reduction);
        const double sqrt_n = std::sqrt(static_cast<double>(total_visits) + 1.0);

        int best_i = 0;
        double best_score = -1e30;
        for (int i = 0; i < n; ++i) {
            const int v = visits[i];
            const double q = (v > 0) ? (value_sums[i] / static_cast<double>(v)) : fpu;
            const double u = static_cast<double>(c_puct) * static_cast<double>(priors[i]) *
                             (sqrt_n / (1.0 + static_cast<double>(v)));
            const double sc = q + u;
            if (sc > best_score) {
                best_score = sc;
                best_i = i;
            }
        }
        return best_i;
    }
};

struct PathStep {
    int32_t dec_id;
    int32_t action_idx;
    int32_t chance_id;    // -1 if deterministic move
    int32_t outcome_slot; // -1 if deterministic move
};

struct MCTSTree {
    std::vector<CDecisionNode> dec_nodes;
    std::vector<CChanceNode> chance_nodes;
    std::vector<PathStep> pending_path;
    int32_t pending_leaf_id = -1;

    void init(const HalaliState& root_state) {
        dec_nodes.clear();
        chance_nodes.clear();
        dec_nodes.reserve(256);
        chance_nodes.reserve(128);
        pending_path.clear();
        pending_path.reserve(64);
        pending_leaf_id = -1;

        CDecisionNode root;
        root.state = root_state;
        // Enforce zero-cheating belief mode
        root.state.belief_mode = 1;
        std::memset(root.state.hidden_board, 0, NUM_SQUARES);
        root.player = root.state.current_player;
        dec_nodes.push_back(std::move(root));
    }
};

static inline double terminal_value_for_player(const HalaliState& s, int player, float score_weight) {
    const double v_win = (player == PLAYER_BLUE) ? static_cast<double>(s.winner)
                                                 : static_cast<double>(-s.winner);
    if (score_weight <= 0.0f) return v_win;
    const double my_s = static_cast<double>(s.scores[player]);
    const double opp_s = static_cast<double>(s.scores[1 - player]);
    const double v_score = std::tanh((my_s - opp_s) / 30.0);
    return (1.0 - static_cast<double>(score_weight)) * v_win + static_cast<double>(score_weight) * v_score;
}

static void expand_node(CDecisionNode& node, const float* policy_logits, float value) {
    int32_t tmp_actions[ACTION_SPACE_SIZE];
    const int n = halali_get_legal_actions(&node.state, tmp_actions);
    node.legal_actions.assign(tmp_actions, tmp_actions + n);
    node.logits.resize(n);
    node.priors.resize(n);
    node.visits.assign(n, 0);
    node.value_sums.assign(n, 0.0);
    node.child_ids.assign(n, -1);
    node.raw_value = value;
    node.is_expanded = true;

    if (n == 0) return;

    double max_l = -1e30;
    for (int i = 0; i < n; ++i) {
        const double l = static_cast<double>(policy_logits[tmp_actions[i]]);
        node.logits[i] = static_cast<float>(l);
        if (l > max_l) max_l = l;
    }
    double sum_e = 0.0;
    for (int i = 0; i < n; ++i) {
        const double e = std::exp(static_cast<double>(node.logits[i]) - max_l);
        node.priors[i] = static_cast<float>(e);
        sum_e += e;
    }
    const double inv_sum = (sum_e > 1e-18) ? (1.0 / sum_e) : (1.0 / static_cast<double>(n));
    for (int i = 0; i < n; ++i) {
        node.priors[i] = static_cast<float>(static_cast<double>(node.priors[i]) * inv_sum);
    }
}

static void add_dirichlet_noise(CDecisionNode& node, float alpha, float eps, std::mt19937_64& rng) {
    const int n = static_cast<int>(node.priors.size());
    if (!node.is_expanded || n <= 1 || eps <= 0.0f) return;
    std::gamma_distribution<double> gamma_dist(static_cast<double>(alpha), 1.0);
    std::vector<double> noise(n);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        double g = gamma_dist(rng);
        if (g < 1e-12) g = 1e-12;
        noise[i] = g;
        sum += g;
    }
    for (int i = 0; i < n; ++i) {
        const double p_noise = noise[i] / sum;
        node.priors[i] = static_cast<float>((1.0 - eps) * static_cast<double>(node.priors[i]) + eps * p_noise);
    }
}

static void backprop(MCTSTree& tree, int32_t leaf_id, double leaf_val) {
    CDecisionNode& leaf = tree.dec_nodes[leaf_id];
    leaf.total_visits += 1;
    leaf.value_sum += leaf_val;
    int cur_player = leaf.player;
    double val = leaf_val;

    for (int idx = static_cast<int>(tree.pending_path.size()) - 1; idx >= 0; --idx) {
        const PathStep& st = tree.pending_path[idx];
        CDecisionNode& dnode = tree.dec_nodes[st.dec_id];
        if (dnode.player != cur_player) {
            val = -val;
            cur_player = dnode.player;
        }
        if (st.chance_id >= 0) {
            CChanceNode& cnode = tree.chance_nodes[st.chance_id];
            cnode.total_visits += 1;
            cnode.outcome_visits[st.outcome_slot] += 1;
            cnode.value_sum += val;
        }
        dnode.visits[st.action_idx] += 1;
        dnode.value_sums[st.action_idx] += val;
        dnode.total_visits += 1;
        dnode.value_sum += val;
    }
}

struct MCTSBatch {
    std::vector<MCTSTree> trees;
    std::vector<int32_t> pending_tree_ids;
    std::vector<float> obs_scratch;
    std::vector<uint8_t> is_pending;
    float c_puct;
    float fpu_reduction;
    float score_weight;
};

static bool select_leaf_for_tree(
    MCTSTree& tree,
    int32_t forced_action,
    bool has_forced,
    float c_puct,
    float fpu_reduction,
    float score_weight,
    float* obs_dst
) {
    tree.pending_path.clear();
    tree.pending_leaf_id = -1;

    if (tree.dec_nodes[0].state.done || tree.dec_nodes[0].legal_actions.empty()) {
        return false;
    }
    if (has_forced && forced_action < 0) {
        return false;
    }

    int32_t node_id = 0;
    int depth = 0;
    while (tree.dec_nodes[node_id].is_expanded && !tree.dec_nodes[node_id].state.done) {
        if (tree.dec_nodes[node_id].legal_actions.empty()) break;

        int a_idx;
        if (depth == 0 && has_forced) {
            a_idx = forced_action;
        } else {
            a_idx = tree.dec_nodes[node_id].select_action_idx_puct(c_puct, fpu_reduction);
        }
        const int32_t action = tree.dec_nodes[node_id].legal_actions[a_idx];

        if (action < NUM_SQUARES) {
            // Stochastic flip -> ChanceNode
            int32_t cid = tree.dec_nodes[node_id].child_ids[a_idx];
            if (cid < 0) {
                CChanceNode cn;
                cn.sq = action;
                cn.num_outcomes = halali_get_flip_outcomes(
                    &tree.dec_nodes[node_id].state, cn.outcome_tiles, cn.outcome_probs
                );
                for (int k = 0; k < 10; ++k) {
                    cn.outcome_visits[k] = 0;
                    cn.child_dec_id[k] = -1;
                }
                cid = static_cast<int32_t>(tree.chance_nodes.size());
                tree.chance_nodes.push_back(cn);
                tree.dec_nodes[node_id].child_ids[a_idx] = cid;
            }
            const int slot = tree.chance_nodes[cid].select_outcome_slot();
            int32_t child_id = tree.chance_nodes[cid].child_dec_id[slot];
            if (child_id < 0) {
                HalaliState nxt = tree.dec_nodes[node_id].state;
                halali_apply_flip_outcome(&nxt, action, tree.chance_nodes[cid].outcome_tiles[slot]);
                CDecisionNode dn;
                dn.state = nxt;
                dn.player = nxt.current_player;
                child_id = static_cast<int32_t>(tree.dec_nodes.size());
                tree.dec_nodes.push_back(std::move(dn));
                tree.chance_nodes[cid].child_dec_id[slot] = child_id;
            }
            tree.pending_path.push_back({node_id, a_idx, cid, slot});
            node_id = child_id;
        } else {
            // Deterministic move/capture/exit
            int32_t child_id = tree.dec_nodes[node_id].child_ids[a_idx];
            if (child_id < 0) {
                HalaliState nxt = tree.dec_nodes[node_id].state;
                halali_step(&nxt, action);
                CDecisionNode dn;
                dn.state = nxt;
                dn.player = nxt.current_player;
                child_id = static_cast<int32_t>(tree.dec_nodes.size());
                tree.dec_nodes.push_back(std::move(dn));
                tree.dec_nodes[node_id].child_ids[a_idx] = child_id;
            }
            tree.pending_path.push_back({node_id, a_idx, -1, -1});
            node_id = child_id;
        }
        ++depth;
    }

    const auto& leaf = tree.dec_nodes[node_id];
    if (leaf.state.done || leaf.is_expanded) {
        const double tv = terminal_value_for_player(leaf.state, leaf.player, score_weight);
        backprop(tree, node_id, tv);
        return false;
    } else {
        tree.pending_leaf_id = node_id;
        halali_encode_obs(&leaf.state, obs_dst);
        return true;
    }
}

}  // namespace mcts

extern "C" {

mcts::MCTSBatch* mcts_batch_create(
    const HalaliState* states,
    int32_t batch_size,
    float c_puct,
    float fpu_reduction,
    float score_weight
) {
    auto* batch = new mcts::MCTSBatch();
    batch->c_puct = c_puct;
    batch->fpu_reduction = fpu_reduction;
    batch->score_weight = score_weight;
    batch->trees.resize(batch_size);
    batch->pending_tree_ids.reserve(batch_size);
    if (batch_size >= 16) {
        batch->obs_scratch.resize(static_cast<size_t>(batch_size) * OBS_CHANNELS * NUM_SQUARES);
        batch->is_pending.resize(batch_size, 0);
    }
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic) if (batch_size >= 16)
#endif
    for (int i = 0; i < batch_size; ++i) {
        batch->trees[i].init(states[i]);
    }
    return batch;
}

void mcts_batch_destroy(mcts::MCTSBatch* batch) {
    delete batch;
}

int32_t mcts_batch_get_root_obs(
    mcts::MCTSBatch* batch,
    float* obs_out,
    int32_t* active_ids_out
) {
    const int b = static_cast<int>(batch->trees.size());
    constexpr size_t OBS_SLICE = static_cast<size_t>(OBS_CHANNELS) * NUM_SQUARES;

    if (b >= 16) {
        float* scratch = batch->obs_scratch.data();
        uint8_t* pending = batch->is_pending.data();
        const float sw = batch->score_weight;
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic)
#endif
        for (int i = 0; i < b; ++i) {
            auto& root = batch->trees[i].dec_nodes[0];
            if (root.state.done) {
                root.raw_value = static_cast<float>(
                    mcts::terminal_value_for_player(root.state, root.player, sw)
                );
                root.is_expanded = true;
                pending[i] = 0;
            } else {
                halali_encode_obs(&root.state, scratch + static_cast<size_t>(i) * OBS_SLICE);
                pending[i] = 1;
            }
        }
        int32_t count = 0;
        for (int i = 0; i < b; ++i) {
            if (pending[i]) {
                std::memcpy(
                    obs_out + static_cast<size_t>(count) * OBS_SLICE,
                    scratch + static_cast<size_t>(i) * OBS_SLICE,
                    OBS_SLICE * sizeof(float)
                );
                active_ids_out[count] = i;
                ++count;
            }
        }
        return count;
    }

    int32_t count = 0;
    for (int i = 0; i < b; ++i) {
        auto& root = batch->trees[i].dec_nodes[0];
        if (root.state.done) {
            root.raw_value = static_cast<float>(
                mcts::terminal_value_for_player(root.state, root.player, batch->score_weight)
            );
            root.is_expanded = true;
            continue;
        }
        halali_encode_obs(&root.state, obs_out + static_cast<size_t>(count) * OBS_SLICE);
        active_ids_out[count] = i;
        ++count;
    }
    return count;
}

void mcts_batch_expand_roots(
    mcts::MCTSBatch* batch,
    const int32_t* active_ids,
    int32_t count,
    const float* policy_logits,
    const float* values,
    int32_t add_noise,
    float dir_alpha,
    float dir_eps,
    uint64_t seed
) {
    std::mt19937_64 rng(seed ? seed : 0x517cc1b727220a95ULL);
    for (int k = 0; k < count; ++k) {
        const int tid = active_ids[k];
        auto& root = batch->trees[tid].dec_nodes[0];
        mcts::expand_node(
            root,
            policy_logits + static_cast<size_t>(k) * ACTION_SPACE_SIZE,
            values[k]
        );
        if (add_noise) {
            mcts::add_dirichlet_noise(root, dir_alpha, dir_eps, rng);
        }
    }
}

int32_t mcts_batch_select_leaves(
    mcts::MCTSBatch* batch,
    const int32_t* forced_root_action_idx,
    float* obs_out,
    int32_t* pending_tree_ids_out
) {
    batch->pending_tree_ids.clear();
    const int b = static_cast<int>(batch->trees.size());
    const bool has_forced = (forced_root_action_idx != nullptr);
    const float c_puct = batch->c_puct;
    const float fpu_reduction = batch->fpu_reduction;
    const float score_weight = batch->score_weight;
    constexpr size_t OBS_SLICE = static_cast<size_t>(OBS_CHANNELS) * NUM_SQUARES;

    if (b >= 16) {
        float* scratch = batch->obs_scratch.data();
        uint8_t* pending = batch->is_pending.data();

#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic)
#endif
        for (int i = 0; i < b; ++i) {
            const int32_t forced = has_forced ? forced_root_action_idx[i] : -1;
            const bool is_pend = mcts::select_leaf_for_tree(
                batch->trees[i],
                forced,
                has_forced,
                c_puct,
                fpu_reduction,
                score_weight,
                scratch + static_cast<size_t>(i) * OBS_SLICE
            );
            pending[i] = is_pend ? 1 : 0;
        }

        int32_t pending_count = 0;
        for (int i = 0; i < b; ++i) {
            if (pending[i]) {
                std::memcpy(
                    obs_out + static_cast<size_t>(pending_count) * OBS_SLICE,
                    scratch + static_cast<size_t>(i) * OBS_SLICE,
                    OBS_SLICE * sizeof(float)
                );
                pending_tree_ids_out[pending_count] = i;
                batch->pending_tree_ids.push_back(i);
                ++pending_count;
            }
        }
        return pending_count;
    }

    int32_t pending_count = 0;
    for (int i = 0; i < b; ++i) {
        const int32_t forced = has_forced ? forced_root_action_idx[i] : -1;
        if (mcts::select_leaf_for_tree(
                batch->trees[i],
                forced,
                has_forced,
                c_puct,
                fpu_reduction,
                score_weight,
                obs_out + static_cast<size_t>(pending_count) * OBS_SLICE)) {
            pending_tree_ids_out[pending_count] = i;
            batch->pending_tree_ids.push_back(i);
            ++pending_count;
        }
    }
    return pending_count;
}

void mcts_batch_expand_and_backprop(
    mcts::MCTSBatch* batch,
    const float* policy_logits,
    const float* values
) {
    const int m = static_cast<int>(batch->pending_tree_ids.size());
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic) if (m >= 16)
#endif
    for (int k = 0; k < m; ++k) {
        const int tid = batch->pending_tree_ids[k];
        auto& tree = batch->trees[tid];
        const int32_t leaf_id = tree.pending_leaf_id;
        mcts::expand_node(
            tree.dec_nodes[leaf_id],
            policy_logits + static_cast<size_t>(k) * ACTION_SPACE_SIZE,
            values[k]
        );
        mcts::backprop(tree, leaf_id, static_cast<double>(values[k]));
    }
    batch->pending_tree_ids.clear();
}

void mcts_batch_get_results(
    mcts::MCTSBatch* batch,
    float* visit_policies_out,
    float* root_values_out
) {
    const int b = static_cast<int>(batch->trees.size());
    std::memset(visit_policies_out, 0, static_cast<size_t>(b) * ACTION_SPACE_SIZE * sizeof(float));
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (b >= 16)
#endif
    for (int i = 0; i < b; ++i) {
        const auto& root = batch->trees[i].dec_nodes[0];
        float* pol = visit_policies_out + static_cast<size_t>(i) * ACTION_SPACE_SIZE;
        const int n = static_cast<int>(root.legal_actions.size());
        double total_v = 0.0;
        for (int j = 0; j < n; ++j) total_v += static_cast<double>(root.visits[j]);
        if (total_v > 0.0) {
            for (int j = 0; j < n; ++j) {
                pol[root.legal_actions[j]] = static_cast<float>(static_cast<double>(root.visits[j]) / total_v);
            }
        } else {
            for (int j = 0; j < n; ++j) {
                pol[root.legal_actions[j]] = root.priors[j];
            }
        }
        root_values_out[i] = static_cast<float>(root.mean_value());
    }
}

int32_t mcts_batch_get_root_stats(
    mcts::MCTSBatch* batch,
    int32_t tree_id,
    int32_t* legal_out,
    float* logits_out,
    float* priors_out,
    int32_t* visits_out,
    double* value_sums_out,
    float* raw_value_out
) {
    const auto& root = batch->trees[tree_id].dec_nodes[0];
    const int32_t n = static_cast<int32_t>(root.legal_actions.size());
    if (n > 0) {
        std::memcpy(legal_out, root.legal_actions.data(), static_cast<size_t>(n) * sizeof(int32_t));
        std::memcpy(logits_out, root.logits.data(), static_cast<size_t>(n) * sizeof(float));
        std::memcpy(priors_out, root.priors.data(), static_cast<size_t>(n) * sizeof(float));
        std::memcpy(visits_out, root.visits.data(), static_cast<size_t>(n) * sizeof(int32_t));
        std::memcpy(value_sums_out, root.value_sums.data(), static_cast<size_t>(n) * sizeof(double));
    }
    *raw_value_out = root.raw_value;
    return n;
}

}  // extern "C"
