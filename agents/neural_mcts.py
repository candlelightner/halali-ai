"""Neural MCTS (Exact Chance-Node AlphaZero + Gumbel AlphaZero) & Batched GPU Self-Play.

Key Halali-specific design:
1. Flip actions (a < 49) branch through EXPLICIT CHANCE NODES with exact posterior
   probabilities p_k over remaining unrevealed tiles (at most 10 outcomes).
2. Chance node outcome selection uses low-discrepancy proportional-deficit allocation:
   argmax_k (p_k * (N_total + 1) - N_k), giving O(1/N) expectation accuracy instead
   of O(1/sqrt(N)) Monte Carlo variance.
3. Batched GPU inference runs B games concurrently so a single T4/A100 evaluates
   64-128 leaves per forward pass under AMP fp16/bf16.
4. Supports BOTH:
   - Classic AlphaZero PUCT + Dirichlet root noise
   - Gumbel AlphaZero (Gumbel-Top-k + Sequential Halving + completed-Q improved policy)
"""

from typing import Dict, List, Optional, Tuple
import math
import numpy as np
import torch
import torch.nn.functional as F

from agents.base import Agent
from halali.constants import (
    ACTION_SPACE_SIZE,
    NUM_SQUARES,
    SYM_INV,
)
from halali.engine import transform_obs_policy, untransform_policy
from halali.fast_engine import FastHalaliEngine


def _combined_value(wdl_logits: torch.Tensor, score_diff: torch.Tensor, score_weight: float = 0.08) -> torch.Tensor:
    """KataGo-style utility: mostly WDL win-loss, plus a small smooth score-margin tiebreak."""
    probs = F.softmax(wdl_logits, dim=-1)
    v_wdl = probs[..., 2] - probs[..., 0]
    if score_weight <= 0.0:
        return v_wdl
    v_score = torch.tanh(score_diff)
    return (1.0 - score_weight) * v_wdl + score_weight * v_score


class ChanceNode:
    """Stochastic chance node following a flip action at `sq`."""

    __slots__ = ("sq", "outcomes", "children", "outcome_visits", "total_visits", "value_sum")

    def __init__(self, sq: int, outcomes: List[Tuple[int, float]]):
        self.sq = sq
        self.outcomes = outcomes  # list of (tile_type, prob)
        self.children: Dict[int, "DecisionNode"] = {}
        self.outcome_visits: Dict[int, int] = {tile: 0 for tile, _ in outcomes}
        self.total_visits: int = 0
        self.value_sum: float = 0.0

    def select_outcome(self) -> int:
        """Low-discrepancy proportional selection: maximizes p_k * (N+1) - N_k."""
        target_n = self.total_visits + 1
        best_tile = self.outcomes[0][0]
        best_deficit = -1e18
        for tile, prob in self.outcomes:
            deficit = prob * target_n - self.outcome_visits[tile]
            if deficit > best_deficit:
                best_deficit = deficit
                best_tile = tile
        return best_tile


class DecisionNode:
    """Player decision node in Chance-Node MCTS."""

    __slots__ = (
        "state",
        "player",
        "is_expanded",
        "legal_actions",
        "priors",
        "logits",
        "visits",
        "value_sums",
        "total_visits",
        "value_sum",
        "raw_value",
        "children",
    )

    def __init__(self, state: FastHalaliEngine):
        self.state = state
        self.player = state.current_player
        self.is_expanded = False
        self.legal_actions: Optional[np.ndarray] = None
        self.priors: Optional[np.ndarray] = None
        self.logits: Optional[np.ndarray] = None
        self.visits: Optional[np.ndarray] = None
        self.value_sums: Optional[np.ndarray] = None
        self.total_visits: int = 0
        self.value_sum: float = 0.0
        self.raw_value: float = 0.0
        # action_idx (into legal_actions) -> DecisionNode (if move) or ChanceNode (if flip)
        self.children: Dict[int, object] = {}

    def expand(self, policy_logits: np.ndarray, value: float):
        legal = np.asarray(self.state.legal_actions(), dtype=np.int32)
        self.legal_actions = legal
        if len(legal) == 0:
            self.priors = np.empty(0, dtype=np.float32)
            self.logits = np.empty(0, dtype=np.float32)
            self.visits = np.empty(0, dtype=np.int32)
            self.value_sums = np.empty(0, dtype=np.float64)
            self.raw_value = value
            self.is_expanded = True
            return

        l_logits = policy_logits[legal].astype(np.float64)
        l_logits_shift = l_logits - np.max(l_logits)
        exp_l = np.exp(l_logits_shift)
        priors = (exp_l / np.sum(exp_l)).astype(np.float32)

        self.logits = l_logits.astype(np.float32)
        self.priors = priors
        self.visits = np.zeros(len(legal), dtype=np.int32)
        self.value_sums = np.zeros(len(legal), dtype=np.float64)
        self.raw_value = float(value)
        self.is_expanded = True

    def add_dirichlet_noise(self, rng: np.random.Generator, alpha: float = 0.3, eps: float = 0.25):
        if not self.is_expanded or len(self.priors) <= 1:
            return
        noise = rng.dirichlet(np.full(len(self.priors), alpha, dtype=np.float64)).astype(np.float32)
        self.priors = (1.0 - eps) * self.priors + eps * noise

    def mean_value(self) -> float:
        if self.total_visits == 0:
            return self.raw_value
        return self.value_sum / self.total_visits

    def q_values(self, fpu_reduction: float = 0.15) -> np.ndarray:
        """Return Q(s, a) array for all legal actions, with First-Play Urgency (FPU)."""
        parent_v = self.mean_value()
        fpu = parent_v - fpu_reduction
        q = np.full(len(self.legal_actions), fpu, dtype=np.float64)
        visited = self.visits > 0
        q[visited] = self.value_sums[visited] / self.visits[visited]
        return q

    def select_action_idx_puct(self, c_puct: float = 1.5, fpu_reduction: float = 0.15) -> int:
        q = self.q_values(fpu_reduction=fpu_reduction)
        sqrt_n = math.sqrt(self.total_visits + 1.0)
        u = c_puct * self.priors * (sqrt_n / (1.0 + self.visits))
        return int(np.argmax(q + u))


def _terminal_value_for_player(state: FastHalaliEngine, player: int, score_weight: float = 0.08) -> float:
    """Exact terminal outcome from `player`'s perspective in [-1, 1]."""
    w = state.winner  # +1 Blue, -1 Brown, 0 Draw
    v_win = float(w) if player == 0 else float(-w)
    if score_weight <= 0.0:
        return v_win
    my_s = state.scores[player]
    opp_s = state.scores[1 - player]
    v_score = math.tanh((my_s - opp_s) / 30.0)
    return (1.0 - score_weight) * v_win + score_weight * v_score


def _sigma_q(q_vals: np.ndarray, max_visit: int, c_visit: float = 50.0, c_scale: float = 1.0) -> np.ndarray:
    """Monotonic Q-transformation from Gumbel MuZero / AlphaZero (Danihelka et al. 2022)."""
    return (c_visit + max_visit) * c_scale * q_vals


def _completed_q_values(root: DecisionNode) -> np.ndarray:
    """Compute completed Q values for all legal actions at root (Gumbel AlphaZero)."""
    n_legal = len(root.legal_actions)
    visited = root.visits > 0
    if not np.any(visited):
        return np.full(n_legal, root.raw_value, dtype=np.float64)

    # Mixed value v_mix for unvisited actions (Eq. 33 in Gumbel MuZero paper)
    sum_n = float(np.sum(root.visits))
    q_vis = np.zeros(n_legal, dtype=np.float64)
    q_vis[visited] = root.value_sums[visited] / root.visits[visited]
    pi_vis_sum = float(np.sum(root.priors[visited]))
    if pi_vis_sum > 1e-8:
        weighted_q = float(np.sum(root.priors[visited] * q_vis[visited])) / pi_vis_sum
    else:
        weighted_q = root.raw_value
    v_mix = (root.raw_value + sum_n * weighted_q) / (1.0 + sum_n)

    completed = np.full(n_legal, v_mix, dtype=np.float64)
    completed[visited] = q_vis[visited]
    return completed


def _gumbel_improved_policy(root: DecisionNode, c_visit: float = 50.0, c_scale: float = 1.0) -> np.ndarray:
    """Compute improved policy pi' = softmax(logits + sigma(completed_Q)) over full 1421 space."""
    policy = np.zeros(ACTION_SPACE_SIZE, dtype=np.float32)
    if len(root.legal_actions) == 0:
        return policy
    comp_q = _completed_q_values(root)
    max_n = int(np.max(root.visits)) if len(root.visits) > 0 else 0
    improved_logits = root.logits.astype(np.float64) + _sigma_q(comp_q, max_n, c_visit=c_visit, c_scale=c_scale)
    improved_logits -= np.max(improved_logits)
    probs = np.exp(improved_logits)
    probs /= np.sum(probs)
    policy[root.legal_actions] = probs.astype(np.float32)
    return policy


class BatchedChanceMCTS:
    """Batched GPU-accelerated Chance-Node AlphaZero & Gumbel AlphaZero search.

    Can search B roots in parallel (for ultra-fast self-play) or B=1 (for evaluation).
    """

    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        c_puct: float = 1.5,
        fpu_reduction: float = 0.15,
        score_weight: float = 0.08,
        dirichlet_alpha: float = 0.3,
        dirichlet_eps: float = 0.25,
        use_amp: bool = True,
        gumbel_m: int = 12,
        gumbel_c_visit: float = 50.0,
        gumbel_c_scale: float = 1.0,
    ):
        self.model = model
        self.device = device
        self.c_puct = c_puct
        self.fpu_reduction = fpu_reduction
        self.score_weight = score_weight
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_eps = dirichlet_eps
        self.use_amp = use_amp and (device.type == "cuda")
        self.gumbel_m = gumbel_m
        self.gumbel_c_visit = gumbel_c_visit
        self.gumbel_c_scale = gumbel_c_scale

    @torch.no_grad()
    def _eval_batch(self, obs_list: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate a batch of (36, 7, 7) numpy observations on GPU."""
        if not obs_list:
            return np.empty((0, ACTION_SPACE_SIZE), dtype=np.float32), np.empty(0, dtype=np.float32)
        arr = np.stack(obs_list, axis=0)
        x = torch.from_numpy(arr).to(self.device, non_blocking=True)
        with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
            out = self.model(x)
            val = _combined_value(out["wdl_logits"], out["score_diff"], self.score_weight)
        return out["policy_logits"].float().cpu().numpy(), val.float().cpu().numpy()

    def _step_from_decision(
        self,
        node: DecisionNode,
        action_idx: int,
    ) -> Tuple[DecisionNode, Optional[Tuple[ChanceNode, int]]]:
        """Advance one step from a decision node along `action_idx`.

        Returns (child_decision_node, chance_info) where chance_info is
        (chance_node, tile_outcome) if the action was a flip, else None.
        """
        action = int(node.legal_actions[action_idx])
        if action < NUM_SQUARES:
            # Stochastic flip -> ChanceNode
            cnode = node.children.get(action_idx)
            if cnode is None:
                outcomes = node.state.get_flip_outcomes()
                cnode = ChanceNode(action, outcomes)
                node.children[action_idx] = cnode
            tile = cnode.select_outcome()
            child = cnode.children.get(tile)
            if child is None:
                nxt = node.state.clone()
                nxt.apply_flip_outcome(action, tile)
                child = DecisionNode(nxt)
                cnode.children[tile] = child
            return child, (cnode, tile)
        else:
            # Deterministic move/capture/exit
            child = node.children.get(action_idx)
            if child is None:
                nxt = node.state.clone()
                nxt.step(action)
                child = DecisionNode(nxt)
                node.children[action_idx] = child
            return child, None

    def _backprop(
        self,
        path: List[Tuple[DecisionNode, int, Optional[Tuple[ChanceNode, int]]]],
        leaf_node: DecisionNode,
        leaf_value_for_leaf_player: float,
    ):
        """Backpropagate leaf value up the decision/chance path."""
        leaf_node.total_visits += 1
        leaf_node.value_sum += leaf_value_for_leaf_player
        cur_player = leaf_node.player
        val = leaf_value_for_leaf_player

        for dec_node, action_idx, chance_info in reversed(path):
            # Convert value to dec_node.player's perspective
            if dec_node.player != cur_player:
                val = -val
                cur_player = dec_node.player

            if chance_info is not None:
                cnode, tile = chance_info
                cnode.total_visits += 1
                cnode.outcome_visits[tile] += 1
                cnode.value_sum += val

            dec_node.visits[action_idx] += 1
            dec_node.value_sums[action_idx] += val
            dec_node.total_visits += 1
            dec_node.value_sum += val

    def _descend_to_leaf(
        self,
        root: DecisionNode,
        forced_root_action_idx: Optional[int] = None,
    ) -> Tuple[List[Tuple[DecisionNode, int, Optional[Tuple[ChanceNode, int]]]], DecisionNode]:
        """Traverse from root down to an unexpanded or terminal DecisionNode."""
        path: List[Tuple[DecisionNode, int, Optional[Tuple[ChanceNode, int]]]] = []
        node = root
        depth = 0
        while node.is_expanded and not node.state.done:
            if len(node.legal_actions) == 0:
                break
            if depth == 0 and forced_root_action_idx is not None:
                a_idx = forced_root_action_idx
            else:
                a_idx = node.select_action_idx_puct(self.c_puct, self.fpu_reduction)
            child, chance_info = self._step_from_decision(node, a_idx)
            path.append((node, a_idx, chance_info))
            node = child
            depth += 1
        return path, node

    def search_puct_batch(
        self,
        states: List[FastHalaliEngine],
        num_sims: int,
        rng: np.random.Generator,
        add_noise: bool = True,
    ) -> Tuple[List[np.ndarray], List[float]]:
        """Run Chance-Node PUCT MCTS in parallel over a batch of belief states.

        Returns:
          - policies: list of (1421,) visit-count probability distributions
          - root_values: list of float root search values (current player's perspective)
        """
        roots = [DecisionNode(s.to_belief_state()) for s in states]
        # 1. Batch-evaluate & expand all roots
        root_obs = [r.state.encode_obs() for r in roots]
        p_logits, vals = self._eval_batch(root_obs)
        for i, r in enumerate(roots):
            if r.state.done:
                r.raw_value = _terminal_value_for_player(r.state, r.player, self.score_weight)
                r.is_expanded = True
                r.legal_actions = np.empty(0, dtype=np.int32)
                r.visits = np.empty(0, dtype=np.int32)
            else:
                r.expand(p_logits[i], float(vals[i]))
                if add_noise:
                    r.add_dirichlet_noise(rng, self.dirichlet_alpha, self.dirichlet_eps)

        # 2. Run `num_sims` batched simulations across all roots
        for _ in range(num_sims):
            pending_paths = []
            pending_leaves = []
            pending_obs = []

            for r in roots:
                if r.state.done or len(r.legal_actions) == 0:
                    continue
                path, leaf = self._descend_to_leaf(r)
                if leaf.state.done:
                    v = _terminal_value_for_player(leaf.state, leaf.player, self.score_weight)
                    self._backprop(path, leaf, v)
                elif leaf.is_expanded:
                    # Leaf had 0 legal moves
                    v = _terminal_value_for_player(leaf.state, leaf.player, self.score_weight)
                    self._backprop(path, leaf, v)
                else:
                    pending_paths.append(path)
                    pending_leaves.append(leaf)
                    pending_obs.append(leaf.state.encode_obs())

            if pending_obs:
                lp, lv = self._eval_batch(pending_obs)
                for j, leaf in enumerate(pending_leaves):
                    leaf.expand(lp[j], float(lv[j]))
                    self._backprop(pending_paths[j], leaf, float(lv[j]))

        # 3. Extract visit-count policies and root values
        policies: List[np.ndarray] = []
        root_vals: List[float] = []
        for r in roots:
            pol = np.zeros(ACTION_SPACE_SIZE, dtype=np.float32)
            if r.legal_actions is not None and len(r.legal_actions) > 0:
                total_v = float(np.sum(r.visits))
                if total_v > 0:
                    pol[r.legal_actions] = (r.visits / total_v).astype(np.float32)
                else:
                    pol[r.legal_actions] = r.priors
            policies.append(pol)
            root_vals.append(r.mean_value())
        return policies, root_vals

    def search_gumbel_batch(
        self,
        states: List[FastHalaliEngine],
        num_sims: int,
        rng: np.random.Generator,
        add_gumbel: bool = True,
    ) -> Tuple[List[int], List[np.ndarray], List[float]]:
        """Run Gumbel AlphaZero (Gumbel-Top-k + Sequential Halving) over a batch of states.

        Returns:
          - selected_actions: list of chosen action_ids (deterministic argmax of Gumbel+logits+sigma(Q))
          - improved_policies: list of (1421,) improved policy targets softmax(logits + sigma(completed_Q))
          - root_values: list of float root values
        """
        roots = [DecisionNode(s.to_belief_state()) for s in states]
        root_obs = [r.state.encode_obs() for r in roots]
        p_logits, vals = self._eval_batch(root_obs)

        # Initialize Gumbel noise and candidate sets per root
        gumbels: List[np.ndarray] = []
        candidates: List[List[int]] = []
        for i, r in enumerate(roots):
            if r.state.done:
                r.raw_value = _terminal_value_for_player(r.state, r.player, self.score_weight)
                r.is_expanded = True
                r.legal_actions = np.empty(0, dtype=np.int32)
                r.visits = np.empty(0, dtype=np.int32)
                gumbels.append(np.empty(0, dtype=np.float64))
                candidates.append([])
                continue

            r.expand(p_logits[i], float(vals[i]))
            n_legal = len(r.legal_actions)
            if n_legal == 0:
                gumbels.append(np.empty(0, dtype=np.float64))
                candidates.append([])
                continue

            if add_gumbel:
                g = rng.gumbel(loc=0.0, scale=1.0, size=n_legal)
            else:
                g = np.zeros(n_legal, dtype=np.float64)
            gumbels.append(g)

            m = min(self.gumbel_m, n_legal, max(1, num_sims))
            scores = g + r.logits.astype(np.float64)
            top_idx = np.argsort(-scores)[:m].tolist()
            candidates.append(top_idx)

        # Build Sequential Halving schedule (identical across batch; per-root shrinks if fewer candidates)
        # Number of halving phases for max_m
        max_m = max((len(c) for c in candidates), default=1)
        if max_m <= 1 or num_sims <= 0:
            num_phases = 0
        else:
            num_phases = max(1, int(math.ceil(math.log2(max_m))))

        sims_used = 0
        for phase in range(num_phases):
            rem_phases = num_phases - phase
            rem_sims = num_sims - sims_used
            if rem_sims <= 0:
                break
            cur_max_k = max((len(c) for c in candidates), default=1)
            if cur_max_k <= 1:
                break
            # Visits per candidate in this phase
            visits_per_cand = max(1, rem_sims // (rem_phases * cur_max_k))
            # Don't exceed total budget
            max_rounds = visits_per_cand * cur_max_k
            if sims_used + max_rounds > num_sims:
                visits_per_cand = max(1, (num_sims - sims_used) // max(1, cur_max_k))

            for rep in range(visits_per_cand):
                for c_slot in range(cur_max_k):
                    if sims_used >= num_sims:
                        break
                    pending_paths = []
                    pending_leaves = []
                    pending_obs = []

                    for i, r in enumerate(roots):
                        cands = candidates[i]
                        if not cands or r.state.done:
                            continue
                        a_idx = cands[c_slot % len(cands)]
                        path, leaf = self._descend_to_leaf(r, forced_root_action_idx=a_idx)
                        if leaf.state.done or leaf.is_expanded:
                            v = _terminal_value_for_player(leaf.state, leaf.player, self.score_weight)
                            self._backprop(path, leaf, v)
                        else:
                            pending_paths.append(path)
                            pending_leaves.append(leaf)
                            pending_obs.append(leaf.state.encode_obs())

                    if pending_obs:
                        lp, lv = self._eval_batch(pending_obs)
                        for j, leaf in enumerate(pending_leaves):
                            leaf.expand(lp[j], float(lv[j]))
                            self._backprop(pending_paths[j], leaf, float(lv[j]))

                    sims_used += 1

            # Halve candidates for each root based on g(a) + logits(a) + sigma(Q(a))
            for i, r in enumerate(roots):
                cands = candidates[i]
                if len(cands) <= 1:
                    continue
                comp_q = _completed_q_values(r)
                max_n = int(np.max(r.visits)) if len(r.visits) > 0 else 0
                sig_q = _sigma_q(comp_q, max_n, self.gumbel_c_visit, self.gumbel_c_scale)
                scored = [(gumbels[i][idx] + float(r.logits[idx]) + float(sig_q[idx]), idx) for idx in cands]
                scored.sort(key=lambda t: t[0], reverse=True)
                keep = max(1, len(cands) // 2)
                candidates[i] = [idx for _, idx in scored[:keep]]

        # Use any leftover simulation budget on remaining top candidates
        while sims_used < num_sims:
            pending_paths = []
            pending_leaves = []
            pending_obs = []
            any_active = False
            for i, r in enumerate(roots):
                cands = candidates[i]
                if not cands or r.state.done:
                    continue
                any_active = True
                a_idx = cands[sims_used % len(cands)]
                path, leaf = self._descend_to_leaf(r, forced_root_action_idx=a_idx)
                if leaf.state.done or leaf.is_expanded:
                    v = _terminal_value_for_player(leaf.state, leaf.player, self.score_weight)
                    self._backprop(path, leaf, v)
                else:
                    pending_paths.append(path)
                    pending_leaves.append(leaf)
                    pending_obs.append(leaf.state.encode_obs())
            if not any_active:
                break
            if pending_obs:
                lp, lv = self._eval_batch(pending_obs)
                for j, leaf in enumerate(pending_leaves):
                    leaf.expand(lp[j], float(lv[j]))
                    self._backprop(pending_paths[j], leaf, float(lv[j]))
            sims_used += 1

        # Pick best action and compute improved policy targets
        selected_actions: List[int] = []
        improved_policies: List[np.ndarray] = []
        root_vals: List[float] = []
        for i, r in enumerate(roots):
            if r.state.done or r.legal_actions is None or len(r.legal_actions) == 0:
                selected_actions.append(-1)
                improved_policies.append(np.zeros(ACTION_SPACE_SIZE, dtype=np.float32))
                root_vals.append(r.mean_value())
                continue
            comp_q = _completed_q_values(r)
            max_n = int(np.max(r.visits)) if len(r.visits) > 0 else 0
            sig_q = _sigma_q(comp_q, max_n, self.gumbel_c_visit, self.gumbel_c_scale)
            cands = candidates[i] if candidates[i] else list(range(len(r.legal_actions)))
            best_idx = max(cands, key=lambda idx: gumbels[i][idx] + float(r.logits[idx]) + float(sig_q[idx]))
            selected_actions.append(int(r.legal_actions[best_idx]))
            improved_policies.append(
                _gumbel_improved_policy(r, self.gumbel_c_visit, self.gumbel_c_scale)
            )
            root_vals.append(r.mean_value())

        return selected_actions, improved_policies, root_vals


class NeuralMCTSAgent(Agent):
    """Eval-ready Halali agent wrapping a neural network with PUCT, Gumbel, Raw Policy, or 1-ply Expectimax."""

    def __init__(
        self,
        name: str,
        model: torch.nn.Module,
        device: torch.device,
        mode: str = "puct",  # "puct", "gumbel", "policy", "expectimax1", "det_puct"
        num_sims: int = 128,
        c_puct: float = 1.5,
        score_weight: float = 0.08,
        temperature: float = 0.0,
        use_tta: bool = False,
        det_k: int = 8,
    ):
        self.name = name
        self.model = model
        self.device = device
        self.mode = mode
        self.num_sims = num_sims
        self.temperature = temperature
        self.use_tta = use_tta
        self.det_k = det_k
        self.score_weight = score_weight
        self.model.eval()
        try:
            from agents.fast_neural_mcts import FastBatchedChanceMCTS
            self.searcher = FastBatchedChanceMCTS(
                model=model,
                device=device,
                c_puct=c_puct,
                score_weight=score_weight,
                dirichlet_eps=0.0,
                gumbel_m=8,
            )
        except Exception:
            self.searcher = BatchedChanceMCTS(
                model=model,
                device=device,
                c_puct=c_puct,
                score_weight=score_weight,
                dirichlet_eps=0.0,
                gumbel_m=8,
            )

    def reset(self):
        pass

    @torch.no_grad()
    def _eval_single_obs(self, obs: np.ndarray) -> Tuple[np.ndarray, float]:
        if not self.use_tta:
            x = torch.from_numpy(obs[None]).to(self.device)
            with torch.amp.autocast(device_type=self.device.type, enabled=(self.device.type == "cuda")):
                out = self.model(x)
                val = _combined_value(out["wdl_logits"], out["score_diff"], self.score_weight)
            return out["policy_logits"][0].float().cpu().numpy(), float(val[0].item())

        # D4 8-fold Test-Time Augmentation
        dummy = np.zeros(ACTION_SPACE_SIZE, dtype=np.float32)
        obs_batch = []
        for sym in range(8):
            t_obs, _ = transform_obs_policy(obs, dummy, sym)
            obs_batch.append(t_obs)
        x = torch.from_numpy(np.stack(obs_batch, axis=0)).to(self.device)
        with torch.amp.autocast(device_type=self.device.type, enabled=(self.device.type == "cuda")):
            out = self.model(x)
            vals = _combined_value(out["wdl_logits"], out["score_diff"], self.score_weight)
        logits_all = out["policy_logits"].float().cpu().numpy()
        avg_probs = np.zeros(ACTION_SPACE_SIZE, dtype=np.float64)
        for sym in range(8):
            l = logits_all[sym] - np.max(logits_all[sym])
            p = np.exp(l)
            p /= np.sum(p)
            avg_probs += untransform_policy(p.astype(np.float32), sym)
        avg_probs /= 8.0
        avg_logits = np.log(np.clip(avg_probs, 1e-12, 1.0)).astype(np.float32)
        return avg_logits, float(vals.float().mean().item())

    @torch.no_grad()
    def _select_expectimax1(self, state: FastHalaliEngine) -> int:
        """1-ply exact neural Expectimax: evaluates every legal move and every flip chance outcome."""
        legal = np.asarray(state.legal_actions(), dtype=np.int32)
        if len(legal) == 1:
            return int(legal[0])
        me = state.current_player
        obs_to_eval = []
        eval_specs = []  # list of (action_idx, weight, is_terminal, term_val, next_player)

        flip_outcomes = state.get_flip_outcomes() if state.face_down_count > 0 else []

        for idx, a in enumerate(legal):
            a_int = int(a)
            if a_int < NUM_SQUARES:
                for tile, prob in flip_outcomes:
                    nxt = state.clone()
                    nxt.apply_flip_outcome(a_int, tile)
                    if nxt.done:
                        tv = _terminal_value_for_player(nxt, me, self.score_weight)
                        eval_specs.append((idx, prob, True, tv, -1))
                    else:
                        obs_to_eval.append(nxt.encode_obs())
                        eval_specs.append((idx, prob, False, 0.0, nxt.current_player))
            else:
                nxt = state.clone()
                nxt.step(a_int)
                if nxt.done:
                    tv = _terminal_value_for_player(nxt, me, self.score_weight)
                    eval_specs.append((idx, 1.0, True, tv, -1))
                else:
                    obs_to_eval.append(nxt.encode_obs())
                    eval_specs.append((idx, 1.0, False, 0.0, nxt.current_player))

        nn_vals = np.empty(0, dtype=np.float32)
        if obs_to_eval:
            # Evaluate in chunks of 256
            chunks = []
            for start in range(0, len(obs_to_eval), 256):
                _, v = self.searcher._eval_batch(obs_to_eval[start : start + 256])
                chunks.append(v)
            nn_vals = np.concatenate(chunks, axis=0)

        action_scores = np.zeros(len(legal), dtype=np.float64)
        ptr = 0
        for idx, weight, is_term, tv, nxt_p in eval_specs:
            if is_term:
                action_scores[idx] += weight * tv
            else:
                v = float(nn_vals[ptr])
                ptr += 1
                v_me = v if nxt_p == me else -v
                action_scores[idx] += weight * v_me

        return int(legal[int(np.argmax(action_scores))])

    def _select_det_puct(self, state: FastHalaliEngine, rng: np.random.Generator) -> int:
        """Root-determinized Neural PUCT (samples K full worlds, runs sims//K each, sums visits)."""
        from halali.constants import (
            BaseTile,
            INITIAL_TILE_COUNTS,
            TileType,
        )

        # Reconstruct remaining unrevealed tiles list
        unrev = state.unrevealed_counts
        face_down_sqs = [sq for sq in range(NUM_SQUARES) if state.board[sq] == TileType.FACE_DOWN]
        if len(face_down_sqs) == 0:
            policies, _ = self.searcher.search_puct_batch([state], self.num_sims, rng, add_noise=False)
            return int(np.argmax(policies[0]))

        base_pool: List[int] = []
        base_map = [
            TileType.BEAR,
            TileType.FOX,
            TileType.LUMBERJACK,
            -1,  # hunter: random orientation per determinization
            TileType.PHEASANT,
            TileType.DUCK,
            TileType.TREE,
        ]
        for b_idx, cnt in enumerate(unrev):
            base_pool.extend([base_map[b_idx]] * int(cnt))

        det_states = []
        sims_per_det = max(1, self.num_sims // self.det_k)
        for _ in range(self.det_k):
            perm = rng.permutation(len(base_pool))
            ds = state.clone()
            # Switch clone to deterministic hidden_board mode
            hb = np.zeros(NUM_SQUARES, dtype=np.uint8)
            for sq, p_i in zip(face_down_sqs, perm):
                t = base_pool[int(p_i)]
                if t == -1:
                    t = int(TileType.HUNTER_N) + int(rng.integers(0, 4))
                hb[sq] = t
            ds._state.belief_mode = 0
            ds.hidden_board[:] = hb
            det_states.append(ds)

        py_helper = BatchedChanceMCTS(
            model=self.model,
            device=self.device,
            c_puct=self.searcher.c_puct,
            fpu_reduction=self.searcher.fpu_reduction,
            score_weight=self.score_weight,
            dirichlet_eps=0.0,
        )
        # Run PUCT in parallel across all K determinizations!
        roots = [DecisionNode(ds) for ds in det_states]
        root_obs = [r.state.encode_obs() for r in roots]
        p_logits, vals = py_helper._eval_batch(root_obs)
        for i, r in enumerate(roots):
            r.expand(p_logits[i], float(vals[i]))

        for _ in range(sims_per_det):
            pending_paths = []
            pending_leaves = []
            pending_obs = []
            for r in roots:
                if r.state.done or len(r.legal_actions) == 0:
                    continue
                path = []
                node = r
                while node.is_expanded and not node.state.done and len(node.legal_actions) > 0:
                    a_idx = node.select_action_idx_puct(py_helper.c_puct, py_helper.fpu_reduction)
                    child = node.children.get(a_idx)
                    if child is None:
                        nxt = node.state.clone()
                        nxt.step(int(node.legal_actions[a_idx]))
                        child = DecisionNode(nxt)
                        node.children[a_idx] = child
                    path.append((node, a_idx, None))
                    node = child
                if node.state.done or node.is_expanded:
                    v = _terminal_value_for_player(node.state, node.player, self.score_weight)
                    py_helper._backprop(path, node, v)
                else:
                    pending_paths.append(path)
                    pending_leaves.append(node)
                    pending_obs.append(node.state.encode_obs())
            if pending_obs:
                lp, lv = py_helper._eval_batch(pending_obs)
                for j, leaf in enumerate(pending_leaves):
                    leaf.expand(lp[j], float(lv[j]))
                    py_helper._backprop(pending_paths[j], leaf, float(lv[j]))

        total_visits = np.zeros(ACTION_SPACE_SIZE, dtype=np.float64)
        for r in roots:
            if r.legal_actions is not None and len(r.legal_actions) > 0:
                total_visits[r.legal_actions] += r.visits
        return int(np.argmax(total_visits))

    def select_action(self, state: FastHalaliEngine, rng: np.random.Generator) -> int:
        legal = np.asarray(state.legal_actions(), dtype=np.int32)
        if len(legal) == 1:
            return int(legal[0])

        if self.mode == "policy":
            logits, _ = self._eval_single_obs(state.encode_obs())
            l_legal = logits[legal]
            if self.temperature <= 1e-6:
                return int(legal[int(np.argmax(l_legal))])
            l_legal = (l_legal - np.max(l_legal)) / self.temperature
            probs = np.exp(l_legal)
            probs /= np.sum(probs)
            return int(rng.choice(legal, p=probs))

        if self.mode == "expectimax1":
            return self._select_expectimax1(state)

        if self.mode == "gumbel":
            actions, _, _ = self.searcher.search_gumbel_batch(
                [state], self.num_sims, rng, add_gumbel=False
            )
            return int(actions[0])

        if self.mode == "det_puct":
            return self._select_det_puct(state, rng)

        # Default: Exact Chance-Node PUCT
        policies, _ = self.searcher.search_puct_batch(
            [state], self.num_sims, rng, add_noise=False
        )
        pol = policies[0]
        if self.temperature <= 1e-6:
            return int(legal[int(np.argmax(pol[legal]))])
        p_legal = np.power(np.clip(pol[legal], 1e-12, 1.0), 1.0 / self.temperature)
        p_legal /= np.sum(p_legal)
        return int(rng.choice(legal, p=p_legal))
