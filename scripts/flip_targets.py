"""One-ply Track 6 match-score targets from public Halali positions."""
from pathlib import Path

import numpy as np
import torch

from halali.constants import NUM_SQUARES, OBS_SHAPE
from models.networks import build_model


PARENT = Path(__file__).resolve().parents[1] / "checkpoints" / "hybrid_large_a100_best.pt"
BATCH = 512


def load_parent():
    checkpoint = torch.load(PARENT, map_location="cpu", weights_only=False)
    model = build_model(checkpoint["arch"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.cuda().eval().requires_grad_(False)


def _check_public(model, states):
    if model.training:
        raise ValueError("The frozen Track 6 model must be in evaluation mode")
    for i, state in enumerate(states):
        if not state.belief_mode or state.hidden_board.any():
            raise ValueError(f"Expected a public belief state with no hidden tiles at index {i}")


@torch.no_grad()
def features(model, states):
    """Return CUDA float32 observations, post-block maps and mover match scores."""
    _check_public(model, states)
    n = len(states)
    obs = torch.empty((n, *OBS_SHAPE), device="cuda", dtype=torch.float32)
    feat = torch.empty((n, 176, 7, 7), device="cuda", dtype=torch.float32)
    root = torch.empty(n, device="cuda", dtype=torch.float32)

    def capture(module, inputs, output):
        feat[start:stop].copy_(output)

    hook = model.post_blocks.register_forward_hook(capture)
    try:
        with torch.autocast("cuda"):
            for start in range(0, n, BATCH):
                stop = min(start + BATCH, n)
                batch = np.stack([s.encode_obs() for s in states[start:stop]])
                obs[start:stop].copy_(torch.from_numpy(batch))
                value = model(obs[start:stop])["value"].float()
                root[start:stop] = (1 + value) * .5
    finally:
        hook.remove()
    return obs, feat, root


@torch.no_grad()
def enumerate_actions(model, states, actions):
    """Map each requested legal action to tiles, probabilities, mover scores and mean.

    The engine splits remaining hunter mass equally over four orientations.
    A deterministic action has one outcome with tile ID zero.
    """
    if len(states) != len(actions):
        raise ValueError("Expected one action list per state")
    _check_public(model, states)
    result = []
    # Only nonterminal child observations enter the network. Keep destination
    # references with each row so batches can span both actions and positions.
    host = torch.empty((BATCH, *OBS_SHAPE), dtype=torch.float32, pin_memory=True)
    buffer = host.numpy()
    pending = []

    def flush():
        if pending:
            batch = host[:len(pending)].cuda(non_blocking=True)
            value = model(batch)["value"].float()
            scores = ((1 - value) * .5).cpu().tolist()
            for (dest, j), score in zip(pending, scores):
                dest[j] = score
            pending.clear()

    with torch.autocast("cuda"):
        for i, (state, requested) in enumerate(zip(states, actions)):
            legal = set(state.legal_actions())
            flips = state.get_flip_outcomes()
            mover = state.current_player
            row = {}
            result.append(row)
            for raw in requested:
                if (not isinstance(raw, (int, np.integer)) or isinstance(raw, bool)
                        or raw not in legal or state.done):
                    raise ValueError(f"Illegal action {raw} at state {i}")
                action = int(raw)
                if action in row:
                    continue
                outcomes = flips if action < NUM_SQUARES else [(0, 1.)]
                mass = sum(p for _, p in outcomes)
                if abs(mass - 1.) > 1e-6:
                    raise ValueError(f"Invalid chance distribution at state {i}")
                scores = [None] * len(outcomes)
                row[action] = dict(tiles=[t for t, _ in outcomes],
                                   probs=[p / mass for _, p in outcomes], scores=scores)
                for j, (tile, _) in enumerate(outcomes):
                    child = state.clone()
                    if tile:
                        child.apply_flip_outcome(action, tile)
                    else:
                        child.step(action)
                    if child.done:
                        scores[j] = (1 + child.outcome(mover)) * .5
                    else:
                        if child.current_player == mover:
                            raise RuntimeError("Expected the opponent to move after a legal action")
                        buffer[len(pending)] = child.encode_obs()
                        pending.append((scores, j))
                        if len(pending) == BATCH:
                            flush()
        flush()

    for row in result:
        for info in row.values():
            info["mean"] = sum(p * s for p, s in zip(info["probs"], info["scores"]))
    return result


@torch.no_grad()
def training_data(model, states):
    """Return features plus full after-flip scores indexed by [state, tile ID - 1, square].

    Only legal and possible outcomes are filled. Other entries stay zero.
    """
    obs, feat, root = features(model, states)
    targets = np.zeros((len(states), 10, NUM_SQUARES), dtype=np.float32)
    # Bound temporary action dictionaries independently of the training set size.
    for start in range(0, len(states), 64):
        group = states[start:start + 64]
        actions = [[a for a in s.legal_actions() if a < NUM_SQUARES] for s in group]
        rows = enumerate_actions(model, group, actions)
        for i, row in enumerate(rows, start):
            for square, info in row.items():
                for tile, score in zip(info["tiles"], info["scores"]):
                    targets[i, tile - 1, square] = score
    return obs, feat, root, torch.from_numpy(targets).cuda()
