"""Frozen PUCT search with a single H2D and D2H copy per batch."""
import copy

import numpy as np
import torch

from agents.neural_mcts import _combined_value


class _Batch:
    def __init__(self, model, obs, device, score_weight):
        self.device = device
        self.host = torch.zeros(obs.shape, dtype=torch.float32, pin_memory=True)
        self.host_view = self.host.numpy()
        self.input = x = torch.empty_like(self.host, device=device)
        self.stream = torch.cuda.Stream(device=device)
        self.stream.wait_stream(torch.cuda.current_stream(device))

        def evaluate():
            x.copy_(self.host, non_blocking=True)
            out = model(x)
            val = _combined_value(out["wdl_logits"], out["score_diff"], score_weight)
            return out["policy_logits"].float(), val.float()

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(self.stream), torch.amp.autocast("cuda", cache_enabled=False):
            for _ in range(3):
                policy, value = evaluate()
            self.output = torch.empty(policy.numel() + value.numel(), dtype=torch.float32, pin_memory=True)
            self.policy = self.output[:policy.numel()].view_as(policy).numpy()
            self.value = self.output[policy.numel():].view_as(value).numpy()
            self.stream.synchronize()
            self.graph.capture_begin()
            try:
                p, v = evaluate()
                self.output.copy_(torch.cat((p.flatten(), v.flatten())), non_blocking=True)
            finally:
                self.graph.capture_end()

    def __call__(self, obs):
        np.copyto(self.host_view, obs)
        self.graph.replay()
        torch.cuda.current_stream(self.device).synchronize()
        # The synchronous C++ PUCT expander consumes both views before the next call.
        return self.policy, self.value


class SearchReplay:
    """Serial PUCT only. Outputs are borrowed until the next search batch."""
    def __init__(self, model, device, score_weight):
        self.reference = model
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        for layer in self.model.modules():
            if isinstance(layer, (torch.nn.Conv2d, torch.nn.Linear)):
                layer.half()
        self.device = device
        self.score_weight = score_weight
        self.cache = {}
        self.checked = set()

    def refresh(self):
        # Copy into the same storage captured by each graph, including BN buffers.
        self.model.load_state_dict(self.reference.state_dict(), strict=True)
        self.checked.clear()

    @torch.no_grad()
    def __call__(self, obs):
        if self.reference.training:
            raise ValueError("Reference must be in evaluation mode")
        n = len(obs)
        if n not in self.cache:
            with torch.cuda.device(self.device):
                self.cache[n] = _Batch(self.model, obs, self.device, self.score_weight)
        actual = self.cache[n](obs)
        if n not in self.checked:
            with torch.amp.autocast("cuda"):
                ref = self.reference(torch.from_numpy(obs).to(self.device))
                ref_val = _combined_value(ref["wdl_logits"], ref["score_diff"], self.score_weight)
            np.testing.assert_array_equal(actual[0], ref["policy_logits"].float().cpu().numpy())
            np.testing.assert_array_equal(actual[1], ref_val.float().cpu().numpy())
            self.checked.add(n)
        return actual
