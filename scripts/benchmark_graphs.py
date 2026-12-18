"""Optional CUDA graph replay for the grand benchmark's frozen neural agents.

Call wrap_models(models) once before constructing agents. The runner executes
one forward at a time on the same CUDA stream. Keep model parameters and
buffers fixed for the duration of the benchmark.
"""

from collections import OrderedDict

import torch


class _ForwardGraph:
    """Capture one exact batch shape under the caller's autocast settings."""

    def __init__(self, model, obs):
        self.input = torch.zeros_like(obs)
        self.graph = torch.cuda.CUDAGraph()
        origin = torch.cuda.current_stream()
        side = torch.cuda.Stream()
        side.wait_stream(origin)
        with torch.cuda.stream(side):
            # Initialize kernels and workspaces outside capture. Avoid references
            # to temporary weights in the caller's autocast cache.
            with torch.amp.autocast(
                "cuda", enabled=torch.is_autocast_enabled(),
                dtype=torch.get_autocast_dtype("cuda"), cache_enabled=False,
            ):
                for _ in range(3):
                    model(self.input)
                with torch.cuda.graph(self.graph, stream=side):
                    self.output = model(self.input)
        origin.wait_stream(side)

        # Replay with a real observation after capturing on zeros, checking
        # input replacement as well as every returned head at native precision.
        expected = model(obs)
        actual = self(obs)
        if expected.keys() != actual.keys():
            raise ValueError("CUDA graph changed the output keys")
        for key, tensor in expected.items():
            torch.testing.assert_close(actual[key], tensor, rtol=0, atol=0, msg=key)

    def __call__(self, obs):
        self.input.copy_(obs)
        self.graph.replay()
        # The next replay overwrites the static tensors, including when both
        # players or the ensemble use the same underlying network.
        return {key: tensor.clone() for key, tensor in self.output.items()}


class _GraphModel(torch.nn.Module):
    def __init__(self, label, model, cache, max_graphs):
        super().__init__()
        self.label = label
        self.model = model
        self.cache = cache
        self.max_graphs = max_graphs
        self.disabled = False

    def forward(self, obs):
        if (self.disabled or self.training or self.model.training or torch.is_grad_enabled()
                or not obs.is_cuda or not obs.is_contiguous() or obs.shape[0] == 0):
            return self.model(obs)

        try:
            amp = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else None
            key = (self.label, obs.device, obs.dtype, obs.shape, amp)
            graph = self.cache.get(key)
            if graph is None:
                if len(self.cache) >= self.max_graphs:
                    self.cache.popitem(last=False)
                with torch.cuda.device(obs.device):
                    graph = _ForwardGraph(self.model, obs)
                self.cache[key] = graph
                print(f"[CUDA graph] {self.label} batch={len(obs)} verified, "
                      f"cached={len(self.cache)}", flush=True)
            else:
                self.cache.move_to_end(key)
            return graph(obs)
        except Exception as exc:
            # One failed capture, validation or replay disables this network
            # for the rest of the run. Never substitute unverified outputs.
            self.disabled = True
            for key in list(self.cache):
                if key[0] == self.label:
                    del self.cache[key]
            print(f"[CUDA graph] {self.label} falling back to eager inference: "
                  f"{type(exc).__name__}: {exc}", flush=True)
        return self.model(obs)


def wrap_models(models, max_graphs=96):
    """Wrap the frozen checkpoint roster, sharing one bounded LRU graph cache.

    With ten duplicate boards, eight checkpoints need at most 80 batch shapes
    in the round robin. Larger headline and self-play batches evict old shapes.
    Build the ensemble from these wrappers, leaving its averaging code eager.
    """
    if max_graphs < 1:
        raise ValueError("max_graphs must be positive")
    cache = OrderedDict()
    return {
        label: _GraphModel(label, model, cache, max_graphs).eval()
        for label, model in models.items()
    }
