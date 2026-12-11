"""Find the first module whose output is non-finite (enable with POLYV_DEBUG_NONFINITE=1)."""
import torch


class NonfiniteWatch:
    """Forward hooks on the vision tower and every decoder layer, attention, MLP/MoE,
    router and expert; `first` holds the first non-finite output of the current pass."""

    def __init__(self, backbone):
        self.first = None
        self.handles = []
        inner = backbone.model
        self._watch(inner.visual, "visual")
        for i, layer in enumerate(inner.language_model.layers):
            self._watch(layer.self_attn, f"layers.{i}.self_attn")
            self._watch(layer.mlp, f"layers.{i}.mlp")
            self._watch(layer, f"layers.{i}")
            if hasattr(layer.mlp, "router"):
                self._watch(layer.mlp.router, f"layers.{i}.mlp.router")
                for e, expert in enumerate(layer.mlp.experts):
                    self._watch(expert, f"layers.{i}.mlp.experts.{e}")

    def _watch(self, module, name):
        def hook(module, inputs, output):
            value = output[0] if isinstance(output, tuple) else output
            if (self.first is None and isinstance(value, torch.Tensor) and value.is_floating_point()
                    and not torch.isfinite(value).all()):
                finite = value[torch.isfinite(value)]
                largest = finite.abs().max().item() if finite.numel() else float("nan")
                source = inputs[0] if inputs and isinstance(inputs[0], torch.Tensor) else None
                source_ok = bool(torch.isfinite(source).all()) if source is not None else None
                self.first = (f"{name}: {int((~torch.isfinite(value)).sum())}/{value.numel()} non-finite, "
                              f"finite max|x| {largest:.3e}, dtype {value.dtype}, input finite: {source_ok}")
        self.handles.append(module.register_forward_hook(hook))

    def reset(self):
        self.first = None

    def remove(self):
        for handle in self.handles:
            handle.remove()
