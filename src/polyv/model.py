from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from .geometry import sinusoidal_xyz
from .moe import SparseMoE


class SynergyEmbedding(nn.Module):
    """Trainable input embedding of <synergy>, kept apart from the frozen 152K-row table.

    Replaces the embedding output at synergy positions. A module of its own, so FSDP
    gives it its own FP32 unit and the frozen table stays untouched.
    """

    def __init__(self, initial, token_id):
        super().__init__()
        self.weight = nn.Parameter(initial.detach().clone().reshape(1, -1))
        self.token_id = token_id

    def forward(self, input_ids, embeddings):
        mask = (input_ids == self.token_id)[..., None]
        return torch.where(mask, self.weight.to(embeddings.dtype), embeddings)


@dataclass
class PolyVConfig:
    moe_layers: tuple = (0, 4, 8, 12, 16, 20, 24)
    num_experts: int = 4
    top_k: int = 2
    synergy_token_id: int = -1
    num_synergy_tokens: int = 8
    video_dim: int = 0
    geometry_dim: int = 0


class PolyV(nn.Module):
    """Adapter for Transformers 4.57.1 Qwen2.5-VL; no upstream code copied."""

    def __init__(self, backbone, config):
        super().__init__()
        self.backbone = backbone
        self.polyv_config = config
        layers = backbone.model.language_model.layers
        width = backbone.config.text_config.hidden_size
        if len(set(config.moe_layers)) != len(config.moe_layers):
            raise ValueError("Duplicate MoE layer")
        if any(i < 0 or i >= len(layers) for i in config.moe_layers):
            raise ValueError(f"MoE indices must be in [0, {len(layers)-1}]")
        for i in config.moe_layers:
            layers[i].mlp = SparseMoE(layers[i].mlp, width, config.num_experts, config.top_k)
        # Data parallel (FSDP): every rank must run the vision tower the same number of
        # times per forward, or the per-block all-gathers pair up wrongly across ranks
        # (corrupt weights; observed as 1e37 router outputs). Set by the trainer.
        self.sync_visual_calls = False
        self.alignment = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, dim))
            for name, dim in (("video", config.video_dim), ("geometry", config.geometry_dim)) if dim > 0
        })
        # Stage 2 models learn the <synergy> input embedding (initialized from its table row,
        # set by init_processor.py); Stage 1 models never contain the token.
        self.synergy = None
        if config.moe_layers and config.synergy_token_id >= 0:
            table = backbone.get_input_embeddings()
            self.synergy = SynergyEmbedding(table.weight[config.synergy_token_id], config.synergy_token_id)
            table.register_forward_hook(lambda module, args, output: self.synergy(args[0], output))

    @property
    def moes(self):
        return [self.backbone.model.language_model.layers[i].mlp for i in self.polyv_config.moe_layers]

    def set_stage(self, stage, router_only=False, ffn_layers=None):
        """ffn_layers: Stage 1-2 only; the dense FFNs that later become experts."""
        if stage not in ("stage1_1", "stage1_2", "stage2_1", "stage2_2"):
            raise ValueError(stage)
        self.requires_grad_(False)
        layers = self.backbone.model.language_model.layers
        if stage.startswith("stage1") and self.moes:
            raise ValueError("Stage 1 requires dense model: configure moe_layers=[]")
        if (ffn_layers is not None) != (stage == "stage1_2"):
            raise ValueError("ffn_layers is required for, and only valid in, stage1_2")
        if stage == "stage1_1":
            self.backbone.model.visual.merger.requires_grad_(True)
        elif stage == "stage1_2":
            # Untrained FFNs stay identical across branches, so assemble needs no merge rule.
            if not ffn_layers or len(set(ffn_layers)) != len(ffn_layers):
                raise ValueError("ffn_layers must be non-empty and unique")
            if any(i < 0 or i >= len(layers) for i in ffn_layers):
                raise ValueError(f"ffn_layers must be in [0, {len(layers)-1}]")
            for i in ffn_layers:
                layers[i].mlp.requires_grad_(True)
        else:
            if not self.moes:
                raise ValueError("Stage 2 requires MoE layers")
            for moe in self.moes:
                moe.router.requires_grad_(True)
                if not router_only:
                    moe.experts.requires_grad_(True)
            if stage == "stage2_1":
                self.alignment.requires_grad_(True)
                if self.synergy is not None:
                    self.synergy.requires_grad_(True)

    VISUAL_CALLS = 2  # Qwen2.5-VL runs the vision tower once for images, once for videos

    def _pad_visual_calls(self, inputs):
        """Zero-weighted dummy vision passes so each rank makes VISUAL_CALLS of them."""
        calls = ("pixel_values" in inputs and inputs["pixel_values"] is not None) + \
                ("pixel_values_videos" in inputs and inputs["pixel_values_videos"] is not None)
        device = inputs["input_ids"].device
        visual = self.backbone.model.visual
        total = torch.zeros((), device=device)
        for _ in range(self.VISUAL_CALLS - calls):
            grid = torch.tensor([[1, 4, 4]], device=device)
            # 3 channels x temporal patch 2 x 14 x 14 values per patch (Qwen2.5-VL layout).
            pixels = torch.zeros(16, visual.patch_embed.in_channels * visual.patch_embed.temporal_patch_size
                                 * visual.patch_embed.patch_size ** 2, device=device)
            output = visual(pixels, grid_thw=grid)
            output = output[0] if isinstance(output, tuple) else getattr(output, "pooler_output", output)
            total = total + output.float().sum() * 0
        return total

    def _geometry_hook(self, geometry, inputs):
        """Add coordinate encodings to the visual output; None when there is no geometry.

        Geometry is aligned to the final visual output order, after window reversal.
        The hook fires whenever the vision tower runs (once, at prefill, in generation).
        """
        if geometry is None:
            return None
        if "pixel_values_videos" in inputs:
            raise ValueError("Geometry adapter currently accepts image/multi-view inputs only")
        if "pixel_values" not in inputs:
            raise ValueError("Geometry requires pixel_values")

        def inject(module, args, output):
            xyz, valid = geometry["xyz"], geometry["valid"]
            if xyz.shape != (output.shape[0], 3) or valid.shape != output.shape[:1]:
                raise ValueError("Geometry must match merged visual tokens in processor order")
            if not torch.isfinite(xyz).all():
                raise ValueError("Geometry contains nonfinite coordinates")
            return output + sinusoidal_xyz(xyz, output.shape[-1], valid).to(output)

        return self.backbone.model.visual.register_forward_hook(inject)

    @torch.no_grad()
    def generate(self, geometry=None, **inputs):
        """Teacher-free generation through the backbone's generate (KV cache).

        MoE layers replace the backbone MLPs in place, so HF generation routes through them;
        routing statistics then cover all tokens. Synergy tokens, if used, must already be
        at the end of the prompt (the dataset appends them in generation mode).
        """
        for moe in self.moes:
            moe.valid_mask = None
            moe.reset_selections()
        handle = self._geometry_hook(geometry, inputs)
        try:
            return self.backbone.generate(**inputs)
        finally:
            if handle is not None:
                handle.remove()

    def forward(self, teacher_targets=None, teacher_masks=None, geometry=None,
                balance_weight=0.01, ce_weight=1.0, logits_to_keep=None, **inputs):
        """logits_to_keep: last-k positions (generation). Default: the positions that
        predict supervised labels when CE is used, otherwise none."""
        # Before the geometry hook is attached: dummy passes must not receive coordinates.
        padding = self._pad_visual_calls(inputs) if self.sync_visual_calls else None
        handle = self._geometry_hook(geometry, inputs)
        for moe in self.moes:
            moe.valid_mask = inputs.get("attention_mask")
            moe.aux_loss = None
            # Choices of an earlier forward were consumed by its backward or are stale.
            moe.reset_selections()
        labels = inputs.pop("labels", None)
        if ce_weight == 0:
            labels = None
        if labels is not None and logits_to_keep is not None:
            raise ValueError("logits_to_keep is for generation; CE needs the supervised positions")
        try:
            # Base model + lm_head on selected positions: full-vocabulary logits for every
            # visual token would dominate activation memory.
            outputs = self.backbone.model(**inputs, use_cache=False)
        finally:
            if handle is not None:
                handle.remove()
        hidden = outputs.last_hidden_state  # after the final norm, as hidden_states[-1]
        zero = hidden.reshape(-1)[0] * 0
        if logits_to_keep is not None:
            logits = self.backbone.lm_head(hidden[:, -logits_to_keep:])
            ce = zero
        elif labels is not None:
            # Position p predicts token p+1; keep positions supervised in any batch row.
            targets = labels[:, 1:]
            positions = (targets != -100).any(0).nonzero().flatten()
            logits = self.backbone.lm_head(hidden[:, positions])
            ce = (F.cross_entropy(logits.float().flatten(0, 1), targets[:, positions].flatten(),
                                  ignore_index=-100) if positions.numel() else zero)
        else:
            logits = self.backbone.lm_head(hidden[:, :0])
            ce = zero
        outputs = SimpleNamespace(logits=logits, last_hidden_state=hidden)
        balance = torch.stack([m.aux_loss for m in self.moes]).mean() if self.moes else zero
        losses = {"ce": ce, "balance": balance}
        total = ce_weight * ce + balance_weight * balance
        if padding is not None:
            total = total + padding.to(total.dtype)
        if teacher_targets:
            token_mask = inputs["input_ids"] == self.polyv_config.synergy_token_id
            counts = token_mask.sum(-1)
            if not torch.all(counts == self.polyv_config.num_synergy_tokens):
                raise ValueError("Each sample must contain configured synergy token count")
            latent = (hidden * token_mask[..., None]).sum(1) / counts[:, None]
            for name, target in teacher_targets.items():
                if name not in self.alignment:
                    raise ValueError(f"No alignment head configured for {name}")
                predicted = self.alignment[name](latent)
                if target.shape != predicted.shape:
                    raise ValueError(f"Teacher {name} shape must be {tuple(predicted.shape)}")
                valid = (teacher_masks or {}).get(name, torch.ones(len(target), device=target.device, dtype=torch.bool))
                if valid.shape != (len(target),) or valid.dtype != torch.bool:
                    raise ValueError("Teacher masks must be bool [batch]")
                if not torch.isfinite(target[valid]).all():
                    raise ValueError("Nonfinite teacher targets")
                loss = F.mse_loss(predicted[valid].float(), target[valid].float()) if valid.any() else predicted.sum()*0
                losses[name] = loss
                total = total + loss
        return {"loss": total, "losses": losses, "outputs": outputs}
