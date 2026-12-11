import copy

import torch
from torch import nn
from torch.nn import functional as F


class SparseMoE(nn.Module):
    """Dropless token-level top-k routing; auxiliary statistics exclude padding."""

    def __init__(self, ffn, hidden_size, num_experts=4, top_k=2):
        super().__init__()
        if not 1 <= top_k <= num_experts:
            raise ValueError("Require 1 <= top_k <= num_experts")
        self.experts = nn.ModuleList([copy.deepcopy(ffn) for _ in range(num_experts)])
        parameter = next(ffn.parameters())
        self.router = nn.Linear(hidden_size, num_experts, bias=False).to(parameter)
        self.top_k = top_k
        self.valid_mask = None
        self.aux_loss = None
        self.stats = {}
        # Expert choices of training forwards, replayed when activation checkpointing
        # recomputes this layer during backward (see forward).
        self._selections = []

    def reset_selections(self):
        self._selections = []

    def forward(self, hidden):
        flat = hidden.reshape(-1, hidden.shape[-1])
        probabilities = F.softmax(self.router(flat).float(), dim=-1)
        # A checkpoint recomputation runs inside backward. Its router input can differ from
        # the original forward in the last bits (kernel/stream nondeterminism), and BF16
        # router logits often tie, so top-k could pick other experts and change the
        # per-expert token counts the checkpoint saved. Replaying the forward's choices keeps
        # shapes identical; the weights are still recomputed, so the router gets gradients.
        recomputing = torch._C._current_graph_task_id() != -1
        # Both paths build the same autograd graph (choice without grad, then gather), as
        # the checkpoint compares the tensors saved by the forward and the recomputation.
        if recomputing and self._selections:
            selected = self._selections.pop(0)
            if selected.shape != (flat.shape[0], self.top_k):
                raise RuntimeError("Recomputed MoE input does not match the saved routing")
        else:
            selected = probabilities.detach().topk(self.top_k, dim=-1).indices
            if torch.is_grad_enabled() and not recomputing:
                self._selections.append(selected)
        weights = probabilities.gather(-1, selected)
        weights = weights / weights.sum(-1, keepdim=True)
        output = torch.zeros_like(flat)
        for index, expert in enumerate(self.experts):
            tokens, slots = torch.where(selected == index)
            # Empty expert batches are valid and keep the implementation dropless.
            if tokens.numel():
                values = expert(flat[tokens]) * weights[tokens, slots, None].to(flat.dtype)
                output.index_add_(0, tokens, values)
            elif torch.is_grad_enabled() and any(p.requires_grad for p in expert.parameters()):
                # Zero-valued use keeps every trainable expert in the graph, so data-parallel
                # ranks reduce identical gradient sets even when routing differs.
                output = output + expert(flat[:1]).sum().to(flat.dtype) * 0
        valid = torch.ones(flat.shape[0], dtype=torch.bool, device=flat.device)
        if self.valid_mask is not None:
            if self.valid_mask.numel() != flat.shape[0]:
                raise ValueError("Routing mask and hidden sequence differ")
            valid = self.valid_mask.reshape(-1).bool()
        if valid.any():
            assignment = F.one_hot(selected[valid], len(self.experts)).float().mean((0, 1))
            mean_probability = probabilities[valid].mean(0)
            self.aux_loss = len(self.experts) * (assignment * mean_probability).sum()
            self.stats = {"fraction": assignment.detach(), "probability": mean_probability.detach()}
        else:
            self.aux_loss = probabilities.sum() * 0
            self.stats = {}
        return output.reshape_as(hidden)
