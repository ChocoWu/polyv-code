"""Precision and FSDP2 helpers shared by the trainer and its distributed smoke test."""
import math
import torch
from torch import nn


def check_visible_gpus(local_rank, world):
    visible = torch.cuda.device_count()
    if local_rank >= visible:
        raise RuntimeError(f"{world} processes launched but only {visible} GPU(s) visible "
                           "(CUDA_VISIBLE_DEVICES / Slurm --gres); request more GPUs or lower --nproc_per_node")


def keep_trainable_fp32(model):
    """Store trainable tensors in FP32; frozen weights stay as loaded (BF16).
    """
    for parameter in model.parameters():
        if parameter.requires_grad and parameter.dtype != torch.float32:
            parameter.data = parameter.data.float()


def fsdp_api():
    try:
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    except ImportError:  # torch < 2.6 location
        from torch.distributed._composable.fsdp import MixedPrecisionPolicy, fully_shard
    return fully_shard, MixedPrecisionPolicy


def trainable_units(model):
    """Outermost called modules whose parameters are all trainable (MoE, FFN, merger, heads).

    Containers are skipped because FSDP hooks fire on forward, which they never run.
    """
    units = []

    def visit(module):
        parameters = list(module.parameters())
        if (parameters and not isinstance(module, (nn.ModuleList, nn.ModuleDict))
                and all(p.requires_grad for p in parameters)):
            units.append(module)
            return
        for child in module.children():
            visit(child)

    visit(model)
    return units


def check_uniform_units(model, units):
    """FSDP2 (torch 2.6) requires one original dtype per unit; nested units own their params."""
    owned = set()
    for name, unit in [(type(u).__name__, u) for u in units] + [("root", model)]:
        mine = [p for p in unit.parameters() if id(p) not in owned]
        owned.update(id(p) for p in mine)
        dtypes = {p.dtype for p in mine}
        if len(dtypes) > 1:
            raise ValueError(f"FSDP unit {name} mixes dtypes {dtypes}")


def shard(model, mesh, blocks):
    """FSDP2 (ZeRO-3) units: each all-trainable module (FP32), then each block, then root.
    """
    for parameter in model.parameters():
        if parameter.requires_grad and parameter.dtype != torch.float32:
            raise ValueError("Call keep_trainable_fp32 before sharding")
        if not parameter.requires_grad and parameter.dtype != torch.bfloat16:
            parameter.data = parameter.data.to(torch.bfloat16)  # e.g. frozen alignment heads
    units = trainable_units(model) + list(blocks)  # inner units first
    check_uniform_units(model, units)
    fully_shard, MixedPrecisionPolicy = fsdp_api()
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32,
                                  cast_forward_inputs=False)
    for unit in units:
        fully_shard(unit, mesh=mesh, mp_policy=policy)
    fully_shard(model, mesh=mesh, mp_policy=policy)
    return model


def qwen_blocks(model):
    backbone = model.backbone.model
    return list(backbone.visual.blocks) + list(backbone.language_model.layers)


def full_state_dict(model, distributed):
    """Collective when distributed: every rank must call; only rank 0 receives tensors."""
    if not distributed:
        return model.state_dict()
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
    return get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))


def group_grad_norms(groups):
    """Gradient norm per named parameter group (before clipping); collective under FSDP."""
    norms = {}
    for name, parameters in groups.items():
        with_grad = [p for p in parameters if p.grad is not None]
        if not with_grad:
            norms[name] = 0.0
            continue
        norm = torch.nn.utils.clip_grad_norm_(with_grad, float("inf"))  # measures, never scales
        norms[name] = float(norm.full_tensor() if hasattr(norm, "full_tensor") else norm)
    return norms


def clip_groups(groups, max_norm):
    """
    Clip each named group to max_norm on its own; returns (total norm before clipping, per-group norms).
    """
    norms = {}
    for name, parameters in groups.items():
        with_grad = [p for p in parameters if p.grad is not None]
        if not with_grad:
            norms[name] = 0.0
            continue
        norm = torch.nn.utils.clip_grad_norm_(with_grad, max_norm)
        norms[name] = float(norm.full_tensor() if hasattr(norm, "full_tensor") else norm)
    total = math.sqrt(sum(v*v for v in norms.values()))
    if not math.isfinite(total):
        raise FloatingPointError("Nonfinite gradient norm")
    return total, norms


def clip_and_check(parameters, max_norm):
    norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm)
    if hasattr(norm, "full_tensor"):  # DTensor under FSDP2
        norm = norm.full_tensor()
    if not torch.isfinite(norm):
        raise FloatingPointError("Nonfinite gradient norm")
    return float(norm)


def _snapshot_options():
    from torch.distributed.checkpoint.state_dict import StateDictOptions
    # Frozen weights come from the backbone and initial checkpoint; only trained state is saved.
    return StateDictOptions(ignore_frozen_params=True, strict=False)


def save_snapshot(path, model, optimizer):
    """Trainable parameters + optimizer state via torch.distributed.checkpoint (collective
    under FSDP, also works in a single process). Each rank writes its own shards."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict
    model_state, optim_state = get_state_dict(model, optimizer, options=_snapshot_options())
    dcp.save({"model": model_state, "optim": optim_state}, checkpoint_id=str(path))


def load_snapshot(path, model, optimizer):
    """Inverse of save_snapshot; model and optimizer must be built (and sharded) as when saved."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
    model_state, optim_state = get_state_dict(model, optimizer, options=_snapshot_options())
    state = {"model": model_state, "optim": optim_state}
    dcp.load(state, checkpoint_id=str(path))
    set_state_dict(model, optimizer, model_state_dict=state["model"], optim_state_dict=state["optim"],
                   options=_snapshot_options())
