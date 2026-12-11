"""
PolyV checkpoints: full or partial state dicts on top of a fixed backbone directory.
"""
import json
from pathlib import Path

import torch

def is_new_key(key):
    """Keys that do not exist in the pretrained backbone and must come from a checkpoint."""
    return (key.startswith(("alignment.", "synergy.")) or ".mlp.experts." in key
            or ".mlp.router." in key)


def resolved(path):
    return str(Path(path).resolve())


def same_config(saved, current):
    # JSON lists versus dataclass tuples need structural normalization.
    return json.dumps(saved, sort_keys=True) == json.dumps(current, sort_keys=True)


def load_checkpoint(model, path, backbone, check_config=True):
    """Load a full or partial checkpoint into model (built from `backbone`).

    Returns its metadata plus "_keys", the stored tensor names.

    Tensors are copied into the existing parameters, so their dtype follows the model
    (FP32 for trainable, BF16 for frozen parameters).
    """
    # One sequential read: mmap page faults from every rank fetch a large checkpoint on
    # network storage in small random pieces (a few MB/s per rank on shared file systems).
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=False)
    if check_config and not same_config(checkpoint["config"], model.polyv_config.__dict__):
        raise ValueError(f"{path}: model config {checkpoint['config']} differs from "
                         f"{model.polyv_config.__dict__}")
    metadata = dict(checkpoint.get("metadata", {}))
    state = checkpoint["state_dict"]
    metadata["_keys"] = set(state)
    if not metadata.get("partial"):
        model.load_state_dict(state, strict=True)
        return metadata
    if metadata.get("backbone_resolved") and metadata["backbone_resolved"] != resolved(backbone):
        raise ValueError(f"{path} is partial over {metadata['backbone_resolved']}, "
                         f"but the model was built from {resolved(backbone)}")
    expected = model.state_dict().keys()
    unexpected = sorted(set(state) - set(expected))
    if unexpected:
        raise ValueError(f"{path}: unexpected keys {unexpected[:5]}")
    absent_new = sorted(k for k in expected if k not in state and is_new_key(k))
    if absent_new:
        raise ValueError(f"{path}: partial checkpoint lacks PolyV modules {absent_new[:5]}")
    model.load_state_dict(state, strict=False)
    return metadata


def partial_keys(model, carried=()):
    """Keys to save: trainable now, carried from the initial checkpoint, or new modules."""
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    return {k for k in model.state_dict() if k in trainable or k in carried or is_new_key(k)}


def save_checkpoint(model, path, state_dict, keys, backbone, **metadata):
    """state_dict: full (possibly gathered) state; only `keys` are written."""
    missing = sorted(set(keys) - set(state_dict))
    if missing:
        raise ValueError(f"Keys to save are absent from the state dict: {missing[:5]}")
    torch.save({"config": dict(model.polyv_config.__dict__),
                "state_dict": {k: state_dict[k] for k in sorted(keys)},
                "metadata": {**metadata, "partial": True, "backbone": str(backbone),
                             "backbone_resolved": resolved(backbone)}}, path)

