"""Merge dense specialist FFNs into the Stage 2 MoE initialization, rejecting shared-weight drift.

  python scripts/assemble.py --config configs/stage2_1.json \
      --experts outputs/stage1_2_image/epoch-1.pt outputs/stage1_2_video/epoch-1.pt \
                outputs/stage1_2_3d/epoch-1.pt base \
      --shared outputs/stage1_1/epoch-1.pt --output outputs/assembled.pt

Each --experts entry is a dense checkpoint (full or partial) or `base`: the FFN as it is
after --shared / the backbone (Stage 1 never trains it, so this is the original Qwen FFN).
Which source the fourth expert uses is not given by the paper; the choice is recorded.
Non-expert tensors (e.g. the Stage 1-1 merger) must agree across all sources; values that
differ only by the FP32 -> BF16 rounding of a frozen tensor count as equal.
"""
import argparse
import json
from pathlib import Path

import torch


def same(a, b):
    if a.shape != b.shape:
        return False
    if a.dtype == b.dtype:
        return torch.equal(a, b)
    low = a.dtype if torch.finfo(a.dtype).bits < torch.finfo(b.dtype).bits else b.dtype
    return torch.equal(a.to(low), b.to(low))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Target stage2 training JSON")
    parser.add_argument("--experts", nargs=4, required=True,
                        help="Four dense checkpoints in expert order, or `base`")
    parser.add_argument("--shared", help="Checkpoint whose non-expert tensors all sources share "
                                         "(normally Stage 1-1); required when an expert is `base`")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if Path(args.output).exists():
        raise FileExistsError(args.output)
    if "base" in args.experts and not args.shared:
        parser.error("--shared is required with a `base` expert")
    from transformers import Qwen2_5_VLForConditionalGeneration, set_seed
    from polyv.checkpoint import is_new_key, save_checkpoint
    from polyv.model import PolyV, PolyVConfig
    cfg = json.loads(Path(args.config).read_text())
    set_seed(cfg.get("seed", 42))  # reproducible router and alignment initialization
    backbone = Qwen2_5_VLForConditionalGeneration.from_pretrained(cfg["backbone"], dtype="auto")
    model = PolyV(backbone, PolyVConfig(**cfg["model"]))
    for moe in model.moes:
        moe.experts.float()  # keep Stage 1-2 FP32 FFN values; train.py also trains them in FP32
    target = model.state_dict()
    selected = set(model.polyv_config.moe_layers)
    if not selected:
        raise ValueError("Target config has no MoE layers")

    def layer(key):
        return int(key.split(".layers.")[1].split(".")[0]) if ".layers." in key else None

    def is_expert_source(key):
        return ".language_model.layers." in key and ".mlp." in key and layer(key) in selected

    def load(path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["config"]["moe_layers"]:
            raise ValueError(f"{path}: expert source must be dense")
        trained = checkpoint.get("metadata", {}).get("trainable_ffn_layers")
        if trained is not None and set(trained) != selected:
            raise ValueError(f"{path} trained FFN layers {trained}, target MoE layers {sorted(selected)}")
        return checkpoint["state_dict"]

    sources = [load(args.shared)] if args.shared else []
    expert_states = [None if path == "base" else load(path) for path in args.experts]
    sources += [s for s in expert_states if s is not None]
    # Shared (non-expert) tensors: every source must agree, a missing key means the backbone value.
    shared_keys = sorted({k for s in sources for k in s if not is_expert_source(k)})
    shared = {}
    for key in shared_keys:
        if key not in target or is_new_key(key):
            raise ValueError(f"Unexpected source tensor: {key}")
        values = [s.get(key, target[key]) for s in sources]
        if any(not same(v, values[0]) for v in values[1:]):
            raise ValueError(f"Sources differ at {key}; Stage 1-2 branches must start from the same "
                             "Stage 1-1 checkpoint and set trainable_ffn_layers equal to moe_layers")
        shared[key] = values[0]
        target[key] = values[0]
    for index, state in enumerate(expert_states):
        prefix_keys = [k for k in target if ".mlp.experts." in k and k.split(".mlp.experts.")[1].split(".")[0] == str(index)]
        for key in prefix_keys:
            source_key = key.replace(f".mlp.experts.{index}.", ".mlp.")
            if state is not None and source_key in state:
                value = state[source_key]
            elif state is not None and source_key not in state:
                raise ValueError(f"{args.experts[index]} lacks {source_key}; was it trained on the MoE layers?")
            else:
                continue  # `base`: the copy of the backbone FFN made when the MoE was built
            if value.shape != target[key].shape:
                raise ValueError(f"Shape mismatch for {key}")
            target[key] = value
    model.load_state_dict(target, strict=True)
    keys = set(shared) | {k for k in target if is_new_key(k)}
    save_checkpoint(model, args.output, model.state_dict(), keys, cfg["backbone"],
                    stage="assembled", experts=args.experts, shared=args.shared,
                    fourth_expert_policy=args.experts[3])
    print(json.dumps({"output": args.output, "experts": args.experts, "shared_tensors": len(shared),
                      "saved_tensors": len(keys)}))


if __name__ == "__main__":
    main()
