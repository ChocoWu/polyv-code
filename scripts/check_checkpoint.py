"""Compare a training checkpoint with its starting weights: which tensors changed, by how much.

  python scripts/check_checkpoint.py --checkpoint outputs/stage1_1/epoch-1.pt --base models/initialized
--base is a HF model dir (start of Stage 1) or another PolyV checkpoint (--base-checkpoint).
Confirms that only the intended modules moved and that tiny-lr updates were not lost.
"""
import argparse
import re
from collections import defaultdict

import torch


def group(name):
    """Collapse per-layer names: ...layers.12.mlp.down_proj.weight -> layers.12.mlp."""
    match = re.search(r"(layers\.\d+\.(?:mlp(?:\.experts\.\d+|\.router)?|self_attn|[a-z_]+layernorm))", name)
    if match:
        return match.group(1)
    for part in ("visual.merger", "visual.blocks", "embed_tokens", "lm_head", "alignment", "synergy"):
        if part in name:
            return part
    return "other"


class SafetensorsBase:
    """Lazy per-tensor reads from a HF model directory (no model is built; low memory).

    Saved key names may be the legacy layout (model.layers.*, visual.*) or the
    transformers >= 4.52 layout (model.language_model.*, model.visual.*); both are tried.
    """

    def __init__(self, directory):
        import json
        from pathlib import Path
        from safetensors import safe_open
        directory = Path(directory)
        index = directory / "model.safetensors.index.json"
        files = (json.loads(index.read_text())["weight_map"] if index.exists()
                 else {k: "model.safetensors" for k in safe_open(directory / "model.safetensors", "pt").keys()})
        self.handles = {f: safe_open(directory / f, "pt") for f in set(files.values())}
        self.where = files

    def get(self, name):
        key = name.removeprefix("backbone.")
        candidates = [key, key.replace("model.language_model.", "model.", 1),
                      key.replace("model.visual.", "visual.", 1)]
        for candidate in candidates:
            if candidate in self.where:
                return self.handles[self.where[candidate]].get_tensor(candidate)
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--base", help="HF model directory the run started from")
    parser.add_argument("--base-checkpoint", help="PolyV checkpoint the run started from")
    args = parser.parse_args()
    if bool(args.base) == bool(args.base_checkpoint):
        parser.error("Give exactly one of --base / --base-checkpoint")
    trained = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    print("metadata:", trained.get("metadata"))
    state = trained["state_dict"]
    if args.base_checkpoint:
        loaded = torch.load(args.base_checkpoint, map_location="cpu", weights_only=True, mmap=True)
        base, meta = loaded["state_dict"], loaded.get("metadata", {})
        if meta.get("partial"):  # keys it does not store are the backbone's
            backbone = SafetensorsBase(meta["backbone_resolved"])

            def lookup(name):
                return base[name] if name in base else backbone.get(name)
        else:
            lookup = base.get
    else:
        lookup = SafetensorsBase(args.base).get
    stats = defaultdict(lambda: {"tensors": 0, "changed": 0, "max_abs": 0.0, "rel": 0.0, "dtypes": set()})
    missing = []
    for index, (name, value) in enumerate(state.items(), 1):
        if index % 100 == 0:
            print(f"  compared {index}/{len(state)}", flush=True)
        reference = lookup(name)
        if reference is None and ".mlp.experts." in name:
            # Experts start as copies of the layer's FFN (or of a Stage 1-2 branch with
            # --base-checkpoint assembled.pt): compare each expert with that source.
            reference = lookup(re.sub(r"\.mlp\.experts\.\d+\.", ".mlp.", name))
        if reference is None:
            missing.append(name)
            continue
        entry = stats[group(name)]
        entry["tensors"] += 1
        entry["dtypes"].add(str(value.dtype).replace("torch.", ""))
        delta = (value.float() - reference.float())
        if delta.abs().max() > 0:
            entry["changed"] += 1
            entry["max_abs"] = max(entry["max_abs"], float(delta.abs().max()))
            entry["rel"] = max(entry["rel"], float(delta.norm() / reference.float().norm().clamp_min(1e-12)))
    changed = {k: v for k, v in stats.items() if v["changed"]}
    print(f"{len(state)} tensors, {sum(v['changed'] for v in stats.values())} changed, "
          f"{len(missing)} not in base (new modules)")
    for name in sorted(changed, key=lambda k: (len(k), k)):
        v = changed[name]
        print(f"  changed {name:32s} {v['changed']}/{v['tensors']} tensors, max|d| {v['max_abs']:.2e}, "
              f"max rel {v['rel']:.2e}, dtype {sorted(v['dtypes'])}")
    unchanged = sorted(k for k, v in stats.items() if not v["changed"])
    print(f"  unchanged groups ({len(unchanged)}): {', '.join(unchanged[:12])}{' ...' if len(unchanged) > 12 else ''}")
    if missing:
        print("  new (no reference; norms shown):")
        norms = defaultdict(list)
        for name in missing:
            norms[group(name)].append(float(state[name].float().norm()))
        for name in sorted(norms, key=lambda k: (len(k), k)):
            print(f"    {name:32s} {len(norms[name])} tensors, norm {max(norms[name]):.3e}")


if __name__ == "__main__":
    main()
