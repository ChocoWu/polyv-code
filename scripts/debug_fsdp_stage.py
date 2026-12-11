"""Check a stage's FSDP2 model against its checkpoint, then run forwards on one sample.

  torchrun --standalone --nproc_per_node=4 scripts/debug_fsdp_stage.py --config configs/smoke/s2_2.json \
      --sample smoke_pairs/6

1. After sharding, every parameter is gathered (full_tensor) and checked for non-finite
   values; tensors stored in the initial checkpoint are compared with it (rank 0).
2. The same sample is run on every rank: no grad, then with grad (gradient checkpointing
   as configured), and the first non-finite module is reported for each pass.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).parent))
from train import build_dataset, build_model  # noqa: E402

from polyv.debug import NonfiniteWatch  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--sample", required=True, help="Record id to run")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    device = torch.device("cuda", local_rank)
    model, backbone, _ = build_model(cfg, True, world, device)

    # 1. Parameters after sharding.
    reference = None
    if rank == 0 and cfg.get("initial_checkpoint"):
        reference = torch.load(cfg["initial_checkpoint"], map_location="cpu", weights_only=True, mmap=True)["state_dict"]
    bad, differ, compared = [], [], 0
    for name, parameter in model.named_parameters():
        full = parameter.full_tensor() if hasattr(parameter, "full_tensor") else parameter
        if rank == 0:
            if not torch.isfinite(full).all():
                bad.append(name)
            if reference is not None and name in reference:
                compared += 1
                if not torch.equal(full.detach().cpu().to(reference[name].dtype), reference[name]):
                    if not torch.equal(full.detach().cpu().float().to(full.dtype),
                                       reference[name].to(full.dtype)):
                        differ.append(name)
    if rank == 0:
        print(json.dumps({"check": "parameters", "nonfinite": bad[:10], "nonfinite_count": len(bad),
                          "compared_with_checkpoint": compared, "differ": differ[:10],
                          "differ_count": len(differ)}), flush=True)

    # 2. Forwards on one sample.
    dataset = build_dataset(cfg, cfg["stage"])
    index = next(i for i, r in enumerate(dataset.records) if r["id"] == args.sample)
    batch = dataset[index]
    batch.pop("sample_id", None)
    batch.pop("teacher_targets", None)
    batch.pop("teacher_masks", None)

    def move(value):
        if isinstance(value, torch.Tensor):
            return value.to(device)
        if isinstance(value, dict):
            return {k: move(v) for k, v in value.items()}
        return value

    batch = move(batch)
    watch = NonfiniteWatch(backbone)
    model.train()
    for mode in ("no_grad", "grad"):
        watch.reset()
        context = torch.no_grad() if mode == "no_grad" else torch.enable_grad()
        with context, torch.autocast("cuda", dtype=torch.bfloat16):
            result = model(**dict(batch), ce_weight=cfg["ce_weight"], balance_weight=cfg["balance_weight"])
        losses = {k: float(v) for k, v in result["losses"].items()}
        print(json.dumps({"check": "forward", "rank": rank, "mode": mode, "losses": losses,
                          "first_nonfinite": watch.first}), flush=True)
        if mode == "grad":
            result["loss"].backward()
            model.zero_grad(set_to_none=True)
        dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
