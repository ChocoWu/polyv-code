"""Offline, single-GPU 7B memory profile. Not a benchmark or a training run.

Inputs are synthetic (random pixels, fixed answer); they exercise shapes, not content.
Forward and backward peaks are measured separately; optimizer memory is only projected.
"""
import argparse
import json
import time
from pathlib import Path

import torch

from polyv.model import PolyV, PolyVConfig
from polyv.training import keep_trainable_fp32

MOE_LAYERS = (0, 4, 8, 12, 16, 20, 24)
GIB = 2**30


def gib(value):
    return value / GIB


def round28(value):
    return max(28, round(value / 28) * 28)


def build_inputs(args, processor):
    """Return (content, media kwargs, expected grids); media sizes are multiples of 28."""
    from PIL import Image
    if args.input == "image":
        image = Image.open(args.image).convert("RGB") if args.image else Image.new("RGB", (448, 448), "red")
        return [{"type": "image"}], {"images": [image]}, None
    height, width = round28(args.height), round28(args.width)
    generator = torch.Generator().manual_seed(42)
    frames = torch.randint(0, 256, (args.frames, 3, height, width), dtype=torch.uint8, generator=generator)
    if args.input == "video":
        if args.frames < 2 or args.frames % 2:
            raise ValueError("Video frames must be even (temporal patch size 2)")
        expected = [[args.frames // 2, height // 14, width // 14]]
        return [{"type": "video"}], {"videos": [frames]}, ("video_grid_thw", expected)
    images = [Image.fromarray(frame.permute(1, 2, 0).numpy()) for frame in frames]
    expected = [[1, height // 14, width // 14]] * args.frames
    return [{"type": "image"}] * args.frames, {"images": images}, ("image_grid_thw", expected)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Local Qwen checkpoint/processor directory")
    parser.add_argument("--mode", choices=["dense", "moe"], help="Default: from --stage, else dense")
    parser.add_argument("--backward", action="store_true", help="One backward pass; no optimizer step")
    parser.add_argument("--stage", choices=["stage1_1", "stage1_2", "stage2_1", "stage2_2"],
                        help="Freezing rule; implies --backward. Default stage1_1 (dense) / stage2_1 (moe)")
    parser.add_argument("--router-only", action="store_true", help="stage2_1 with experts frozen")
    parser.add_argument("--input", choices=["image", "video", "views"], default="image",
                        help="image: one 256-token image (as before); video: one clip; views: multi-view images")
    parser.add_argument("--image", help="Optional real image for --input image")
    parser.add_argument("--frames", type=int, default=32, help="Video frames or number of views")
    parser.add_argument("--width", type=int, default=640, help="Rounded to a multiple of 28")
    parser.add_argument("--height", type=int, default=480, help="Rounded to a multiple of 28")
    parser.add_argument("--extra-text-tokens", type=int, default=0,
                        help="Append roughly this many filler prompt tokens (long-text test)")
    parser.add_argument("--geometry", action="store_true", help="Inject random xyz (image/views only)")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--output", required=True, help="New JSON report file")
    args = parser.parse_args()

    args.backward = args.backward or args.stage is not None  # a freezing rule implies backward
    mode = args.mode or ("moe" if args.stage and args.stage.startswith("stage2") else "dense")
    stage = args.stage or (("stage2_1" if mode == "moe" else "stage1_1") if args.backward else None)
    if stage and (mode == "moe") != stage.startswith("stage2"):
        parser.error(f"{stage} is incompatible with --mode {mode}")
    if args.router_only and stage != "stage2_1":
        parser.error("--router-only requires --backward with stage2_1")
    if args.gradient_checkpointing and not args.backward:
        parser.error("--gradient-checkpointing only matters with --backward")
    if args.geometry and args.input == "video":
        parser.error("Geometry adapter accepts image/multi-view inputs only")
    if args.image and args.input != "image":
        parser.error("--image is only used with --input image")
    if args.frames < 1:
        parser.error("--frames must be positive")
    if not Path(args.model).is_dir():
        raise FileNotFoundError(args.model)
    if Path(args.output).exists():
        raise FileExistsError(args.output)
    if not torch.cuda.is_available():
        raise RuntimeError("Run inside an allocated NVIDIA GPU job")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This profile requires a BF16-capable GPU")
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    torch.manual_seed(42)
    started = time.perf_counter()
    # The image test keeps its earlier fixed 256-token budget; video/views use processor
    # defaults, which leave 28-multiple 640x480-class frames unresized (checked below).
    pixels = {"min_pixels": 256*28*28, "max_pixels": 256*28*28} if args.input == "image" else {}
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, **pixels)
    backbone = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa")
    indices = MOE_LAYERS if mode == "moe" else ()
    model = PolyV(backbone, PolyVConfig(moe_layers=indices))
    model.to(device="cuda", dtype=torch.bfloat16)
    load_seconds = time.perf_counter() - started
    if args.backward:
        model.set_stage(stage, router_only=args.router_only,
                        ffn_layers=MOE_LAYERS if stage == "stage1_2" else None)
        keep_trainable_fp32(model)  # as train.py: FP32 trainable tensors, BF16 autocast compute
        if args.gradient_checkpointing:
            backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
    else:
        model.requires_grad_(False)
        model.eval()

    content, media, expected = build_inputs(args, processor)
    text = "Briefly describe the visual input."
    if args.extra_text_tokens:
        text += " context" * args.extra_text_tokens
    messages = [{"role": "user", "content": content + [{"type": "text", "text": text}]}]
    prefix = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    # Fixed answer only exercises the CE/gradient path. It is not a gold annotation.
    answer = "This is a synthetic input." + processor.tokenizer.eos_token
    batch = dict(processor(text=[prefix+answer], return_tensors="pt", **media))
    prompt = processor(text=[prefix], return_tensors="pt", **media)["input_ids"]
    if not torch.equal(batch["input_ids"][:, :prompt.shape[1]], prompt):
        raise ValueError("Prompt tokenization differs from full text")
    if expected and batch[expected[0]].tolist() != expected[1]:
        raise RuntimeError(f"Processor resized/resampled media: {expected[0]}="
                           f"{batch[expected[0]].tolist()[:2]}..., expected {expected[1][:2]}...")
    labels = batch["input_ids"].clone()
    labels[:, :prompt.shape[1]] = -100
    batch["labels"] = labels
    grids = {k: batch[k].tolist() for k in ("image_grid_thw", "video_grid_thw") if k in batch}
    visual_tokens = int(sum(t*h*w for grid in grids.values() for t, h, w in grid)) // 4
    batch = {k: v.to("cuda") for k, v in batch.items()}
    if args.geometry:
        merged = int(batch["image_grid_thw"].prod(-1).sum()) // 4
        batch["geometry"] = {"xyz": torch.randn(merged, 3, device="cuda"),
                             "valid": torch.ones(merged, dtype=torch.bool, device="cuda")}

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    report = {"status": "ok", "mode": mode, "stage": stage, "backward": args.backward,
              "router_only": args.router_only, "gradient_checkpointing": args.gradient_checkpointing,
              "input": args.input, "frames": args.frames if args.input != "image" else None,
              "frame_hw": [round28(args.height), round28(args.width)] if args.input != "image" else None,
              "extra_text_tokens": args.extra_text_tokens, "geometry": args.geometry,
              "model_path": str(Path(args.model).resolve()), "gpu": torch.cuda.get_device_name(0),
              "gpu_memory_gib": gib(torch.cuda.get_device_properties(0).total_memory),
              "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
              "decoder_layers": len(backbone.model.language_model.layers), "moe_layers": list(indices),
              "trainable_ffn_layers": list(MOE_LAYERS) if stage == "stage1_2" else None,
              "total_parameters": sum(p.numel() for p in model.parameters()),
              "trainable_parameters": trainable,
              "input_tokens": batch["input_ids"].shape[1], "visual_tokens": visual_tokens, "grids": grids,
              "image_source": args.image or "synthetic pixels, engineering check only",
              "load_seconds": load_seconds}

    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated()
    report["weights_and_inputs_gib"] = gib(resident)
    torch.cuda.reset_peak_memory_stats()
    try:
        started = time.perf_counter()
        with torch.set_grad_enabled(args.backward), torch.autocast("cuda", dtype=torch.bfloat16):
            result = model(**batch)
        torch.cuda.synchronize()
        report["forward_seconds"] = time.perf_counter() - started
        report["forward_peak_gib"] = gib(torch.cuda.max_memory_allocated())
        report["forward_peak_reserved_gib"] = gib(torch.cuda.max_memory_reserved())
        # Saved-for-backward activations plus logits still held by the result.
        report["forward_retained_gib"] = gib(torch.cuda.memory_allocated() - resident)
        if not torch.isfinite(result["loss"]):
            raise FloatingPointError("Nonfinite loss")
        report["losses"] = {k: float(v.detach()) for k, v in result["losses"].items()}
        if args.backward:
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            result["loss"].backward()
            torch.cuda.synchronize()
            report["backward_seconds"] = time.perf_counter() - started
            report["backward_peak_gib"] = gib(torch.cuda.max_memory_allocated())
            del result
            torch.cuda.synchronize()
            report["gradients_gib"] = gib(torch.cuda.memory_allocated() - resident)
            parameters = [p for p in model.parameters() if p.requires_grad]
            if not any(p.grad is not None for p in parameters):
                raise RuntimeError("No trainable gradients")
            if any(not torch.isfinite(p.grad).all() for p in parameters if p.grad is not None):
                raise FloatingPointError("Nonfinite gradients")
    except torch.cuda.OutOfMemoryError as error:
        report["status"] = "oom"
        report["error"] = str(error).splitlines()[0]
    # Peak stats were reset before backward; combine both phases.
    report["peak_allocated_gib"] = max(report.get("forward_peak_gib", 0),
                                       gib(torch.cuda.max_memory_allocated()))
    report["peak_reserved_gib"] = max(report.get("forward_peak_reserved_gib", 0),
                                      gib(torch.cuda.max_memory_reserved()))
    # Estimate, not measured: two FP32 Adam moments, unsharded. Trainable weights are
    # already FP32 here (measured above), so no separate master copy.
    report["projected_fp32_adam_states_gib"] = gib(trainable * 8)
    report["limitations"] = ("Synthetic media, one step, no optimizer, no teachers or synergy tokens; "
                             "first-step timings include CUDA warm-up")

    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as file:
        json.dump(report, file, indent=2)
    print(json.dumps(report, indent=2))
    if report["status"] != "ok":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
