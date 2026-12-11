<div align="center">
<h1>PolyV: Modeling Cross-vision Synergy for Unified Large Vision Model</h1>
<p><b>CVPR 2026</b></p>

<p>
  <a href="https://vitron-llm.github.io/PolyV/"><img src="https://img.shields.io/badge/Homepage-Project%20Page-blue" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2603.03564"><img src="https://img.shields.io/badge/arXiv-2603.03564-b31b1b" alt="arXiv"></a>
  <a href="https://cvpr.thecvf.com/"><img src="https://img.shields.io/badge/CVPR-2026-6f42c1" alt="CVPR 2026"></a>
</p>
</div>


**PolyV** is a unified large vision model for images, videos and 3D data. It uses a sparse mixture-of-experts design with a dynamic modality router and synergy-aware training, so that each visual modality can draw on the priors of the others.


## Repository layout

```
configs/                 stage configs;
scripts/
  init_processor.py      add <synergy> to the backbone
  build_manifest.py      one manifest per source; build_all_manifests.sh for all stages
  fetch_media.py         prefetch media into the cache
  fetch_scene_infos.sh   LLaVA-3D camera parameters -> data/scene_infos (split_scene_infos.py)
  filter_local_scenes.py keep 3D records whose scans exist locally
  extract_teachers.py    V-JEPA 2 / VGGT features and their statistics
  train.sh               launch a stage with FSDP2 on all visible GPUs (default)
  train.py               all four stages (FSDP2 under torchrun, or a single GPU)
  assemble.py            Stage 1-2 branches -> MoE checkpoint
  predict.py             greedy generation with KV cache
  check_*.py, debug_*.py, profile_7b.py    checks and diagnostics
src/polyv/
  model.py               PolyV wrapper: MoE layers, synergy embedding, alignment heads, 3D encoding
  moe.py                 sparse MoE layer and balance loss
  geometry.py            depth unprojection, pooling to visual tokens, sinusoidal encoding
  teachers.py            V-JEPA 2 and VGGT feature extractors
  training.py            precision, FSDP2 sharding, gradient clipping, snapshots
  checkpoint.py          partial checkpoints
  data/                  sources, Hugging Face access, media decoding, 3D scenes, dataset
tests/                   CPU unit tests
```


## Installation

Python 3.11 and an NVIDIA GPU with BF16 support (Ampere or newer) are required for training.

```bash
git clone https://github.com/ChocoWu/polyv-code.git polyv && cd polyv
conda create -n polyv python=3.11 -y && conda activate polyv

# 1. PyTorch (CUDA 12.4 wheels; pick the index matching your driver)
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124

# 2. Other dependencies and this package
pip install -r requirements.txt
pip install -e . --no-deps

# 3. VGGT, only needed to extract geometry teacher features (pinned commit; --no-deps keeps torch 2.6)
pip install --no-deps "git+https://github.com/facebookresearch/vggt@a288dd0f14786c93483e45524328726ab7b1b4ce"
pip install einops

# 4. Check the environment
python scripts/check_environment.py
pip install pytest && PYTHONPATH=src:tests python -m pytest -q tests    # CPU unit tests
```

Optional settings:

```bash
export HF_HOME=/path/with/space/huggingface     # model and dataset downloads
export HF_TOKEN=...                             # higher Hugging Face rate limits
export POLYV_CACHE=data/cache/media             # decoded media cache (default)
export POLYV_TEACHERS=data/cache/teachers       # teacher feature cache (default)
```

Two further checks use a tiny random Qwen2.5-VL, so they need no downloads:
- `python scripts/smoke_qwen.py` checks the integration with Transformers: a multimodal forward and backward pass, and that CE and logits match Hugging Face's own forward.
- `torchrun --standalone --nproc_per_node=4 scripts/smoke_fsdp.py` checks the FSDP2 / NCCL training path.

## Pretrained models

**Backbone.** Download Qwen2.5-VL-7B-Instruct, then add the `<synergy>` token once. Every stage uses the resulting directory as `backbone`:

```bash
huggingface-cli download Qwen/Qwen2.5-VL-7B-Instruct --local-dir models/Qwen2.5-VL-7B-Instruct
python scripts/init_processor.py --backbone models/Qwen2.5-VL-7B-Instruct --output models/initialized
```

The new token gets id `151665`, the value of `model.synergy_token_id` in the Stage 2 configs. `init_processor.py` refuses to overwrite an existing output.

**Teachers** are downloaded from the Hugging Face Hub on first use by `scripts/extract_teachers.py`:

| Head | Model | Feature dim |
|---|---|---|
| video | [`facebook/vjepa2-vitl-fpc64-256`](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256) | 1024 |
| geometry | [`facebook/VGGT-1B`](https://huggingface.co/facebook/VGGT-1B) (CC BY-NC 4.0) | 2048 |

## Data preparation

### How data is stored

Training reads **manifests**: JSONL files with one sample per line (conversation turns plus references to media), built by `scripts/build_manifest.py`. Datasets are not downloaded as a whole. Annotations go to `data/annotations/`, and media are fetched from the Hugging Face Hub when a sample is first used, then cached under `POLYV_CACHE`.

| Source (`--source`) | Hugging Face dataset | Access |
|---|---|---|
| `llava_pretrain` | `liuhaotian/LLaVA-Pretrain` | random access into `images.zip` (HTTP range requests) |
| `sharegpt4video` | `ShareGPT4Video/ShareGPT4Video` | random access into zips; student = first key frame, teacher = whole clip |
| `llava_665k` | `kaiyuyue/llava-1.5-665k-instructions` | tar.gz streamed once while building the manifest; kept images are cached |
| `llava_video` | `lmms-lab/LLaVA-Video-178K` | tar.gz streamed once; kept videos are decoded to 32 frames and cached |
| `llava3d` | `ChaimZhu/LLaVA-3D-Data` | annotations only; frames, depth and poses come from local scans (below) |

Compute nodes need access to `huggingface.co`. If they do not have it, build the manifests and run `scripts/fetch_media.py` on a machine that does, so that training reads only the local cache.

### 1. 3D scans (ScanNet and 3RScan)

LLaVA-3D samples refer to ScanNet and 3RScan scenes. Obtain the scans under each dataset's own terms of use, and place them as follows (the paths are set in `data.scenes` of each config):

```
data/datasets/scannet/posed_images/<scene>/00000.jpg, 00000.png, ...   # EmbodiedScan posed images
data/datasets/3RScan/<scan uuid>/sequence.zip                          # or an extracted sequence/
```

Then download LLaVA-3D's camera parameter file and split it per scene into `data/scene_infos/`:

```bash
bash scripts/fetch_scene_infos.sh
```

If only part of the scans is available, build the 3D manifests with `--prefixes 3rscan` or `--prefixes scannet`, and drop records whose scans are missing:

```bash
python scripts/filter_local_scenes.py --config configs/stage1_1.json \
    --input data/manifests/s1_1_3d.jsonl --output data/manifests/s1_1_3d_local.jsonl
```

### 2. Manifests

`scripts/build_all_manifests.sh` builds every manifest that the configs expect, with fixed seeds:

```bash
bash scripts/build_all_manifests.sh image     # one group first: image | video | 3d | stage2
bash scripts/build_all_manifests.sh all
```

| Manifest | Used by | Content |
|---|---|---|
| `s1_1_3d` | Stage 1-1 | 40K LLaVA-3D multi-view samples with geometry |
| `s1_2_image`, `s1_2_video`, `s1_2_3d` | Stage 1-2 branches | 15K each |
| `s2_1_sharegpt4video`, `s2_1_scan2cap`, `s2_1_3rscan` | Stage 2-1 | 25K + 12.5K + 12.5K student/teacher pairs |
| `s2_2_csqa`, `s2_2_665k`, `s2_2_video`, `s2_2_3d` | Stage 2-2 | 20K CSQA + 7K + 7K + 6K replay |

Useful checks:

```bash
python scripts/check_data.py --manifests data/manifests/s1_2_image.jsonl --processor models/initialized
python scripts/fetch_media.py --manifests data/manifests/s2_1_sharegpt4video.jsonl --teachers  # prefetch media
python scripts/inspect_cache.py --manifests data/manifests/s2_1_sharegpt4video.jsonl --show 2
```

Decoding parameters (frames, pixel limits) are stored in each manifest and are part of the cache key: rebuild the manifest to change them. LLaVA-3D samples containing `<boxes>` are excluded by default; `--boxes text` writes boxes as text coordinates (used for Scan2Cap).

### 3. CSQA (Stage 2-2)

The CSQA can be found in [USG](https://github.com/ChocoWu/USG). Stage 2-2 expects `data/manifests/s2_2_csqa.jsonl` in manifest format, with `"source": "csqa"` and one `<media>` marker per media item:

```json
{"id": "csqa/0001", "source": "csqa",
 "turns": [{"role": "user", "text": "<media>\n<media>\nIs the red cup in the image also visible in the video?"},
           {"role": "assistant", "text": "Yes."}],
 "media": [{"type": "image", "ref": {...}, "decode": {...}}, {"type": "video", "ref": {...}, "decode": {...}}],
 "meta": {"pair": "image-video"}}
```

Convert and validate such a file with `python scripts/build_manifest.py --source csqa --input csqa.jsonl --output data/manifests/s2_2_csqa.jsonl`.


### 4. Teacher features (Stage 2-1)

Teachers run offline once; training reads only the cache. Each `--head` writes to its own directory under `POLYV_TEACHERS`, and features are shared between samples with the same input.

```bash
SCENES=$(python -c "import json; print(json.dumps(json.load(open('configs/stage2_1.json'))['data']['scenes']))")
python scripts/extract_teachers.py --head video --manifests data/manifests/s2_1_sharegpt4video.jsonl
python scripts/extract_teachers.py --head geometry --scenes "$SCENES" \
    --manifests data/manifests/s2_1_scan2cap.jsonl data/manifests/s2_1_3rscan.jsonl
# After each head is complete: per-dimension mean/std, used to z-score the targets
python scripts/extract_teachers.py --head video --stats
python scripts/extract_teachers.py --head geometry --stats
```

To use several GPUs, start one process per GPU with `--shard i --num-shards n`. Reruns skip features that already exist.

## Training

All settings are in `configs/*.json`: backbone, stage, model, optimizer, data and output. Run from the repository root. Checkpoints are written to `outputs/<stage>/epoch-<n>.pt`.

By default every stage trains on **all visible GPUs** with FSDP2. `scripts/train.sh CONFIG` starts `torchrun` with one process per GPU and passes any extra arguments (such as `--resume`) to `scripts/train.py`:

```bash
# Stage 1-1: projector alignment pre-training
bash scripts/train.sh configs/stage1_1.json

# Stage 1-2: three branches from the same Stage 1-1 checkpoint, one after another
bash scripts/train.sh configs/stage1_2_image.json
bash scripts/train.sh configs/stage1_2_video.json
bash scripts/train.sh configs/stage1_2_3d.json

# Assemble: experts = image, video, 3D branches + original FFN (`base`) as the general expert
python scripts/assemble.py --config configs/stage2_1.json \
    --experts outputs/stage1_2_image/epoch-1.pt outputs/stage1_2_video/epoch-1.pt outputs/stage1_2_3d/epoch-1.pt base \
    --shared outputs/stage1_1/epoch-1.pt --output outputs/assembled.pt

# Stage 2-1: coarse distillation
bash scripts/train.sh configs/stage2_1.json

# Stage 2-2: fine-grained QA
bash scripts/train.sh configs/stage2_2.json
```

To choose the GPUs, set `CUDA_VISIBLE_DEVICES` (e.g. `CUDA_VISIBLE_DEVICES=0,1,2,3`) or `NGPUS=n` (the first n visible GPUs). With a single GPU, `train.sh` runs one plain process. To train the three Stage 1-2 branches at the same time on separate GPU groups, give each job its own port:

```bash
CUDA_VISIBLE_DEVICES=0,1 MASTER_PORT=29501 bash scripts/train.sh configs/stage1_2_image.json &
CUDA_VISIBLE_DEVICES=2,3 MASTER_PORT=29502 bash scripts/train.sh configs/stage1_2_video.json &
CUDA_VISIBLE_DEVICES=4,5 MASTER_PORT=29503 bash scripts/train.sh configs/stage1_2_3d.json &
wait
```

**Some Useful Notes:**

- **Global batch.** `global_batch` in each config is the number of samples per optimizer step (8 for Stage 1, 32 for Stage 2), whatever the number of GPUs: each GPU processes one sample per forward pass and accumulates gradients over `global_batch / GPUs` passes. `global_batch` must be a multiple of the number of GPUs.
- **Checkpoints are partial.** They store only tensors that differ from `backbone`; loading checks the backbone path and the model config. Keep `models/initialized` in place.
- **Resuming.** A snapshot (trainable parameters + optimizer state) is written every `snapshot_every_steps` steps and at each epoch end; only the newest one is kept. After an interruption, rerun the same command with `--resume`, with the same config and number of GPUs. The last snapshot is deleted after a successful run unless `keep_final_snapshot` is true.
- **Stage 2-1** trains only the router, alignment heads and synergy embedding for the first `router_only_steps` steps, then also the experts.
- **Logs.** `outputs/<stage>/metrics.jsonl` has losses (`ce`, `balance`, `video`, `geometry`), per-group gradient norms and expert load per step.
- **Checking a checkpoint.** `scripts/check_checkpoint.py` lists which modules changed relative to the starting weights: `python scripts/check_checkpoint.py --checkpoint outputs/stage2_1/epoch-1.pt --base-checkpoint outputs/assembled.pt`.


## Inference

`scripts/predict.py` runs greedy decoding with KV cache over manifest records. It applies the same preprocessing as training, uses the last assistant turn of each record as the reference, and appends synergy tokens for Stage 2 checkpoints.

```bash
# PolyV
python scripts/predict.py --config configs/stage2_2.json --checkpoint outputs/stage2_2/epoch-1.pt \
    --manifests data/manifests/eval.jsonl --output outputs/predictions/polyv.jsonl
# Backbone baseline: omit --checkpoint
python scripts/predict.py --config configs/stage2_2.json \
    --manifests data/manifests/eval.jsonl --output outputs/predictions/qwen.jsonl
```

Each output line holds `id`, `prediction`, `reference` and timing; failed samples are written with an `error` field rather than dropped. Benchmark scorers are not included.





## Acknowledgements

Built on [Qwen2.5-VL](https://github.com/QwenLM/Qwen2.5-VL),
[V-JEPA 2](https://github.com/facebookresearch/vjepa2), [VGGT](https://github.com/facebookresearch/vggt)
and the data released with [LLaVA](https://github.com/haotian-liu/LLaVA),
[LLaVA-Video](https://huggingface.co/datasets/lmms-lab/LLaVA-Video-178K),
[ShareGPT4Video](https://huggingface.co/datasets/ShareGPT4Video/ShareGPT4Video) and
[LLaVA-3D](https://github.com/ZCMax/LLaVA-3D). Each model and dataset is subject to its own license.
