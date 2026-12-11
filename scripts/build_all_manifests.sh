#!/usr/bin/env bash
# Build every stage manifest with the counts used by configs/*.json.
# Paper (Appendix Table 6) totals: Stage 1-1 40K, Stage 1-2 45K, Stage 2-1 50K, Stage 2-2 40K.
# Splits inside a stage are implementation choices (the paper gives no ratios):
#   Stage 1-2: 15K image + 15K video + 15K 3D
#   Stage 2-1: 25K ShareGPT4Video keyframe/clip pairs + 12.5K Scan2Cap + 12.5K 3RScan single-view/all-view pairs
#              (Scan2Cap prompts always reference a box: written as text coordinates)
# 3D sources: ScanNet + 3RScan scenes of LLaVA-3D (Matterport3D reader not implemented).
#   Stage 2-2: 20K CSQA (placeholder) + 7K LLaVA-665K + 7K LLaVA-Video + 6K LLaVA-3D replay
# Usage: bash scripts/build_all_manifests.sh [image|video|3d|stage2|all]
# Annotations are downloaded to data/annotations; media caches go to $POLYV_CACHE.
# 3D manifests only need annotations; training on them needs local ScanNet scenes.
set -euo pipefail
WHAT=${1:-all}
M=data/manifests
CACHE=${POLYV_CACHE:-data/cache/media}
mkdir -p "$M"
build() {  # build NAME ARGS...; skips manifests that already exist
    local name=$1
    shift
    if [ -e "$M/$name.jsonl" ]; then echo "skip $name"; return; fi
    python scripts/build_manifest.py --cache-dir "$CACHE" --output "$M/$name.jsonl" "$@"
}
case $WHAT in image|all)
    build s1_2_image --source llava_pretrain --num 15000 --seed 12 ;;
esac
case $WHAT in video|all)
    build s1_2_video --source llava_video --num 15000 --seed 12 ;;
esac
case $WHAT in 3d|all)
    build s1_1_3d --source llava3d --prefixes scannet 3rscan --num 40000 --seed 11
    build s1_2_3d --source llava3d --prefixes scannet 3rscan --num 15000 --seed 12 ;;
esac
case $WHAT in stage2|all)
    build s2_1_sharegpt4video --source sharegpt4video --num 25000 --seed 21
    build s2_1_scan2cap --source llava3d --datasets scan2cap --boxes text --student single_view --num 12500 --seed 21
    build s2_1_3rscan --source llava3d --prefixes 3rscan --student single_view --num 12500 --seed 21
    build s2_2_665k --source llava_665k --num 7000 --seed 22
    build s2_2_video --source llava_video --num 7000 --seed 22 --folders 30_60_s_academic_v0_1 30_60_s_youtube_v0_1
    build s2_2_3d --source llava3d --prefixes scannet 3rscan --num 6000 --seed 22
    echo "CSQA: build s2_2_csqa with --source csqa --input <manifest-format JSONL> once generated" ;;
esac
