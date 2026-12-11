#!/usr/bin/env bash
# Train one stage with FSDP2 on all visible GPUs (the default for every stage).
#
#   bash scripts/train.sh configs/stage1_1.json [--resume] [--stop-after-steps N]
#   NGPUS=2 bash scripts/train.sh CONFIG                     # use the first 2 visible GPUs
#   CUDA_VISIBLE_DEVICES=4,5,6,7 bash scripts/train.sh CONFIG
#
# With one GPU it falls back to a plain single-process run. Extra arguments go to train.py.
# Set MASTER_PORT to run two jobs on one node at the same time.
set -euo pipefail
[ $# -ge 1 ] || { echo "usage: bash scripts/train.sh CONFIG [train.py args]" >&2; exit 2; }
CONFIG=$1
shift
VISIBLE=$(python -c "import torch; print(torch.cuda.device_count())")
NGPUS=${NGPUS:-$VISIBLE}
if [ "$NGPUS" -lt 1 ] || [ "$NGPUS" -gt "$VISIBLE" ]; then
    echo "NGPUS=$NGPUS but $VISIBLE GPU(s) visible" >&2
    exit 1
fi
export TOKENIZERS_PARALLELISM=${TOKENIZERS_PARALLELISM:-false}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
echo "$CONFIG on $NGPUS GPU(s)"
if [ "$NGPUS" -eq 1 ]; then
    exec python scripts/train.py --config "$CONFIG" "$@"
fi
if [ -n "${MASTER_PORT:-}" ]; then
    exec torchrun --nnodes=1 --nproc_per_node="$NGPUS" --master_port="$MASTER_PORT" \
        scripts/train.py --config "$CONFIG" "$@"
fi
exec torchrun --standalone --nproc_per_node="$NGPUS" scripts/train.py --config "$CONFIG" "$@"
