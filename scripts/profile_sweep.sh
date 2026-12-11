#!/usr/bin/env bash
# Run profile_7b.py configurations, one process each, on one allocated GPU.
# Usage: bash scripts/profile_sweep.sh MODEL_DIR [OUTPUT_DIR]
# Existing reports are skipped; OOM/errors are logged and the sweep continues.
set -u
MODEL=${1:?usage: profile_sweep.sh MODEL_DIR [OUTPUT_DIR]}
OUT=${2:-outputs/profile}
mkdir -p "$OUT"

run() {
    local name=$1
    shift
    if [ -e "$OUT/$name.json" ]; then
        echo "skip $name"
        return
    fi
    echo "=== $name"
    python scripts/profile_7b.py --model "$MODEL" --output "$OUT/$name.json" "$@" \
        > "$OUT/$name.log" 2>&1 || echo "FAILED $name (see $OUT/$name.log)"
}

# Forward only: activation scale of long inputs.
run fwd-moe-video32   --mode moe --input video --frames 32
run fwd-moe-views32   --mode moe --input views --frames 32 --geometry

# Stage 1-1 (projector, 3D multi-view).
run s1_1-views32-gc   --stage stage1_1 --input views --frames 32 --geometry --gradient-checkpointing
# Stage 1-2 (7 FFN layers), per modality.
run s1_2-image        --stage stage1_2 --input image
run s1_2-video32      --stage stage1_2 --input video --frames 32
run s1_2-video32-gc   --stage stage1_2 --input video --frames 32 --gradient-checkpointing
run s1_2-views32-gc   --stage stage1_2 --input views --frames 32 --geometry --gradient-checkpointing
# Stage 2-1 router-only phase and Stage 2-2 (all experts trainable).
run s2_1r-views32-gc  --stage stage2_1 --router-only --input views --frames 32 --geometry --gradient-checkpointing
run s2_2-image        --stage stage2_2 --input image
run s2_2-video32      --stage stage2_2 --input video --frames 32
run s2_2-video32-gc   --stage stage2_2 --input video --frames 32 --gradient-checkpointing
run s2_2-views32-gc   --stage stage2_2 --input views --frames 32 --geometry --gradient-checkpointing
# Frame scaling and pure long text.
run s2_2-video8-gc    --stage stage2_2 --input video --frames 8 --gradient-checkpointing
run s2_2-video16-gc   --stage stage2_2 --input video --frames 16 --gradient-checkpointing
run s2_2-text8k-gc    --stage stage2_2 --input image --extra-text-tokens 8000 --gradient-checkpointing

python - "$OUT" <<'EOF'
import json, sys
from pathlib import Path
rows = []
for path in sorted(Path(sys.argv[1]).glob("*.json")):
    r = json.loads(path.read_text())
    rows.append((path.stem, r["status"], r["input_tokens"], r["trainable_parameters"]/1e9,
                 r.get("forward_peak_gib", float("nan")), r.get("backward_peak_gib", float("nan")),
                 r["peak_reserved_gib"], r["projected_fp32_adam_states_gib"]))
print(f"{'run':20} {'status':6} {'tokens':>7} {'train_B':>8} {'fwd_GiB':>8} {'bwd_GiB':>8} {'resv_GiB':>8} {'+adam32':>8}")
for row in rows:
    print(f"{row[0]:20} {row[1]:6} {row[2]:7d} {row[3]:8.2f} {row[4]:8.1f} {row[5]:8.1f} {row[6]:8.1f} {row[7]:8.1f}")
EOF
