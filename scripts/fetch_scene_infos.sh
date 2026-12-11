#!/usr/bin/env bash
# Download LLaVA-3D's camera parameter file (embodiedscan_infos_full.json, ~290 MB, public
# Google Drive link from the LLaVA-3D README) and split it per scene into data/scene_infos.
# Usage: bash scripts/fetch_scene_infos.sh   (run on a node with internet and torch-free python)
set -euo pipefail
ID=1a-1MCFLkfoXNgn9XdlmS9Gnzplrzw7vf
OUT=data/annotations/llava3d_camera
mkdir -p "$OUT"
FILE=$OUT/embodiedscan_infos_full.json
if [ ! -s "$FILE" ]; then
    COOKIES=$(mktemp)
    PAGE=$(mktemp)
    # Drive shows a virus-scan page for large files; its form carries the confirm uuid.
    curl -sL -c "$COOKIES" "https://drive.google.com/uc?export=download&id=$ID" -o "$PAGE"
    UUID=$(grep -o 'name="uuid" value="[^"]*"' "$PAGE" | sed 's/.*value="//;s/"$//' || true)
    curl -L -b "$COOKIES" -o "$FILE.part" \
        "https://drive.usercontent.google.com/download?id=$ID&export=download&confirm=t&uuid=$UUID"
    head -c 1 "$FILE.part" | grep -q '{' || { echo "Download is not JSON; fetch it manually from the LLaVA-3D README" >&2; exit 1; }
    mv "$FILE.part" "$FILE"
    rm -f "$COOKIES" "$PAGE"
fi
python scripts/split_scene_infos.py --infos "$FILE" --output data/scene_infos
