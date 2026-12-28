#!/usr/bin/env bash
set -euo pipefail
dir="${HOME}/.cache/farm_bot_v2"
mkdir -p "$dir"
model="$dir/model_quantized.onnx"
url="https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_quantized.onnx"
sha="fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d"
if [ -f "$model" ] && printf '%s  %s\n' "$sha" "$model" | sha256sum -c --status; then
    printf 'Model already verified: %s\n' "$model"
    exit 0
fi
tmp="$(mktemp "$dir/model.XXXXXX")"
trap 'rm -f "$tmp"' EXIT
curl --fail --location --retry 3 --output "$tmp" "$url"
printf '%s  %s\n' "$sha" "$tmp" | sha256sum -c
mv "$tmp" "$model"
printf 'Model ready: %s\n' "$model"
