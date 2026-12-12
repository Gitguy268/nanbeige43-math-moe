#!/bin/sh
set -eu
root=${1:?Pass a working directory on a drive with at least 15 GB free}
mkdir -p "$root/base"
repo=https://huggingface.co/alfiwillianz/Nanbeige4.3-3B-Abliterated
rev=9bd929b39cb34d1a4f378387bad1b23039c56b2e
for file in config.json model-00001-of-00002.safetensors model-00002-of-00002.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json; do
    curl -fL --retry 4 -C - "$repo/resolve/$rev/$file" -o "$root/base/$file"
done
curl -fL --retry 4 https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl -o "$root/train.jsonl"
curl -fL --retry 4 https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl -o "$root/test.jsonl"
