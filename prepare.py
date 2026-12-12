"""Verify the source and build a frozen 4-bit MLX backbone in two shards."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import mlx.core as mx

SHA256 = {
    "model-00001-of-00002.safetensors": "59778b4d2d8184c156d0583dd3549f3fd0b7702ccccb6d48b50223489164955b",
    "model-00002-of-00002.safetensors": "e764fe8662253860b40f1528f5b1d409e1d692cebef13e58c47dcc69c9b320bf",
    "tokenizer.json": "1d858a0fc007f22af6ae18bfa1ae52d30e398aa9cd1ea06e7777176869346a3f",
    "train.jsonl": "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
}


def main(root):
    src = root / "base"
    dst = root / "q4"
    dst.mkdir(exist_ok=True)
    mx.set_cache_limit(256 << 20)
    for name, digest in SHA256.items():
        path = (root if name == "train.jsonl" else src) / name
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Checksum mismatch: {path}")
        print("Verified", name)
        if not name.endswith(".safetensors"):
            continue
        out = {}
        for key, w in mx.load(str(path)).items():
            if w.ndim == 2:
                q = mx.quantize(w, group_size=64, bits=4)
                mx.eval(q)
                for suffix, value in zip(("weight", "scales", "biases"), q):
                    out[key.removesuffix("weight") + suffix] = value
            else:
                out[key] = w
        mx.save_safetensors(str(dst / name), out, metadata={"format": "mlx"})
        del out
    cfg = json.loads((src / "config.json").read_text())
    cfg.pop("auto_map", None)
    cfg["quantization"] = dict(bits=4, group_size=64, mode="affine")
    (dst / "config.json").write_text(json.dumps(cfg, indent=2))
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        shutil.copyfile(src / name, dst / name)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
