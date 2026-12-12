"""Check the self-contained export against validation metrics and cached decoding."""
import json
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import generate, load

from features import prompt


def main(root):
    mx.set_cache_limit(512 << 20)
    release = root / "release"
    metrics = json.loads((release / "metrics.json").read_text())
    best = metrics["epochs"][metrics["selected_epoch"] - 1]
    model, tok = load(str(release), trust_remote_code=True)
    data = mx.load(str(root / "valid.safetensors"))
    h, routes = model.moe(data["x"], report=True)
    total = 0
    for i in range(0, len(h), 128):
        logits = model.lm_head(h[i:i+128]).astype(mx.float32)
        total += nn.losses.cross_entropy(logits, data["y"][i:i+128], reduction="sum").item()
    assert abs(total / len(h) - best["nll"]) < 1e-4
    for (_, ids), counts in zip(routes, best["route_counts"], strict=True):
        assert min(counts) > 0 and sum(counts) == 2 * len(h)
        assert (ids[..., None] == mx.arange(4)).sum(axis=(0, 1)).tolist() == counts
    print("Reloaded validation loss and all route counts match.")
    question = "Mia has 4 bags with 7 pears each. She gives away 5 pears. How many are left?"
    ids = prompt(tok, question)
    inputs = mx.array([ids])
    full = model(inputs)[:, -1]
    cache = model.make_cache()
    model(inputs[:, :-1], cache=cache)
    step = model(inputs[:, -1:], cache=cache)[:, -1]
    assert len(cache) == 44
    assert mx.argmax(full).item() == mx.argmax(step).item()
    print("First token agrees with and without the cache.")
    answer = generate(model, tok, prompt=ids, max_tokens=160)
    assert answer.strip()
    print(question, answer, sep="\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
