"""Fit only the sparse head to cached answer states and export a full MLX model."""
import json
import math
import shutil
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm.utils import load_model

from moe import ModelArgs, SparseHead

BATCH = 128
EPOCHS = 3


def export(root, head, cfg, metrics):
    dest = root / "release"
    dest.mkdir(exist_ok=True)
    src = root / "q4"
    cfg.update(model_file="moe.py", architectures=["NanbeigeSparseForCausalLM"],
               num_experts=4, top_k=2, expert_width=128, moe_depth=2)
    (dest / "config.json").write_text(json.dumps(cfg, indent=2))
    (dest / "metrics.json").write_text(json.dumps(metrics, indent=2))
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        shutil.copyfile(src / name, dest / name)
    shutil.copyfile(Path(__file__).with_name("moe.py"), dest / "moe.py")
    weights = dict(tree_flatten({"moe": head.parameters()}))
    index, size = {}, 0
    for i in range(1, 4):
        name = f"model-{i:05d}-of-00003.safetensors"
        path = dest / name
        if i < 3:
            shutil.copyfile(src / f"model-{i:05d}-of-00002.safetensors", path)
        else:
            mx.save_safetensors(str(path), weights, metadata={"format": "mlx"})
        with path.open("rb") as f:
            header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        header.pop("__metadata__", None)
        for key, desc in header.items():
            assert key not in index
            index[key] = name
            start, end = desc["data_offsets"]
            size += end - start
    (dest / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": size}, "weight_map": index}, indent=2))


def main(root):
    mx.set_cache_limit(512 << 20)
    model, cfg = load_model(root / "q4", lazy=True)
    project = model.lm_head
    del model
    train, valid = [mx.load(str(root / f"{s}.safetensors")) for s in ("train", "valid")]
    mx.random.seed(43)
    args = ModelArgs.from_dict(cfg)
    head = SparseHead(args)
    optimizer = optim.AdamW(learning_rate=0.0003, weight_decay=0.01)

    def loss_fn(head, x, y):
        h, routes = head(x, report=True)
        loss = nn.losses.cross_entropy(project(h).astype(mx.float32), y, reduction="mean")
        for logits, ids in routes:
            freq = (ids[..., None] == mx.arange(args.num_experts)).mean(axis=(0, 1))
            prob = mx.softmax(logits, axis=-1).mean(axis=0)
            loss += 0.25 * args.num_experts * mx.sum(prob * freq)
        return loss

    def evaluate(use_head):
        n = len(valid["y"])
        ce, matches = 0, 0
        counts = mx.zeros((args.moe_depth, args.num_experts), dtype=mx.int32)
        for i in range(0, n, BATCH):
            x, y = (valid[k][i:i+BATCH] for k in ("x", "y"))
            if use_head:
                x, routes = head(x, report=True)
                for j, (_, ids) in enumerate(routes):
                    counts[j] += (ids[..., None] == mx.arange(args.num_experts)).sum(axis=(0, 1))
            logits = project(x).astype(mx.float32)
            ce += nn.losses.cross_entropy(logits, y, reduction="sum").item()
            matches += (mx.argmax(logits, axis=-1) == y).sum().item()
        result = dict(nll=ce/n, token_accuracy=matches/n)
        if use_head:
            result["route_counts"] = counts.tolist()
        return result

    grad_fn = nn.value_and_grad(head, loss_fn)
    n = len(train["y"])
    metrics = dict(train_tokens=n, validation_tokens=len(valid["y"]),
                   trainable_parameters=sum(v.size for _, v in tree_flatten(head.parameters())),
                   baseline=evaluate(False), epochs=[])
    print(metrics)
    best = math.inf
    for epoch in range(1, EPOCHS + 1):
        order = mx.random.permutation(n)
        total = 0
        for i in range(0, n, BATCH):
            idx = order[i:i+BATCH]
            loss, grad = grad_fn(head, train["x"][idx], train["y"][idx])
            grad, _ = optim.clip_grad_norm(grad, 1.0)
            optimizer.update(head, grad)
            mx.eval(head.parameters(), optimizer.state, loss)
            total += loss.item() * len(idx)
            if i % (BATCH * 32) == 0:
                print("epoch", epoch, "step", i // BATCH, "loss", loss.item())
        if not math.isfinite(total):
            raise ValueError("Non-finite training loss")
        scores = evaluate(True)
        print("validation", epoch, scores)
        metrics["epochs"].append(dict(epoch=epoch, train_objective=total/n, **scores))
        if scores["nll"] < best:
            best = scores["nll"]
            metrics["selected_epoch"] = epoch
            head.save_weights(str(root / "best.safetensors"))
    head.load_weights(str(root / "best.safetensors"))
    assert evaluate(True)["nll"] == best
    export(root, head, cfg, metrics)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
