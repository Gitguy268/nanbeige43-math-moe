"""Small GPU self-check without any downloaded weights."""
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn

from moe import SparseHead


def test_sparse_head():
    mx.random.seed(0)
    args = SimpleNamespace(hidden_size=64, num_experts=4, top_k=2,
                           expert_width=32, moe_depth=2)
    head = SparseHead(args)
    x = mx.random.normal((2, 48, 64))
    assert mx.array_equal(head(x), x).item()
    _, grads = nn.value_and_grad(head, lambda h: mx.mean(h(x) ** 2))(head)
    for i, block in enumerate(head.blocks):
        grad = grads["blocks"][i]["experts"]["down_proj"]["weight"]
        assert (mx.abs(grad).sum(axis=(1, 2)) > 0).all().item()
        block.experts.down_proj.weight = -100 * grad
    y, routes = head(x, report=True)
    for logits, ids in routes:
        assert ids.shape == (2, 48, 2)
        assert (ids[..., 0] != ids[..., 1]).all().item()
        assert mx.array_equal(ids[..., 0], mx.argmax(logits, axis=-1)).item()
    assert not mx.array_equal(y, x).item()
    assert mx.allclose(y[:, -1:], head(x[:, -1:]), atol=1e-5).item()
    _, grads = nn.value_and_grad(head, lambda h: mx.mean(h(x) ** 2))(head)
    for block in grads["blocks"]:
        assert mx.abs(block["router"]["weight"]).sum().item() > 0


if __name__ == "__main__":
    test_sparse_head()
    print("Sparse routing, per-expert gradients, router gradients and decode parity passed.")
