"""Sparse residual experts between Nanbeige's second loop and vocabulary head."""
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models import nanbeige
from mlx_lm.models.switch_layers import SwitchGLU


@dataclass
class ModelArgs(nanbeige.ModelArgs):
    num_experts: int = 4
    top_k: int = 2
    expert_width: int = 128
    moe_depth: int = 2


class SparseBlock(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.k = args.top_k
        self.router = nn.Linear(args.hidden_size, args.num_experts, bias=False)
        self.experts = SwitchGLU(args.hidden_size, args.expert_width, args.num_experts)
        down = self.experts.down_proj
        down.weight = mx.zeros_like(down.weight)

    def __call__(self, x):
        rms = mx.sqrt(mx.mean(mx.square(x), axis=-1, keepdims=True) + 1e-6)
        z = x / rms
        logits = self.router(z)
        ids = mx.stop_gradient(mx.argsort(-logits, axis=-1)[..., :self.k])
        scores = mx.softmax(mx.take_along_axis(logits, ids, axis=-1), axis=-1)
        delta = (self.experts(z, ids) * scores[..., None]).sum(axis=-2)
        return x + rms * delta, logits, ids


class SparseHead(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.blocks = [SparseBlock(args) for _ in range(args.moe_depth)]

    def __call__(self, x, report=False):
        h = x.astype(mx.float32)
        routes = []
        for block in self.blocks:
            h, logits, ids = block(h)
            if report:
                routes.append((logits, ids))
        h = h.astype(x.dtype)
        return (h, routes) if report else h


class Model(nanbeige.Model):
    def __init__(self, args):
        super().__init__(args)
        self.moe = SparseHead(args)

    def __call__(self, inputs, cache=None):
        return self.lm_head(self.moe(self.model(inputs, cache)))
