"""Add a fixed vector to the residual stream after one transformer block, at every position."""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn


class Steered(nn.Module):
    """Wraps a block: output = block(x) + vec (vec is broadcast over batch and positions)."""

    def __init__(self, block, vec):
        super().__init__()
        self.block = block
        self.vec = vec

    def __call__(self, x, mask=None, cache=None):
        out = self.block(x, mask, cache)
        return out + self.vec.astype(out.dtype)


def base_block(model, layer: int):
    blk = model.model.layers[layer - 1]
    return blk.block if isinstance(blk, Steered) else blk


def set_steering(model, layer: int, vec):
    """Steer after block `layer` (1-based) with vec (array-like of shape [d]); vec=None removes it."""
    base = base_block(model, layer)
    model.model.layers[layer - 1] = base if vec is None else Steered(base, mx.array(vec, dtype=mx.float32))


def clear_all(model):
    for i, blk in enumerate(model.model.layers):
        if isinstance(blk, Steered):
            model.model.layers[i] = blk.block
