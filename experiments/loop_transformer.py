# /// script
# requires-python = ">=3.13,<3.14"
# dependencies = ["torch==2.7.0", "coremltools==9.0", "numpy==2.2.6"]
# ///
"""Looped transformer on the ANE: one weight-shared block applied LOOPS times.

Compares a fully unrolled graph (Core ML and ane-native) against looping a single block
with ane-native, either through the host or with linked evaluation.
Layout follows Apple's ANE transformer guidance: [1, channels, 1, sequence], 1x1 convs.
"""

import subprocess
import sys

import numpy as np
import torch
from torch import nn

import harness

DIMENSION, HEADS, FFN_DIMENSION, SEQUENCE = 512, 8, 2048, 128
LOOPS = 12


class ChannelLayerNorm(nn.Module):
    """LayerNorm over the channel axis of a [1, C, 1, S] tensor."""

    def __init__(self, dimension):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, dimension, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, dimension, 1, 1))

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)
        centered = x - mean
        variance = (centered * centered).mean(dim=1, keepdim=True)
        return centered * torch.rsqrt(variance + 1e-5) * self.weight + self.bias


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention_norm = ChannelLayerNorm(DIMENSION)
        self.query = nn.Conv2d(DIMENSION, DIMENSION, 1)
        self.key = nn.Conv2d(DIMENSION, DIMENSION, 1)
        self.value = nn.Conv2d(DIMENSION, DIMENSION, 1)
        self.projection = nn.Conv2d(DIMENSION, DIMENSION, 1)
        self.ffn_norm = ChannelLayerNorm(DIMENSION)
        self.expand = nn.Conv2d(DIMENSION, FFN_DIMENSION, 1)
        self.contract = nn.Conv2d(FFN_DIMENSION, DIMENSION, 1)

    def attention(self, x):
        head_dimension = DIMENSION // HEADS
        # [1, C, 1, S] -> [heads, head_dimension, S]
        query = self.query(x).view(HEADS, head_dimension, SEQUENCE)
        key = self.key(x).view(HEADS, head_dimension, SEQUENCE)
        value = self.value(x).view(HEADS, head_dimension, SEQUENCE)
        scores = torch.matmul(query.transpose(1, 2), key) * head_dimension ** -0.5
        weights = torch.softmax(scores, dim=-1)  # [heads, S, S]
        mixed = torch.matmul(value, weights.transpose(1, 2))  # [heads, head_dimension, S]
        return self.projection(mixed.reshape(1, DIMENSION, 1, SEQUENCE))

    def forward(self, x):
        x = x + self.attention(self.attention_norm(x))
        return x + self.contract(torch.nn.functional.gelu(self.expand(self.ffn_norm(x))))


class Unrolled(nn.Module):
    def __init__(self, block, loops):
        super().__init__()
        self.block, self.loops = block, loops

    def forward(self, x):
        for _ in range(self.loops):
            x = self.block(x)
        return x


class Renamed(nn.Module):
    """Same block; a distinct wrapper so the converted ports get different names."""

    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, y):
        return self.block(y)


def main():
    torch.manual_seed(0)
    block = Block().eval()
    # Scale residual branches down so 12 loops stay in a sane FP16 range.
    with torch.no_grad():
        block.projection.weight.mul_(0.2)
        block.contract.weight.mul_(0.2)
    x = torch.randn(1, DIMENSION, 1, SEQUENCE)

    harness.compare(f"loop_unrolled_{LOOPS}", Unrolled(block, LOOPS), {"x": x}, ["out"])
    harness.compare("loop_block", block, {"x": x}, ["out"])

    # Loop a single block on ane-native: host round trip vs linked evaluation.
    package_a = harness.convert("loop_block", block, {"x": x}, ["out"])
    package_b = harness.convert("loop_block_b", Renamed(block), {"y": x}, ["out_b"])
    io_directory = package_a.with_suffix(".io")
    io_directory.mkdir(exist_ok=True)
    x.numpy().astype(np.float32).tofile(io_directory / "in_x.f32")
    with torch.inference_mode():
        reference = Unrolled(block, LOOPS)(x).numpy()
    print()
    for loops in (1, 4, LOOPS, 24):
        completed = subprocess.run(
            [str(harness.EXPERIMENTS / "build" / "ane_loop"),
             str(harness.compiled_directory(package_a)), str(harness.compiled_directory(package_b)),
             str(io_directory), str(loops)], capture_output=True, text=True)
        if completed.returncode != 0:
            sys.exit(completed.stderr)
        print(completed.stdout.strip())
    # The last timing run used 24 loops; rerun at LOOPS to check accuracy.
    subprocess.run([str(harness.EXPERIMENTS / "build" / "ane_loop"),
                    str(harness.compiled_directory(package_a)),
                    str(harness.compiled_directory(package_b)), str(io_directory), str(LOOPS), "3"],
                   check=True, capture_output=True)
    for mode in ("host", "linked"):
        output = np.fromfile(io_directory / f"out_{mode}.f32", dtype=np.float32)
        print(f"{mode:6s} loops={LOOPS} cosine vs fp32 {harness.cosine(output, reference):.5f}")


if __name__ == "__main__":
    main()
