"""Prepare local benchmark fixtures from real pooled FP32 features and EventGeM weights."""
import argparse
from pathlib import Path
import sys

import numpy as np


def quantize_rows(values, bits):
    limit = (1 << (bits - 1)) - 1
    scale = np.max(np.abs(values), axis=1, keepdims=True) / np.float32(limit)
    scale[scale == 0] = 1
    return np.rint(values / scale).clip(-limit, limit).astype(np.int8), scale


def pack(values, bits):
    unsigned = values.view(np.uint8)
    if bits == 8:
        return np.ascontiguousarray(unsigned)
    return (unsigned[:, 0::2] & 15) | (unsigned[:, 1::2] << 4)


def lane_products(inputs, weights, bits):
    # One 32-byte operand contains eight interleaved INT32 accumulator lanes.
    # Binary32 matmul gives exact integers under this per-lane absolute bound.
    elements = 256 // bits
    width = inputs.shape[1]
    pad = -width % elements
    assert ((width + pad) // 8) * ((1 << (bits - 1)) - 1) ** 2 < 2**24
    xs = np.pad(inputs, ((0, 0), (0, pad))).reshape(len(inputs), -1, 8, elements // 8)
    ws = np.pad(weights, ((0, 0), (0, pad))).reshape(len(weights), -1, 8, elements // 8)
    lanes = np.empty((len(xs), len(ws), 8), dtype=np.int32)
    for lane in range(8):
        left = np.ascontiguousarray(xs[:, :, lane, :], dtype=np.float32).reshape(len(xs), -1)
        right = np.ascontiguousarray(ws[:, :, lane, :], dtype=np.float32).reshape(len(ws), -1)
        lanes[:, :, lane] = (left @ right.T).astype(np.int32)
    return lanes


def reductions(values):
    # Mirror the AArch64 four-lane accumulation and the native CUDA warp tree.
    square = np.square(values)
    cpu = np.zeros((len(values), 4), np.float32)
    for col in range(0, 2048, 4):
        cpu += square[:, col:col+4]
    cpu_norm = np.sqrt((cpu[:, 0] + cpu[:, 1]) + (cpu[:, 2] + cpu[:, 3]))
    if (cpu_norm == 0).any() or not np.isfinite(cpu_norm).all():
        raise ValueError("Projection produced an invalid descriptor norm")

    gpu = np.zeros((len(values), 256), np.float32)
    for col in range(0, 2048, 256):
        gpu += square[:, col:col+256]
    warps = gpu.reshape(-1, 8, 32)
    for step in (16, 8, 4, 2, 1):
        warps[:, :, :step] += warps[:, :, step:2*step]
    totals = warps[:, :, 0].copy()
    for step in (4, 2, 1):
        totals[:, :step] += totals[:, step:2*step]
    gpu_norm = np.maximum(np.sqrt(totals[:, 0]), np.float32(1e-12))
    return values / cpu_norm[:, None], values / gpu_norm[:, None]


def prepare(inputs, weights, bits):
    data = {}
    current = inputs
    for layer, checkpoint_index in enumerate((0, 3), start=1):
        linear = f"mlp.{checkpoint_index}"
        weight, bias = (weights[f"{linear}.{key}"] for key in ("weight", "bias"))
        if weight.shape != ((1638, 2048) if layer == 1 else (2048, 1638)):
            raise ValueError(f"Unexpected weight shape for {linear}: {weight.shape}")
        if bias.shape != (len(weight),) or not np.isfinite(weight).all() or not np.isfinite(bias).all():
            raise ValueError(f"Invalid parameters for {linear}")
        qw, sw = quantize_rows(weight, bits)
        xq, sx = quantize_rows(current, bits)
        lanes = lane_products(xq, qw, bits)
        sums = lanes.sum(axis=2, dtype=np.int32)
        linear_out = sums.astype(np.float32) * (sx * sw.T) + bias
        # The native GPU kernels use zero tails out to a multiple of 128 columns.
        padded = np.pad(qw, ((0, 0), (0, -qw.shape[1] % 128)))
        data[f"weight{layer}"] = pack(padded, bits)
        data[f"weight_scale{layer}"] = sw.ravel()
        if layer == 1:
            current = np.maximum(linear_out, np.float32(0))
            data["request"] = pack(xq, bits)
            data["input_scale"] = sx.ravel()
        else:
            data["lanes"] = lanes
            data["return_words"] = np.column_stack((sums.view(np.uint32), sx.view(np.uint32)))
            data["cpu_descriptor"], data["gpu_descriptor"] = reductions(inputs + linear_out)
    return {f"int{bits}_{k}": v for k, v in data.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pooled", type=Path, required=True, help="NPZ with ids and pooled [N,2048] FP32 inputs")
    p.add_argument("--checkpoint", type=Path, required=True, help="Upstream eventgem.pt")
    p.add_argument("--output", type=Path, required=True, help="New fixture NPZ file")
    args = p.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    from check_global_scores import load_head
    weights = load_head(args.checkpoint)
    with np.load(args.pooled, allow_pickle=False) as features:
        ids, x = features["ids"], np.ascontiguousarray(features["pooled"])
    if ids.ndim != 1 or ids.dtype.kind != "U" or len(set(ids)) != len(ids) or len(ids) == 0:
        raise ValueError("ids must be a nonempty vector of unique Unicode strings")
    if x.shape != (len(ids), 2048) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("pooled must be finite float32 with shape [N,2048]")
    data = dict(ids=ids, pooled=x, bias1=weights["mlp.0.bias"], bias2=weights["mlp.3.bias"])
    for bits in (8, 4):
        data.update(prepare(x, weights, bits))
    with args.output.open("xb") as f:
        np.savez(f, **data)
    print(f"Prepared {len(ids)} inputs at both precisions.")


if __name__ == "__main__":
    main()
