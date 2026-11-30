"""Check NumPy post-head retrieval against the pinned EventGeM output for 10 refs and 1 query."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


HEAD_SHA256 = "788ee5cf066bc810a2e89b67e1d5955b8abddf205d6707df48db89dde50f742b"
ATOL = 1e-5


def load_head(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != HEAD_SHA256:
        raise ValueError("EventGeM checkpoint differs from the pinned release")
    allowed = [np._core.multiarray._reconstruct, np.ndarray, np.dtype,
               type(np.dtype("float32")), type(np.dtype("float64"))]
    with torch.serialization.safe_globals(allowed):
        weights = torch.load(path, map_location="cpu", weights_only=True)["head"]
    return {k: v.numpy() for k, v in weights.items()}


def final_vectors(pooled, head):
    hidden = np.maximum(pooled @ head["mlp.0.weight"].T + head["mlp.0.bias"], 0)
    residual = hidden @ head["mlp.3.weight"].T + head["mlp.3.bias"]
    vectors = pooled + residual
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("Invalid final descriptor")
    return vectors / norms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-features", type=Path, required=True)
    parser.add_argument("--query-features", type=Path, required=True)
    parser.add_argument("--distance", type=Path, required=True)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pooled = [torch.load(path, map_location="cpu", weights_only=True).numpy()
              for path in (args.reference_features, args.query_features)]
    refs, query = pooled
    distances = np.load(args.distance, allow_pickle=False)
    if refs.shape != (10, 2048) or query.shape != (1, 2048) or distances.shape != (10, 1):
        raise ValueError(f"Unexpected shapes: {refs.shape}, {query.shape}, {distances.shape}")
    for array in [refs, query, distances]:
        if array.dtype != np.float32 or not np.isfinite(array).all():
            raise ValueError("Expected finite FP32 inputs")
    head = load_head(args.head)
    final_refs, final_query = [final_vectors(x, head) for x in pooled]
    scores = (final_refs @ final_query.T)[:, 0]
    target = 1.0 - distances[:, 0]
    pre_scores = (refs @ query.T)[:, 0]
    order = np.argsort(-scores, kind="stable")
    oracle_order = np.argsort(distances[:, 0], kind="stable")
    worst = float(np.max(np.abs(scores - target)))
    pre_error = float(np.max(np.abs(pre_scores - target)))
    separated_winner = float(target[oracle_order[0]] - target[oracle_order[1]]) > 2 * ATOL
    passed = bool(worst <= ATOL and np.array_equal(order, oracle_order)
                  and separated_winner and pre_error > ATOL
                  and np.argmax(distances[:, 0]) != oracle_order[0])
    result = dict(passed=passed, atol=ATOL, rtol=0, reference_rows=10, dimension=2048,
                  max_abs_score_error=worst, pre_head_max_abs_score_error=pre_error,
                  ours_descending=order.tolist(), upstream_ascending=oracle_order.tolist(),
                  pre_head_descending=np.argsort(-pre_scores, kind="stable").tolist(),
                  wrong_distance_argmax=int(np.argmax(distances[:, 0])),
                  unambiguous_winner=separated_winner,
                  per_reference=[dict(row=i, ours_similarity=float(scores[i]),
                                      upstream_distance=float(distances[i, 0]),
                                      upstream_similarity=float(target[i]),
                                      pre_head_similarity=float(pre_scores[i]))
                                 for i in range(len(refs))])
    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / "reference_post_head.npy", final_refs)
    np.save(args.output / "query_post_head.npy", final_query)
    (args.output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k:v for k,v in result.items() if k != "per_reference"},indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
