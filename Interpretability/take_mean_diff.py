#!/usr/bin/env python3
"""
mean_diff_vectors.py

Compute ⟨step180 – step0⟩ for each (layer, anchor) and save the result.

Usage
-----
python mean_diff_vectors.py \
    --step0 qwen3_skipkth_two_anchors_step0.pt \
    --step180 qwen3_skipkth_two_anchors_step180.pt \
    --out mean_diff_vectors.pt
"""

import argparse, torch

# ------------------------------------------------------------
def load(path: str) -> dict:
    """Load a checkpoint saved with torch.save()."""
    return torch.load(path, map_location="cpu")

def mean_difference(vec0: dict, vec1: dict) -> dict:
    """
    For each layer / anchor:
        mean_i [ vec1[i] – vec0[i] ]   (i = example index)
    Assumes both dicts share exactly the same keys & example ordering.
    """
    out = {}
    for layer, anchors0 in vec0.items():
        if layer not in vec1:
            raise KeyError(f"Layer {layer} missing in step-180 file")
        anchors1 = vec1[layer]

        out[layer] = {}
        for anchor, ex0 in anchors0.items():
            if anchor not in anchors1:
                raise KeyError(f"Anchor {anchor} missing in layer {layer} (step-180)")
            ex1 = anchors1[anchor]

            if len(ex0) != len(ex1):
                raise ValueError(f"Unequal #examples at layer {layer}, anchor {anchor}")

            # stack list[Tensor[d_model]] → Tensor[n_examples, d_model]
            diff = torch.stack([v1 - v0 for v0, v1 in zip(ex0, ex1)], dim=0)
            out[layer][anchor] = diff.mean(dim=0)        # Tensor[d_model]

    return out

# ------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--step0", required=True, help=".pt file for step 0")
    p.add_argument("--step180", required=True, help=".pt file for step 180")
    p.add_argument("--out", default="Interpretability/mean_diff_vectors.pt", help="output filename")
    return p.parse_args()

def main():
    args = parse_args()

    vec0 = load(args.step0)
    vec1 = load(args.step180)

    mean_diff = mean_difference(vec0, vec1)
    torch.save(mean_diff, args.out)
    print(f"Saved mean-difference vectors →  {args.out}")

if __name__ == "__main__":
    main()
