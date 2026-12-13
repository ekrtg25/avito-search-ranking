"""Evaluate one score per candidate against the Bootcamp NDCG@10 rule."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from rank import KEYS, STRING_KEYS, load_scores


def evaluate(candidates, scores):
    frame = candidates.join(scores, on=KEYS, how="left", validate="1:1", maintain_order="left")
    if len(frame) != len(scores) or frame["score"].null_count():
        raise ValueError("The score table and candidate labels must have the same keys")
    if frame["target"].null_count() or not frame["target"].is_in([0, 1, 3]).all():
        raise ValueError("Targets must be 0, 1 or 3")
    ordered = frame.sort(KEYS)
    sizes = ordered.group_by("search_id", maintain_order=True).len()["len"].to_numpy().astype(np.int64)
    labels = ordered["target"].to_numpy().astype(np.float64)
    values = ordered["score"].to_numpy()
    group = np.repeat(np.arange(len(sizes)), sizes)
    offsets = np.r_[0, sizes.cumsum()[:-1]]
    position = np.arange(len(ordered)) - offsets[group]
    top = position < 10
    discount = 1. / np.log2(position[top] + 2)

    def dcg(rank):
        return np.bincount(group[top], weights=labels[rank[top]] * discount, minlength=len(sizes))

    best = dcg(np.lexsort((-labels, group)))
    eligible = best > 0
    observed = dcg(np.lexsort((-values, group)))
    if not np.any(eligible):
        raise ValueError("No searches with an opening or a contact")
    return observed[eligible] / best[eligible]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    args = parser.parse_args()
    candidates = pl.read_csv(args.labels, columns=KEYS + ["target"], schema_overrides=STRING_KEYS)
    ndcg = evaluate(candidates, load_scores(args.scores))
    print(f"NDCG@10 = {ndcg.mean():.8f} on {len(ndcg):,} searches")


if __name__ == "__main__":
    main()
