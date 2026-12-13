"""Rebuild v8 from v6, the pairwise correction and four model snapshots."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from rank import KEYS, load_scores


def load_array(path, length):
    values = np.load(path, allow_pickle=False)
    if values.shape != (length,) or not np.isfinite(values).all():
        raise ValueError(f"{path}: expected {length:,} finite scores in key order")
    return values


def standardize(group, scores):
    count = np.bincount(group)
    mean = np.bincount(group, weights=scores) / count
    centered = scores - mean[group]
    spread = np.sqrt(np.bincount(group, weights=centered ** 2) / count)
    return centered / np.maximum(spread[group], 1e-8)


def assemble(base, snapshots, pair):
    ordered = base.sort(KEYS)
    sizes = ordered.group_by("search_id", maintain_order=True).len()["len"].to_numpy()
    group = np.repeat(np.arange(len(sizes)), sizes)
    score = ordered["score"].to_numpy().copy()
    for snapshot in snapshots:
        score += .0625 * (standardize(group, snapshot) - ordered["score"].to_numpy())
    score += 2. * pair
    predicted = ordered.select(KEYS).with_columns(pl.Series("score", score))
    return base.select(KEYS).join(predicted, on=KEYS, how="left", validate="1:1",
                                  maintain_order="left")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="v6 score CSV")
    parser.add_argument("--snapshots", type=Path, nargs=4, required=True)
    parser.add_argument("--pair-delta", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base = load_scores(args.base)
    snapshots = [load_array(path, len(base)) for path in args.snapshots]
    pair = load_array(args.pair_delta, len(base))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    assemble(base, snapshots, pair).write_csv(args.output)


if __name__ == "__main__":
    main()
