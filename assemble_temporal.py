"""Rebuild v6 from the first-level predictions and the saved stack weights."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from assemble_anchor import load_array, standardize
from rank import KEYS, load_scores

WEIGHTS = np.array([
    .29239046013272585, .28692586596114461, .16363747740058679,
    0., .083221368180667485, .17382482832487534,
])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tabular", type=Path, required=True)
    parser.add_argument("--neural", type=Path, nargs=2, required=True)
    parser.add_argument("--plr", type=Path, required=True)
    parser.add_argument("--market", type=Path, required=True)
    parser.add_argument("--pctr-pretrain", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    original = load_scores(args.tabular)
    frame = original.sort(KEYS)
    sizes = frame.group_by("search_id", maintain_order=True).len()["len"].to_numpy()
    group = np.repeat(np.arange(len(sizes)), sizes)

    def normalized(path):
        return standardize(group, load_array(path, len(frame)))

    stage = np.column_stack((
        frame["score"].to_numpy(),
        .5 * (normalized(args.neural[0]) + normalized(args.neural[1])),
        normalized(args.plr),
        np.zeros(len(frame)),  # Distillation has zero weight here, but is used in v3.
        normalized(args.market),
        normalized(args.pctr_pretrain),
    ))
    ordered = frame.select(KEYS).with_columns(pl.Series("score", stage @ WEIGHTS))
    result = original.select(KEYS).join(ordered, on=KEYS, how="left", validate="1:1",
                                        maintain_order="left")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.write_csv(args.output)


if __name__ == "__main__":
    main()
