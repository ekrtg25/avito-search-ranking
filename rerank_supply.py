"""Reorder a v9 score table using listing age, normalized title and price."""
import argparse
from pathlib import Path

import numpy as np
import polars as pl


KEYS = ["search_id", "item_id"]
HISTORY = ["user_item_views_7d", "user_logcat_views_7d", "user_logcat_hours_since_view"]


def history_bonus(frame, scores):
    group = frame["search_id"].rle_id().to_numpy().astype(np.int64)
    viewed = frame["user_item_views_7d"].fill_null(0).to_numpy() > 0
    counts = frame["user_logcat_views_7d"].fill_null(0).to_numpy()
    gap = frame["user_logcat_hours_since_view"].fill_null(0).to_numpy()
    age = frame["item_age_days"].to_numpy() * 24.
    mass = np.exp(.6 * scores)
    probability = mass / np.bincount(group, mass)[group]
    viewed_share = np.bincount(group, viewed * probability)[group]
    dominance = viewed * probability / (.01 + viewed_share)
    # Test view counts are frozen at the start of day 8.
    frozen_hours = 24. * np.maximum(frame["day"].to_numpy().astype(np.int64) - 8, 0)
    novelty = (age < gap - frozen_hours) * np.log1p(counts) / np.log(31.)
    return .25 * dominance + .10 * novelty


def rerank(frame):
    """The input is sorted lexicographically by (search_id, item_id)."""
    scores = frame["score"].to_numpy()
    scores = scores + history_bonus(frame, scores)
    if not np.isfinite(scores).all():
        raise ValueError("Invalid history adjustment")
    sizes = frame.group_by("search_id", maintain_order=True).len()["len"].to_numpy().astype(np.int64)
    starts = np.r_[0, sizes.cumsum()[:-1]]
    title = (pl.col("title").fill_null("").str.to_lowercase().str.replace_all("ё", "е")
             .str.replace_all(r"\[скрыто\]", " ").str.replace_all(r"[^\p{L}\p{N}]+", " ")
             .str.strip_chars())
    labels = frame.select(title).to_series()
    names = labels.hash().to_numpy()
    valid = labels.ne("").to_numpy()
    price = np.log1p(frame["price"].to_numpy().astype(np.float64))
    age = frame["item_age_days"].to_numpy().astype(np.float64) * 86400.
    result = np.empty(len(frame), dtype=np.int64)

    for size in np.unique(sizes):
        groups = starts[sizes == size]
        for offset in range(0, len(groups), 256):
            rows = groups[offset:offset+256, None] + np.arange(size)
            order = np.argsort(-scores[rows], axis=1, kind="stable")
            rows = np.take_along_axis(rows, order, axis=1)
            seconds = age[rows]
            batch = np.abs(seconds[:, :, None] - seconds[:, None, :]) < 120.
            together = batch & ~np.eye(size, dtype=bool)
            adjusted = scores[rows] - .20 * together.any(axis=2)
            indexes = np.argsort(-adjusted, axis=1, kind="stable")
            ordered = np.take_along_axis(rows, indexes, axis=1)
            result[ordered] = -10 - np.arange(size)[None, :]
            shortlist = ordered[:, :24]
            initial = np.take_along_axis(adjusted, indexes[:, :24], axis=1)
            values = price[shortlist]
            gap = np.abs(values[:, :, None] - values[:, None, :])
            comparable = (gap < .20) | (values[:, :, None] * values[:, None, :] == 0.)
            titles = names[shortlist]
            matches = (titles[:, :, None] == titles[:, None, :]) & valid[shortlist, None]
            published = age[shortlist]
            separate = np.abs(published[:, :, None] - published[:, None, :]) >= 120.
            peers = matches & comparable & separate
            count = np.zeros_like(initial)
            selected = np.zeros_like(initial, dtype=bool)
            ids = np.arange(len(rows))
            for rank in range(min(10, size)):
                updated = np.where(selected, -np.inf, initial + .10 * np.minimum(count, 2))
                choice = np.argmax(updated, axis=1)
                result[shortlist[ids, choice]] = -rank
                selected[ids, choice] = True
                count += peers[ids, choice]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() in (args.anchor.resolve(), args.test.resolve()):
        raise ValueError("Choose a separate output file")
    types = dict.fromkeys(KEYS, pl.String)
    features = ["title", "price", "item_age_days", "day", *HISTORY]
    test = pl.read_csv(args.test, columns=KEYS + features,
                       schema_overrides={**types, **dict.fromkeys(["price", "item_age_days", *HISTORY], pl.Float32)})
    original = pl.read_csv(args.anchor, schema_overrides={**types, "score": pl.Float64})
    frame = (original.with_row_index("row").join(test, on=KEYS, how="inner", validate="1:1")
             .sort(KEYS))
    if len(frame) != len(test) or len(frame) != len(original):
        raise ValueError("Candidate pairs differ")
    if not frame["score"].is_finite().fill_null(False).all():
        raise ValueError("Missing or non-finite score")
    ranked = frame.with_columns(pl.Series("score", rerank(frame))).sort("row").select(*KEYS, "score")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    ranked.write_csv(args.output)
    print(f"Ranked {len(ranked):,} candidates in {ranked['search_id'].n_unique():,} searches")


if __name__ == "__main__":
    main()
