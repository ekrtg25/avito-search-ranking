"""Fit the CatBoost preference model and export its v8 correction."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl
from catboost import CatBoostClassifier
from scipy.special import expit

from assemble_anchor import standardize
from rank import KEYS, load_scores, shortlist

ITEM = (
    "lctr", "pctr_rank", "lp", "la", "stem_cover", "char3_q", "num_cover", "local_n", "viewed_item",
    "user_item_views_7d", "user_logcat_view_share_7d", "price_vs_user_logcat_median_7d",
    "market_matched_lp_difference", "market_lex_ctr_difference", "market_title_head_count",
    "intent_query_coverage", "intent_front_match", "intent_title_parts", "intent_title_cover",
    "intent_conflict_winter", "intent_conflict_woman",
)
CONTEXT = ("n", "q_words", "pctr_mean", "ctr_std", "viewed_item_mean", "stem_cover_mean", "category")


def load_features(path, anchor, training):
    frame = pl.read_parquet(path).sort(KEYS)
    if training:
        frame = frame.filter(pl.col("target").max().over("search_id") > 0)
    scores = load_scores(anchor)
    frame = frame.join(scores, on=KEYS, how="left", validate="1:1", maintain_order="left")
    if frame["score"].null_count() or len(frame) != len(scores):
        raise ValueError(f"{path}: candidate keys do not match {anchor}")
    if training:
        sizes = frame.group_by("search_id", maintain_order=True).len()["len"].to_numpy()
        group = np.repeat(np.arange(len(sizes)), sizes)
        frame = frame.with_columns(pl.Series("score", standardize(group, frame["score"].to_numpy())))
    rows, index, mask = shortlist(frame, 17)
    item = frame.select(pl.col(ITEM).cast(pl.Float32)).to_numpy(order="c")
    context = frame.select(pl.col(CONTEXT).cast(pl.Float32)).to_numpy(order="c")
    return frame, rows[index], mask, (item, context, frame["location_id"].to_numpy(),
                                     frame["score"].to_numpy().astype(np.float32))


def compare(features, a, b, pos_a, pos_b):
    item, context, location, prior = features
    left, right = item[a], item[b]
    same = (location[a] == location[b]).astype(np.float32)
    extras = np.column_stack((prior[a] - prior[b], (prior[a] + prior[b]) * .5, pos_a, pos_b, same))
    return np.ascontiguousarray(
        np.column_stack((left - right, (left + right) * .5, extras, context[a])), dtype=np.float32,
    )


def pairs(rows, mask, target):
    rng = np.random.default_rng(740)
    a, b, pa, pb, gain = [], [], [], [], []
    for slate, exists in zip(rows, mask, strict=True):
        slate = slate[exists]
        labels = target[slate]
        for i in np.flatnonzero(labels > 0):
            worse = np.flatnonzero(labels < labels[i])
            if len(worse) > 10:
                weights = (1 + worse) ** -.45
                worse = rng.choice(worse, size=10, replace=False, p=weights / weights.sum())
            a.extend(np.repeat(slate[i], len(worse)))
            b.extend(slate[worse])
            pa.extend(np.repeat(i, len(worse)))
            pb.extend(worse)
            gain.extend(labels[i] - labels[worse])
    if not a:
        raise ValueError("No preference pairs")
    return tuple(np.asarray(values) for values in (a, b, pa, pb, gain))


def score_slates(model, features, scores, rows, legal, threads):
    correction = np.zeros(len(scores), dtype=np.float32)
    distinct = ~np.eye(rows.shape[1], dtype=bool)[None, :, :]
    for start in range(0, len(rows), 320):
        local = rows[start:start + 320]
        valid = legal[start:start + 320]
        mask = valid[:, :, None] & valid[:, None, :] & distinct
        if not mask.any():
            continue
        batch, i, j = np.where(mask)
        pred = model.predict(compare(features, local[batch, i], local[batch, j], i, j),
                             prediction_type="RawFormulaVal", thread_count=threads)
        logits = np.zeros(mask.shape, dtype=np.float32)
        logits[mask] = pred
        preference = expit((logits - logits.transpose(0, 2, 1)) * .5)
        current = scores[local]
        baseline = expit(current[:, :, None] - current[:, None, :])
        opponents = np.exp(current * .35)[:, None, :] * mask
        gap = ((preference - baseline) * opponents).sum(axis=2) / opponents.sum(axis=2).clip(min=1e-6)
        centered = gap - (gap * valid).sum(axis=1, keepdims=True) / valid.sum(axis=1, keepdims=True)
        correction[local[valid]] = centered[valid]
    return correction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-features", type=Path, required=True)
    parser.add_argument("--oof-anchor", type=Path, required=True)
    parser.add_argument("--test-features", type=Path, required=True)
    parser.add_argument("--test-anchor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    train, rows, mask, features = load_features(args.train_features, args.oof_anchor, training=True)
    test, test_rows, test_mask, test_features = load_features(args.test_features, args.test_anchor, training=False)
    a, b, pa, pb, gains = pairs(rows, mask, train["target"].to_numpy())
    matrix = compare(features, np.r_[a, b], np.r_[b, a], np.r_[pa, pb], np.r_[pb, pa])
    labels = np.r_[np.ones(len(a), dtype=np.int8), np.zeros(len(a), dtype=np.int8)]
    top = np.minimum(pa, pb)
    discount = np.where(top < 10, 1. / np.log2(top + 2.), .10)
    weights = np.sqrt(gains) * (.50 + discount)
    model = CatBoostClassifier(iterations=340, depth=6, learning_rate=.06, l2_leaf_reg=9.,
                               thread_count=args.threads, random_seed=711, allow_writing_files=False,
                               border_count=56, verbose=100)
    print(f"{len(a):,} preference pairs and their reversals", flush=True)
    model.fit(matrix, labels, sample_weight=np.r_[weights, weights])
    del matrix
    delta = score_slates(model, test_features, test["score"].to_numpy(), test_rows, test_mask, args.threads)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, delta, allow_pickle=False)


if __name__ == "__main__":
    main()
