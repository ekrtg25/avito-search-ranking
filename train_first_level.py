"""Fit the first-level predictors and the out-of-fold CatBoost teacher."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl
import torch

from assemble_anchor import standardize
from rank import KEYS, STRING_KEYS
from training.neural import PLR_FEATURES, Searches, fit, transform

CAT_MODELS = (
    (250, 4, 0.11, 311, 0.50),
    (225, 6, 0.12, 310, 0.35),
    (125, 8, 0.075, 312, 0.15),
)


def sizes(frame):
    return frame.group_by("search_id", maintain_order=True).len()["len"].to_numpy()


def load(path, days):
    frame = pl.scan_parquet(path).filter(pl.col("day").is_in(days)).collect().sort(KEYS)
    if frame.is_empty() or frame.select(KEYS).is_duplicated().any():
        raise ValueError(f"{path}: no candidates or duplicate keys for days {days}")
    return frame


def feature_names(frame, market=False, intent=False, history=True):
    omitted = {*KEYS, "target", "day", "user_item_hours_since_view"}
    return [
        name
        for name in frame.columns
        if name not in omitted
        and (market or not name.startswith("market_"))
        and (intent or not name.startswith("intent_"))
        and (history or not name.startswith("h_"))
    ]


def array(frame, names):
    return frame.select(pl.col(names).cast(pl.Float32)).to_numpy(order="c")


def cat_fit(features, labels, group_sizes, options, threads, smoke):
    from catboost import CatBoostClassifier

    iterations, depth, rate, seed, _ = options
    labels = labels.astype(np.float64)
    group = np.repeat(np.arange(len(group_sizes)), group_sizes)
    offsets = np.r_[0, group_sizes.cumsum()[:-1]]
    position = np.arange(len(labels)) - offsets[group]
    top = position < 10
    ideal_order = np.lexsort((-labels, group))
    ideal = np.bincount(
        group[top], labels[ideal_order[top]] / np.log2(position[top] + 2.0), minlength=len(group_sizes)
    )
    target = labels / ideal[group].clip(min=1)
    classifier = CatBoostClassifier(
        loss_function="CrossEntropy",
        iterations=4 if smoke else iterations,
        depth=depth,
        learning_rate=rate,
        l2_leaf_reg=6,
        thread_count=threads,
        random_seed=seed,
        allow_writing_files=False,
        border_count=64,
        verbose=False,
    )
    return classifier.fit(features, target)


def cat_predict(model, features, threads):
    return model.predict(features, prediction_type="RawFormulaVal", thread_count=threads)


def teacher(train, threads, smoke):
    names = feature_names(train, history=False)
    features = array(train, names)
    labels = train["target"].to_numpy()
    group_sizes = sizes(train)
    group = np.repeat(np.arange(len(group_sizes)), group_sizes)
    offsets = np.r_[0, group_sizes.cumsum()[:-1]]
    folds = train["search_id"].hash(seed=331).to_numpy()[offsets] % 3
    scores = np.empty(len(train), dtype=np.float64)
    for fold in range(3):
        used = folds != fold
        rows = used[group]
        if not rows.any() or rows.all():
            raise ValueError("The out-of-fold teacher requires searches in all three folds")
        model = cat_fit(
            features[rows], labels[rows], group_sizes[used], (230, 4, 0.11, 311, 1.0), threads, smoke
        )
        scores[~rows] = cat_predict(model, features[~rows], threads)
    return scores


def neural(
    train,
    test,
    args,
    seed=71,
    last=6,
    epochs=8,
    periodic=False,
    market=False,
    intent=False,
    teacher_scores=None,
    pretrain=None,
    snapshots=None,
):
    names = feature_names(train, market, intent)
    reference = train if pretrain is None else pretrain
    left, right = transform(array(reference, names), array(test, names))
    target = train["target"].to_numpy()
    heldout = Searches(right, sizes(test))
    periodic_columns = tuple(names.index(name) for name in PLR_FEATURES) if periodic else ()
    warm = None
    if pretrain is not None:
        group_sizes = sizes(pretrain)
        groups = np.repeat(np.arange(len(group_sizes)), group_sizes)
        targets = standardize(groups, pretrain["lctr"].to_numpy()).clip(-5, 5).astype(np.float32)
        hidden = [
            i
            for i, name in enumerate(names)
            if name in {"pctr", "lctr", "ctr_std"} or name.startswith(("pctr_", "lctr_"))
        ]
        warm = Searches(left, group_sizes, batch=224), targets, hidden, 1 if args.smoke else 2
        positive = pretrain.select(pl.col("target").max().over("search_id") > 0).to_series().to_numpy()
        left = left[positive]
    labeled = Searches(left, sizes(train), target, teacher=teacher_scores)
    schedule = (1,) if args.smoke else (snapshots or (last,))
    return fit(
        labeled, heldout, periodic_columns, args.device, seed, 1 if args.smoke else epochs, schedule, warm
    )


def score_table(frame, values, template=None):
    prediction = frame.select(KEYS).with_columns(pl.Series("score", values))
    if template is None:
        return prediction
    order = pl.read_csv(template, columns=KEYS, schema_overrides=STRING_KEYS).select(KEYS)
    result = order.join(prediction, on=KEYS, how="left", validate="1:1", maintain_order="left")
    if len(result) != len(prediction) or result["score"].null_count():
        raise ValueError("Candidate keys do not match the submission template")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--template", type=Path)
    parser.add_argument("--train-days", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--eval-days", type=int, nargs="+", default=[8, 9, 10, 11, 12])
    parser.add_argument("--eval-on-train", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if max(args.train_days) >= min(args.eval_days):
        parser.error("Training days must precede evaluation days")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    full = load(args.features / "train_features.parquet", args.train_days)
    if not (full["target"] == 0).any():
        parser.error("Expected both zero and positive target rows")
    active = full.filter(pl.col("target").max().over("search_id") > 0)
    if len(active) == len(full) and not args.smoke:
        parser.error("Prepare features with --include-inactive for pCTR pretraining")
    split = "train" if args.eval_on_train else "test"
    test = load(args.features / f"{split}_features.parquet", args.eval_days)
    if args.eval_on_train:
        test = test.filter(pl.col("target").max().over("search_id") > 0)
    group = np.repeat(np.arange(test["search_id"].n_unique()), sizes(test))

    names = feature_names(active)
    train_matrix, test_matrix = array(active, names), array(test, names)
    labels, group_sizes = active["target"].to_numpy(), sizes(active)
    tabular = np.zeros(len(test))
    for options in CAT_MODELS:
        model = cat_fit(train_matrix, labels, group_sizes, options, args.threads, args.smoke)
        tabular += options[-1] * standardize(group, cat_predict(model, test_matrix, args.threads))
    score_table(test, tabular, args.template).write_csv(args.output / "base.csv")
    del train_matrix, test_matrix
    hint = teacher(active, args.threads, args.smoke)
    score_table(active, hint).write_csv(args.output / "teacher_oof.csv")

    variants = [
        ("nn_a", {"seed": 71, "last": 5, "epochs": 6}),
        ("nn_b", {"seed": 191, "last": 4, "epochs": 6}),
        ("plr", {"periodic": True}),
        ("distill", {"teacher_scores": hint}),
        ("market", {"periodic": True, "market": True, "last": 5}),
        ("pctr_pretrain", {"periodic": True, "pretrain": full, "last": 3}),
    ]
    variants.extend(
        (
            f"market_{seed}",
            {
                "seed": seed,
                "periodic": True,
                "market": True,
                "intent": seed in (231, 433),
                "snapshots": (4, 5, 6, 7),
            },
        )
        for seed in (71, 191, 231, 433)
    )
    saved = {}
    for name, options in variants:
        print(f"Training {name}", flush=True)
        predicted = neural(active, test, args, **options)
        np.save(args.output / f"{name}.npy", predicted, allow_pickle=False)
        saved[name] = predicted
    ensemble = (
        0.45 * tabular
        + 0.15 * standardize(group, saved["nn_a"])
        + 0.15 * standardize(group, saved["nn_b"])
        + 0.125 * standardize(group, saved["plr"])
        + 0.125 * standardize(group, saved["distill"])
    )
    score_table(test, ensemble, args.template).write_csv(args.output / "v3.csv")


if __name__ == "__main__":
    main()
