"""Reproduce the v9 reranking stage from an existing v8 score table."""

import argparse
import os
from pathlib import Path
from unicodedata import normalize

import numpy as np
import polars as pl


KEYS = ["search_id", "item_id"]
STRING_KEYS = dict.fromkeys(KEYS, pl.String)
MODEL = "Trendyol/TY-ecomm-asure-relevance"
REVISION = "d51c5e8d25808c1d9ac89bc249ef40dd631d98f1"
TAIL = (
    "\ncategory: unknown\nbrand: unknown\ngender: unknown\nage_group: unknown"
    "\nmarketplace_sellers: unknown\nattributes: unknown"
)


def load_scores(path):
    scores = pl.read_csv(path, schema_overrides={**STRING_KEYS, "score": pl.Float64})
    if scores.columns != KEYS + ["score"] or scores.select(KEYS).is_duplicated().any():
        raise ValueError(f"{path}: expected one score per candidate")
    if scores["score"].null_count() or not scores["score"].is_finite().all():
        raise ValueError(f"{path}: scores must be finite")
    return scores


def canonical(text):
    return normalize("NFC", (text or "").replace("[скрыто]", "").lower()).replace("i̇", "i").strip()


def shortlist(frame, width):
    sizes = frame.group_by("search_id", maintain_order=True).len()["len"].to_numpy().astype(np.int64)
    starts = np.r_[0, sizes.cumsum()[:-1]]
    group = np.repeat(np.arange(len(sizes)), sizes)
    position = np.arange(len(frame)) - starts[group]
    order = np.lexsort((-frame["score"].to_numpy(), group))
    rows = order[position < width]
    kept = np.minimum(sizes, width)
    offsets = np.r_[0, kept.cumsum()[:-1]]
    slot = np.arange(width)[None, :]
    mask = slot < kept[:, None]
    index = offsets[:, None] + np.minimum(slot, kept[:, None] - 1)
    return rows, index, mask


def correction(logits, rows, index, mask, length):
    margin = (logits["exact"] - logits["substitute"]).to_numpy()
    if not np.isfinite(margin).all():
        raise ValueError("Nonfinite relevance scores")
    slate = margin[index]
    count = mask.sum(axis=1, keepdims=True)
    mean = (slate * mask).sum(axis=1, keepdims=True) / count
    scale = np.maximum(.25, np.sqrt(((slate - mean) ** 2 * mask).sum(axis=1, keepdims=True) / count))
    result = np.zeros(length, dtype=np.float32)
    result[rows] = ((slate - mean) / scale)[mask]
    return result


class RelevanceModel:
    def __init__(self, path, device, batch_size):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model_path = path or snapshot_download(MODEL, revision=REVISION)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=True, use_safetensors=True,
        ).eval().to(device=device, dtype=torch.float32)
        self.torch = torch
        self.device = device
        self.batch_size = batch_size
        torch.backends.mha.set_fastpath_enabled(False)

    def score(self, frame):
        pairs = (
            frame.select("query", "title").unique()
            .with_columns((pl.col("query").str.len_chars().fill_null(0)
                           + pl.col("title").str.len_chars().fill_null(0)).alias("length"))
            .sort(["length", "query", "title"]).with_row_index("pair")
        )
        queries = [canonical(value) for value in pairs["query"]]
        titles = [f"title: {canonical(value) or 'unknown'}" + TAIL for value in pairs["title"]]
        logits = np.empty((len(pairs), 4), dtype=np.float32)
        with self.torch.inference_mode():
            for start in range(0, len(pairs), self.batch_size):
                stop = min(start + self.batch_size, len(pairs))
                batch = self.tokenizer(
                    queries[start:stop], titles[start:stop], padding=True, truncation="longest_first",
                    max_length=80, return_tensors="pt", return_token_type_ids=False,
                ).to(self.device)
                logits[start:stop] = self.model(**batch).logits.float().cpu().numpy()
        order = frame.join(pairs.select("query", "title", "pair"), on=["query", "title"],
                           how="left", nulls_equal=True, validate="m:1", maintain_order="left")["pair"]
        return frame.select(KEYS).with_columns(pl.Series("exact", logits[order.to_numpy(), 3]),
                                                pl.Series("substitute", logits[order.to_numpy(), 2]))


def rerank(args):
    baseline = load_scores(args.anchor)
    raw = pl.read_csv(args.test, columns=KEYS + ["day", "query", "title"], schema_overrides=STRING_KEYS)
    raw = raw.join(baseline, on=KEYS, how="left", validate="1:1", maintain_order="left")
    if len(raw) != len(baseline) or raw["score"].null_count():
        raise ValueError("The test candidates and v8 score table differ")
    normalized_query = (pl.col("query").fill_null("").str.to_lowercase().str.replace_all("ё", "е")
                        .str.replace_all(r"\[скрыто\]", " ").str.replace_all(r"[^\p{L}\p{N}]+", " "))
    raw = raw.with_columns(normalized_query.str.extract_all(r"[\p{L}\p{N}]+").list.len().alias("words"))
    model = None
    updates = []
    for day in raw["day"].unique().sort():
        frame = raw.filter((pl.col("day") == day) & (pl.col("words") >= 3)).sort(KEYS)
        if frame.is_empty():
            continue
        rows, index, mask = shortlist(frame, 14)
        candidates = frame[rows]
        cache = args.cache_dir / f"trendyol_day{day}.parquet" if args.cache_dir else None
        if cache and cache.exists():
            logits = pl.read_parquet(cache)
        else:
            if model is None:
                model = RelevanceModel(args.model_dir, args.device, args.batch_size)
            logits = model.score(candidates)
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                logits.write_parquet(cache)
        if not logits.select(KEYS).equals(candidates.select(KEYS)):
            raise ValueError(f"Cached shortlist differs on day {day}")
        values = .10 * correction(logits, rows, index, mask, len(frame))
        updates.append(frame.select(KEYS).with_columns(pl.Series("correction", values)))
        print(f"day {day}: {len(candidates):,} candidates scored", flush=True)
    if updates:
        result = baseline.join(pl.concat(updates), on=KEYS, how="left", validate="1:1",
                               maintain_order="left").with_columns(
            (pl.col("score") + pl.col("correction").fill_null(0)).alias("score")
        ).drop("correction")
    else:
        result = baseline
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.write_csv(args.output)
    print(f"{len(result):,} scores in {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--anchor", type=Path, required=True, help="v8 candidate scores")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--model-dir", type=Path, default=os.environ.get("AVITO_MODEL_DIR"))
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=96)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    rerank(args)


if __name__ == "__main__":
    main()
