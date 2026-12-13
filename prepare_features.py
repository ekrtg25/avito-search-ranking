"""Build the candidate features used by the first-level and pairwise models."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from rank import STRING_KEYS
from training.features import HIST, KEYS, history_features, local_features
from training.intent_features import extract as intent_features
from training.market_features import market_features
from training.text_features import text as text_features

FLOATS = (
    "pctr", "price", "item_age_days", "user_views_7d", "user_item_views_7d", "user_logcat_views_7d",
    "user_item_hours_since_view", "user_logcat_view_share_7d", "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d", "price_vs_user_logcat_median_7d",
)
SCHEMA = {
    **STRING_KEYS, **dict.fromkeys(FLOATS, pl.Float32),
    "day": pl.Int16, "target": pl.Int8, "category": pl.Int32, "location_id": pl.Int32,
    "user_known": pl.Int8, "user_history_present": pl.Int8,
}


def build(args):
    args.output.mkdir(parents=True, exist_ok=True)
    history = []
    history_keys = sorted({key for _, columns, _ in HIST for key in columns} | {"target", "day", "pctr"})
    with TemporaryDirectory(dir=args.output) as work:
        for split, source in [("train", args.train), ("test", args.test)]:
            parquet = Path(work) / f"{split}.parquet"
            pl.scan_csv(source, schema_overrides=SCHEMA).sink_parquet(parquet)
            raw = pl.scan_parquet(parquet)
            days = raw.select("day").unique().sort("day").collect()["day"]
            parts = []
            for day in days:
                today = raw.filter(pl.col("day") == day).collect().sort(KEYS)
                base = local_features(today)
                if split == "train":
                    history.append((day, base.select(history_keys)))
                past = [table for earlier, table in history if earlier <= day - 2]
                base = history_features(base, pl.concat(past) if past else pl.DataFrame())
                base = base.drop("q", "t").sort(KEYS)
                texts = text_features(today.select(KEYS + ["query", "title"]))
                market = market_features(today.select(KEYS + ["title"]), base, texts)
                intent = intent_features(today.select(KEYS + ["query", "title"]))
                for extra in (texts, market, intent):
                    if not base.select(KEYS).equals(extra.select(KEYS)):
                        raise ValueError(f"Different feature keys on day {day}")
                    base = base.hstack(extra.drop(KEYS))
                if split == "train" and not args.include_inactive:
                    base = base.filter(pl.col("target").max().over("search_id") > 0)
                path = Path(work) / f"{split}_{day}.parquet"
                base.write_parquet(path, compression="zstd")
                parts.append(pl.scan_parquet(path))
                print(f"{split} day {day}: {len(base):,} candidates", flush=True)
            pl.concat(parts).sort(KEYS).sink_parquet(args.output / f"{split}_features.parquet")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-inactive", action="store_true",
                        help="Keep searches without actions for pCTR pretraining.")
    build(parser.parse_args())


if __name__ == "__main__":
    main()
