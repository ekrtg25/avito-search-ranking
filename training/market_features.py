"""Measure an offer against alternative listings for the same search."""
import numpy as np
import polars as pl

from .features import KEYS, normal, stem

CUES = {
    "condition": r"(?i)\b(новый|новая|новое|новые|запечатан\w*|идеал\w*|бу|б/у|б у|как нов\w*)\b",
    "defect": r"(?i)\b(ремонт\w*|разбор\w*|нерабоч\w*|сломан\w*|дефект\w*|неисправ\w*|запчаст\w*)\b",
    "bulk": r"(?i)\b(комплект\w*|набор\w*|лот\w*|оптом|партия|упаков\w*)\b",
    "service": r"(?i)\b(услуг\w*|аренд\w*|прокат\w*|установк\w*|изготовлен\w*|обучен\w*)\b",
    "accessory": r"(?i)\b(чехол\w*|заряд\w*|стекло|коробк\w*|аксессуар\w*|адаптер\w*|держател\w*)\b",
    "sale": r"(?i)\b(дешево|дёшево|срочно|скидк\w*|торг\w*|бесплат\w*|даром|акци[яи])\b",
    "dimension": r"(?i)\d\s*(гб|тб|gb|tb|мл|см|мм|дюйм\w*|кг|литр\w*)\b",
}


def peer_features(frame):
    sizes = frame.group_by("search_id", maintain_order=True).len()["len"].to_numpy().astype(np.int64)
    starts = np.r_[0, sizes.cumsum()[:-1]]
    signals = frame.select(
        "lp", "la", "lctr", "char3_q", "stem_cover", "local_idf", "location_id", "region",
        "first_title", "second_title", "user_logcat_views_7d", "price_vs_user_logcat_median_7d",
    ).fill_null(0).to_numpy(order="c").astype(np.float32)
    result = np.empty((len(frame), 25), dtype=np.float32)
    for size in np.unique(sizes):
        groups = np.flatnonzero(sizes == size)
        off_diagonal = ~np.eye(size, dtype=bool)[None, :, :]
        for offset in range(0, len(groups), 256):
            rows = starts[groups[offset:offset+256], None] + np.arange(size)
            v = signals[rows]
            lp, la, ctr, char, stem_match, _idf, loc, region, first, second, views, _relative = v.transpose(2, 0, 1)
            def same(values):
                return values[:, :, None] == values[:, None, :]
            def distance(values):
                return np.abs(values[:, :, None] - values[:, None, :])
            lexical = np.exp(-5 * distance(char) - 2 * distance(stem_match))
            geo = .10 + .30 * same(region) + .60 * same(loc)
            term = .12 + .56 * same(first) + .32 * same(second)
            weights = [geo, lexical, term * lexical, geo * term * lexical, np.exp(-1.6*distance(lp))]
            means = []
            for score in weights:
                w = score * off_diagonal
                mass = w.sum(axis=2)
                for signal in (lp, ctr, la, char):
                    weighted = (w @ signal[:, :, None]).squeeze(2)
                    means.append(signal - (weighted + .2*signal.mean(axis=1, keepdims=True)) / (mass + .2))
            means.extend([
                np.log1p((same(first) & off_diagonal).sum(axis=2)),
                np.log1p((same(second) & off_diagonal).sum(axis=2)),
                np.log1p((same(views) & off_diagonal).sum(axis=2)),
                np.log1p(((distance(lp) < .20) & off_diagonal).sum(axis=2)),
                np.log1p(((distance(ctr) < .10) & off_diagonal).sum(axis=2)),
            ])
            result[rows] = np.stack(means, axis=-1)
    names = [f"market_{w}_{x}_difference" for w in ("geo", "lex", "terms", "matched", "price")
             for x in ("lp", "ctr", "age", "char")]
    names += ["market_title_head_count", "market_title_second_count", "market_same_history_count",
              "market_price_neighbor_count", "market_ctr_neighbor_count"]
    return frame.select(KEYS).with_columns(pl.Series(name, result[:, i]) for i, name in enumerate(names))


def market_features(raw, base, text):
    columns = ["lp", "la", "lctr", "pctr", "pctr_rank", "stem_cover", "location_id", "region",
               "user_logcat_views_7d", "price_vs_user_logcat_median_7d", "user_item_hours_since_view",
               "user_logcat_hours_since_view", "user_item_views_7d", "price", "item_age_days"]
    base = base.select(KEYS + columns)
    text = text.select(KEYS + ["char3_q", "local_idf"])
    if not base.select(KEYS).equals(text.select(KEYS)) or not base.select(KEYS).equals(raw.select(KEYS)):
        raise ValueError("Market feature inputs have different candidate keys")
    extra = raw.with_columns(
        normal("title").str.extract_all(r"[\p{L}\p{N}]+").alias("words"),
        *(pl.col("title").fill_null("").str.contains(pattern).alias(f"market_cue_{name}")
          for name, pattern in CUES.items()),
    ).with_columns(stem("words").alias("stems"))
    frame = base.hstack(text.drop(KEYS)).hstack(extra.select(
        pl.col("stems").list.get(i, null_on_oob=True).fill_null("").hash().mod(2**21).alias(name)
        for i, name in enumerate(("first_title", "second_title"))
    ))
    engineered = frame.with_columns(
        (pl.col("price").mod(100) == 0).alias("market_round100"),
        (pl.col("price").mod(1000) == 0).alias("market_round1000"),
        (pl.col("price") < 1).alias("market_free"),
        (pl.col("item_age_days") - pl.col("item_age_days").floor()).alias("market_fractional_age"),
        (pl.col("pctr").rank(descending=True, method="average").over(["search_id", "location_id"])).alias("market_location_ctr_rank"),
        (pl.col("lp").rank(method="min").over(["search_id", "location_id"])).alias("market_location_price_rank"),
        (pl.col("lctr") - pl.col("lctr").max().over(["search_id", "location_id"])).alias("market_location_ctr_gap"),
        (pl.col("lp") - pl.col("lp").median().over(["search_id", "location_id"])).alias("market_location_price_gap"),
        pl.col("user_item_hours_since_view").clip(0, 240).log1p().alias("market_item_recency"),
        pl.col("user_logcat_hours_since_view").clip(0, 240).log1p().alias("market_cat_recency"),
        (pl.col("user_item_views_7d") * (1 / (1 + pl.col("user_item_hours_since_view").fill_null(168) / 24))).alias("market_recency_views"),
    )
    return peer_features(frame).hstack(engineered.select(pl.selectors.starts_with("market_"))).hstack(
        extra.select(pl.selectors.starts_with("market_"))
    )
