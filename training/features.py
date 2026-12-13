import polars as pl

KEYS = ["search_id", "item_id"]
HIST = [
    ("item", ["item_id"], 20),
    ("item_q", ["item_id", "q"], 15),
    ("title", ["category", "t"], 30),
    ("title_q", ["q", "t"], 25),
    ("query", ["category", "q"], 70),
    ("loc", ["category", "location_id"], 100),
    ("query_loc", ["category", "q", "location_id"], 50),
    ("geo", ["category", "region"], 180),
]

def normal(column):
    return (pl.col(column).fill_null("").str.to_lowercase().str.replace_all("ё", "е")
            .str.replace_all(r"\[скрыто\]", " ").str.replace_all(r"[^\p{L}\p{N}]+", " ").str.strip_chars())

def stem(column):
    # A short prefix also matches inflected Russian names and descriptors.
    return pl.col(column).list.eval(
        pl.when(pl.element().str.contains(r"^[а-я]{5,}$"))
        .then(pl.element().str.slice(0, 4))
        .otherwise(pl.element())
    )

def contains(column, pattern):
    return pl.col(column).str.contains(pl.col(pattern), literal=True)

def size(column):
    return pl.col(column).list.len().cast(pl.Float32)

def local_features(frame):
    group = "search_id"
    f = frame.with_columns(
        normal("query").alias("q"), normal("title").alias("t"),
        (pl.col("location_id") // 10000).alias("region"),
        pl.col("price").clip(lower_bound=0).log1p().alias("lp"),
        pl.col("item_age_days").clip(lower_bound=0).log1p().alias("la"),
        pl.col("pctr").clip(lower_bound=1e-6, upper_bound=0.999999).log().alias("lctr"),
    )
    f = f.with_columns(
        pl.col("q").str.extract_all(r"[\p{L}\p{N}]+").alias("qw"),
        pl.col("t").str.extract_all(r"[\p{L}\p{N}]+").alias("tw"),
        pl.col("q").str.extract_all(r"\d+").alias("qn"),
        pl.col("t").str.extract_all(r"\d+").alias("tn"),
        pl.col("q").str.extract_all(r"[a-z0-9]+").alias("ql"),
        pl.col("t").str.extract_all(r"[a-z0-9]+").alias("tl"),
        pl.col("q").str.len_chars().alias("q_chars"),
        pl.col("t").str.len_chars().alias("t_chars"),
        ((pl.col("q") != "") & contains("t", "q")).alias("phrase"),
        ((pl.col("q") != "") & (pl.col("q") == pl.col("t"))).alias("exact"),
        pl.col("title").fill_null("").str.contains(r"\[скрыто\]").alias("redacted"),
        pl.col("t").str.starts_with(pl.col("q")).alias("prefix"),
    ).with_columns(
        stem("qw").alias("qs"), stem("tw").alias("ts"),
        pl.col("qw").list.first().fill_null("").alias("first_q"),
        pl.col("qw").list.last().fill_null("").alias("last_q"),
        pl.col("tw").list.first().fill_null("").alias("first_t"),
        pl.col("tw").list.slice(0, 4).alias("top_t"),
    ).with_columns(
        pl.col("tw").list.set_intersection("qw").alias("hit"),
        pl.col("ts").list.set_intersection("qs").alias("stem_hit"),
        pl.col("tn").list.set_intersection("qn").alias("number_hit"),
        pl.col("tl").list.set_intersection("ql").alias("latin_hit"),
        pl.col("top_t").list.set_intersection("qw").alias("early_hit"),
    ).with_columns(
        size("qw").alias("q_words"), size("tw").alias("t_words"),
        size("hit").alias("word_hit"), size("stem_hit").alias("stem_hit_n"),
        size("qn").alias("q_nums"), size("tn").alias("t_nums"), size("ql").alias("q_latin"),
        (size("hit") / size("qw").clip(1)).alias("q_cover"),
        (size("hit") / size("tw").clip(1)).alias("t_cover"),
        (size("stem_hit") / size("qs").clip(1)).alias("stem_cover"),
        (size("number_hit") / size("qn").clip(1)).alias("num_cover"),
        (size("latin_hit") / size("ql").clip(1)).alias("latin_cover"),
        size("early_hit").alias("early_hits"),
        (pl.col("first_t") == pl.col("first_q")).alias("same_start"),
        pl.col("tw").list.contains(pl.col("first_q")).alias("first_word_hit"),
        pl.col("tw").list.contains(pl.col("last_q")).alias("last_word_hit"),
        (pl.col("user_item_views_7d").fill_null(0) > 0).alias("viewed_item"),
        pl.len().over(group).alias("n"),
        pl.len().over([group, "location_id"]).alias("local_n"),
        pl.len().over([group, "region"]).alias("regional_n"),
        pl.len().over([group, "t"]).alias("title_n"),
    )
    contextual = ["pctr", "lp", "la", "q_cover", "stem_cover", "num_cover", "early_hits", "t_chars", "user_item_views_7d", "price_vs_user_logcat_median_7d"]
    f = f.with_columns(
        *[(pl.col(k) - pl.col(k).mean().over(group)).alias(f"{k}_dev") for k in contextual],
        *[(pl.col(k) - pl.col(k).max().over(group)).alias(f"{k}_frommax") for k in ["pctr", "q_cover", "stem_cover", "la", "num_cover"]],
        *[pl.col(k).rank(method="average", descending=True).over(group).cast(pl.Float32).alias(f"{k}_rank") for k in contextual],
        *[pl.col(k).mean().over(group).alias(f"{k}_mean") for k in ["pctr", "lp", "la", "q_cover", "stem_cover", "viewed_item"]],
        (pl.col("lp") - pl.col("lp").median().over(group)).alias("lp_med_dev"),
        (pl.col("pctr").std(ddof=0).over(group)).alias("ctr_std"),
        (pl.col("lctr") - pl.col("lctr").max().over(group)).alias("lctr_frommax"),
    )
    return f.drop("query", "title", "qw", "tw", "qs", "ts", "qn", "tn", "ql", "tl", "first_t", "first_q", "last_q", "top_t", "hit", "stem_hit", "number_hit", "latin_hit", "early_hit")

def history_features(current, previous):
    for name, keys, smoothing in HIST:
        if previous.is_empty():
            current = current.with_columns(pl.lit(None, dtype=pl.Float32).alias(f"h_{name}_{key}") for key in ("n", "gain", "click", "contact"))
            continue
        prior_click = float(previous.select((pl.col("target") > 0).mean()).item())
        prior_contact = float(previous.select((pl.col("target") == 3).mean()).item())
        sample = previous.group_by(keys).agg(
            pl.len().alias("_hn"), (pl.col("target") > 0).sum().alias("_click"),
            (pl.col("target") == 3).sum().alias("_contact"),
            pl.col("pctr").sum().alias("_pctr"),
        ).with_columns(
            (pl.col("_click") + smoothing * prior_click).truediv(pl.col("_hn") + smoothing).cast(pl.Float32).alias(f"h_{name}_click"),
            (pl.col("_contact") + smoothing * prior_contact).truediv(pl.col("_hn") + smoothing).cast(pl.Float32).alias(f"h_{name}_contact"),
            ((pl.col("_click") + 2 * pl.col("_contact") + smoothing * (prior_click + 2 * prior_contact)) /
             (pl.col("_hn") + smoothing)).cast(pl.Float32).alias(f"h_{name}_gain"),
            pl.col("_hn").cast(pl.Float32).log1p().alias(f"h_{name}_n"),
        ).select(keys + [f"h_{name}_{key}" for key in ("n", "gain", "click", "contact")])
        current = current.join(sample, on=keys, how="left")
    return current
