import polars as pl

from .features import KEYS, normal


def grams(column, width):
    s = pl.col(column)
    return pl.concat_list(*(s.str.slice(i).str.extract_all("." * width) for i in range(width))).list.unique()

def length(column):
    return pl.col(column).list.len().cast(pl.Float32)

def parts(column):
    return pl.col(column).str.extract_all(r"\p{L}+|\p{N}+")

def text(frame):
    df = frame.with_columns(normal("query").alias("q"), normal("title").alias("t")).drop("query", "title")
    df = df.with_columns(
        parts("q").list.unique().alias("qw"), parts("t").list.unique().alias("tw"),
        pl.col("q").str.replace_all(" ", "").alias("qc"), pl.col("t").str.replace_all(" ", "").alias("tc"),
        (" " + pl.col("q").str.replace_all(" ", "  ") + " ").alias("qp"),
        (" " + pl.col("t").str.replace_all(" ", "  ") + " ").alias("tp"),
    )
    df = df.with_columns(
        grams("qp", 3).alias("qg"), grams("tp", 3).alias("tg"),
        grams("qc", 2).alias("qb"), grams("tc", 2).alias("tb"),
        pl.col("tw").list.set_intersection("qw").alias("terms"),
        ((pl.col("qc") != "") & pl.col("tc").str.contains(pl.col("qc"), literal=True)).alias("compact_phrase"),
    ).with_columns(
        pl.col("qg").list.set_intersection("tg").alias("gmatch"),
        pl.col("qb").list.set_intersection("tb").alias("bmatch"),
    )
    df = df.with_columns(
        (length("gmatch") / length("qg").clip(1)).alias("char3_q"),
        (length("gmatch") / length("tg").clip(1)).alias("char3_t"),
        (length("bmatch") / length("qb").clip(1)).alias("char2_q"),
        (length("bmatch") / length("tb").clip(1)).alias("char2_t"),
        (length("terms") / length("qw").clip(1)).alias("split_cover"),
        (length("terms") / length("tw").clip(1)).alias("split_precision"),
        pl.len().over("search_id").alias("candidates"),
    )
    counts = df.select("search_id", "item_id", "candidates", pl.col("terms").alias("term")).explode("term").drop_nulls("term")
    counts = counts.with_columns(pl.len().over(["search_id", "term"]).alias("df"))
    weights = counts.with_columns(((pl.col("candidates") + 1) / (pl.col("df") + 0.5)).log().alias("idf"))
    weights = weights.group_by(KEYS).agg(
        (pl.col("idf").sum() / pl.col("candidates").first().log1p()).alias("local_idf"),
        pl.col("idf").max().alias("local_idf_max"),
    )
    keys = ["char3_q", "char3_t", "char2_q", "char2_t", "split_cover", "split_precision", "compact_phrase"]
    result = df.select(KEYS + keys).join(weights, on=KEYS, how="left").with_columns(pl.col("local_idf", "local_idf_max").fill_null(0))
    return result.with_columns(
        *[(pl.col(k) - pl.col(k).max().over("search_id")).alias(k + "_frommax") for k in ("char3_q", "char2_q", "split_cover", "local_idf")],
        *[pl.col(k).rank(method="average", descending=True).over("search_id").alias(k + "_rank") for k in ("char3_q", "split_cover", "local_idf")],
    ).sort(KEYS)
