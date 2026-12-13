"""Match explicit attributes and common Russian/Latin product aliases."""
import polars as pl

from .features import KEYS, normal

ALIASES = {
    r"(?i)\b(?:ай\s*фон|ифон|iphone)\b": " iphone ",
    r"(?i)\b(?:пл[еэ]йст[еэ]й?ш[еэ]?н|play\s*station|пс|ps)\b": " playstation ",
    r"(?i)\b(?:икс\s*бокс|x\s*box)\b": " xbox ",
    r"(?i)\b(?:мак\s*бук|mac\s*book)\b": " macbook ",
    r"(?i)\b(?:с[аэ]мсунг|samsung)\b": " samsung ",
    r"(?i)\b(?:ксиаоми|сяоми|шаоми|xiaomi)\b": " xiaomi ",
    r"(?i)\b(?:н[аэ]йк|nike)\b": " nike ",
    r"(?i)\b(?:адидас|adidas)\b": " adidas ",
    r"(?i)\b(?:со[нн]и|sony)\b": " sony ",
    r"\bмакс\b": " max ",
    r"\bплюс\b": " plus ",
    r"\bмини\b": " mini ",
    r"\b(?:gb|гб|gbyte|гигабайт\w*)\b": " gb ",
    r"\b(?:tb|тб|tbyte|терабайт\w*)\b": " tb ",
}
CYR = "абвгдежзийклмнопрстуфхцчшщьыъэюя"
LAT = ("a", "b", "v", "g", "d", "e", "zh", "z", "i", "i", "k", "l", "m", "n", "o",
       "p", "r", "s", "t", "u", "f", "h", "ts", "ch", "sh", "sch", "", "y", "", "e", "yu", "ya")

ATTRIBUTES = {
    "woman": r"\b(?:женск\w+|девуш\w+|девоч\w+)\b",
    "man": r"\b(?:мужск\w+|мальчи\w+|парн\w+)\b",
    "child": r"\b(?:детск\w+|подростк\w+|мальчи\w+|девоч\w+|малыш\w+)\b",
    "winter": r"\b(?:зим\w+|утеплен\w+|тепл\w+|пуховик\w*)\b",
    "summer": r"\b(?:летн\w+|плаж\w+|легк\w+)\b",
    "midseason": r"\b(?:весенн\w+|осенн\w+|демисезон\w+)\b",
    "original": r"\b(?:оригинал\w*|подлин\w*)\b",
    "replica": r"\b(?:реплик\w+|копия|аналог\w*)\b",
    "used": r"\b(?:б у|бу|бувш\w*|ненов\w*)\b",
    "new": r"\b(?:новы\w*|новая|новое|нераспечат\w*|запечат\w*)\b",
    "parts": r"\b(?:запчаст\w*|нерабоч\w*|разбор\w*|слом\w*|неисправ\w*)\b",
    "cover": r"\b(?:чехол\w*|кейс\w*|аксессуар\w*|адаптер\w*|крышк\w*)\b",
    "set": r"\b(?:комплект\w*|набор\w*|оптом|партия|лот)\b",
    "rental": r"\b(?:аренда|напрокат|прокат\w*|наем)\b",
}


def canonical(col):
    text = normal(col).str.replace_all(r"(\p{L})(\p{N})", "$1 $2").str.replace_all(r"(\p{N})(\p{L})", "$1 $2")
    for pattern, replacement in ALIASES.items():
        text = text.str.replace_all(pattern, replacement)
    return text.str.replace_many(list(CYR), list(LAT)).str.replace_all(r"\s+", " ").str.strip_chars()


def count(name):
    return pl.col(name).list.len().cast(pl.Float32)


def extract(frame):
    frame = frame.with_columns(
        normal("query").alias("q"), normal("title").alias("t"),
        canonical("query").alias("qc"), canonical("title").alias("tc"),
    ).with_columns(
        pl.col("qc").str.extract_all(r"[a-z]+|\d+").list.unique(maintain_order=True).alias("qwords"),
        pl.col("tc").str.extract_all(r"[a-z]+|\d+").list.unique(maintain_order=True).alias("twords"),
        pl.col("q").str.extract_all(r"\d+\s*(?:гб|gb|тб|tb|кг|мм|см|дюйм\w*)").alias("qspec"),
        pl.col("t").str.extract_all(r"\d+\s*(?:гб|gb|тб|tb|кг|мм|см|дюйм\w*)").alias("tspec"),
        pl.col("t").str.extract(r"^(.+?)\b(?:для|под)\b").fill_null("").alias("addon_prefix"),
        pl.col("t").str.extract(r"(?:\bдля\b|\bпод\b)\s*(.+)$").fill_null("").alias("addon_suffix"),
        *(pl.col("q").str.contains(regex).alias(f"q_{attr}") for attr, regex in ATTRIBUTES.items()),
        *(pl.col("t").str.contains(regex).alias(f"t_{attr}") for attr, regex in ATTRIBUTES.items()),
    ).with_columns(
        pl.col("qwords").list.set_intersection("twords").alias("overlap"),
        pl.col("qwords").list.set_intersection(pl.col("twords").list.slice(0, 4)).alias("first_overlap"),
        pl.col("qspec").list.set_intersection("tspec").alias("spec_overlap"),
    )
    result = frame.select(
        *KEYS,
        (count("overlap") / count("qwords").clip(1)).alias("intent_query_coverage"),
        (count("overlap") / count("twords").clip(1)).alias("intent_title_precision"),
        count("first_overlap").alias("intent_front_match"),
        count("spec_overlap").alias("intent_matching_units"),
        (count("qspec")-count("spec_overlap")).alias("intent_unmatched_units"),
        ((pl.col("qc") != "") & pl.col("tc").str.contains(pl.col("qc"), literal=True)).alias("intent_canonical_phrase"),
        ((pl.col("q") != "") & pl.col("addon_suffix").str.contains(pl.col("q"), literal=True)).alias("intent_accessory_only_match"),
        ((pl.col("q") != "") & pl.col("addon_prefix").str.contains(pl.col("q"), literal=True)).alias("intent_accessory_prefix_match"),
        *((pl.col(f"q_{attr}") & pl.col(f"t_{attr}")).alias(f"intent_matching_{attr}") for attr in ATTRIBUTES),
        *((~pl.col(f"q_{attr}") & pl.col(f"t_{attr}")).alias(f"intent_title_{attr}") for attr in ATTRIBUTES),
        *((pl.col(f"q_{first}") & pl.col(f"t_{second}")).alias(f"intent_conflict_{first}")
          for first, second in (("woman", "man"), ("man", "woman"), ("winter", "summer"), ("new", "used"), ("original", "replica"))),
    )
    return result.with_columns(
        (pl.col("intent_query_coverage")-pl.col("intent_query_coverage").max().over("search_id")).alias("intent_from_top"),
        pl.col("intent_query_coverage").rank(descending=True, method="average").over("search_id").alias("intent_rank"),
    )
