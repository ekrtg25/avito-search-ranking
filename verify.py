"""Verify an official packed upload against its candidate score table."""

import argparse
import base64
import hashlib
import zlib
from pathlib import Path

import numpy as np
import polars as pl

from rank import KEYS, STRING_KEYS, load_scores


def verify(scores, packed, template):
    template = pl.read_csv(template, columns=KEYS, schema_overrides=STRING_KEYS)
    if not scores.select(KEYS).equals(template):
        raise ValueError("The score keys or their order differ from the template")
    ordered = scores.sort(KEYS)
    sizes = ordered.group_by("search_id", maintain_order=True).len()["len"].to_numpy().astype(np.int64)
    offsets = np.r_[0, sizes.cumsum()[:-1]]
    digest = hashlib.sha256()
    for search, item in ordered.select(KEYS).iter_rows():
        digest.update(f"{len(search)}:{search}{len(item)}:{item}".encode())
    header, fingerprint, payload = packed.read_text(encoding="ascii").splitlines()
    if header != "BOOTCAMP-TOP10-1" or fingerprint != digest.hexdigest():
        raise ValueError("The packed file refers to a different candidate set")
    maximum = sizes.max()
    dtype = "u1" if maximum <= 256 else "<u2" if maximum <= 65536 else "<u4"
    positions = np.frombuffer(zlib.decompress(base64.b64decode(payload, validate=True)), dtype=dtype)
    values = ordered["score"].to_numpy()
    expected = np.concatenate([
        np.argsort(-values[start:start + size], kind="stable")[:10]
        for start, size in zip(offsets, sizes, strict=True)
    ])
    if not np.array_equal(positions, expected):
        raise ValueError("Packed top ten does not match the scores")
    print(f"{len(scores):,} scores, {len(sizes):,} searches, {len(positions):,} packed positions")
    print(f"SHA-256 {hashlib.sha256(packed.read_bytes()).hexdigest()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--packed", type=Path, required=True)
    parser.add_argument("--template", type=Path, required=True)
    args = parser.parse_args()
    verify(load_scores(args.scores), args.packed, args.template)


if __name__ == "__main__":
    main()
