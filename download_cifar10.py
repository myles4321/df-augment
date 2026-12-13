"""Download the CIFAR-10 test split (10,000 images) for the image comparison.

Usage
-----
    uv run python download_cifar10.py

Saves ``sample_data/cifar10/cifar10_test.parquet`` with an ``image`` column
(PNG bytes) and an int ``label`` column (0-9). The source is the Hugging Face
copy of CIFAR-10 (Krizhevsky, 2009), ``uoft-cs/cifar10``.
"""

from __future__ import annotations

import io
import urllib.request
from pathlib import Path

import pandas as pd
from PIL import Image

URL = (
    "https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/"
    "plain_text/test-00000-of-00001.parquet"
)
OUT = Path(__file__).parent / "sample_data" / "cifar10" / "cifar10_test.parquet"
N_ROWS, N_CLASSES, SIZE = 10_000, 10, (32, 32)


def main() -> None:
    if OUT.exists():
        print(f"{OUT} already exists, nothing to do.")
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    raw = OUT.with_suffix(".download.parquet")
    print(f"Downloading {URL} ...", flush=True)
    urllib.request.urlretrieve(URL, raw)

    df = pd.read_parquet(raw)
    if {"img", "label"} - set(df.columns):
        raise SystemExit(f"Unexpected columns {list(df.columns)}; expected img, label.")
    images = df["img"].map(lambda c: c["bytes"] if isinstance(c, dict) else c)
    out = pd.DataFrame({"image": images, "label": df["label"].astype("int64")})

    counts = out["label"].value_counts()
    if len(out) != N_ROWS or len(counts) != N_CLASSES or counts.nunique() != 1:
        raise SystemExit(f"Unexpected size or class counts: {counts.to_dict()}")
    for cell in out["image"]:
        img = Image.open(io.BytesIO(cell))
        if img.mode != "RGB" or img.size != SIZE:
            raise SystemExit(f"Unexpected image {img.mode} {img.size}")

    out.to_parquet(OUT, index=False)
    raw.unlink()
    print(f"Saved {len(out)} images ({counts.iloc[0]} per class) to {OUT}")


if __name__ == "__main__":
    main()
