"""Build a balanced 10k-sample IMDB sentiment dataset.

The course hands out `imdb_balanced_10k.csv` but does not ship it inside the
git repository. This script reconstructs an equivalent file from the canonical
Stanford IMDB dataset (aclImdb_v1) so that the repository stays fully
reproducible and no binary data needs to be committed.

Output: data/imdb_balanced_10k.csv with columns [text, label]
  label 1 -> positive review
  label 0 -> negative review

The file is deterministic: a fixed seed is used for shuffling.
"""

from __future__ import annotations

import argparse
import csv
import io
import random
import tarfile
import urllib.request
from pathlib import Path

URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
N_PER_CLASS = 5000
SEED = 42


def iter_reviews(tar: tarfile.TarFile, split: str, label: str):
    """Yield decoded review texts for one split/label folder."""
    for member in tar.getmembers():
        parts = member.name.split("/")
        # e.g. aclImdb/train/pos/1234_8.txt
        if len(parts) == 4 and parts[1] == split and parts[2] == label and member.isfile():
            handle = tar.extractfile(member)
            if handle is None:
                continue
            text = handle.read().decode("utf-8", errors="replace")
            text = text.replace("\r\n", " ").replace("\n", " ").strip()
            if text:
                yield text


def build(cache_dir: Path, out_path: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    archive = cache_dir / "aclImdb_v1.tar.gz"

    if not archive.exists():
        print(f"Downloading {URL} ...")
        urllib.request.urlretrieve(URL, archive)

    print("Extracting reviews from archive ...")
    with tarfile.open(archive, "r:gz") as tar:
        positives = []
        for text in iter_reviews(tar, "train", "pos"):
            positives.append(text)
            if len(positives) >= N_PER_CLASS:
                break
        negatives = []
        for text in iter_reviews(tar, "train", "neg"):
            negatives.append(text)
            if len(negatives) >= N_PER_CLASS:
                break

    print(f"Collected {len(positives)} positive / {len(negatives)} negative")
    if len(positives) < N_PER_CLASS or len(negatives) < N_PER_CLASS:
        raise RuntimeError("Not enough reviews found in the archive")

    rows = [(t, 1) for t in positives] + [(t, 0) for t in negatives]
    random.Random(SEED).shuffle(rows)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "label"])
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", default="data/raw", help="where to cache the 84MB tarball")
    parser.add_argument("--out", default="data/imdb_balanced_10k.csv", help="output csv path")
    args = parser.parse_args()

    build(Path(args.cache_dir), Path(args.out))


if __name__ == "__main__":
    main()
