"""Download only the pinned AgeDB metadata and preregistered images."""

from __future__ import annotations

import csv
import hashlib
import os
import re
import time
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from huggingface_hub import snapshot_download  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REPO = "marcelohaps/agedb"
REVISION = "b7bc0fa52ece28e00631341b00d3f6001f1b8872"
AGE_HASH = "GlassID-AgeDB-20261218|"
IMAGE_HASH = "GlassID-AgeDB-img-20261218|"


def fetch(patterns: list[str], workers: int) -> Path:
    return Path(snapshot_download(
        repo_id=REPO,
        repo_type="dataset",
        revision=REVISION,
        local_dir=ROOT / "data" / "agedb",
        allow_patterns=patterns,
        max_workers=workers,
    ))


def fetch_one(root: Path, repo_path: str) -> str:
    target = root / repo_path
    if target.exists() and target.stat().st_size > 0:
        return repo_path
    url = ("https://hf-mirror.com/datasets/" + REPO + "/resolve/" + REVISION + "/"
           + urllib.parse.quote(repo_path, safe="/"))
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                data = response.read()
            if not data:
                raise ValueError("empty response")
            temporary = target.with_name(target.name + ".part")
            temporary.write_bytes(data)
            os.replace(temporary, target)
            return repo_path
        except Exception:
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise AssertionError("unreachable")


def norm(value: str) -> str:
    return re.sub(r"[^a-z]", "", value.lower())


def main() -> None:
    root = fetch(["README.md", "train/metadata.csv"], 4)
    metadata_path = root / "train" / "metadata.csv"
    if not metadata_path.exists():
        metadata_path = root / "train" / "metadata.csv"
    rows = list(csv.DictReader(metadata_path.open(encoding="utf-8")))
    counts = Counter(row["identity"] for row in rows)
    lfw = {name.rsplit("_", 1)[0] for name in
           pq.read_table(ROOT / "data" / "lfw_full.parquet", columns=["filename"])
           .column("filename").to_pylist()}
    lfw_names = {norm(name) for name in lfw}
    remaining = [name for name in counts if norm(name) not in lfw_names]
    eligible = sorted((name for name in remaining if counts[name] >= 6),
                      key=lambda name: hashlib.sha256((AGE_HASH + name).encode()).hexdigest())
    by_identity: dict[str, list[dict]] = {}
    for row in rows:
        by_identity.setdefault(row["identity"], []).append(row)
    needed: list[str] = []
    for idx, name in enumerate(eligible):
        chosen = sorted(by_identity[name], key=lambda row: hashlib.sha256(
            (IMAGE_HASH + row["source_filename"]).encode()).hexdigest())[:6]
        assert len(chosen) == 6
        needed.extend("train/" + row["file_name"] for row in chosen)
    print(f"eligible={len(eligible)} selected_images={len(needed)}", flush=True)
    with ThreadPoolExecutor(max_workers=24) as pool:
        futures = [pool.submit(fetch_one, root, repo_path) for repo_path in needed]
        for index, future in enumerate(as_completed(futures), 1):
            future.result()
            if index % 250 == 0 or index == len(futures):
                print(f"downloaded/verified {index}/{len(futures)}", flush=True)
    missing = [name for name in needed if not (root / name).exists()]
    if missing:
        raise FileNotFoundError(f"missing {len(missing)} selected images, e.g. {missing[:3]}")
    print(f"downloaded selected images: {len(needed)}", flush=True)


if __name__ == "__main__":
    main()
