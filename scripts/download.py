#!/usr/bin/env python
"""Download the release files that are too large for git and check every SHA-256 hash in weights/MANIFEST.json.

  weights/smearlens_atlas.pt     concept atlas (137 MB)
  data/A/regions.parquet         Cohort A candidate regions with labels and atlas measurements (4 MB)
  weights/smearlens_heads.npz    trained heads (7 MB, already in git; only fetched if missing or changed)

With --downstream, also the inputs of scripts/evaluate_downstream.py (Table 4, docs/downstream.md):
  data/A/downstream_tiles.parquet   tiles of the 36 slides with an expert myelogram, with probe outputs (109 MB)
  data/A/downstream_scores.parquet  region scores of SmearLens, UNI, DINOv3 and UNI2-h on these slides (4 MB)
  data/A/expert_myelogram.csv       expert differential counts per slide
  weights/cell_probes.npz           the local and the independent cell-type probe (0.4 MB)

Usage: python scripts/download.py [--downstream] [--base-url URL]
"""
import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "weights" / "MANIFEST.json").read_text())
BASE = f"https://github.com/xmindflow/smearlens/releases/download/{MANIFEST['release']}"
TARGETS = {"smearlens_atlas.pt": ROOT / "weights" / "smearlens_atlas.pt",
           "cohort_a_regions.parquet": ROOT / "data" / "A" / "regions.parquet",
           "smearlens_heads.npz": ROOT / "weights" / "smearlens_heads.npz"}
DOWNSTREAM = {"cohort_a_downstream_tiles.parquet": ROOT / "data" / "A" / "downstream_tiles.parquet",
              "cohort_a_downstream_scores.parquet": ROOT / "data" / "A" / "downstream_scores.parquet",
              "cohort_a_expert_myelogram.csv": ROOT / "data" / "A" / "expert_myelogram.csv",
              "cell_probes.npz": ROOT / "weights" / "cell_probes.npz"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=BASE)
    ap.add_argument("--downstream", action="store_true", help="also the inputs of the downstream evaluation")
    a = ap.parse_args()
    for name, path in (TARGETS | DOWNSTREAM if a.downstream else TARGETS).items():
        expected = MANIFEST["sha256"][name]
        if path.exists() and sha256(path) == expected:
            print(f"ok          {path.relative_to(ROOT)}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {a.base_url}/{name}")
        urllib.request.urlretrieve(f"{a.base_url}/{name}", path.with_suffix(".part"))
        path.with_suffix(".part").replace(path)
        if sha256(path) != expected:
            raise SystemExit(f"wrong SHA-256 for {path}")
        print(f"ok          {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
