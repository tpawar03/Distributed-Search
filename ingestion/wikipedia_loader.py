"""Convert a Wikipedia extract to our JSONL Document schema.

Works with output from https://github.com/attardi/wikiextractor which emits
one JSON object per line like:
  {"id": "12", "title": "...", "text": "...", "url": "..."}

Usage:
  # 1. Download and extract a Wikipedia dump
  wget https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles1.xml-p1p41242.bz2
  python -m wikiextractor.WikiExtractor enwiki-latest-pages-articles1.xml-p1p41242.bz2 \
      --json -o wiki_out
  # 2. Convert all output shards into a single JSONL file
  python -m ingestion.wikipedia_loader --input wiki_out --output data/wiki.jsonl
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
from typing import Iterator

from tqdm import tqdm

from common.schemas import Document
from common.logging_utils import get_logger

log = get_logger("wikipedia_loader")


def iter_wikiextractor_files(root: Path) -> Iterator[Path]:
    """wikiextractor produces nested folders like wiki_out/AA/wiki_00 ..."""
    for p in sorted(root.rglob("wiki_*")):
        if p.is_file():
            yield p


def iter_wiki_docs(root: Path) -> Iterator[Document]:
    for fp in iter_wikiextractor_files(root):
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    raw = json.loads(line)
                except Exception:
                    continue
                text = raw.get("text", "")
                if not text or len(text) < 50:  # skip stubs
                    continue
                yield Document(
                    doc_id=f"wiki:{raw.get('id', '')}",
                    title=raw.get("title"),
                    text=text,
                    source=raw.get("url"),
                    timestamp=time.time(),
                )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="wikiextractor output directory")
    parser.add_argument("--output", required=True, help="Output JSONL path")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out_path, "w", encoding="utf-8") as out:
        for doc in tqdm(iter_wiki_docs(in_path), desc="convert", unit="doc"):
            out.write(doc.model_dump_json() + "\n")
            n += 1
            if args.limit and n >= args.limit:
                break
    log.info(f"Wrote {n} documents to {out_path}")


if __name__ == "__main__":
    main()
