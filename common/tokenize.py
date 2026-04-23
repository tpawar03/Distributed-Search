"""Shared tokenizer. Must be used identically by ingestion, indexing, and query.

Pure-stdlib, deterministic. If you change this, every index must be rebuilt.
"""
from __future__ import annotations
import re
from typing import List, Iterable

# English stopwords (common small set; expand if needed)
STOPWORDS = frozenset("""
a an and are as at be but by for from has he i in is it its of on or that the
to was were will with this these those they them their there where when who
what which how why can could should would may might must shall do does did
done have had having been being not no nor so than too very just also only
into over under between against through during before after above below about
because while until if else any all each every some such other another one two
""".split())

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9']+")


def tokenize(
    text: str,
    min_len: int = 2,
    max_len: int = 30,
    remove_stopwords: bool = True,
) -> List[str]:
    """Lowercase, regex-extract alphanumeric tokens, filter length + stopwords."""
    if not text:
        return []
    tokens = [t.lower() for t in _TOKEN_RE.findall(text)]
    out: List[str] = []
    for t in tokens:
        if len(t) < min_len or len(t) > max_len:
            continue
        if remove_stopwords and t in STOPWORDS:
            continue
        out.append(t)
    return out


def tokenize_stream(texts: Iterable[str], **kwargs) -> Iterable[List[str]]:
    for t in texts:
        yield tokenize(t, **kwargs)
