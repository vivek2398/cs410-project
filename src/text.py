"""Shared tokenizer for BM25 and query parsing: lowercase, alphanumeric tokens,
stopwords removed, Porter-stemmed."""
from __future__ import annotations

import re
from functools import lru_cache

from nltk.stem import PorterStemmer

_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_stemmer = PorterStemmer()

# Standard English stopwords, plus words that appear in nearly every game review
# and carry no retrieval signal.
STOPWORDS = frozenset("""
a about above after again against all am an and any are as at be because been before being
below between both but by can could did do does doing down during each few for from further
had has have having he her here hers herself him himself his how i if in into is it its itself
just me more most my myself no nor not now of off on once only or other our ours ourselves out
over own same she should so some such than that the their theirs them themselves then there
these they this those through to too under until up very was we were what when where which
while who whom why will with would you your yours yourself yourselves i'm it's don't can't
dont im ive i've you're isn't doesn't didn't won't wont also get got really even
game games play played playing
""".split())


@lru_cache(maxsize=200_000)
def _stem(tok: str) -> str:
    return _stemmer.stem(tok)


def tokenize(text: str) -> list[str]:
    toks = _TOKEN.findall(text.lower())
    return [_stem(t) for t in toks if t not in STOPWORDS and len(t) > 1]
