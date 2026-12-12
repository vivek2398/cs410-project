"""Okapi BM25 over one document per game, stored as a sparse doc x term weight matrix.

Precomputing the full BM25 weight for every (doc, term) pair means a query is just a
sum of a few sparse columns, so scoring all ~11k games takes a few milliseconds.

    w(d, t) = idf(t) * tf(d,t) * (k1 + 1) / (tf(d,t) + k1 * (1 - b + b * |d| / avgdl))
    idf(t)  = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))       (Lucene's non-negative form)
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from src.text import tokenize


class BM25Index:
    def __init__(self, weights: sp.csc_matrix, vocab: dict[str, int], appids: np.ndarray):
        self.W = weights            # docs x terms, CSC so column slices are cheap
        self.vocab = vocab
        self.appids = appids        # row i of W is game appids[i]

    @classmethod
    def build(cls, docs: list[str], appids: np.ndarray, k1: float = 1.2, b: float = 0.75):
        vocab: dict[str, int] = {}
        rows, cols, vals, lengths = [], [], [], []
        for i, doc in enumerate(docs):
            toks = tokenize(doc)
            lengths.append(len(toks))
            for term, tf in Counter(toks).items():
                rows.append(i)
                cols.append(vocab.setdefault(term, len(vocab)))
                vals.append(tf)
        tf = sp.csr_matrix((np.array(vals, dtype=np.float32), (rows, cols)),
                           shape=(len(docs), len(vocab)))

        n = len(docs)
        df = np.bincount(tf.indices, minlength=len(vocab))
        idf = np.log1p((n - df + 0.5) / (df + 0.5)).astype(np.float32)
        dl = np.asarray(lengths, dtype=np.float32)
        norm = k1 * (1 - b + b * dl / dl.mean())            # per-document

        w = tf.copy()
        row_of = np.repeat(np.arange(n), np.diff(tf.indptr))
        w.data = idf[tf.indices] * tf.data * (k1 + 1) / (tf.data + norm[row_of])
        return cls(w.tocsc(), vocab, np.asarray(appids))

    def score(self, query: str) -> np.ndarray:
        """BM25 score of every game for `query` (aligned with self.appids)."""
        q = Counter(t for t in tokenize(query) if t in self.vocab)
        if not q:
            return np.zeros(self.W.shape[0], dtype=np.float32)
        cols = [self.vocab[t] for t in q]
        qtf = np.array([q[t] for t in q], dtype=np.float32)
        return np.asarray(self.W[:, cols] @ qtf).ravel()

    def save(self, d: Path) -> None:
        d.mkdir(parents=True, exist_ok=True)
        sp.save_npz(d / "bm25_weights.npz", self.W)
        np.save(d / "bm25_appids.npy", self.appids)
        (d / "bm25_vocab.json").write_text(json.dumps(self.vocab))

    @classmethod
    def load(cls, d: Path) -> "BM25Index":
        return cls(sp.load_npz(d / "bm25_weights.npz").tocsc(),
                   json.loads((d / "bm25_vocab.json").read_text()),
                   np.load(d / "bm25_appids.npy"))
