"""Dense retrieval with sentence embeddings (BAAI/bge-small-en-v1.5).

Two kinds of vectors:
  - one per game for its store text (name, genres, short description)
  - one per review

A game's dense score mixes both: how well the query matches what the game says about
itself, and how well it matches the best few things players say about it:

    dense(g) = desc_weight * cos(q, desc_g) + (1 - desc_weight) * mean(top-k cos(q, review))

Embedding reviews one by one (rather than one long concatenated document per game)
avoids the model's 512-token cut-off and lets a single on-point review surface a game.
Search is a brute-force matrix product; at ~300k x 384 that takes milliseconds,
so no ANN library is needed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.sparse as sp

MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def load_model():
    import torch
    from sentence_transformers import SentenceTransformer
    device = "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu")
    model = SentenceTransformer(MODEL_NAME, device=device)
    model.max_seq_length = 256      # covers ~90% of reviews; long rants get truncated
    return model


def encode(model, texts: list[str], batch_size: int = 128, progress: bool = False) -> np.ndarray:
    return model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=progress).astype(np.float16)


class DenseIndex:
    def __init__(self, game_emb, appids, review_emb, review_game, model=None):
        # Stored as fp16 on disk; held as fp32 in memory because numpy has no fast fp16 matmul.
        self.game_emb = np.asarray(game_emb, dtype=np.float32)   # (n_games, dim), aligned with appids
        self.appids = appids
        self.review_emb = np.asarray(review_emb, dtype=np.float32)  # (n_reviews, dim)
        self.review_game = review_game    # (n_reviews,) row index into appids
        self._model = model

    @property
    def model(self):
        if self._model is None:
            self._model = load_model()
        return self._model

    def embed_query(self, query: str) -> np.ndarray:
        return encode(self.model, [QUERY_PREFIX + query])[0].astype(np.float32)

    def score(self, query: str, desc_weight: float = 0.5, top_k: int = 3) -> np.ndarray:
        return self.score_vec(self.embed_query(query), desc_weight, top_k)

    def score_vec(self, q: np.ndarray, desc_weight: float = 0.5, top_k: int = 3) -> np.ndarray:
        desc = self.game_emb @ q
        rsim = self.review_emb @ q
        return desc_weight * desc + (1 - desc_weight) * self._topk_mean(rsim, top_k)

    def profiles(self) -> tuple[np.ndarray, np.ndarray]:
        """Unit vectors for "more like this game": (store-text vectors, mean-review vectors).

        Review vectors say how a game plays; store-text vectors include the game's name,
        so on their own they pull in look-alike titles (Hollow Knight -> Scarlet Hollow).
        """
        n = len(self.appids)
        m = len(self.review_game)
        member = sp.csr_matrix((np.ones(m, dtype=np.float32), (self.review_game, np.arange(m))),
                               shape=(n, m))                          # game x review indicator
        rev = np.asarray(member @ self.review_emb)
        rev /= np.maximum(np.linalg.norm(rev, axis=1, keepdims=True), 1e-9)
        desc = self.game_emb / np.maximum(np.linalg.norm(self.game_emb, axis=1, keepdims=True), 1e-9)
        return desc, rev

    def _topk_mean(self, rsim: np.ndarray, k: int) -> np.ndarray:
        """Mean of each game's k highest review similarities (fewer if it has < k)."""
        order = np.lexsort((-rsim, self.review_game))       # by game, then sim desc
        g = self.review_game[order]
        starts = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
        rank = np.arange(len(g)) - np.repeat(starts, np.diff(np.r_[starts, len(g)]))
        keep = order[rank < k]
        n = len(self.appids)
        total = np.bincount(self.review_game[keep], weights=rsim[keep], minlength=n)
        count = np.bincount(self.review_game[keep], minlength=n)
        return (total / np.maximum(count, 1)).astype(np.float32)

    def save(self, d: Path) -> None:
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "dense_game_emb.npy", self.game_emb.astype(np.float16))
        np.save(d / "dense_appids.npy", self.appids)
        np.save(d / "dense_review_emb.npy", self.review_emb.astype(np.float16))
        np.save(d / "dense_review_game.npy", self.review_game)

    @classmethod
    def load(cls, d: Path) -> "DenseIndex":
        return cls(np.load(d / "dense_game_emb.npy"), np.load(d / "dense_appids.npy"),
                   np.load(d / "dense_review_emb.npy"),
                   np.load(d / "dense_review_game.npy"))
