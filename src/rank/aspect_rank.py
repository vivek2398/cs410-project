"""Sentiment-aware re-ranking.

Takes the top `pool` candidates of any retrieval run and re-scores them:

    final = (1 - wa - wq - wp) * relevance + wa * aspect_sentiment + wq * quality
            + wp * popularity

  relevance         retrieval score
  aspect_sentiment  mean over the query's aspects of the game's smoothed aspect score;
                    wa = 0 when the query names no aspect
  quality           share of positive reviews, shrunk toward the catalogue mean
                    (Bayesian average, prior worth `quality_prior` reviews)
  popularity        log of Steam's review count (recommendations_total), the usual public
                    proxy for sales (the dataset has no sales or owner figures). Steam omits
                    the field below ~100 reviews, so missing counts as 100; a few big games
                    are missing through collection gaps and are under-rated by this.
All four are min-max scaled to [0, 1] within the pool.

Games outside the pool keep their retrieval order below every pool member.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.aspects.lexicon import ASPECTS, LABELS


def _minmax(x: np.ndarray) -> np.ndarray:
    """Scale to [0, 1] within the pool, so each weight is a share of influence. (Raw aspect
    and quality scores sit in a narrow band and would barely move the ranking.)"""
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi > lo else np.full_like(x, 0.5, dtype=np.float64)


class AspectRanker:
    def __init__(self, games: pd.DataFrame, scores_path: Path, quality_prior: float = 10.0,
                 pool: int = 100, w_aspect: float = 0.3, w_quality: float = 0.15,
                 w_popularity: float = 0.1):
        self.pool, self.w_aspect, self.w_quality = pool, w_aspect, w_quality
        self.w_popularity = w_popularity
        self.aspects = list(ASPECTS)
        self.col = {a: j for j, a in enumerate(self.aspects)}
        row = pd.Series(np.arange(len(games)), index=games["appid"])

        t = pd.read_parquet(scores_path)
        t = t[t["appid"].isin(row.index)]
        # Games with no mention of an aspect get the aspect's prior mean (what smoothing
        # gives at n = 0), i.e. "no evidence either way".
        mu = (t["raw"] * t["n_reviews"]).groupby(t["aspect"]).sum() \
            / t.groupby("aspect")["n_reviews"].sum()
        self.S = np.tile(mu.reindex(self.aspects).fillna(0).to_numpy(), (len(games), 1))
        r, c = row.loc[t["appid"]].to_numpy(), t["aspect"].map(self.col).to_numpy()
        self.S[r, c] = t["score"].to_numpy()
        self.table = t.set_index(["appid", "aspect"]).sort_index()

        n = games["n_reviews"].to_numpy(dtype=float)
        v = games["pos_ratio"].fillna(0).to_numpy()
        mu_q = (v * n).sum() / n.sum()
        self.Q = (v * n + quality_prior * mu_q) / (n + quality_prior)
        self.P = np.log1p(games["recommendations_total"].fillna(100).to_numpy(dtype=float))

    def rerank(self, base: np.ndarray, aspects: list[str]) -> np.ndarray:
        base = base.astype(np.float64)
        ok = np.isfinite(base)
        order = np.argsort(-np.where(ok, base, -np.inf), kind="stable")
        cand = order[:min(self.pool, int(ok.sum()))]
        out = np.full(len(base), -np.inf)
        if len(cand) == 0:
            return out
        # Everything outside the pool: keep retrieval order, strictly below the pool.
        rest = order[len(cand):][ok[order[len(cand):]]]
        out[rest] = -1.0 - np.arange(len(rest)) / max(len(rest), 1)

        rel = _minmax(base[cand])
        wa = self.w_aspect if aspects else 0.0
        asp = _minmax(self.S[np.ix_(cand, [self.col[a] for a in aspects])].mean(axis=1)) \
            if aspects else 0.0
        wq, wp = self.w_quality, self.w_popularity
        out[cand] = ((1 - wa - wq - wp) * rel + wa * asp + wq * _minmax(self.Q[cand])
                     + wp * _minmax(self.P[cand]))
        return out

    def details(self, appid: int, aspects: list[str], top: int = 3, min_n: int = 3) -> list[dict]:
        """Aspect summaries for a result card: the queried aspects, or else the game's most
        discussed ones."""
        try:
            rows = self.table.loc[appid]
        except KeyError:
            return []
        if aspects:
            rows = rows.reindex(aspects).dropna(subset=["n_reviews"])
        else:
            rows = rows[rows["n_reviews"] >= min_n].sort_values("n_reviews", ascending=False)[:top]
        out = []
        for a, r in rows.iterrows():
            polar = int(r["n_pos"] + r["n_neg"])
            example = r["best_pos"] if r["raw"] >= 0 else r["best_neg"]
            out.append({
                "aspect": a, "label": LABELS[a], "n": int(r["n_reviews"]),
                "positive_pct": round(100 * r["n_pos"] / polar) if polar else None,
                "score": round(float(r["score"]), 3),
                "example": example if isinstance(example, str) else None,
            })
        return out
