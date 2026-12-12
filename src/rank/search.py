"""One interface over every retrieval method, used by the CLI, the web app and evaluation.

Methods
  tag     baseline: genre/category matching + popularity          (src/rank/tags.py)
  bm25    baseline: Okapi BM25 over store text + reviews           (src/index/bm25.py)
  dense   bge-small embeddings of store text + reviews             (src/index/dense.py)
  hybrid  reciprocal rank fusion of bm25 and dense
  aspect  hybrid, re-ranked by review sentiment on the query's aspects, overall quality
          and popularity
          (src/rank/aspect_rank.py)

Usage: python -m src.rank.search "relaxing farming game with a good story" [--method all]
                                 [--platforms mac linux] [-k 10]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.index.bm25 import BM25Index
from src.aspects.lexicon import LABELS, query_aspects
from src.index.dense import DenseIndex
from src.rank.aspect_rank import AspectRanker
from src.rank.query import QueryParser
from src.rank.tags import query_labels, tag_scores

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
INDEX = ROOT / "data" / "index"
METHODS = ("tag", "bm25", "dense", "hybrid", "aspect")
PLATFORMS = ("windows", "mac", "linux")


def ranks(scores: np.ndarray) -> np.ndarray:
    """1-based rank of each item (1 = highest score)."""
    r = np.empty(len(scores), dtype=np.int64)
    r[np.argsort(-scores, kind="stable")] = np.arange(1, len(scores) + 1)
    return r


class Searcher:
    pool_size = 200          # candidates kept from "similar to <game>" before text re-ranking
    review_sim_weight = 0.7  # game-to-game similarity: review vectors vs store-text vectors

    def __init__(self, load_dense: bool = True):
        self.games = pd.read_parquet(PROCESSED / "games.parquet")
        self.bm25 = BM25Index.load(INDEX)
        assert (self.bm25.appids == self.games["appid"].to_numpy()).all(), "rebuild indexes"
        self.dense = None
        if load_dense and (INDEX / "dense_review_emb.npy").exists():
            self.dense = DenseIndex.load(INDEX)
            assert (self.dense.appids == self.games["appid"].to_numpy()).all(), "rebuild indexes"
        self.aspect = None
        if (PROCESSED / "aspect_scores.parquet").exists():
            self.aspect = AspectRanker(self.games, PROCESSED / "aspect_scores.parquet")
        self._rec_ready = False

    def _init_recommend(self) -> None:
        """Extra state for recommend(): title parser, game profiles, review texts."""
        if self._rec_ready:
            return
        if self.dense is None:
            raise RuntimeError("recommend() needs the dense index")
        W = self.bm25.W
        df = np.diff(W.indptr) / W.shape[0]                       # CSC: nnz per term
        common = {t for t, j in self.bm25.vocab.items() if df[j] > 0.05}
        self.parser = QueryParser(self.games, common)
        self.prof_desc, self.prof_rev = self.dense.profiles()
        self.reviews = pd.read_parquet(PROCESSED / "reviews.parquet",
                                       columns=["appid", "review_text", "voted_up"])
        assert len(self.reviews) == len(self.dense.review_game), "rebuild dense index"
        rg = self.dense.review_game
        self._rev_order = np.argsort(rg, kind="stable")
        self._rev_start = np.searchsorted(rg[self._rev_order], np.arange(len(self.games) + 1))
        self._rec_ready = True

    def scores(self, query: str, method: str, rrf_k: int = 60,
               mask: np.ndarray | None = None) -> np.ndarray:
        """Score every game. `mask` (games allowed) matters only for `aspect`, so that its
        re-ranking pool is drawn from eligible games."""
        if method == "tag":
            return tag_scores(query, self.games)
        if method == "bm25":
            return self.bm25.score(query)
        if self.dense is None:
            raise RuntimeError("dense index not built: python -m src.index.build --only dense")
        if method == "dense":
            return self.dense.score(query)
        if method == "hybrid":
            # RRF: rank-based, so BM25's unbounded scores and cosine similarities need no
            # normalisation before fusing. k=60 is the value from Cormack et al. (2009).
            return (1.0 / (rrf_k + ranks(self.bm25.score(query)))
                    + 1.0 / (rrf_k + ranks(self.dense.score(query))))
        if method == "aspect":
            if self.aspect is None:
                raise RuntimeError("no aspect scores: run src.aspects.extract and .aggregate")
            base = self.scores(query, "hybrid", rrf_k)
            if mask is not None:
                base = np.where(mask, base, -np.inf)
            return self.aspect.rerank(base, query_aspects(query))
        raise ValueError(f"unknown method {method!r}")

    def recommend(self, query: str, k: int = 10, platforms: list[str] | None = None,
                  use_aspects: bool = True) -> dict:
        """End-user entry point. Free text -> hybrid search. If the query names games the
        user has played ("I've played Skyrim"), rank by similarity to those games instead,
        fused with hybrid search on whatever text is left ("...but with co-op")."""
        self._init_recommend()
        pq = self.parser.parse(query)
        exclude = np.zeros(len(self.games), dtype=bool)

        if pq.titles:
            # Similarity to the named games: mostly how players describe them, partly the
            # store text. Several titles -> average of their vectors.
            rv = self.prof_rev[pq.titles].mean(axis=0)
            dv = self.prof_desc[pq.titles].mean(axis=0)
            sim = self.review_sim_weight * (self.prof_rev @ rv) \
                + (1 - self.review_sim_weight) * (self.prof_desc @ dv)
            ref = rv / np.linalg.norm(rv)
            for alias in pq.matched:                  # the game itself and its other editions
                exclude[self.parser.same_game(alias)] = True
            exclude[pq.titles] = True
            if pq.has_text:
                # The named game defines the candidates; the extra text ("...but with co-op")
                # re-orders them. Fusing over the whole catalogue instead lets generic co-op
                # games crowd out anything resembling the named game.
                qv = self.dense.embed_query(pq.text)
                text = self._hybrid_vec(pq.text, qv)
                pool = np.zeros(len(sim), dtype=bool)
                pool[np.argsort(-np.where(exclude, -np.inf, sim))[:self.pool_size]] = True
                scores = np.where(pool, 1.0 / (60 + ranks(sim)) + 1.0 / (60 + ranks(text)), -np.inf)
                evidence = qv
            else:
                scores, evidence = sim, ref
        else:
            evidence = self.dense.embed_query(query)
            scores = self._hybrid_vec(query, evidence)

        s = np.where(exclude, -np.inf, scores.astype(np.float64))
        if platforms:
            s = np.where(self.games[list(platforms)].any(axis=1).to_numpy(), s, -np.inf)
        aspects = query_aspects(pq.text if pq.titles else query)
        if self.aspect is not None and use_aspects:
            s = np.where(np.isfinite(s), self.aspect.rerank(s, aspects), -np.inf)
        top = np.argsort(-s, kind="stable")[:k]
        top = top[np.isfinite(s[top])]

        rsim = self.dense.review_emb @ evidence
        results = [self._card(i, rsim, aspects) for i in top]
        return {
            "query": query,
            "similar_to": [self.games["name"].iat[i] for i in pq.titles],
            "text": pq.text if (pq.has_text or not pq.titles) else "",
            "aspects": [{"aspect": a, "label": LABELS[a]} for a in aspects],
            "platforms": platforms or [],
            "results": results,
        }

    def _hybrid_vec(self, query: str, qv: np.ndarray) -> np.ndarray:
        return (1.0 / (60 + ranks(self.bm25.score(query)))
                + 1.0 / (60 + ranks(self.dense.score_vec(qv))))

    def _card(self, i: int, rsim: np.ndarray, aspects: list[str]) -> dict:
        g = self.games.iloc[i]
        rows = self._rev_order[self._rev_start[i]:self._rev_start[i + 1]]
        best = rows[np.argmax(rsim[rows])] if len(rows) else None
        if g["is_free"]:
            price = "Free"
        elif g["currency"] == "USD" and pd.notna(g["price_cents"]):
            price = f"${g['price_cents'] / 100:.2f}"
        else:
            price = None
        snippet = None
        if best is not None:
            t = self.reviews["review_text"].iat[best]
            snippet = {"text": t if len(t) <= 320 else t[:317].rsplit(" ", 1)[0] + "…",
                       "positive": bool(self.reviews["voted_up"].iat[best])}
        return {
            "appid": int(g["appid"]), "name": g["name"],
            "url": f"https://store.steampowered.com/app/{int(g['appid'])}/",
            "image": g["header_image"], "genres": list(g["genres"]),
            "description": g["short_description"], "price": price,
            "platforms": [p for p in PLATFORMS if g[p]],
            "positive_pct": None if pd.isna(g["pos_ratio"]) else round(100 * g["pos_ratio"]),
            "n_reviews": int(g["n_reviews"]),
            "steam_reviews": None if pd.isna(g["recommendations_total"])
            else int(g["recommendations_total"]),
            "release_date": None if pd.isna(g["release_date"]) else str(g["release_date"]),
            "review": snippet,
            "aspects": self.aspect.details(int(g["appid"]), aspects) if self.aspect else [],
        }

    def search(self, query: str, method: str = "hybrid", k: int = 10,
               platforms: list[str] | None = None) -> pd.DataFrame:
        """Top-k games. `platforms`: the systems the user owns; a game qualifies if it
        runs on at least one of them."""
        ok = self.games[list(platforms)].any(axis=1).to_numpy() if platforms else None
        s = self.scores(query, method, mask=ok).astype(np.float64)
        if ok is not None:
            s = np.where(ok, s, -np.inf)
        top = np.argsort(-s, kind="stable")[:k]
        top = top[np.isfinite(s[top])]
        out = self.games.iloc[top][["appid", "name", "genres", "n_reviews", "pos_ratio"]].copy()
        out.insert(0, "rank", np.arange(1, len(out) + 1))
        out["score"] = s[top]
        return out.reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--method", choices=METHODS + ("all",), default="all")
    ap.add_argument("--platforms", nargs="*", choices=PLATFORMS)
    ap.add_argument("-k", type=int, default=10)
    args = ap.parse_args()

    methods = METHODS if args.method == "all" else (args.method,)
    s = Searcher(load_dense=any(m in ("dense", "hybrid", "aspect") for m in methods))
    if s.dense is None:
        methods = tuple(m for m in methods if m in ("tag", "bm25"))
    if s.aspect is None:
        methods = tuple(m for m in methods if m != "aspect")
    print(f"query: {args.query!r}   tag labels: {query_labels(args.query)}   "
          f"aspects: {query_aspects(args.query)}")
    for m in methods:
        res = s.search(args.query, m, args.k, args.platforms)
        print(f"\n[{m}]")
        for r in res.itertuples():
            print(f"  {r.rank:2d}. {r.name[:45]:45s} {', '.join(r.genres)[:40]:40s} {r.score:8.3f}")


if __name__ == "__main__":
    main()
