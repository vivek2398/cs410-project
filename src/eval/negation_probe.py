"""Probe: how does each method handle negated requests ("RPG that is not grindy")?

Bag-of-words retrieval drops the negation and matches the very thing the user wants to avoid
("not grindy" -> the term `grindi`). Aspect re-ranking reads the request as "players should
not complain about grind". This script measures, for each method's top-k, what reviews say
about the negated aspect:

  score    mean smoothed aspect sentiment of the top-k (higher = fewer complaints)
  flagged  how many of the top-k are clear offenders: >= 3 reviews mention the aspect and
           most of those are negative
  talk     mean share of each game's reviews that mention the aspect at all

This is an automatic proxy, not a relevance judgement: a method could pass it by returning
games that avoid the aspect but ignore the rest of the query, so the top results are printed
for inspection. Relevance proper is measured with the judged query set (P@10 / NDCG@10).

Usage: python -m src.eval.negation_probe [-k 10] [--show 5]
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.rank.search import Searcher

# (query, negated aspect). The last one asks for a difficulty *level*, which aspect
# sentiment does not model; it is a control expected to show no real improvement.
QUERIES = [
    ("RPG that is not grindy", "grind"),
    ("survival game that is not repetitive", "grind"),
    ("MMO without pay to win", "value"),
    ("free to play game with no microtransactions", "value"),
    ("open world game without bugs", "performance"),
    ("shooter that does not crash", "performance"),
    ("multiplayer game without cheaters", "multiplayer"),
    ("horror game that is not too short", "length"),
    ("story game where the ending is not disappointing", "story"),
    ("roguelike that is not too hard", "difficulty"),
]
METHODS = ("tag", "bm25", "dense", "hybrid", "aspect")


def measure(s: Searcher, appids: list[int], aspect: str) -> dict:
    j = s.aspect.col[aspect]
    rows = s.games.index[s.games["appid"].isin(appids)]
    t = s.aspect.table
    flagged, talk = 0, []
    for a in appids:
        if (a, aspect) in t.index:
            r = t.loc[(a, aspect)]
            flagged += int(r["n_reviews"] >= 3 and r["n_neg"] > r["n_pos"])
            talk.append(r["salience"])
        else:
            talk.append(0.0)
    return {"score": float(s.aspect.S[rows, j].mean()), "flagged": flagged,
            "talk": float(np.mean(talk))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", type=int, default=10)
    ap.add_argument("--show", type=int, default=5, help="top results printed per method")
    args = ap.parse_args()
    s = Searcher()
    rows = []
    for q, aspect in QUERIES:
        print(f"\n=== {q!r}  (negated aspect: {aspect})")
        for m in METHODS:
            res = s.search(q, m, args.k)
            r = measure(s, res["appid"].tolist(), aspect)
            rows.append({"query": q, "method": m, **r})
            names = ", ".join(n[:28] for n in res["name"][:args.show])
            print(f"  {m:7} score {r['score']:+.2f}  flagged {r['flagged']:2d}/{args.k}  "
                  f"talk {r['talk']:.2f} | {names}")
    df = pd.DataFrame(rows)
    ctrl = QUERIES[-1][0]
    print(f"\n=== mean over the {len(QUERIES) - 1} negation queries (control excluded)")
    print(df[df["query"] != ctrl].groupby("method")[["score", "flagged", "talk"]].mean()
          .reindex(METHODS).round(2).to_string())


if __name__ == "__main__":
    main()
