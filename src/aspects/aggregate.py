"""Aggregate aspect mentions into one sentiment score per (game, aspect).

    mention polarity     p_pos - p_neg                          in [-1, 1]
    review polarity      mean over that review's mentions of the aspect
                         (a review repeating "combat is bad" 4 times counts once)
    game score           Bayesian average over reviews, shrunk toward the aspect's mean
                         over all games:  (sum_r pol_r + m * mu_aspect) / (n + m)

With reviews capped at ~100 per game (often far fewer), the shrinkage matters: a game
with one glowing story mention lands near the global average, not at the top.

Output: data/processed/aspect_scores.parquet
    appid, aspect, n_reviews (mentioning the aspect), n_pos, n_neg,
    raw (unsmoothed mean polarity), score (smoothed, [-1, 1]), salience (share of the
    game's reviews that mention the aspect), best_pos / best_neg (example sentences)

Usage: python -m src.aspects.aggregate [--prior 5]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.aspects.lexicon import still_matches

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
POLAR = 0.3     # |review polarity| above this counts as a clearly positive/negative review


def aggregate(mentions: pd.DataFrame, games: pd.DataFrame, prior: float) -> pd.DataFrame:
    # Re-apply the current lexicon: drops mentions of phrases removed since extraction.
    keep = [still_matches(a, s) for a, s in zip(mentions["aspect"], mentions["sentence"])]
    m = mentions[keep].assign(pol=lambda d: d["p_pos"] - d["p_neg"])
    per_review = m.groupby(["appid", "aspect", "review_idx"], as_index=False)["pol"].mean()
    per_review["is_pos"] = per_review["pol"] > POLAR
    per_review["is_neg"] = per_review["pol"] < -POLAR
    g = per_review.groupby(["appid", "aspect"]).agg(
        n_reviews=("pol", "size"), pol_sum=("pol", "sum"),
        n_pos=("is_pos", "sum"), n_neg=("is_neg", "sum"),
    ).reset_index()
    g["n_mentions"] = m.groupby(["appid", "aspect"]).size().reindex(
        pd.MultiIndex.from_frame(g[["appid", "aspect"]])).to_numpy()
    # Prior mean per aspect: average review polarity across all games (players are, e.g.,
    # much harsher about performance than about music, so one global prior would be unfair).
    mu = per_review.groupby("aspect")["pol"].mean()
    g["raw"] = g["pol_sum"] / g["n_reviews"]
    g["score"] = (g["pol_sum"] + prior * g["aspect"].map(mu)) / (g["n_reviews"] + prior)
    g["salience"] = g["n_reviews"] / g["appid"].map(games.set_index("appid")["n_reviews"])

    # Example sentences for the UI: the most confidently positive and negative mention.
    def best(col: str) -> pd.Series:
        idx = m.groupby(["appid", "aspect"])[col].idxmax()
        out = m.loc[idx, ["appid", "aspect", "sentence", col]]
        out.loc[out[col] < 0.8, "sentence"] = None           # only show clear examples
        return out.set_index(["appid", "aspect"])["sentence"]

    g = g.set_index(["appid", "aspect"])
    g["best_pos"], g["best_neg"] = best("p_pos"), best("p_neg")
    return g.reset_index().drop(columns="pol_sum")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prior", type=float, default=5.0, help="prior strength, in reviews")
    args = ap.parse_args()
    parts = sorted((PROCESSED / "aspect_mentions").glob("part-*.parquet"))
    mentions = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    games = pd.read_parquet(PROCESSED / "games.parquet", columns=["appid", "n_reviews"])
    scores = aggregate(mentions, games, args.prior)
    print(f"dropped by current lexicon: {len(mentions) - scores['n_mentions'].sum():,}")
    scores.to_parquet(PROCESSED / "aspect_scores.parquet", index=False)
    print(f"{len(parts)} parts, {len(mentions):,} mentions -> {len(scores):,} (game, aspect) "
          f"scores over {scores['appid'].nunique():,} games")
    print(scores.groupby("aspect").agg(games=("appid", "size"), mean_score=("score", "mean"),
                                       median_n=("n_reviews", "median")).round(3).to_string())


if __name__ == "__main__":
    main()
