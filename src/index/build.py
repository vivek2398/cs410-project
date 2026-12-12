"""Build the BM25 and dense indexes from data/processed/*.parquet into data/index/.

Usage: python -m src.index.build [--only bm25|dense]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.index.bm25 import BM25Index
from src.index.dense import DenseIndex, encode, load_model

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
INDEX = ROOT / "data" / "index"


def store_text(g: pd.Series) -> str:
    """What the store says about a game: name, genres, categories, short description."""
    return ". ".join(filter(None, [
        g["name"], ", ".join(g["genres"]), ", ".join(g["categories"]), g["short_description"],
    ]))


def build_bm25(games: pd.DataFrame, reviews: pd.DataFrame, store_boost: int) -> None:
    # One document per game. Reviews are ~95% of the text, so the store text is repeated
    # `store_boost` times to keep the game's own description from being drowned out.
    rev_text = reviews.groupby("appid")["review_text"].agg(" ".join)
    docs = [" ".join([store_text(g)] * store_boost + [rev_text.get(g["appid"], "")])
            for _, g in games.iterrows()]
    t = time.time()
    idx = BM25Index.build(docs, games["appid"].to_numpy())
    idx.save(INDEX)
    print(f"bm25: {idx.W.shape[0]:,} docs, {idx.W.shape[1]:,} terms, {time.time() - t:.0f}s")


def build_dense(games: pd.DataFrame, reviews: pd.DataFrame) -> None:
    model = load_model()
    t = time.time()
    game_emb = encode(model, [store_text(g) for _, g in games.iterrows()], progress=True)
    # Sorting by length keeps padding low within each batch, which speeds encoding a lot.
    texts = reviews["review_text"].tolist()
    order = np.argsort([len(x) for x in texts])
    emb_sorted = encode(model, [texts[i] for i in order], progress=True)
    review_emb = np.empty_like(emb_sorted)
    review_emb[order] = emb_sorted

    row_of = pd.Series(np.arange(len(games)), index=games["appid"])
    review_game = row_of.loc[reviews["appid"]].to_numpy()
    DenseIndex(game_emb, games["appid"].to_numpy(), review_emb, review_game).save(INDEX)
    print(f"dense: {len(games):,} games + {len(reviews):,} reviews, {time.time() - t:.0f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["bm25", "dense"])
    ap.add_argument("--store-boost", type=int, default=3)
    args = ap.parse_args()
    games = pd.read_parquet(PROCESSED / "games.parquet")
    reviews = pd.read_parquet(PROCESSED / "reviews.parquet", columns=["appid", "review_text"])
    if args.only in (None, "bm25"):
        build_bm25(games, reviews, args.store_boost)
    if args.only in (None, "dense"):
        build_dense(games, reviews)


if __name__ == "__main__":
    main()
