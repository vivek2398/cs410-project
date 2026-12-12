"""Build the working corpus from the Steam Dataset 2025 CSV package.

Source: https://github.com/vintagedon/steam-dataset-2025 (Zenodo DOI 10.5281/zenodo.17266922),
file steam_dataset_2025_csv_package_v1.zip, extracted under data/raw/steam_dataset_2025_csv/.

Outputs (data/processed/):
  games.parquet    one row per game in the corpus, with clean English genres/categories
  reviews.parquet  English reviews for those games, markup stripped

Corpus rule: type == 'game' and at least --min-reviews English reviews. The dataset holds
at most ~100 reviews per app (first page of Steam's helpfulness ranking), so this
threshold mostly decides how reliable per-game aspect sentiment can be.

Usage: python -m src.data.prepare [--min-reviews 10]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "steam_dataset_2025_csv"
OUT = ROOT / "data" / "processed"

# The genres table mixes English names with rare localized duplicates (<0.1% of rows).
# Keep only the English Steam game genres; drop software genres and content descriptors.
GAME_GENRES = {
    "Action", "Adventure", "Casual", "Indie", "RPG", "Simulation", "Strategy",
    "Sports", "Racing", "Massively Multiplayer", "Free To Play", "Early Access",
}

# Categories useful for search and filtering (player modes, controls, accessibility).
# Store plumbing such as "Family Sharing" or "Steam Cloud" is left out.
USEFUL_CATEGORIES = {
    "Single-player", "Multi-player", "Co-op", "Online Co-op", "LAN Co-op",
    "Shared/Split Screen", "Shared/Split Screen Co-op", "Shared/Split Screen PvP",
    "PvP", "Online PvP", "LAN PvP", "MMO", "Cross-Platform Multiplayer",
    "Remote Play Together", "Full controller support", "Partial Controller Support",
    "VR Only", "VR Supported", "Steam Workshop", "Includes level editor",
    "Adjustable Difficulty", "Save Anytime", "Playable without Timed Input",
    "Mouse Only Option", "Keyboard Only Option", "Touch Only Option",
    "In-App Purchases", "Steam Achievements",
}

_BBCODE = re.compile(r"\[/?[a-zA-Z0-9*]+(?:=[^\]]*)?\]")  # [b], [h1], [url=...], [*]
_HTML = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")


def clean_text(s: str) -> str:
    s = _BBCODE.sub(" ", s)
    s = _HTML.sub(" ", s)
    return _WS.sub(" ", s).strip()


def labels(link_csv: str, lookup_csv: str, fk: str, keep: set[str]) -> pd.Series:
    """appid -> sorted list of English label names, restricted to `keep`."""
    link = pd.read_csv(RAW / link_csv)
    lookup = pd.read_csv(RAW / lookup_csv)
    lookup.columns = ["id", "name"]
    m = link.merge(lookup, left_on=fk, right_on="id")
    m = m[m["name"].isin(keep)]
    return m.groupby("appid")["name"].agg(lambda x: sorted(set(x)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-reviews", type=int, default=10,
                    help="minimum English reviews for a game to enter the corpus")
    ap.add_argument("--min-chars", type=int, default=20,
                    help="drop reviews shorter than this after cleaning")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    apps = pd.read_csv(RAW / "applications.csv", low_memory=False)
    apps = apps[apps["type"] == "game"]

    rev = pd.read_csv(
        RAW / "reviews.csv", low_memory=False,
        usecols=["recommendationid", "appid", "language", "review_text", "voted_up",
                 "votes_up", "votes_funny", "weighted_vote_score",
                 "author_playtime_at_review", "author_playtime_forever",
                 "timestamp_created", "written_during_early_access", "received_for_free"],
    )
    rev = rev[(rev["language"] == "english") & rev["appid"].isin(apps["appid"])]
    rev = rev.drop_duplicates("recommendationid").dropna(subset=["review_text"])
    rev["review_text"] = rev["review_text"].astype(str).map(clean_text)
    rev = rev[rev["review_text"].str.len() >= args.min_chars]

    counts = rev.groupby("appid").size()
    keep = counts[counts >= args.min_reviews].index
    rev = rev[rev["appid"].isin(keep)].drop(columns=["language"]).reset_index(drop=True)

    games = apps[apps["appid"].isin(keep)].copy()
    games["short_description"] = games["short_description"].fillna("").astype(str).map(clean_text)
    games["genres"] = games["appid"].map(
        labels("application_genres.csv", "genres.csv", "genre_id", GAME_GENRES))
    games["categories"] = games["appid"].map(
        labels("application_categories.csv", "categories.csv", "category_id", USEFUL_CATEGORIES))
    for col in ("genres", "categories"):
        games[col] = games[col].map(lambda v: v if isinstance(v, list) else [])

    # The materialized mat_supports_* columns are True for ~99.9% of games, which is wrong;
    # the application_platforms junction table (1=windows, 2=mac, 3=linux) is reliable.
    plat = pd.read_csv(RAW / "application_platforms.csv")
    for pid, col in ((1, "windows"), (2, "mac"), (3, "linux")):
        games[col] = games["appid"].isin(plat.loc[plat["platform_id"] == pid, "appid"])

    games = games.rename(columns={
        "mat_final_price": "price_cents", "mat_currency": "currency",
        "mat_pc_memory_min": "pc_memory_min", "mat_pc_memory_rec": "pc_memory_rec",
        "mat_pc_graphics_min": "pc_graphics_min", "mat_pc_graphics_rec": "pc_graphics_rec",
        "mat_pc_processor_min": "pc_processor_min", "mat_pc_processor_rec": "pc_processor_rec",
    })
    games["n_reviews"] = games["appid"].map(counts).astype(int)
    games["pos_ratio"] = games["appid"].map(rev.groupby("appid")["voted_up"].mean())
    games = games[[
        "appid", "name", "release_date", "is_free", "price_cents", "currency", "short_description",
        "genres", "categories", "windows", "mac", "linux", "metacritic_score",
        "recommendations_total", "n_reviews", "pos_ratio", "header_image",
        "pc_memory_min", "pc_memory_rec", "pc_graphics_min", "pc_graphics_rec",
        "pc_processor_min", "pc_processor_rec",
    ]].reset_index(drop=True)

    games.to_parquet(OUT / "games.parquet", index=False)
    rev.to_parquet(OUT / "reviews.parquet", index=False)

    print(f"games:   {len(games):,}")
    print(f"reviews: {len(rev):,}  (median {int(games['n_reviews'].median())} per game)")
    print(f"empty short_description: {(games['short_description'] == '').sum():,}")
    print(f"no genre after filtering: {(games['genres'].str.len() == 0).sum():,}")


if __name__ == "__main__":
    main()
