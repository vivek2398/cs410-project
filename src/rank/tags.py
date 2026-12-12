"""Tag-search baseline: what a store's filter sidebar gives you.

Query words are mapped to Steam genres/categories through a small phrase dictionary.
Games are ranked by how many of the requested labels they carry, then by popularity
(Steam recommendation count). Free text that maps to no label is ignored; that is the
weakness this baseline is meant to expose.

The dataset has no user-defined Steam tags (e.g. "roguelike", "cozy"), only the
~12 official genres and the feature categories, so this is a weaker baseline than
tag search on the live store.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

# phrase (regex, matched on lowercased query) -> label
PHRASES: list[tuple[str, str]] = [
    (r"\baction\b|\bshooter\b|\bfps\b|\bfighting\b|\bhack and slash\b", "Action"),
    (r"\badventure\b|\bexplor", "Adventure"),
    (r"\bcasual\b|\brelax|\bcozy\b|\bchill\b", "Casual"),
    (r"\bindie\b", "Indie"),
    (r"\brpg\b|\brole[- ]?playing\b", "RPG"),
    (r"\bsim(ulation|ulator)?s?\b", "Simulation"),
    (r"\bstrateg|\brts\b|\b4x\b|\btactic|\bturn[- ]based\b", "Strategy"),
    (r"\bsports?\b|\bfootball\b|\bsoccer\b|\bbasketball\b|\bgolf\b", "Sports"),
    (r"\bracing\b|\bracer\b|\bcars?\b|\bdriving\b", "Racing"),
    (r"\bmmo\b|\bmassively\b", "Massively Multiplayer"),
    (r"\bfree\b|\bf2p\b", "Free To Play"),
    (r"\bearly access\b", "Early Access"),
    (r"\bsingle[- ]?player\b|\bsolo\b|\balone\b", "Single-player"),
    (r"\bmulti[- ]?player\b|\bwith friends\b|\bonline\b", "Multi-player"),
    (r"\bco-?op\b|\bcooperative\b", "Co-op"),
    (r"\bonline co-?op\b", "Online Co-op"),
    (r"\bsplit[- ]?screen\b|\bcouch\b|\blocal (co-?op|multiplayer)\b", "Shared/Split Screen"),
    (r"\bpvp\b|\bcompetitive\b", "PvP"),
    (r"\bcontroller\b|\bgamepad\b", "Full controller support"),
    (r"\bvr\b|\bvirtual reality\b", "VR Supported"),
    (r"\bmods?\b|\bworkshop\b|\bmodding\b", "Steam Workshop"),
    (r"\blevel editor\b", "Includes level editor"),
    (r"\bdifficulty\b|\beasy mode\b", "Adjustable Difficulty"),
]
# A game with either label satisfies the request.
EQUIVALENT = {"VR Supported": {"VR Supported", "VR Only"},
              "Co-op": {"Co-op", "Online Co-op", "LAN Co-op", "Shared/Split Screen Co-op"}}


def query_labels(query: str) -> list[str]:
    q = query.lower()
    return sorted({label for pat, label in PHRASES if re.search(pat, q)})


def tag_scores(query: str, games: pd.DataFrame) -> np.ndarray:
    """Number of requested labels each game has, with popularity as a tie-breaker."""
    wanted = query_labels(query)
    have = [set(g) | set(c) for g, c in zip(games["genres"], games["categories"])]
    matches = np.array([sum(bool(EQUIVALENT.get(w, {w}) & h) for w in wanted) for h in have],
                       dtype=np.float64)
    pop = np.log1p(games["recommendations_total"].fillna(0).to_numpy())
    return matches + pop / (pop.max() + 1)      # popularity < 1, so it only breaks ties
