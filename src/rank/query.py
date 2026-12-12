"""Query understanding: split a request into referenced games and free text.

  "I've played Skyrim, what should I play next"        -> titles=[Skyrim],   text=""
  "games like Hollow Knight but with co-op"             -> titles=[Hollow Knight], text="co-op"
  "I'd like an action adventure game"                   -> titles=[],         text=<whole query>

Titles are only looked for after a cue ("played", "loved", "similar to", "like", but not
"I'd like" / "would like"), which keeps ordinary words in a free-text query from being mistaken for game names
(there are Steam games called "Hades", "Streamline" and "On The Job").

Each game gets several aliases from its official name, so "skyrim" and "witcher 3" match
"The Elder Scrolls V: Skyrim Special Edition" and "The Witcher 3: Wild Hunt".
"""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

import pandas as pd

from src.text import tokenize

CUE = re.compile(
    r"\b(?:i'?ve |i have |i )?(?:played|finished|beat|beaten|loved|enjoyed|liked|"
    r"fan of|similar to|in the vein of|(?<!'d )(?<!would )(?<!wd )like|after)\s+(.+)", re.I)
# Words that end the title part of the request: "Skyrim, what should I play next".
CLAUSE_BREAK = re.compile(r"[,.;:?!]|\b(?:and|but|or|what|which|so|now|then|because|with|"
                          r"though|any|anything|can|could|should|recommend|suggest|"
                          r"please|next|too|also|more|is|was|it|that)\b", re.I)
EDITION = re.compile(
    r"\s+(?:game of the year|goty|special|definitive|complete|enhanced|anniversary|deluxe|"
    r"ultimate|legendary|gold|premium|standard|digital|royal|director s cut|"
    r"directors cut|remastered|remaster|remake|hd|vr|\d{4})(?: edition)?$")
SEQUEL = re.compile(r"\d{1,2}|ii|iii|iv|vi|vii|viii|ix|x")
# Request phrasing, not content: dropped when deciding whether free text remains.
FILLER = set(tokenize(
    "i've i have played play what should next recommend recommendation suggest something "
    "anything similar like games game want looking love loved enjoyed liked finished beat "
    "fan more else please give me some new good great thanks after vein stuff titles lot lots "
    "hours recently much"))


def norm(s: str) -> str:
    s = s.lower().replace("&", " and ")
    s = re.sub(r"[™®©]", "", s)
    s = re.sub(r"'", "", s)
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def aliases(name: str) -> set[str]:
    """Normalised names a player might use for a game."""
    parts = [name] + re.split(r"\s*(?::| - | – | — )\s*", name)
    out = set()
    for p in parts:
        a = norm(p)
        while a:
            out.add(a)
            if a.startswith("the "):
                out.add(a[4:])
            stripped = EDITION.sub("", a)
            if stripped == a:
                break
            a = stripped
    return {a for a in out if len(a) >= 3}


@dataclass
class ParsedQuery:
    raw: str
    titles: list[int] = field(default_factory=list)       # row indices into games
    matched: list[str] = field(default_factory=list)      # alias that matched, per title
    text: str = ""                                         # free text left after titles

    @property
    def has_text(self) -> bool:
        return any(t not in FILLER for t in tokenize(self.text))


class QueryParser:
    def __init__(self, games: pd.DataFrame, common_words: set[str]):
        """common_words: stemmed words too frequent to be a one-word title on their own."""
        pop = games["recommendations_total"].fillna(0).to_numpy()
        self.alias_rows: dict[str, list[int]] = defaultdict(list)
        for i, name in enumerate(games["name"]):
            for a in aliases(name):
                self.alias_rows[a].append(i)
        for a in self.alias_rows:                           # most popular edition first
            self.alias_rows[a].sort(key=lambda i: -pop[i])
        self.common = common_words
        self.max_words = 8

    def _match(self, segment: str) -> tuple[str, list[str]] | None:
        """Longest alias inside `segment`, preferring earlier ones.
        Returns (alias, the segment's other words)."""
        words = norm(segment).split()
        for n in range(min(self.max_words, len(words)), 0, -1):
            for s in range(len(words) - n + 1):
                cand = " ".join(words[s:s + n])
                if cand not in self.alias_rows:
                    continue
                if n == 1 and (set(tokenize(cand)) <= self.common or not tokenize(cand)):
                    continue
                # "portal 2" when only "Portal" is in the corpus: a different game, not a match.
                if s + n < len(words) and SEQUEL.fullmatch(words[s + n]):
                    continue
                return cand, words[:s] + words[s + n:]
        return None

    def parse(self, query: str) -> ParsedQuery:
        pq = ParsedQuery(raw=query)
        leftovers = []
        rest = query
        while (m := CUE.search(rest)):
            leftovers.append(rest[:m.start()])
            tail = m.group(1)
            # Titles sit in the leading clauses after the cue: "Skyrim and Witcher 3, but ..."
            pieces = re.split(r"(\s*(?:,|\band\b|\b&\b)\s*)", tail)
            consumed = 0
            for piece in pieces:
                if not piece.strip() or re.fullmatch(r"\s*(?:,|\band\b|&)\s*", piece):
                    consumed += len(piece)
                    continue
                head = CLAUSE_BREAK.split(piece, maxsplit=1)[0]
                hit = self._match(head)
                if hit is None:
                    break
                alias, others = hit
                leftovers.append(" ".join(others))      # "the story in" Disco Elysium
                row = self.alias_rows[alias][0]
                if row not in pq.titles:
                    pq.titles.append(row)
                    pq.matched.append(alias)
                consumed += len(piece)
                if len(head) < len(piece):                  # clause break inside piece
                    consumed -= len(piece) - len(head)
                    break
            rest = tail[consumed:]
        leftovers.append(rest)
        pq.text = re.sub(r"\s+", " ", " ".join(leftovers)).strip(" ,.;")
        if not pq.titles:
            pq.text = query
        return pq

    def same_game(self, alias: str) -> list[int]:
        """Every edition sharing the matched alias (Skyrim, Skyrim SE, Skyrim VR)."""
        return self.alias_rows.get(alias, [])
