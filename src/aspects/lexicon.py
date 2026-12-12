"""Aspect inventory: what players talk about, with seed phrases that signal each aspect.

Phrases are regexes matched case-insensitively on word boundaries against one sentence
(or a query). Ambiguous words are only accepted in unambiguous phrases, e.g. "short" only
as "too short" / "short game" (never "in short"), "runs" only as "runs well/badly".
Hand-written rather than learned, so every aspect assignment can be explained.
"""
from __future__ import annotations

import re

ASPECTS: dict[str, list[str]] = {
    "story": [
        r"story(?:line|lines|telling)?", r"stories", r"plot", r"narrative", r"writing",
        r"well[- ]written", r"dialogue", r"characters?", r"character development", r"lore",
        r"endings?", r"quests?", r"quest ?lines?", r"cutscenes?", r"protagonist", r"villain",
    ],
    "combat": [
        r"combat", r"fighting", r"fights?", r"battles?", r"boss(?:es)?", r"boss fights?",
        r"weapons?", r"gunplay", r"shooting", r"gun ?feel", r"enem(?:y|ies)", r"enemy ai",
        r"parry(?:ing)?", r"dodg(?:e|ing)", r"melee", r"hack and slash",
    ],
    "graphics": [
        r"graphics?", r"visuals?", r"visually", r"art ?style", r"art direction", r"artwork",
        r"pixel art", r"animations?", r"textures?", r"aesthetics?", r"lighting",
        r"looks (?:beautiful|gorgeous|great|amazing|good|stunning|bad|ugly|dated|nice)",
    ],
    "sound": [
        r"music", r"soundtrack", r"ost", r"sound design", r"sound effects?", r"sfx", r"audio",
        r"voice acting", r"voice actors?", r"voiced",
    ],
    "performance": [
        # "fps" alone is usually the genre (first-person shooter), so only numeric/perf uses.
        r"performance", r"optimi[sz](?:ation|ed)", r"\d+ ?fps", r"fps (?:drops?|dips?|issues?|problems?|cap)",
        r"(?:low|high|stable|steady|bad|good|constant|locked) fps", r"frame ?rates?", r"stutter(?:s|ing)?",
        r"lag(?:gy|s)?", r"crash(?:es|ed|ing)?", r"bugs?", r"buggy", r"glitch(?:es|y)?",
        r"loading times?", r"load times?", r"runs (?:well|smooth(?:ly)?|great|fine|poorly|badly|terribly)",
    ],
    "difficulty": [
        r"difficulty", r"difficult", r"challenging", r"challenge", r"punishing", r"unforgiving",
        r"too (?:hard|easy)", r"(?:very|really|super|extremely) (?:hard|easy)", r"hard mode",
        r"easy mode", r"souls-?like", r"learning curve",
    ],
    "controls": [
        r"controls?", r"control scheme", r"controllers?", r"gamepad", r"keyboard",
        r"mouse and keyboard", r"camera", r"input lag", r"movement",
    ],
    "multiplayer": [
        r"multi-?player", r"co-?op", r"online", r"servers?", r"matchmaking", r"pvp",
        r"with (?:my )?friends?", r"with a friend", r"community", r"cheaters?", r"teammates?",
        r"split[- ]?screen", r"couch",
    ],
    "length": [
        r"length", r"too short", r"(?:pretty|very|quite|rather|fairly|bit) short", r"short game",
        r"short but", r"too long", r"replay(?:ability| value)?", r"replayable", r"endgame",
        r"end game", r"content", r"hours of content",
    ],
    "value": [
        r"price[ds]?", r"pricing", r"worth (?:it|the|every)", r"full price", r"on sale",
        r"overpriced", r"value", r"money", r"cheap", r"expensive", r"microtransactions?",
        r"mtx", r"pay[- ]to[- ]win", r"p2w", r"dlcs?", r"cash grab",
    ],
    "grind": [
        r"grind(?:y|ing)?", r"progression", r"unlocks?", r"upgrades?", r"level(?:l)?ing",
        r"xp", r"pacing", r"repetitive", r"repetition", r"tedious",
    ],
    "world": [
        r"atmosphere", r"atmospheric", r"world", r"open[- ]world", r"exploration", r"exploring",
        r"immersive", r"immersion", r"setting", r"map", r"environments?", r"vibes?",
        r"world ?building", r"level design",
    ],
    "puzzles": [
        r"puzzles?", r"puzzle design", r"riddles?", r"brain ?teasers?",
    ],
}

LABELS = {
    "story": "Story", "combat": "Combat", "graphics": "Graphics", "sound": "Music & sound",
    "performance": "Performance", "difficulty": "Difficulty", "controls": "Controls",
    "multiplayer": "Multiplayer", "length": "Length & content", "value": "Value",
    "grind": "Progression", "world": "World & atmosphere", "puzzles": "Puzzles",
}

# Extra phrases that signal an aspect in a *query* but are too vague inside reviews.
# Left out on purpose: words that state a preferred *level* rather than quality
# ("easy", "relaxing", "short", "cheap"). Aspect sentiment says whether players liked the
# difficulty, not how hard the game is, so those are left to text relevance (and, later,
# to filters such as price).
QUERY_ONLY: dict[str, list[str]] = {
    "story": [r"story[- ]rich", r"narrative[- ]driven", r"good writing"],
    "graphics": [r"beautiful", r"gorgeous", r"pretty", r"good[- ]looking", r"stunning"],
    "performance": [r"runs? (?:well|smooth(?:ly)?)", r"low[- ]end", r"potato", r"optimi[sz]ed",
                    r"well optimi[sz]ed", r"no bugs", r"bug[- ]free", r"stable"],
    "difficulty": [r"hard", r"brutal", r"tough", r"souls-?like"],
    "length": [r"replay", r"lots of content", r"long-lasting"],
    "value": [r"worth", r"no microtransactions", r"good value"],
    "grind": [r"grindy", r"no grind", r"not grindy", r"progression"],
    "world": [r"explore", r"immersive", r"atmospheric", r"open world"],
    "sound": [r"soundtrack", r"music"],
    "controls": [r"tight controls", r"controller"],
}


def _compile(table: dict[str, list[str]]) -> dict[str, re.Pattern]:
    return {a: re.compile(r"(?<![\w-])(?:" + "|".join(ps) + r")(?![\w-])", re.I)
            for a, ps in table.items()}


# Review phrases that state a preferred level when they appear in a query ("cheap game").
REVIEW_ONLY: dict[str, list[str]] = {"value": [r"cheap", r"expensive"]}

_REVIEW = _compile(ASPECTS)
_QUERY = _compile({a: [x for x in ASPECTS[a] if x not in REVIEW_ONLY.get(a, [])]
                      + QUERY_ONLY.get(a, []) for a in ASPECTS})


def find_aspects(sentence: str) -> list[tuple[str, str]]:
    """(aspect, matched phrase) for every aspect mentioned in a review sentence; first
    match per aspect."""
    out = []
    for a, pat in _REVIEW.items():
        m = pat.search(sentence)
        if m:
            out.append((a, m.group(0)))
    return out


def query_aspects(query: str) -> list[str]:
    return [a for a, pat in _QUERY.items() if pat.search(query)]


def still_matches(aspect: str, sentence: str) -> bool:
    """Whether a stored mention still fits the current lexicon (used when aggregating, so
    narrowing a phrase list does not require re-running extraction)."""
    return bool(_REVIEW[aspect].search(sentence))
