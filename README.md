# Steam game recommender (CS410)

Free-text game search over Steam that combines query relevance (BM25 + sentence
embeddings) with aspect-level sentiment mined from player reviews.

## Data

[Steam Dataset 2025](https://github.com/vintagedon/steam-dataset-2025), CSV package from
Zenodo ([DOI 10.5281/zenodo.17266922](https://doi.org/10.5281/zenodo.17266922), MIT license).

```bash
mkdir -p data/raw && cd data/raw
curl -L -o steam_dataset_2025_csv_package_v1.zip \
  https://zenodo.org/api/records/17266923/files/steam_dataset_2025_csv_package_v1.zip/content
md5 steam_dataset_2025_csv_package_v1.zip   # d56d18cc77e08b4ffc8ce84952b7319b
unzip steam_dataset_2025_csv_package_v1.zip
```

Corpus: games with ≥10 English reviews → 11,385 games, 293k reviews.

Known dataset quirks, handled in `src/data/prepare.py`:
- `mat_supports_*` platform columns are True for ~all games; `application_platforms` is used instead.
- Reviews are capped at ~100 per game (Steam's first helpfulness page), ~half non-English.
- Only the short store description is included, and there are no user tags, just genres and categories.

## Setup and pipeline

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m src.data.prepare            # -> data/processed/{games,reviews}.parquet
.venv/bin/python -m src.index.build             # -> data/index/ (BM25 ~10s, embeddings ~11 min)
.venv/bin/python -m src.aspects.extract         # -> aspect_mentions/ (~1 h on Apple GPU, resumable)
.venv/bin/python -m src.aspects.aggregate       # -> aspect_scores.parquet
.venv/bin/python -m src.rank.search "cozy farming game with a good story" --platforms mac
.venv/bin/python -m pytest -q tests
.venv/bin/uvicorn app.server:app --port 8000   # web UI at http://localhost:8000
```

## Web app

![](images/website.png)

`app/server.py` (FastAPI) serves `app/static/index.html` and `GET /api/recommend?q=...&platforms=mac&k=10`.
Requests go through `Searcher.recommend()`:

- **Free text** ("I'd like an action adventure game") → `hybrid` search.
- **Named games** ("I've played Skyrim, what should I play next") → `src/rank/query.py` finds titles
  after a cue word (played / loved / like / similar to …) using aliases built from official names
  ("skyrim" → *The Elder Scrolls V: Skyrim Special Edition*). Games are ranked by similarity to
  the named ones: 0.7 · cos(mean review vectors) + 0.3 · cos(store-text vectors). The named game and
  its other editions are excluded.
- **Both** ("like Hollow Knight but with co-op") → the 200 games most similar to the title are
  re-ranked by RRF of that similarity and hybrid search on the leftover text.

Each result shows the review whose embedding is closest to the request, as evidence.

## Methods

| method   | what it is                                                                 |
|----------|----------------------------------------------------------------------------|
| `tag`    | baseline: query words → Steam genres/categories, ranked by matches then popularity |
| `bm25`   | baseline: Okapi BM25 (k1=1.2, b=0.75) over store text (×3) + all reviews    |
| `dense`  | bge-small-en-v1.5: 0.5·cos(store text) + 0.5·mean(top-3 review cosines)    |
| `hybrid` | reciprocal rank fusion (k=60) of `bm25` and `dense`                        |
| `aspect` | `hybrid` top-100 re-ranked: 0.45·relevance + 0.3·aspect sentiment + 0.15·quality + 0.1·popularity |

Popularity = log of Steam's review count (`recommendations_total`), the usual public proxy for
sales; the dataset has no sales or owner figures. It is missing for 63% of corpus games, mostly
because Steam omits it under ~100 reviews (missing counts as 100), but a few large games
(e.g. MapleStory) are missing from collection gaps and are under-ranked by this signal.

## Aspect sentiment

1. **Lexicon** (`src/aspects/lexicon.py`): 13 aspects (story, combat, graphics, sound, performance,
   difficulty, controls, multiplayer, length, value, grind, world, puzzles) with hand-written
   seed phrases. Ambiguous words only count in unambiguous phrases ("too short", not "in short";
   "60 fps", not the FPS genre).
2. **Extraction** (`src/aspects/extract.py`): reviews are split into sentences; each
   (sentence, matched phrase) pair is scored by an aspect-based sentiment model,
   `yangheng/deberta-v3-base-absa-v1.1`, so "great story but clunky combat" is positive for
   story and negative for combat. ~690k mentions.
3. **Aggregation** (`src/aspects/aggregate.py`): mention polarity = P(pos) − P(neg); averaged per
   review, then a Bayesian average per (game, aspect) shrunk toward the aspect's own mean
   (prior = 5 reviews). Per-aspect priors matter: players mention performance mostly to
   complain and music mostly to praise. The current lexicon is re-applied here, so narrowing a
   phrase list needs no re-extraction.
4. **Ranking** (`src/rank/aspect_rank.py`): query aspects come from the same lexicon plus
   query-only phrases ("story-rich", "runs well"). Words stating a *level* rather than quality
   ("easy", "relaxing", "short", "cheap") are deliberately not mapped: sentiment says whether
   players liked the difficulty, not how hard the game is. Relevance, aspect sentiment and
   overall quality are min-max scaled within the pool before weighting.

Known limitations: the classifier misreads some mixed phrasings ("brutal but fair, loved it"
→ negative); games nobody discusses on an aspect get the prior, which for performance means
"no complaints" is not rewarded; weights are untuned until evaluation.
