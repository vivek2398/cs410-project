"""Extract aspect mentions from reviews and score their sentiment.

For every review sentence that mentions an aspect (src/aspects/lexicon.py), the pair
(sentence, matched phrase) goes through an aspect-based sentiment classifier
(yangheng/deberta-v3-base-absa-v1.1, Negative/Neutral/Positive). The classifier is
conditioned on the phrase, so "great story but clunky combat" is positive for story and
negative for combat.

Output: data/processed/aspect_mentions/part-NNNN.parquet, one row per (sentence, aspect):
    review_idx  row in reviews.parquet      aspect, term   lexicon hit
    appid       game                        sentence       text that was classified
    p_neg, p_neu, p_pos                     classifier probabilities
Parts already on disk are skipped, so an interrupted run resumes where it stopped.

Usage: python -m src.aspects.extract [--chunk 20000] [--batch 128] [--limit N]
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.aspects.lexicon import _REVIEW

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
OUT = PROCESSED / "aspect_mentions"
MODEL = "yangheng/deberta-v3-base-absa-v1.1"

_SENT = re.compile(r"(?<=[.!?])\s+|\s*\n+\s*|\s+[-•*]\s+")
WINDOW = 160    # chars kept each side of the aspect phrase in run-on "sentences"


def mentions(review_idx: int, appid: int, text: str) -> list[tuple]:
    rows = []
    for sent in _SENT.split(text):
        if len(sent) < 8:
            continue
        for aspect, pat in _REVIEW.items():
            m = pat.search(sent)
            if not m:
                continue
            s = sent
            if len(s) > 2 * WINDOW + 40:          # keep the classifier input near the phrase
                lo, hi = max(0, m.start() - WINDOW), min(len(s), m.end() + WINDOW)
                s = s[lo:hi].strip()
            rows.append((review_idx, appid, aspect, m.group(0).lower(), s))
    return rows


def load_model():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    device = "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).to(device).eval()
    labels = {v.lower(): k for k, v in model.config.id2label.items()}
    order = [labels["negative"], labels["neutral"], labels["positive"]]
    return tok, model, device, order


def classify(sents: list[str], terms: list[str], tok, model, device, order,
             batch: int) -> np.ndarray:
    import torch
    out = np.zeros((len(sents), 3), dtype=np.float32)
    idx = np.argsort([len(s) for s in sents])       # similar lengths per batch: less padding
    with torch.no_grad():
        for i in range(0, len(idx), batch):
            b = idx[i:i + batch]
            enc = tok([sents[j] for j in b], [terms[j] for j in b], return_tensors="pt",
                      padding=True, truncation="only_first", max_length=128).to(device)
            p = model(**enc).logits.float().softmax(-1).cpu().numpy()
            out[b] = p[:, order]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", type=int, default=20_000, help="reviews per output part")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--limit", type=int, help="only the first N reviews (for testing)")
    args = ap.parse_args()

    reviews = pd.read_parquet(PROCESSED / "reviews.parquet", columns=["appid", "review_text"])
    out = OUT
    if args.limit:      # test runs go elsewhere so they never pass for finished parts
        reviews = reviews.iloc[:args.limit]
        out = PROCESSED / "aspect_mentions_test"
    out.mkdir(parents=True, exist_ok=True)
    tok = model = None
    n_parts = (len(reviews) + args.chunk - 1) // args.chunk
    t0 = time.time()
    for part in range(n_parts):
        path = out / f"part-{part:04d}.parquet"
        if path.exists():
            continue
        if model is None:
            tok, model, device, order = load_model()
        lo, hi = part * args.chunk, min(len(reviews), (part + 1) * args.chunk)
        rows = []
        for i, (appid, text) in enumerate(zip(reviews["appid"].iloc[lo:hi],
                                              reviews["review_text"].iloc[lo:hi]), start=lo):
            rows.extend(mentions(i, int(appid), text))
        df = pd.DataFrame(rows, columns=["review_idx", "appid", "aspect", "term", "sentence"])
        t = time.time()
        p = classify(df["sentence"].tolist(), df["term"].tolist(), tok, model, device, order,
                     args.batch)
        df["p_neg"], df["p_neu"], df["p_pos"] = p[:, 0], p[:, 1], p[:, 2]
        df.to_parquet(path.with_suffix(".tmp"), index=False)
        path.with_suffix(".tmp").rename(path)            # a part is complete or absent
        print(f"part {part + 1}/{n_parts}: {len(df):,} mentions, {len(df) / (time.time() - t):.0f}/s, "
              f"{(time.time() - t0) / 60:.1f} min elapsed", flush=True)


if __name__ == "__main__":
    main()
