"""Minimal web front end.

Run:  .venv/bin/uvicorn app.server:app --port 8000      then open http://localhost:8000
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from src.rank.search import PLATFORMS, Searcher

STATIC = Path(__file__).parent / "static"
state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    s = Searcher()
    s.recommend("warm up", k=1)        # load the embedding model before the first request
    state["searcher"] = s
    yield


app = FastAPI(title="Steam game recommender", lifespan=lifespan)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/recommend")
def recommend(q: str = Query(..., min_length=1, max_length=500),
              platforms: list[str] = Query(default=[]),
              k: int = Query(default=10, ge=1, le=50),
              aspects: bool = True) -> dict:
    bad = [p for p in platforms if p not in PLATFORMS]
    if bad:
        raise HTTPException(400, f"unknown platform(s): {bad}")
    return state["searcher"].recommend(q, k=k, platforms=platforms or None, use_aspects=aspects)
