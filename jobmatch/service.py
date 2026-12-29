"""Shared setup for the web app and the API: load jobs, build indexes, cache LLM profiles."""
from __future__ import annotations

import copy
import hashlib
import os
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd

from .extract import extract_profile
from .llm import OpenAICompatibleClient
from .pipeline import MatchResult, Matcher
from .retrieval import sentence_transformer_embedder

ROOT = Path(__file__).resolve().parent.parent


LIVE_JOBS = ROOT / "data/live_jobs.csv"     # refreshed daily by scripts/fetch_live_jobs.py
SAMPLE_JOBS = ROOT / "data/jobs.csv"        # fixed 2023-24 sample used for the evaluation


def jobs_path() -> Path:
    """JOBS_PATH if set, else the live jobs when present, else the evaluation sample."""
    if os.getenv("JOBS_PATH"):
        return Path(os.environ["JOBS_PATH"])
    return LIVE_JOBS if LIVE_JOBS.exists() else SAMPLE_JOBS


def live_meta() -> dict | None:
    """Refresh details written by the fetcher, when the app is serving live jobs."""
    meta = ROOT / "data/live_meta.json"
    if jobs_path() != LIVE_JOBS or not meta.exists():
        return None
    import json
    try:
        return json.loads(meta.read_text())
    except ValueError:
        return None


def load_jobs(path: str | Path | None = None) -> pd.DataFrame:
    path = Path(path or jobs_path())
    jobs = pd.read_csv(path, dtype={"job_id": str}).fillna("")
    for col in ("apply_url", "posted_at", "min_years"):
        if col not in jobs:
            jobs[col] = ""
    jobs["remote"] = jobs["remote"].astype(str).str.lower().isin({"true", "1"})
    return jobs


def make_embedder():
    if os.getenv("JOBMATCH_FAKE_EMBED"):  # tests and offline demos: no model download
        from sklearn.feature_extraction.text import HashingVectorizer
        hv = HashingVectorizer(n_features=512, alternate_sign=False, norm="l2")
        return lambda texts: hv.transform(texts).toarray().astype("float32")
    return sentence_transformer_embedder()


def make_client():
    """Client for interactive use: short timeouts and few retries, so a visitor gets an answer
    in well under a minute. The evaluation scripts build their own, more patient client."""
    has_key = bool(os.getenv("GROQ_API_KEY") or os.getenv("LLM_API_KEY"))
    return OpenAICompatibleClient(max_retries=2, timeout=30, max_backoff=6,
                                  reasoning_effort="low", max_tokens=2500) if has_key else None


def make_profile_client():
    """Reading the resume is the easy step, so it runs on the small model. On Groq every model
    has its own per-minute budget, which leaves gpt-oss-120b's budget for the review."""
    has_key = bool(os.getenv("GROQ_API_KEY") or os.getenv("LLM_API_KEY"))
    if not has_key:
        return None
    return OpenAICompatibleClient(model=os.getenv("PROFILE_MODEL", "openai/gpt-oss-20b"),
                                  fallback_models=["openai/gpt-oss-120b"], max_retries=2,
                                  timeout=30, max_backoff=6, reasoning_effort="low",
                                  max_tokens=1200)


# How many retrieved jobs the AI rates in the web app: 15 keeps one review under the
# free tier's 8K tokens per minute. The evaluation used 20.
INTERACTIVE_CANDIDATES = 15


# Tighter than the evaluation (5 rounds, full 1,500-character details, no time limit).
# The cards already hold each job's requirements, so the web app rates in one request (no tools).
INTERACTIVE_RERANK = {"use_tools": False, "time_budget": 35}


class ProfileCache:
    """Small thread-safe LRU cache: the same resume is only sent to the LLM once."""

    def __init__(self, max_size: int = 256):
        self.max_size = max_size
        self._data: OrderedDict[str, dict | None] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    @staticmethod
    def key(text: str) -> str:
        return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()

    def get_or_compute(self, text: str, compute):
        k = self.key(text)
        with self._lock:
            if k in self._data:
                self._data.move_to_end(k)
                self.hits += 1
                return self._data[k]
            self.misses += 1
        value = compute(text)
        with self._lock:
            self._data[k] = value
            if len(self._data) > self.max_size:
                self._data.popitem(last=False)
        return value


class MatchService:
    def __init__(self, matcher: Matcher, profile_client=None,
                 n_candidates: int = 20):
        self.matcher = matcher
        self.profile_client = profile_client
        self.n_candidates = n_candidates
        self.cache = ProfileCache()
        self._results: dict = {}  # finished searches, so a repeat costs no LLM calls
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls) -> "MatchService":
        return cls(Matcher(load_jobs(), make_embedder(), make_client(),
                           rerank_options=INTERACTIVE_RERANK),
                   profile_client=make_profile_client(), n_candidates=INTERACTIVE_CANDIDATES)

    @property
    def llm_enabled(self) -> bool:
        return self.matcher.client is not None

    @property
    def n_jobs(self) -> int:
        return len(self.matcher.jobs)

    def profile(self, resume_text: str) -> dict | None:
        if not self.llm_enabled:
            return None
        if self.profile_client is not None:
            return self.cache.get_or_compute(
                resume_text, lambda text: extract_profile(self.profile_client, text))
        return self.cache.get_or_compute(resume_text, self.matcher.profile)

    def match(self, resume_text: str, method: str = "dense+llm", k: int = 5,
              remote_only: bool = False) -> MatchResult:
        if method == "dense+llm" and not self.llm_enabled:
            raise RuntimeError("LLM re-ranking needs GROQ_API_KEY; use 'dense' or 'bm25'.")
        key = (ProfileCache.key(resume_text), method, k, remote_only)
        cached = self._results.get(key)
        if cached is not None:  # same resume again: no new LLM calls, nothing to rate-limit
            return copy.deepcopy(cached)
        profile = self.profile(resume_text)
        # Over-fetch when filtering so k results usually survive the filter.
        res = self.matcher.match(resume_text, method=method, k=k * 4 if remote_only else k,
                                 n_candidates=max(self.n_candidates, k * 4 if remote_only else k),
                                 profile=profile)
        rows = [r for r in res.results if r["remote"]] if remote_only else res.results
        res.results = [_jsonable(r) for r in rows[:k]]
        if method != "dense+llm" or not res.trace.get("fallback"):
            with self._lock:
                self._results[key] = copy.deepcopy(res)
                while len(self._results) > 128:
                    self._results.pop(next(iter(self._results)))
        return res


def _jsonable(row: dict) -> dict:
    out = {}
    for key, v in row.items():
        if isinstance(v, np.generic):
            v = v.item()
        out[key] = v
    return out
