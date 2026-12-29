"""End-to-end matching: resume -> profile -> retrieve -> (optional) LLM re-rank."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .data import job_text
from .extract import extract_profile, profile_to_query
from .llm import ChatClient
from .rerank import rerank
from .retrieval import BM25Retriever, DenseRetriever, Embedder

METHODS = ("bm25", "dense", "dense+llm")


@dataclass
class MatchResult:
    method: str
    query: str
    profile: dict | None
    results: list[dict]
    trace: dict = field(default_factory=dict)


class Matcher:
    def __init__(self, jobs: pd.DataFrame, embed: Embedder, client: ChatClient | None = None,
                 dense: DenseRetriever | None = None, rerank_options: dict | None = None):
        self.jobs = jobs.reset_index(drop=True)
        self.by_id = self.jobs.set_index("job_id", drop=False)
        texts = [job_text(r) for _, r in self.jobs.iterrows()]
        ids = list(self.jobs["job_id"])
        self.bm25 = BM25Retriever(ids, texts)
        self.dense = dense or DenseRetriever.build(ids, texts, embed)
        self.client = client
        self.rerank_options = rerank_options or {}

    def profile(self, resume_text: str) -> dict | None:
        return extract_profile(self.client, resume_text) if self.client else None

    def match(self, resume_text: str, method: str = "dense+llm", k: int = 5,
              n_candidates: int = 20, profile: dict | None = None) -> MatchResult:
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        if profile is None and self.client is not None:
            profile = self.profile(resume_text)
        # Same query for every method, so the comparison is fair.
        query = profile_to_query(profile) if profile else resume_text[:2000]

        if method == "bm25":
            hits = self.bm25.search(query, k)
            return MatchResult(method, query, profile, self._rows(hits, "retrieval_score"))

        hits = self.dense.search(query, n_candidates)
        if method == "dense" or self.client is None:
            return MatchResult(method, query, profile, self._rows(hits[:k], "retrieval_score"))

        cand = [jid for jid, _ in hits]
        ranking, trace = rerank(self.client, profile or {"summary": query}, cand, self.jobs,
                                **self.rerank_options)
        if trace["fallback"] and self.rerank_options.get("use_tools", True):
            # One retry without tools: a simpler request that fails far less often.
            first_error = trace.get("error")
            opts = {k: v for k, v in self.rerank_options.items()
                    if k not in ("max_rounds", "use_tools")}
            ranking, trace = rerank(self.client, profile or {"summary": query}, cand, self.jobs,
                                    use_tools=False, **opts)
            trace["retried_without_tools"] = True
            trace["first_error"] = first_error
        rows = []
        for r in ranking[:k]:
            row = self.by_id.loc[r["job_id"]].to_dict()
            row.update(llm_score=r["score"], reason=r["reason"], missing=r.get("missing", []))
            rows.append(row)
        return MatchResult(method, query, profile, rows, trace)

    def _rows(self, hits, score_name):
        rows = []
        for jid, score in hits:
            row = self.by_id.loc[jid].to_dict()
            row[score_name] = round(score, 4)
            rows.append(row)
        return rows
