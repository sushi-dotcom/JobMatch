"""Offline evaluation with hand labels.

labels.csv columns: resume_id, job_id, relevant (1 = good match, 0 = not)
Unlabelled (resume, job) pairs count as not relevant, which is the usual
convention when labels come from pooling the top results of every method.
"""
from __future__ import annotations

import pandas as pd


def precision_at_k(ranked: list[str], relevant: set[str], k: int = 5) -> float:
    top = ranked[:k]
    return sum(j in relevant for j in top) / k if top else 0.0


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    for i, j in enumerate(ranked, start=1):
        if j in relevant:
            return 1.0 / i
    return 0.0


def evaluate(runs: dict[str, dict[str, list[str]]], labels: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """runs[method][resume_id] = ranked job_ids. Returns one row per method."""
    labels = labels.copy()
    labels["job_id"] = labels["job_id"].astype(str)
    labels["resume_id"] = labels["resume_id"].astype(str)
    rel = (labels[labels["relevant"] == 1].groupby("resume_id")["job_id"]
           .apply(set).to_dict())
    rows = []
    for method, per_resume in runs.items():
        p, rr = [], []
        for rid, ranked in per_resume.items():
            gold = rel.get(str(rid), set())
            p.append(precision_at_k(ranked, gold, k))
            rr.append(reciprocal_rank(ranked, gold))
        rows.append({"method": method, f"precision@{k}": round(sum(p) / len(p), 3) if p else 0.0,
                     "MRR": round(sum(rr) / len(rr), 3) if rr else 0.0, "resumes": len(p)})
    return pd.DataFrame(rows)


def label_pool(runs: dict[str, dict[str, list[str]]], jobs: pd.DataFrame, depth: int = 10) -> pd.DataFrame:
    """Union of each method's top results per resume, for you to label 1/0 by hand."""
    by_id = jobs.set_index("job_id")
    rows = []
    for rid in sorted({r for per in runs.values() for r in per}):
        pooled = []
        for per in runs.values():
            for jid in per.get(rid, [])[:depth]:
                if jid not in pooled:
                    pooled.append(jid)
        for jid in pooled:
            j = by_id.loc[jid]
            rows.append({"resume_id": rid, "job_id": jid, "title": j["title"],
                         "company": j["company"], "location": j["location"],
                         "level": j["experience_level"], "relevant": ""})
    return pd.DataFrame(rows)
