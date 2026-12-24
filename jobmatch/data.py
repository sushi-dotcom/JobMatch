"""Load job postings into one clean table, whatever the source.

Every source is mapped to the same columns:
    job_id, title, company, location, remote, experience_level, skills, description
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pandas as pd

COLUMNS = ["job_id", "title", "company", "location", "remote",
           "experience_level", "skills", "description"]

# Kaggle "LinkedIn Job Postings" (arshkon/linkedin-job-postings), file postings.csv
KAGGLE_LINKEDIN_MAP = {
    "job_id": "job_id",
    "title": "title",
    "company": "company_name",
    "location": "location",
    "remote": "remote_allowed",
    "experience_level": "formatted_experience_level",
    "skills": "skills_desc",
    "description": "description",
}

# Hugging Face "lukebarousse/data_jobs" (no full descriptions: title + skills only)
HF_DATA_JOBS_MAP = {
    "title": "job_title",
    "company": "company_name",
    "location": "job_location",
    "remote": "job_work_from_home",
    "skills": "job_skills",
}

_WS = re.compile(r"\s+")
_HTML = re.compile(r"<[^>]+>")


def clean_text(text) -> str:
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    text = _HTML.sub(" ", str(text))
    return _WS.sub(" ", text).strip()


def _skills_to_text(value) -> str:
    """Skills may arrive as a list, a stringified list, or free text."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if isinstance(value, (list, tuple)):
        return ", ".join(map(str, value))
    s = str(value).strip()
    if s.startswith("["):
        try:
            return ", ".join(map(str, ast.literal_eval(s)))
        except (ValueError, SyntaxError):
            pass
    return clean_text(s)


def normalise(df: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    """Rename source columns to the shared schema and clean every field."""
    out = pd.DataFrame()
    for col in COLUMNS:
        src = mapping.get(col)
        out[col] = df[src] if src and src in df.columns else ""
    if not mapping.get("job_id"):
        out["job_id"] = [f"J{i:05d}" for i in range(len(df))]
    out["job_id"] = out["job_id"].astype(str)
    out["skills"] = out["skills"].map(_skills_to_text)
    for col in ["title", "company", "location", "experience_level", "description"]:
        out[col] = out[col].map(clean_text)
    out["remote"] = out["remote"].map(lambda v: bool(v) and str(v).lower() not in {"0", "false", "nan", ""})
    out = out[out["title"] != ""]
    return out.drop_duplicates(subset=["title", "company", "location"]).reset_index(drop=True)


def job_text(row, max_chars: int = 1500) -> str:
    """One text per job, used by both BM25 and the embedding model."""
    parts = [row["title"], row["company"], row["location"],
             "Remote" if row["remote"] else "", row["experience_level"],
             f"Skills: {row['skills']}" if row["skills"] else "", row["description"]]
    return clean_text(" | ".join(p for p in parts if p))[:max_chars]


def load_csv(path: str | Path, mapping: dict[str, str] = KAGGLE_LINKEDIN_MAP) -> pd.DataFrame:
    return normalise(pd.read_csv(path), mapping)


def load_hf(name: str = "lukebarousse/data_jobs", split: str = "train",
            mapping: dict[str, str] = HF_DATA_JOBS_MAP, limit: int | None = 20000) -> pd.DataFrame:
    from datasets import load_dataset  # only needed for this source

    ds = load_dataset(name, split=split)
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    return normalise(ds.to_pandas(), mapping)


def sample_jobs(df: pd.DataFrame, n: int = 800, seed: int = 42,
                title_filter: str | None = None) -> pd.DataFrame:
    """Keep the corpus small enough to label and to run on a free CPU."""
    if title_filter:
        df = df[df["title"].str.contains(title_filter, case=False, regex=True)]
    if len(df) > n:
        df = df.sample(n=n, random_state=seed)
    return df.reset_index(drop=True)
