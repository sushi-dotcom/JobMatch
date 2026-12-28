"""Fetch current job openings from public job-board APIs and write data/live_jobs.csv.

Sources are listed in data/live_sources.csv (ats, board, company). Supported boards need no
API key: Ashby (most YC startups), Lever and Greenhouse. Boards that fail are skipped and
reported, so one bad entry never stops the run.

Keeps jobs in India or remote, drops clearly senior titles (the app is for students and new
grads), dedupes, and keeps the newest MAX_JOBS. Runs daily in GitHub Actions
(.github/workflows/refresh-jobs.yml); run it by hand with:  python scripts/fetch_live_jobs.py
"""
from __future__ import annotations

import csv
import html
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from jobmatch.experience import min_years  # noqa: E402  (light module: no heavy imports)

MAX_MIN_YEARS = 2  # the app is for students and new grads: drop jobs that ask for 3+ years
SOURCES = ROOT / "data/live_sources.csv"
OUT = ROOT / "data/live_jobs.csv"
META = ROOT / "data/live_meta.json"
MAX_JOBS = 1500
TIMEOUT = 20
HEADERS = {"User-Agent": "JobMatch/1.0 (student job search demo; github.com/sushi-dotcom/JobMatch)"}

INDIA = re.compile(r"\b(india|bengaluru|bangalore|delhi|new delhi|gurugram|gurgaon|noida|mumbai|pune|"
                   r"hyderabad|chennai|kolkata|ahmedabad|jaipur|kochi|indore|chandigarh|ncr)\b", re.I)
NOT_INDIA_REMOTE = re.compile(r"\b(us|usa|united states|canada|uk|united kingdom|europe|emea|eu|"
                              r"latam|americas|pst|pt|et|est|cet|australia|germany|france)\b", re.I)
SENIOR = re.compile(r"\b(senior|sr\.?|staff|principal|lead|head|director|vp|vice president|chief|"
                    r"architect|distinguished|ii|iii|iv|v|2|3|4)\b", re.I)
# "Manager" roles usually need years of experience; keep the ones open to early-career people.
MANAGER = re.compile(r"\bmanager\b", re.I)
EARLY_MANAGER = re.compile(r"\b(associate|assistant|product|program|project)\s+(product\s+)?manager\b", re.I)
ENTRY = re.compile(r"\b(intern|internship|trainee|apprentice)\b", re.I)
JUNIOR = re.compile(r"\b(junior|jr\.?|associate|graduate|new grad|entry|fresher|analyst i\b|sde ?1|"
                    r"engineer i\b)\b", re.I)

COLUMNS = ["job_id", "title", "company", "location", "remote", "experience_level", "skills",
           "description", "apply_url", "posted_at", "source", "min_years"]


# ---------------------------------------------------------------- text helpers
def html_to_text(raw: str) -> str:
    """HTML to plain text that keeps structure: headings and list items on their own lines."""
    if not raw:
        return ""
    t = html.unescape(raw)
    t = re.sub(r"(?i)<\s*li[^>]*>", "\n- ", t)
    t = re.sub(r"(?i)<\s*(br|/p|/div|/h[1-6]|/ul|/ol|p|h[1-6])[^>]*>", "\n", t)
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"[ \t\u00a0]+", " ", t)
    t = re.sub(r"\n\s*\n+", "\n", t)
    return "\n".join(line.strip() for line in t.split("\n") if line.strip())


def level_from_title(title: str) -> str:
    if ENTRY.search(title):
        return "Internship"
    if JUNIOR.search(title):
        return "Entry level"
    return ""


def keep(title: str, location: str, remote: bool) -> bool:
    if SENIOR.search(title):
        return False
    if MANAGER.search(title) and not EARLY_MANAGER.search(title):
        return False
    if INDIA.search(location):
        return True
    return remote and not NOT_INDIA_REMOTE.search(location)


# ---------------------------------------------------------------- per-ATS parsers
def parse_ashby(data: dict, company: str) -> list[dict]:
    rows = []
    for j in data.get("jobs", []):
        if j.get("isListed") is False:
            continue
        locs = [j.get("location") or ""] + [s.get("location", "") for s in j.get("secondaryLocations") or []]
        location = ", ".join(dict.fromkeys(l for l in locs if l))
        remote = bool(j.get("isRemote")) or (j.get("workplaceType") or "").lower() == "remote"
        rows.append({
            "job_id": f"ashby-{j.get('id')}", "title": j.get("title", ""), "company": company,
            "location": location, "remote": remote,
            "description": j.get("descriptionPlain") or html_to_text(j.get("descriptionHtml", "")),
            "apply_url": j.get("applyUrl") or j.get("jobUrl", ""),
            "posted_at": (j.get("publishedAt") or "")[:10],
        })
    return rows


def parse_lever(data: list, company: str) -> list[dict]:
    rows = []
    for j in data:
        cats = j.get("categories") or {}
        location = ", ".join(cats.get("allLocations") or [cats.get("location") or ""])
        parts = [j.get("openingPlain") or "", j.get("descriptionBodyPlain") or j.get("descriptionPlain") or ""]
        for section in j.get("lists") or []:
            parts.append(f"{section.get('text', '').strip()}:")
            parts.append(html_to_text(section.get("content", "")))
        parts.append(j.get("additionalPlain") or "")
        created = j.get("createdAt")
        rows.append({
            "job_id": f"lever-{j.get('id')}", "title": j.get("text", ""), "company": company,
            "location": location, "remote": (j.get("workplaceType") or "").lower() == "remote",
            "description": "\n".join(p for p in parts if p.strip()),
            "apply_url": j.get("hostedUrl") or j.get("applyUrl", ""),
            "posted_at": datetime.fromtimestamp(created / 1000, timezone.utc).strftime("%Y-%m-%d")
                         if isinstance(created, (int, float)) else "",
        })
    return rows


def parse_greenhouse(data: dict, company: str) -> list[dict]:
    rows = []
    for j in data.get("jobs", []):
        location = (j.get("location") or {}).get("name", "")
        rows.append({
            "job_id": f"gh-{j.get('id')}", "title": j.get("title", ""), "company": company,
            "location": location, "remote": "remote" in location.lower(),
            "description": html_to_text(j.get("content", "")),
            "apply_url": j.get("absolute_url", ""),
            "posted_at": (j.get("updated_at") or "")[:10],
        })
    return rows


ENDPOINTS = {
    "ashby": ("https://api.ashbyhq.com/posting-api/job-board/{board}", parse_ashby),
    "lever": ("https://api.lever.co/v0/postings/{board}?mode=json", parse_lever),
    "greenhouse": ("https://boards-api.greenhouse.io/v1/boards/{board}/jobs?content=true", parse_greenhouse),
}


def fetch_source(ats: str, board: str, company: str, session=requests) -> list[dict]:
    url, parse = ENDPOINTS[ats]
    resp = session.get(url.format(board=board), headers=HEADERS, timeout=TIMEOUT)
    resp.raise_for_status()
    return parse(resp.json(), company)


def build(rows: list[dict]) -> pd.DataFrame:
    """Filter, label, dedupe and order raw rows into the app's schema."""
    kept = []
    for r in rows:
        title = (r.get("title") or "").strip()
        if not title or not keep(title, r.get("location", ""), bool(r.get("remote"))):
            continue
        years = min_years(r.get("description", ""))
        if years is not None and years > MAX_MIN_YEARS:
            continue
        level = level_from_title(title) or ("Entry level" if years is not None and years <= 1 else "")
        r = dict(r, title=title, experience_level=level, skills="",
                 source=r["job_id"].split("-")[0], min_years="" if years is None else years)
        kept.append(r)
    df = pd.DataFrame(kept, columns=COLUMNS)
    if df.empty:
        return df
    df["description"] = df["description"].fillna("").str.slice(0, 6000)
    df = df.drop_duplicates(subset=["company", "title", "location"])
    df = df.sort_values("posted_at", ascending=False).head(MAX_JOBS)
    return df.reset_index(drop=True)


def main() -> int:
    sources = list(csv.DictReader(SOURCES.open()))
    rows, report = [], {}
    session = requests.Session()
    for s in sources:
        ats, board, company = s["ats"].strip().lower(), s["board"].strip(), s["company"].strip()
        try:
            got = fetch_source(ats, board, company, session)
            rows += got
            report[f"{ats}:{board}"] = len(got)
        except Exception as err:  # a bad or retired board must not stop the run
            report[f"{ats}:{board}"] = f"failed: {type(err).__name__}"
        time.sleep(0.5)  # be polite to the job boards
    df = build(rows)
    ok = sum(isinstance(v, int) for v in report.values())
    print(f"{ok}/{len(sources)} boards fetched, {len(rows)} postings, {len(df)} kept "
          "(India or remote, early-career, asks for at most 2 years)")
    for k, v in report.items():
        print(f"  {k}: {v}")
    if len(df) < 50:
        print("Too few jobs kept; leaving the existing file unchanged.")
        return 1
    df.to_csv(OUT, index=False)
    META.write_text(json.dumps({
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "jobs": len(df), "companies": int(df["company"].nunique()),
        "boards_ok": ok, "boards_total": len(sources), "per_board": report,
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
