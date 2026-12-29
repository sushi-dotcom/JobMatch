"""Collect feedback from test users without storing their resumes.

Three kinds of event are sent:
  run     - one per search: method, time taken, how many jobs, the target roles the AI read
  vote    - a thumbs up or down on one result (with its rank, job and AI score)
  overall - the form at the end: usefulness 1-5, would they apply, a comment, optional name

Events go to a Google Sheet through a small Apps Script web app (docs/feedback_apps_script.gs)
whose URL is set as FEEDBACK_URL in the Streamlit secrets or the environment. Every event is
also appended to feedback/feedback.jsonl, which is enough when running locally.
"""
from __future__ import annotations

import json
import os
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

LOCAL_LOG = Path(__file__).resolve().parent.parent / "feedback" / "feedback.jsonl"


def feedback_url() -> str:
    url = os.environ.get("FEEDBACK_URL", "")
    if not url:
        try:
            import streamlit as st
            url = st.secrets.get("FEEDBACK_URL", "")
        except Exception:  # no secrets file, or not running under Streamlit
            url = ""
    return str(url).strip()


def send(event: dict, url: str | None = None, timeout: float = 6.0) -> bool:
    """Save one event. Returns True if it reached the Google Sheet (or no sheet is set up)."""
    event = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), **event}
    try:
        LOCAL_LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOCAL_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
    except OSError:
        pass
    url = feedback_url() if url is None else url
    if not url:
        return True
    try:
        req = urllib.request.Request(url, data=json.dumps(event).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= resp.status < 400
    except Exception:
        return False
