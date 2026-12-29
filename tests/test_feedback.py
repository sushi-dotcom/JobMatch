import json
import sys
from pathlib import Path

import pandas as pd

from jobmatch import feedback

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from feedback_report import report  # noqa: E402


def test_send_logs_locally_without_url(tmp_path, monkeypatch):
    monkeypatch.setattr(feedback, "LOCAL_LOG", tmp_path / "f.jsonl")
    assert feedback.send({"type": "vote", "vote": "up"}, url="") is True
    row = json.loads((tmp_path / "f.jsonl").read_text())
    assert row["vote"] == "up" and "time" in row


def test_send_reports_unreachable_sheet(tmp_path, monkeypatch):
    monkeypatch.setattr(feedback, "LOCAL_LOG", tmp_path / "f.jsonl")
    assert feedback.send({"type": "vote"}, url="http://127.0.0.1:9/nothing", timeout=1) is False
    assert (tmp_path / "f.jsonl").exists()


def test_report_counts_last_vote_per_job():
    df = pd.DataFrame([
        {"type": "vote", "run_id": "a", "method": "dense+llm", "rank": 1, "vote": "down"},
        {"type": "vote", "run_id": "a", "method": "dense+llm", "rank": 1, "vote": "up"},
        {"type": "vote", "run_id": "a", "method": "dense+llm", "rank": 4, "vote": "down"},
        {"type": "overall", "run_id": "a", "method": "dense+llm", "usefulness": 4},
    ])
    out = report(df).iloc[0]
    assert out["votes"] == 2 and out["thumbs_up_top3"] == 1.0 and out["thumbs_up_top5"] == 0.5
    assert out["avg_usefulness"] == 4
