"""Summarise tester feedback.

Usage:
  python scripts/feedback_report.py                      # reads feedback/feedback.jsonl
  python scripts/feedback_report.py Votes.csv Overall.csv  # CSVs downloaded from the sheet tabs

Prints, per matching method: how many searches got votes, the share of thumbs-up among
voted jobs in the top 3 and top 5 (a real-user precision), and the average usefulness score.
"""
import json
import sys
from pathlib import Path

import pandas as pd


def load(args):
    if args:
        frames = [pd.read_csv(a).assign(type="vote" if "vote" in pd.read_csv(a, nrows=0).columns
                                        else "overall") for a in args]
        return pd.concat(frames, ignore_index=True)
    path = Path(__file__).resolve().parent.parent / "feedback" / "feedback.jsonl"
    return pd.DataFrame([json.loads(line) for line in path.read_text().splitlines() if line.strip()])


def report(df: pd.DataFrame) -> pd.DataFrame:
    votes = df[df["type"] == "vote"].copy()
    # a tester can change their mind: keep the last vote per search and rank
    votes = votes.drop_duplicates(["run_id", "rank"], keep="last")
    votes = votes[votes["vote"].isin(["up", "down"])]
    votes["up"] = (votes["vote"] == "up").astype(float)
    rows = []
    for method, g in votes.groupby("method"):
        rows.append({"method": method, "searches": g["run_id"].nunique(), "votes": len(g),
                     "thumbs_up_top3": round(g[g["rank"] <= 3]["up"].mean(), 3),
                     "thumbs_up_top5": round(g[g["rank"] <= 5]["up"].mean(), 3)})
    out = pd.DataFrame(rows)
    overall = df[df["type"] == "overall"]
    if len(overall) and len(out):
        use = overall.groupby("method")["usefulness"].mean().round(2).rename("avg_usefulness")
        out = out.merge(use, left_on="method", right_index=True, how="left")
    return out


if __name__ == "__main__":
    data = load(sys.argv[1:])
    print(report(data).to_string(index=False) if len(data) else "No feedback yet.")
    comments = data[(data["type"] == "overall") & data.get("comment", pd.Series(dtype=str)).fillna("").astype(bool)] \
        if "comment" in data else []
    for _, c in (comments.iterrows() if len(comments) else []):
        print(f"- [{c.get('method')}, {c.get('usefulness')}/5] {c['comment']}")
