"""Compare methods on the labels in data/labels.csv and write results.md.

    python scripts/evaluate.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from jobmatch.evaluate import evaluate  # noqa: E402

runs = json.loads((ROOT / "artifacts/runs.json").read_text())
labels = pd.read_csv(ROOT / "data/labels.csv", dtype={"job_id": str, "resume_id": str})
labels = labels[labels["relevant"].astype(str).isin({"0", "1"})]
labels["relevant"] = labels["relevant"].astype(int)

table = evaluate(runs, labels, k=5)
print(table.to_string(index=False))
md = ["# Results", "",
      f"{labels['resume_id'].nunique()} resumes, {len(labels)} labelled (resume, job) pairs, "
      f"{int(labels['relevant'].sum())} marked relevant. Labels were drafted by an LLM judge "
      "from each job's title, level and company, then reviewed and corrected by hand.", "",
      table.to_markdown(index=False)]
(ROOT / "results.md").write_text("\n".join(md) + "\n")
print("\nwrote results.md")
