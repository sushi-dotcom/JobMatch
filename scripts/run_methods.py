"""Run all three methods on every resume in data/resumes/ and build the labelling sheet.

    python scripts/run_methods.py

Outputs
    artifacts/profiles.json     LLM-extracted profile per resume (cached, so reruns are free)
    artifacts/runs.json         top-10 job_ids per method per resume
    data/labels_to_fill.csv     pooled results to label 1/0, then save as data/labels.csv
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from jobmatch.evaluate import label_pool  # noqa: E402
from jobmatch.llm import OpenAICompatibleClient  # noqa: E402
from jobmatch.pipeline import METHODS, Matcher  # noqa: E402
from jobmatch.retrieval import sentence_transformer_embedder  # noqa: E402

jobs = pd.read_csv(ROOT / "data/jobs.csv", dtype={"job_id": str}).fillna("")
jobs["remote"] = jobs["remote"].astype(str).str.lower().isin({"true", "1"})
client = OpenAICompatibleClient()
matcher = Matcher(jobs, sentence_transformer_embedder(), client)

prof_path = ROOT / "artifacts/profiles.json"
profiles = json.loads(prof_path.read_text()) if prof_path.exists() else {}
runs = {m: {} for m in METHODS}
traces = {}

for path in sorted((ROOT / "data/resumes").glob("*.txt")):
    rid = path.stem
    text = path.read_text()
    if rid not in profiles:
        profiles[rid] = matcher.profile(text)
        prof_path.parent.mkdir(exist_ok=True)
        prof_path.write_text(json.dumps(profiles, indent=2))
    for m in METHODS:
        res = matcher.match(text, method=m, k=10, profile=profiles[rid])
        runs[m][rid] = [r["job_id"] for r in res.results]
        if m == "dense+llm":
            traces[rid] = res.trace
    print(f"{rid}: done ({len(traces[rid]['tool_calls'])} tool calls, "
          f"fallback={traces[rid]['fallback']})")

(ROOT / "artifacts/runs.json").write_text(json.dumps(runs, indent=2))
(ROOT / "artifacts/traces.json").write_text(json.dumps(traces, indent=2))
pool = label_pool(runs, jobs, depth=10)
pool.to_csv(ROOT / "data/labels_to_fill.csv", index=False)
print(f"\nLabel {len(pool)} rows in data/labels_to_fill.csv (relevant = 1 or 0), "
      "then save it as data/labels.csv and run scripts/evaluate.py")
