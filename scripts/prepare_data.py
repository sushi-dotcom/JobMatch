"""Build data/jobs.csv from a public job-postings dataset.

Kaggle (recommended, has full descriptions):
    python scripts/prepare_data.py --source kaggle --path postings.csv --n 800
Hugging Face (no account needed, but title + skills only):
    python scripts/prepare_data.py --source hf --n 800
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jobmatch.data import load_csv, load_hf, sample_jobs  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--source", choices=["kaggle", "hf"], default="kaggle")
p.add_argument("--path", help="path to postings.csv for --source kaggle")
p.add_argument("--n", type=int, default=800, help="how many jobs to keep")
p.add_argument("--title-filter", default=None,
               help="optional regex on titles, e.g. 'data|analyst|product|machine learning|ai'")
p.add_argument("--out", default="data/jobs.csv")
args = p.parse_args()

if args.source == "kaggle":
    if not args.path:
        sys.exit("--path is required for --source kaggle")
    df = load_csv(args.path)
else:
    df = load_hf()

df = df[df["description"].str.len() > 200] if args.source == "kaggle" else df
df = sample_jobs(df, n=args.n, title_filter=args.title_filter)
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
df.to_csv(args.out, index=False)
print(f"saved {len(df)} jobs to {args.out}")
print(df[["title", "company", "location", "experience_level"]].head(10).to_string())
