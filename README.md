# JobMatch: semantic job search for students

I was applying to 15+ roles a month and keyword job search kept showing me senior roles or irrelevant ones. JobMatch is a small project to learn how retrieval, re-ranking and evaluation work in practice: paste a resume and get the best-fitting jobs, each with a reason.

**Live demo:** _add your Hugging Face Spaces link_

## How it works

```
resume ──► LLM extracts a profile (JSON: roles, skills, seniority, location)
                │
                ▼
        search query ──► 1. BM25 keyword search        (baseline)
                     ──► 2. Embeddings + FAISS         (semantic retrieval, top 20)
                                   │
                                   ▼
                         3. LLM re-ranker with tools   (re-orders the 20, explains top 5)
                              tools: get_job_details, filter_jobs
```

| Part | Tools | Why |
|---|---|---|
| Data | Kaggle LinkedIn Job Postings (≈800 jobs sampled), Pandas | Real postings with full descriptions |
| Baseline | BM25 (`rank_bm25`) | Classic keyword retrieval to compare against |
| Retrieval | `sentence-transformers/all-MiniLM-L6-v2` + FAISS | Semantic search: finds "LLM engineer" for a resume that says "RAG, prompt engineering" |
| Profile extraction | LLM (Groq, OpenAI-compatible API) with validated JSON output | Turns a messy resume into structured fields |
| Re-ranking | LLM with function calling | Judges seniority and fit better than similarity alone; can read a full description or filter by remote/location/level when unsure |
| Evaluation | Hand labels, precision@5 and MRR | Measures whether each step actually helps |
| App | Streamlit, Docker, Hugging Face Spaces | Live demo |

## Results

_Fill in from `results.md` after running the evaluation; do not estimate._

| Method | precision@5 | MRR |
|---|---|---|
| BM25 (keyword) | – | – |
| Embeddings | – | – |
| Embeddings + LLM re-rank | – | – |

**Setup:** 6 resumes (mine + 5 made-up personas in `data/resumes/`), top-10 results from each method pooled and labelled by hand as relevant or not (`data/labels.csv`).

## Design decisions

- **Retrieve then re-rank.** Scoring every job with an LLM is slow and costly. Embeddings narrow ~800 jobs to 20 in milliseconds, and the LLM only judges those 20.
- **Same query for every method.** All three methods search with the same profile-based query, so the comparison is fair.
- **Reliable LLM output.** JSON is validated against a schema; invalid output is sent back to the model once with the error, made-up job IDs are dropped, and if the LLM fails entirely the app falls back to the retrieval order instead of breaking. Rate limits are retried with backoff.
- **Tool use, not a single prompt.** The re-ranker sees short job cards and can call `get_job_details` or `filter_jobs` when a card is not enough. Every call is logged in the app's "Agent trace".

## Limitations

- Small, hand-labelled evaluation set (labels by one person), so numbers are indicative, not definitive.
- Job postings are a static sample, not live listings.
- The embedding model is used off the shelf, not fine-tuned on job data.

## Next steps

- Fine-tune the embedding model on (resume, relevant job) pairs.
- Hybrid retrieval (BM25 + embeddings) and an LLM-as-a-judge evaluation to label more pairs automatically.
- Live job feeds and a "fresher-friendly / remote during semester" filter for students.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q tests                      # offline tests, no API calls

# 1. data (Kaggle postings.csv from arshkon/linkedin-job-postings)
python scripts/prepare_data.py --source kaggle --path postings.csv --n 800 \
  --title-filter "data|analyst|product|machine learning|ml|ai|engineer|developer|marketing|growth|intern"

# 2. methods + labelling sheet
export GROQ_API_KEY=...                         # free key at console.groq.com
python scripts/run_methods.py                   # writes data/labels_to_fill.csv

# 3. label 1/0 by hand, save as data/labels.csv, then
python scripts/evaluate.py                      # writes results.md

# 4. app
streamlit run app.py
```

Or open `run_on_colab.ipynb` in Google Colab and run the cells top to bottom.

### Deploy on Hugging Face Spaces

Create a new Space with the **Docker** SDK, push this repo to it (including `data/jobs.csv`), and add `GROQ_API_KEY` under Settings → Variables and secrets. The Dockerfile serves the app on port 7860.

## Project layout

```
jobmatch/data.py       load and clean postings into one schema
jobmatch/retrieval.py  BM25 and embedding + FAISS retrievers
jobmatch/llm.py        OpenAI-compatible client, retries, JSON parsing and validation
jobmatch/extract.py    resume -> profile JSON
jobmatch/rerank.py     LLM re-ranker with tool calling and fallback
jobmatch/pipeline.py   end-to-end matching
jobmatch/evaluate.py   precision@k, MRR, label pooling
scripts/               prepare data, run methods, evaluate
app.py                 Streamlit app
tests/                 offline tests with a fake LLM
```
