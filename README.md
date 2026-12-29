# JobMatch: semantic job search for students

I was applying to 15+ roles a month and keyword job search kept showing me senior roles or irrelevant ones. JobMatch is a small project to learn how retrieval, re-ranking and evaluation work in practice: paste a resume and get the best-fitting jobs, each with a reason.

**Live demo:** [jobmatch-iitg.streamlit.app](https://jobmatch-iitg.streamlit.app) (free hosting sleeps when idle; the first load takes about a minute)

## Live jobs, refreshed daily

The app serves **current openings**, not a frozen dataset. `scripts/fetch_live_jobs.py` pulls open roles from the public job-board APIs that startups use (Ashby, Lever, Greenhouse; no API keys), keeps roles in India or remote that are not senior, dedupes them, and writes `data/live_jobs.csv` with an apply link and posting date for each. A GitHub Action (`.github/workflows/refresh-jobs.yml`) runs it every morning and commits the result, and Streamlit Community Cloud redeploys on the push. Boards are listed in `data/live_sources.csv`; one that fails is skipped and reported, never fatal.

The 800-posting 2023–24 sample in `data/jobs.csv` is kept unchanged so the evaluation below stays reproducible.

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
                                   │
                                   ▼
                      Streamlit app  +  FastAPI REST API (/match, /profile, /health)
```

| Part | Tools | Why |
|---|---|---|
| Data | Kaggle LinkedIn Job Postings (≈800 jobs sampled), Pandas | Real postings with full descriptions |
| Baseline | BM25 (`rank_bm25`) | Classic keyword retrieval to compare against |
| Retrieval | `sentence-transformers/all-MiniLM-L6-v2` + FAISS | Semantic search: finds "LLM engineer" for a resume that says "RAG, prompt engineering" |
| Profile extraction | LLM (Groq, OpenAI-compatible API) with validated JSON output | Turns a messy resume into structured fields |
| Re-ranking | LLM with function calling | Judges seniority and fit better than similarity alone; can read a full description or filter by remote/location/level when unsure |
| Evaluation | Hand labels, precision@5 and MRR | Measures whether each step actually helps |
| API | FastAPI, Pydantic, Uvicorn | `/match`, `/profile` and `/health` endpoints with input validation, clear error codes, profile caching and request logging |
| App | Streamlit on Streamlit Community Cloud; Docker image for any container host | Live demo |

## Results

The LLM re-ranker nearly doubles precision@5 over keyword search (0.667 vs 0.367), and its first result was relevant for every test resume.

| Method | precision@5 | MRR |
|---|---|---|
| BM25 (keyword baseline) | 0.367 | 0.435 |
| Embeddings (MiniLM + FAISS) | 0.333 | 0.528 |
| **Embeddings + LLM re-rank** | **0.667** | **1.000** |

**Setup:** 6 resumes (mine + 5 made-up personas in `data/resumes/`) searched against 800 LinkedIn postings. The top-10 results of every method were pooled and labelled by hand, 1 if the person would reasonably apply and 0 if not: 119 pairs, 42 relevant (`data/labels.csv`). Unlabelled results count as not relevant. Re-ranking used `openai/gpt-oss-120b` on Groq.

**What it shows:**
- Embeddings alone did not beat BM25 on precision here; they mostly surfaced similar-sounding roles at the wrong seniority. The gain came from the LLM judging level and role fit.
- In the run, the provider rejected a tool call for 2 of the 6 resumes; the re-ranker finished those without tools instead of falling back, so all 6 got LLM rankings (`artifacts/traces.json`).
- The set is small and labelled by one person, so read these as indicative, not definitive.

## Feedback from real users

Each result has a thumbs up or down ("Good match for you?"), and a short form under the results
asks how useful the shortlist was (1 to 5), whether the tester would apply, and what was wrong.
Votes, answers, the method used and the job titles shown are saved; the resume text is not.

Events go to a Google Sheet through a small Apps Script web app
([docs/feedback_apps_script.gs](docs/feedback_apps_script.gs)): one tab each for searches, votes
and form answers. Set its URL as `FEEDBACK_URL` in the Streamlit secrets. Without it, events are
written to `feedback/feedback.jsonl` only. `python scripts/feedback_report.py Votes.csv
Overall.csv` turns the downloaded tabs into a thumbs-up rate for the top 3 and top 5 per method,
a precision measured by real users rather than by my own labels.

## Design decisions

- **Retrieve then re-rank.** Scoring every job with an LLM is slow and costly. Embeddings narrow ~800 jobs to 20 in milliseconds, and the LLM only judges those 20.
- **Same query for every method.** All three methods search with the same profile-based query, so the comparison is fair.
- **Reliable LLM output.** JSON is validated against a schema; invalid output is sent back to the model once with the error, made-up job IDs are dropped, and if the LLM fails entirely the app falls back to the retrieval order instead of breaking. Rate limits are retried with backoff.
- **API built like a service.** Indexes are built once at startup, not per request. Inputs are validated (resume length, method, k ≤ 20) and bad requests get a 422. A missing API key returns 503 and an LLM failure returns 502 instead of crashing. Each LLM profile is cached by a hash of the resume (LRU, thread-safe), so repeat requests skip the LLM call. Every request logs its method, result count and latency.
- **Tool use, not a single prompt.** The re-ranker sees short job cards and can call `get_job_details` or `filter_jobs` when a card is not enough. Every call is logged in the app's "Agent trace".
- **Fast mode for the live app.** The evaluation let the re-ranker use up to 5 tool rounds with full job details. The app caps it at 2 rounds, shorter details and a 35-second budget, with shorter timeouts and fewer retries, so a visitor gets an answer in well under a minute instead of waiting on rate-limit retries.

## Limitations

- Small, hand-labelled evaluation set (labels by one person), so numbers are indicative, not definitive.
- Live jobs cover the companies in `data/live_sources.csv`, not the whole market; the evaluation uses the older fixed sample.
- The embedding model is used off the shelf, not fine-tuned on job data.

## Next steps

- Fine-tune the embedding model on (resume, relevant job) pairs.
- Hybrid retrieval (BM25 + embeddings) and an LLM-as-a-judge evaluation to label more pairs automatically.
- Live job feeds and a "fresher-friendly / remote during semester" filter for students.

## Run it

```bash
pip install -r requirements-dev.txt   # app + data scripts + tests
python -m pytest -q tests                      # offline tests, no API calls

# 1. data (Kaggle postings.csv from arshkon/linkedin-job-postings)
python scripts/prepare_data.py --source kaggle --path postings.csv --n 800 \
  --title-filter "data|analyst|product|machine learning|ml|ai|engineer|developer|marketing|growth|intern"

# 2. methods + labelling sheet
export GROQ_API_KEY=...                         # free key at console.groq.com
python scripts/run_methods.py                   # writes data/labels_to_fill.csv

# 3. label 1/0 by hand, save as data/labels.csv, then
python scripts/evaluate.py                      # writes results.md

# 4. app and API
streamlit run app.py
uvicorn api:app --port 8000                    # interactive docs at localhost:8000/docs
```

### API

```bash
curl -X POST localhost:8000/match -H "Content-Type: application/json" \
  -d '{"resume_text": "Final-year student, Python, SQL, Power BI ...", "method": "dense+llm", "k": 5, "remote_only": false}'
```

| Endpoint | What it does |
|---|---|
| `GET /health` | Status, number of jobs, whether the LLM is enabled, cache hits and misses |
| `POST /profile` | Resume text → structured profile JSON |
| `POST /match` | Resume text → top-k jobs with retrieval score, LLM fit score and reason, plus latency, tool-call count and whether the fallback was used |

Docker: `docker build -t jobmatch .` then `docker run -p 7860:7860 jobmatch` for the app, or `docker run -e APP=api -p 7860:7860 jobmatch` for the API.

Or open `run_on_colab.ipynb` in Google Colab and run the cells top to bottom.

### Deploy

**Streamlit Community Cloud (live demo):** sign in at share.streamlit.io with GitHub, create an app from this repo with main file `app.py` and Python 3.12, and add `GROQ_API_KEY = "..."` under Secrets.

**Docker (any container host):** `docker build -t jobmatch .` then `docker run -p 7860:7860 -e GROQ_API_KEY=... jobmatch`; add `-e APP=api` to serve the REST API instead.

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
jobmatch/service.py    shared setup for app and API, profile cache
api.py                 FastAPI REST API
app.py                 Streamlit app
tests/                 offline tests with a fake LLM (pipeline and API)
```
