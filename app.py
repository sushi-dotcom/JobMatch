"""JobMatch web app: paste or upload a resume, get a ranked shortlist of jobs with reasons.

Run locally:  streamlit run app.py
Needs data/jobs.csv (see README). Set GROQ_API_KEY for the AI review;
without it the app still works with meaning and keyword matching.
"""
from html import escape

import streamlit as st

from jobmatch.service import MatchService

st.set_page_config(page_title="JobMatch: find jobs worth applying to", layout="centered")

REPO = "https://github.com/sushi-dotcom/JobMatch"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@62..125,400..800&family=Source+Serif+4:opsz,wght@8..60,400;8..60,500&display=swap');

:root {
  --paper: #F3F4F0; --ink: #1E2430; --muted: #5F6673; --rule: #CDD1CB;
  --pine: #2F5D50; --mark: #E9EE7A;
}
.stApp, .stApp .stMarkdown, .stApp label, .stApp [data-testid="stCaptionContainer"],
.stApp button p, .stApp input, .stApp [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stExpander"] summary p {
  font-family: 'Archivo', system-ui, sans-serif;
}
.stApp { background: var(--paper); color: var(--ink); }
[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 760px; padding-top: 3rem; padding-bottom: 4rem; }

.jm-mast { border-bottom: 2px solid var(--ink); padding-bottom: 14px; margin-bottom: 28px; }
.jm-word {
  font-family: 'Archivo', sans-serif; font-stretch: 125%; font-weight: 800;
  font-size: 44px; letter-spacing: -0.02em; line-height: 1; margin: 0; color: var(--ink);
}
.jm-dek { font-size: 17px; color: var(--muted); margin: 10px 0 0; max-width: 34em; line-height: 1.45; }
.jm-count { font-size: 14px; color: var(--muted); margin-top: 6px; }

.jm-h { font-stretch: 112%; font-weight: 700; font-size: 20px; margin: 36px 0 4px; color: var(--ink); }
.jm-sub { font-size: 14px; color: var(--muted); margin: 0 0 8px; }

.jm-read { font-family: 'Source Serif 4', Georgia, serif; font-size: 16px; line-height: 1.6;
  color: var(--ink); margin: 6px 0 4px; }

.jm-row { display: grid; grid-template-columns: 56px 1fr; gap: 0 18px;
  border-top: 1px solid var(--rule); padding: 22px 0 10px; }
.jm-rank { font-stretch: 62%; font-weight: 700; font-size: 44px; line-height: 0.9;
  color: var(--ink); font-variant-numeric: tabular-nums; }
.jm-title { font-weight: 700; font-size: 19px; line-height: 1.3; margin: 0; color: var(--ink); }
.jm-co { font-weight: 400; color: var(--ink); }
.jm-meta { font-size: 14px; color: var(--muted); margin: 4px 0 10px; }
.jm-meta span + span::before { content: ", "; }
.jm-fit { display: inline-block; font-weight: 700; font-size: 14px; color: var(--ink);
  background: linear-gradient(transparent 18%, var(--mark) 18%, var(--mark) 88%, transparent 88%);
  padding: 0 6px; margin: 2px 0 8px -6px; }
.jm-fit-low { background: linear-gradient(transparent 18%, #E3E5DF 18%, #E3E5DF 88%, transparent 88%); }
.jm-why { font-family: 'Source Serif 4', Georgia, serif; font-size: 17px; line-height: 1.6;
  color: var(--ink); margin: 0 0 8px; max-width: 36em; }
.jm-skills { font-size: 14px; color: var(--muted); margin: 0 0 6px; }

.jm-empty { border-top: 1px solid var(--rule); padding: 22px 0; color: var(--ink); font-size: 16px; }
.jm-foot { border-top: 2px solid var(--ink); margin-top: 48px; padding-top: 14px;
  font-size: 14px; color: var(--muted); }
.jm-foot a, .jm-link { color: var(--pine); }

/* Streamlit widgets, tuned to the page */
.stButton > button[kind="primary"] {
  background: var(--pine); border: 1px solid var(--pine); border-radius: 3px;
  font-weight: 700; font-size: 16px; padding: 0.55rem 1.4rem;
}
.stButton > button[kind="primary"]:hover { background: #244A40; border-color: #244A40; }
.stButton > button:focus-visible { outline: 3px solid var(--ink); outline-offset: 2px; }
textarea, [data-testid="stFileUploaderDropzone"] { border-radius: 3px !important; }
textarea { font-family: 'Source Serif 4', Georgia, serif !important; font-size: 15px !important; }
[data-testid="stExpander"] details { border: none; border-left: 2px solid var(--rule); border-radius: 0; }
[data-testid="stExpander"] summary { font-size: 14px; color: var(--muted); padding-left: 10px; }
@media (max-width: 640px) {
  .jm-word { font-size: 34px; }
  .jm-row { grid-template-columns: 40px 1fr; gap: 0 12px; }
  .jm-rank { font-size: 34px; }
}
</style>
"""

METHOD_LABELS = {
    "dense+llm": "AI review",
    "dense": "Meaning match",
    "bm25": "Keyword match",
}
METHOD_HELP = {
    "dense+llm": "Finds 20 jobs close in meaning to your resume, then an AI reads them and ranks "
                 "the best by role, level and skills, with a reason for each.",
    "dense": "Ranks jobs whose descriptions mean something similar to your resume, "
             "even when the words differ.",
    "bm25": "Ranks jobs that share the most words with your resume. "
            "Fast, but misses jobs described differently.",
}


@st.cache_resource(show_spinner="Loading 800 job postings. The first visit takes about a minute.")
def load_service():
    return MatchService.from_env()


def read_upload(file) -> str:
    if file.name.lower().endswith(".pdf"):
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(file).pages)
    return file.read().decode("utf-8", errors="ignore")


def profile_sentence(p: dict) -> str:
    """The extracted profile, as one plain sentence instead of raw JSON."""
    parts = []
    if p.get("seniority"):
        parts.append(f"{escape(str(p['seniority'])).capitalize()}-level candidate")
    if p.get("target_roles"):
        parts.append("looking for " + escape(", ".join(p["target_roles"][:3])) + " roles")
    text = " ".join(parts) or "Candidate"
    if p.get("skills"):
        text += ", with " + escape(", ".join(p["skills"][:8]))
    if p.get("preferred_locations"):
        text += "; prefers " + escape(", ".join(p["preferred_locations"][:3]))
    if p.get("open_to_remote"):
        text += " or remote"
    return text + "."


def result_row(i: int, r: dict) -> str:
    loc = str(r.get("location") or "")
    remote = "Remote" if r.get("remote") and "remote" not in loc.lower() else ""
    meta = [m for m in (loc, remote, r.get("experience_level")) if m]
    meta_html = "".join(f"<span>{escape(str(m))}</span>" for m in meta)
    score = r.get("llm_score")
    fit = ""
    if score is not None:
        cls = "jm-fit" if score >= 6 else "jm-fit jm-fit-low"
        fit = f'<div class="{cls}">Fit {score:.0f} out of 10</div>'
    why = f'<div class="jm-why">{escape(r["reason"])}</div>' if r.get("reason") and score is not None else ""
    skills = f'<div class="jm-skills">Skills asked for: {escape(r["skills"][:180])}</div>' if r.get("skills") else ""
    return (f'<div class="jm-row"><div class="jm-rank">{i}</div><div>'
            f'<div class="jm-title">{escape(r["title"])} <span class="jm-co">at {escape(r["company"] or "a company")}</span></div>'
            f'<div class="jm-meta">{meta_html}</div>{fit}{why}{skills}</div></div>')


st.markdown(CSS, unsafe_allow_html=True)
svc = load_service()
llm_on = svc.llm_enabled

st.markdown(
    '<div class="jm-mast"><div class="jm-word">JobMatch</div>'
    '<div class="jm-dek">Paste your resume and get a short list of jobs worth applying to, '
    'each with the reason it fits.</div>'
    f'<div class="jm-count">Searching {svc.n_jobs} LinkedIn job postings.</div></div>',
    unsafe_allow_html=True)

upload = st.file_uploader("Upload your resume as a PDF or text file", type=["pdf", "txt"])
resume = st.text_area("Or paste it here", height=190,
                      value=read_upload(upload) if upload else "",
                      placeholder="Education, skills, projects, internships, and the roles you want.")

methods = ["dense+llm", "dense", "bm25"] if llm_on else ["dense", "bm25"]
c1, c2 = st.columns([3, 2])
with c1:
    method = st.radio("How to match", methods, format_func=METHOD_LABELS.get, horizontal=True)
with c2:
    k = st.select_slider("Jobs to show", options=[3, 5, 7, 10], value=5)
st.caption(METHOD_HELP[method])
remote_only = st.checkbox("Remote jobs only")
if not llm_on:
    st.caption("AI review is off on this copy because no Groq API key is set.")

go = st.button("Find jobs", type="primary", disabled=not resume.strip())
if not resume.strip():
    st.caption("Add your resume above to search.")

if go:
    with st.spinner("Reading your resume and ranking jobs. AI review takes up to 30 seconds."):
        res = svc.match(resume, method=method, k=k, remote_only=remote_only)

    if res.profile:
        st.markdown('<div class="jm-h">How your resume was read</div>'
                    f'<div class="jm-read">{profile_sentence(res.profile)}</div>',
                    unsafe_allow_html=True)

    label = {"dense+llm": "AI review", "dense": "meaning match", "bm25": "keyword match"}[method]
    st.markdown(f'<div class="jm-h">Your shortlist</div><div class="jm-sub">Ranked by {label}.</div>',
                unsafe_allow_html=True)

    if not res.results:
        st.markdown('<div class="jm-empty">No jobs match with remote only switched on. '
                    'Switch it off to see jobs in any location.</div>', unsafe_allow_html=True)
    for i, r in enumerate(res.results, start=1):
        st.markdown(result_row(i, r), unsafe_allow_html=True)
        with st.expander("Read the full posting"):
            st.write(r["description"][:2500] or "This posting has no description in the dataset.")

    calls = len(res.trace.get("tool_calls", []))
    if method == "dense+llm":
        note = (f"The AI looked up details {calls} time{'s' if calls != 1 else ''} before ranking."
                if calls else "The AI ranked these from the job summaries alone.")
        if res.trace.get("fallback"):
            note = "The AI review failed this time, so these are in meaning-match order."
        st.caption(note)

with st.expander("How it works"):
    st.markdown(
        "1. An AI turns your resume into a short profile: target roles, skills, level and location.\n"
        "2. Every job and your profile are turned into vectors that capture meaning "
        "(MiniLM embeddings, searched with FAISS), and the 20 closest jobs are kept.\n"
        "3. An LLM (gpt-oss-120b on Groq) reads those 20, can open a full posting or filter "
        "by level and location when a summary isn't enough, and ranks the best with a reason.\n\n"
        "Tested on 119 hand-labelled resume and job pairs, AI review put 3.3 relevant jobs in "
        "the top 5 on average, against 1.8 for keyword matching.")

st.markdown(f'<div class="jm-foot">Built by Kshitij Verma. '
            f'<a href="{REPO}">Code, tests and evaluation on GitHub</a>. '
            'Job postings are a 2023–24 LinkedIn sample, so they are for demonstration, '
            'not live openings.</div>', unsafe_allow_html=True)
