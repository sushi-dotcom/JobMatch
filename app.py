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
.jm-dek { font-size: 16px; color: var(--muted); margin: 10px 0 0; max-width: 34em; line-height: 1.45; }
.jm-count { font-size: 14px; color: var(--muted); margin-top: 6px; }

.jm-h { font-stretch: 112%; font-weight: 700; font-size: 16px; margin: 40px 0 4px; color: var(--pine); }
.jm-sub { font-size: 14px; color: var(--muted); margin: 0 0 8px; }

.jm-read { font-family: 'Source Serif 4', Georgia, serif; font-size: 16px; line-height: 1.6;
  color: var(--ink); margin: 6px 0 4px; }

.jm-row { display: grid; grid-template-columns: 56px 1fr; gap: 0 18px;
  border-top: 1px solid var(--rule); padding: 22px 0 10px; }
.jm-rank { font-stretch: 62%; font-weight: 700; font-size: 44px; line-height: 0.9;
  color: var(--ink); font-variant-numeric: tabular-nums; }
.jm-title { font-weight: 700; font-size: 16px; line-height: 1.3; margin: 0; color: var(--ink); }
.jm-co { font-weight: 400; color: var(--ink); }
.jm-meta { font-size: 14px; color: var(--muted); margin: 4px 0 10px; }
.jm-meta span + span::before { content: ", "; }
.jm-fit { display: inline-block; font-weight: 700; font-size: 14px; color: var(--ink);
  background: linear-gradient(transparent 18%, var(--mark) 18%, var(--mark) 88%, transparent 88%);
  padding: 0 6px; margin: 2px 0 8px -6px; }
.jm-fit-low { background: linear-gradient(transparent 18%, #E3E5DF 18%, #E3E5DF 88%, transparent 88%); }
.jm-why { font-family: 'Source Serif 4', Georgia, serif; font-size: 16px; line-height: 1.6;
  color: var(--ink); margin: 0 0 8px; max-width: 36em; }
.jm-skills { font-size: 14px; color: var(--muted); margin: 0 0 6px; }

.jm-empty { border-top: 1px solid var(--rule); padding: 22px 0; color: var(--ink); font-size: 16px; }
.jm-foot { border-top: 2px solid var(--ink); margin-top: 48px; padding-top: 14px;
  font-size: 14px; color: var(--muted); }
.jm-foot a, .jm-link { color: var(--pine); }

/* Streamlit widgets, tuned to the page */
.stButton > button[kind="primary"] {
  background: var(--pine); border: 1px solid var(--pine); border-radius: 6px;
  font-weight: 700; font-size: 16px; padding: 0.55rem 1.4rem;
}
.stButton > button[kind="primary"]:hover { background: #244A40; border-color: #244A40; }
.stButton > button:focus-visible { outline: 3px solid var(--ink); outline-offset: 2px; }
textarea, [data-testid="stFileUploaderDropzone"] { border-radius: 3px !important; }
textarea { font-family: 'Source Serif 4', Georgia, serif !important; font-size: 16px !important; }
[data-testid="stExpander"] details { border: none; border-left: 2px solid var(--rule); border-radius: 0; }
[data-testid="stExpander"] summary { font-size: 14px; color: var(--muted); padding-left: 10px; }
@media (max-width: 640px) {
  .jm-word { font-size: 34px; }
  .jm-row { grid-template-columns: 40px 1fr; gap: 0 12px; }
  .jm-rank { font-size: 34px; }
}
:root { --gold: #2F5D50; --silver: #3E5C8A; --bronze: #8A6A3E; --band: #E6ECE7; }
.stApp [data-testid="stWidgetLabel"] p { font-size: 14px; color: var(--muted); }

/* method tiles */
.stApp [data-testid="stRadioGroup"] { gap: 10px; flex-wrap: wrap; }
.stApp label[data-testid="stRadioOption"] {
  border: 1px solid var(--rule); background: #FBFBF9; border-radius: 6px;
  padding: 10px 14px; margin: 0; min-width: 170px; cursor: pointer;
}
.stApp label[data-testid="stRadioOption"]:hover { border-color: var(--muted); }
.stApp label[data-testid="stRadioOption"][data-selected="true"] {
  border: 2px solid var(--pine); background: #E3EEE9; padding: 9px 13px;
}
.stApp label[data-testid="stRadioOption"]:has(input:focus-visible) { outline: 3px solid var(--ink); outline-offset: 2px; }
.stApp label[data-testid="stRadioOption"] > div > div:first-child { display: none; }
.stApp label[data-testid="stRadioOption"] p { font-size: 14px; line-height: 1.4; color: var(--muted); }
.stApp label[data-testid="stRadioOption"] p strong { font-size: 16px; color: var(--ink); }
.stApp label[data-testid="stRadioOption"][data-selected="true"] p strong { color: var(--pine); }

/* podium */
.jm-podium { display: flex; align-items: flex-end; gap: 14px; background: var(--band);
  border-radius: 8px; padding: 22px 18px 0; margin: 8px 0 6px; }
.jm-place { flex: 1; display: flex; flex-direction: column; min-width: 0; }
.jm-card { background: #FFFFFF; border-radius: 6px 6px 0 0; padding: 14px 14px 12px;
  border-top: 4px solid var(--c); }
.jm-card .jm-title { margin-bottom: 4px; }
.jm-card .jm-why { font-size: 14px; line-height: 1.5; margin: 6px 0 0; }
.jm-step { background: var(--c); color: #FFFFFF; display: flex; align-items: center;
  justify-content: center; font-stretch: 62%; font-weight: 800; font-size: 40px; }
.jm-p1 { --c: var(--gold); order: 2; } .jm-p1 .jm-step { height: 112px; }
.jm-p2 { --c: var(--silver); order: 1; } .jm-p2 .jm-step { height: 80px; }
.jm-p3 { --c: var(--bronze); order: 3; } .jm-p3 .jm-step { height: 56px; }
.jm-place-label { font-size: 14px; color: var(--muted); margin-bottom: 6px; }
.jm-score { font-weight: 700; font-size: 14px; color: var(--c); margin-top: 6px; }
@media (max-width: 640px) {
  .jm-podium { flex-direction: column; align-items: stretch; padding: 14px; gap: 10px; }
  .jm-p1, .jm-p2, .jm-p3 { order: 0; }
  .jm-step { height: 36px !important; font-size: 22px; border-radius: 0 0 6px 6px; }
}
/* background, masthead band, panels */
.stApp {
  background-color: var(--paper);
  background-image: radial-gradient(#D6DAD2 1px, transparent 1px);
  background-size: 22px 22px;
}
.jm-mast {
  background: var(--pine); color: #FFFFFF; border-bottom: none;
  margin: -4.5rem calc(50% - 50vw) 30px; padding: 70px calc(50vw - 50%) 26px;
}
.jm-mast .jm-word { color: #FFFFFF; }
.jm-mast .jm-dek { color: #D9E6E0; }
.jm-facts { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px; }
.jm-fact { background: rgba(255,255,255,0.12); color: #FFFFFF; border-radius: 999px;
  padding: 4px 12px; font-size: 14px; }
.stApp [data-testid="stVerticalBlockBorderWrapper"]:has(textarea) {
  background: #FFFFFF; border: 1px solid var(--rule) !important; border-radius: 10px;
  padding: 6px 8px;
}
.jm-results { background: #E4ECF0; border-radius: 10px; padding: 4px 18px 10px; margin-top: 18px; }
.jm-results .jm-h { margin-top: 18px; color: var(--silver); }
.jm-podium { background: transparent; padding: 18px 0 0; }
.jm-read-box { background: #FFFFFF; border-left: 4px solid var(--pine); border-radius: 6px;
  padding: 12px 16px; margin: 8px 0 4px; }
.jm-read-box .jm-read { margin: 0; }
</style>
"""

METHOD_LABELS = {
    "dense+llm": "AI review",
    "dense": "Meaning match",
    "bm25": "Keyword match",
}
METHOD_TILES = {
    "dense+llm": "**AI review**  \nBest: an AI ranks the top 20",
    "dense": "**Meaning match**  \nSimilar meaning, any wording",
    "bm25": "**Keyword match**  \nShared words only",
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


def podium(rows: list[dict]) -> str:
    places = []
    for i, r in enumerate(rows[:3], start=1):
        score = r.get("llm_score")
        sc = f'<div class="jm-score">Fit {score:.0f} out of 10</div>' if score is not None else ""
        why = (f'<div class="jm-why">{escape(r["reason"])}</div>'
               if r.get("reason") and score is not None else "")
        loc = escape(str(r.get("location") or ""))
        lvl = escape(str(r.get("experience_level") or ""))
        meta = ", ".join(m for m in (loc, lvl) if m)
        places.append(
            f'<div class="jm-place jm-p{i}"><div class="jm-card">'
            f'<div class="jm-title">{escape(r["title"])}</div>'
            f'<div class="jm-meta">{escape(r["company"] or "")}{" in " + meta if meta else ""}</div>'
            f'{sc}{why}</div><div class="jm-step">{i}</div></div>')
    return f'<div class="jm-podium">{"".join(places)}</div>'


st.markdown(CSS, unsafe_allow_html=True)
svc = load_service()
llm_on = svc.llm_enabled

st.markdown(
    '<div class="jm-mast"><div class="jm-word">JobMatch</div>'
    '<div class="jm-dek">Paste your resume and get a short list of jobs worth applying to, '
    'each with the reason it fits.</div>'
    '<div class="jm-facts">'
    f'<span class="jm-fact">{svc.n_jobs} LinkedIn postings</span>'
    '<span class="jm-fact">3 ways to match</span>'
    '<span class="jm-fact">Tested on 119 labelled pairs</span></div></div>',
    unsafe_allow_html=True)

panel = st.container(border=True)
with panel:
    upload = st.file_uploader("Upload your resume as a PDF or text file", type=["pdf", "txt"])
    resume = st.text_area("Or paste it here", height=190,
                          value=read_upload(upload) if upload else "",
                          placeholder="Education, skills, projects, internships, and the roles you want.")

methods = ["dense+llm", "dense", "bm25"] if llm_on else ["dense", "bm25"]
method = st.radio("How to match", methods, format_func=METHOD_TILES.get, horizontal=True)
st.caption(METHOD_HELP[method])
k = st.select_slider("Jobs to show", options=[3, 5, 7, 10], value=5)
remote_only = st.checkbox("Remote jobs only")
if not llm_on:
    st.caption("AI review is off on this copy because no Groq API key is set.")

go = st.button("Find jobs", type="primary", disabled=not resume.strip())
if not resume.strip():
    st.caption("Add your resume above to search.")

if go:
    import time as _time
    t0 = _time.monotonic()
    with st.status("Reading your resume", expanded=False) as status:
        if llm_on:
            svc.profile(resume)  # cached, so match() below reuses it
        status.update(label="AI is reviewing the 20 closest jobs" if method == "dense+llm"
                      else "Ranking jobs")
        res = svc.match(resume, method=method, k=k, remote_only=remote_only)
        status.update(label=f"Done in {_time.monotonic() - t0:.0f} seconds", state="complete")

    if res.profile:
        st.markdown('<div class="jm-h">How your resume was read</div>'
                    f'<div class="jm-read-box"><div class="jm-read">{profile_sentence(res.profile)}</div></div>',
                    unsafe_allow_html=True)

    label = {"dense+llm": "AI review", "dense": "meaning match", "bm25": "keyword match"}[method]
    st.markdown(f'<div class="jm-h">Your shortlist</div><div class="jm-sub">Ranked by {label}.</div>',
                unsafe_allow_html=True)

    if not res.results:
        st.markdown('<div class="jm-empty">No jobs match with remote only switched on. '
                    'Switch it off to see jobs in any location.</div>', unsafe_allow_html=True)
    top, rest = res.results[:3], res.results[3:]
    if top:
        st.markdown(f'<div class="jm-results"><div class="jm-h">Top 3</div>{podium(top)}</div>',
                    unsafe_allow_html=True)
        for i, r in enumerate(top, start=1):
            with st.expander(f"Full posting for place {i}: {r['title']}"):
                st.write(r["description"][:2500] or "This posting has no description in the dataset.")
    if rest:
        st.markdown('<div class="jm-h">Also worth a look</div>', unsafe_allow_html=True)
    for i, r in enumerate(rest, start=4):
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
