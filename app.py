"""JobMatch web app: paste or upload a resume, get a ranked shortlist of jobs with reasons.

Run locally:  streamlit run app.py
Serves data/live_jobs.csv when present, else the data/jobs.csv sample (see README). Set GROQ_API_KEY for the AI review;
without it the app still works with meaning and keyword matching.
"""
import re
import time
import uuid
from html import escape
from pathlib import Path

import streamlit as st

from jobmatch.service import MatchService, jobs_path, live_meta
from jobmatch.feedback import feedback_url, send as send_feedback
from jobmatch.jdsections import skills_in
from jobmatch.textfmt import format_description

st.set_page_config(page_title="JobMatch: find jobs worth applying to", layout="wide")

REPO = "https://github.com/sushi-dotcom/JobMatch"
RESUMES = Path(__file__).parent / "data/resumes"
SAMPLES = {  # button label -> file in data/resumes
    "ML student": "kshitij.txt",
    "Analyst": "persona_data_analyst.txt",
    "Frontend": "persona_frontend.txt",
    "Product": "persona_product.txt",
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@62..125,400..800&family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&display=swap');

:root {
  --paper: #F3F4F0; --ink: #1E2430; --muted: #5F6673; --rule: #D3D7D0;
  --pine: #2F5D50; --pine-dark: #234A3F; --pine-tint: #E3EEE9;
  --gold: #2F5D50; --silver: #3E5C8A; --bronze: #8A6A3E;
  --mark: #E9EE7A; --band: #E4ECF0; --card: #FFFFFF;
}
.stApp, .stApp .stMarkdown, .stApp label, .stApp [data-testid="stCaptionContainer"],
.stApp button p, .stApp input, .stApp [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stExpander"] summary p {
  font-family: 'Archivo', system-ui, sans-serif;
}
.stApp {
  background-color: var(--paper); color: var(--ink);
  background-image: radial-gradient(#D6DAD2 1px, transparent 1px); background-size: 22px 22px;
}
[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1040px; padding-top: 3rem; padding-bottom: 4rem; }
.stApp [data-testid="stWidgetLabel"] p { font-size: 14px; color: var(--muted); }

/* ---------- hero ---------- */
.jm-hero {
  background: var(--pine); color: #FFFFFF;
  margin: -4.5rem calc(50% - 50vw) 0; padding: 76px calc(50vw - 50%) 44px;
}
.jm-hero-grid { display: grid; grid-template-columns: 1.15fr 1fr; gap: 48px; align-items: center; }
.jm-brand { font-stretch: 125%; font-weight: 800; font-size: 16px; letter-spacing: 0.01em;
  color: #CFE3DA; margin-bottom: 22px; }
.jm-headline { font-weight: 800; font-size: 46px; line-height: 1.05;
  letter-spacing: -0.02em; color: #FFFFFF; margin: 0 0 16px; }
.jm-lede { font-size: 16px; line-height: 1.55; color: #D9E6E0; max-width: 30em; margin: 0; }
.jm-facts { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 22px; }
.jm-fact { background: rgba(255,255,255,0.12); color: #FFFFFF; border-radius: 999px;
  padding: 5px 12px; font-size: 14px; }

/* preview card in the hero: what a result looks like */
.jm-preview { background: var(--card); color: var(--ink); border-radius: 12px; padding: 18px 18px 14px;
  box-shadow: 0 18px 40px rgba(12, 32, 26, 0.35); transform: rotate(-1.2deg); }
.jm-preview-top { display: flex; align-items: center; gap: 12px; }
.jm-medal { width: 38px; height: 38px; border-radius: 8px; background: var(--pine); color: #fff;
  display: flex; align-items: center; justify-content: center; font-stretch: 62%;
  font-weight: 800; font-size: 24px; flex: none; }
.jm-preview .jm-meta { margin: 2px 0 0; }
.jm-preview .jm-why { font-size: 14px; margin: 12px 0 10px; }
.jm-preview-under { font-size: 14px; color: #CFE3DA; margin: 14px 4px 0; }

/* ---------- steps strip ---------- */
.jm-steps { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin: 26px 0 30px; }
.jm-stepcard { background: var(--card); border: 1px solid var(--rule); border-radius: 10px;
  padding: 14px 16px; }
.jm-stepnum { width: 26px; height: 26px; border-radius: 50%; background: var(--pine-tint);
  color: var(--pine); font-weight: 800; font-size: 14px; display: flex; align-items: center;
  justify-content: center; margin-bottom: 8px; }
.jm-steptitle { font-weight: 700; font-size: 16px; color: var(--ink); }
.jm-steptext { font-size: 14px; color: var(--muted); line-height: 1.45; margin-top: 2px; }

/* ---------- form ---------- */
.jm-h { font-stretch: 112%; font-weight: 700; font-size: 16px; margin: 6px 0 2px; color: var(--pine); }
.jm-sub { font-size: 14px; color: var(--muted); margin: 0 0 10px; }
.stApp [data-testid="stVerticalBlockBorderWrapper"]:has(textarea) {
  background: var(--card); border: 1px solid var(--rule) !important; border-radius: 12px;
  padding: 10px 12px;
}
textarea, [data-testid="stFileUploaderDropzone"] { border-radius: 8px !important; }
textarea { font-family: 'Source Serif 4', Georgia, serif !important; font-size: 16px !important; }

/* sample buttons: quiet chips */
.stApp .stButton > button[kind="secondary"] {
  border-radius: 999px; border: 1px solid var(--rule); background: #FBFBF9; color: var(--ink);
  padding: 2px 8px; min-height: 34px;
}
.stApp .stButton > button[kind="secondary"]:hover { border-color: var(--pine); color: var(--pine); }
.stApp .stButton > button[kind="secondary"] p { font-size: 14px; }

/* method tiles */
.stApp [data-testid="stRadioGroup"] { gap: 10px; width: 100%; }
.stApp [data-testid="stRadioGroup"] > div { width: 100%; }
.stApp label[data-testid="stRadioOption"] {
  border: 1px solid var(--rule); background: #FBFBF9; border-radius: 10px;
  padding: 12px 16px; margin: 0; width: 100%; cursor: pointer;
}
.stApp label[data-testid="stRadioOption"]:hover { border-color: var(--muted); }
.stApp label[data-testid="stRadioOption"][data-selected="true"] {
  border: 2px solid var(--pine); background: var(--pine-tint); padding: 11px 15px;
}
.stApp label[data-testid="stRadioOption"]:has(input:focus-visible) { outline: 3px solid var(--ink); outline-offset: 2px; }
.stApp label[data-testid="stRadioOption"] > div > div:first-child { display: none; }
.stApp label[data-testid="stRadioOption"] p { font-size: 14px; line-height: 1.4; color: var(--muted); }
.stApp label[data-testid="stRadioOption"] p strong { font-size: 16px; color: var(--ink); }
.stApp label[data-testid="stRadioOption"][data-selected="true"] p strong { color: var(--pine); }

/* main action */
.stApp .stButton > button[kind="primary"] {
  background: var(--pine); border: 1px solid var(--pine); border-radius: 10px;
  font-weight: 700; min-height: 50px; width: 100%;
}
.stApp .stButton > button[kind="primary"] p { font-size: 16px; }
.stApp .stButton > button[kind="primary"]:disabled {
  background: #DCE1DA; border-color: #DCE1DA; color: var(--muted); }
.stApp .stButton > button[kind="primary"]:disabled p { color: var(--muted); }
.stApp .stButton > button[kind="primary"]:not(:disabled):hover { background: var(--pine-dark); border-color: var(--pine-dark); }
.stApp .stButton > button:focus-visible { outline: 3px solid var(--ink); outline-offset: 2px; }

/* ---------- results ---------- */
.jm-read-box { background: var(--card); border-left: 4px solid var(--pine); border-radius: 8px;
  padding: 12px 16px; margin: 8px 0 4px; font-family: 'Source Serif 4', Georgia, serif;
  font-size: 16px; line-height: 1.6; color: var(--ink); }
.jm-results { background: var(--band); border-radius: 14px; padding: 6px 20px 18px; margin-top: 18px; }
.jm-results .jm-h { margin-top: 16px; color: var(--silver); }
.jm-podium { display: flex; align-items: flex-end; gap: 14px; padding-top: 14px; }
.jm-place { flex: 1; display: flex; flex-direction: column; min-width: 0; }
.jm-card { background: var(--card); border-radius: 10px 10px 0 0; padding: 14px 14px 12px;
  border-top: 4px solid var(--c); }
.jm-title { font-weight: 700; font-size: 16px; line-height: 1.3; color: var(--ink); }
.jm-meta { font-size: 14px; color: var(--muted); margin: 4px 0 8px; }
.jm-meta span + span::before { content: ", "; }
.jm-score { font-weight: 700; font-size: 14px; color: var(--c); margin-top: 4px; }
.jm-why { font-family: 'Source Serif 4', Georgia, serif; font-size: 16px; line-height: 1.55;
  color: var(--ink); margin: 6px 0 8px; max-width: 40em; }
.jm-card .jm-why { font-size: 14px; }
.jm-vote { font-size: 13px; color: #5B6270; margin: 8px 0 0; }
.jm-missing { font-size: 13px; color: #8A6A3E; margin: 2px 0 6px; }
.jm-chips { display: flex; flex-wrap: wrap; gap: 6px; margin: 6px 0 4px; }
.jm-chip { background: var(--pine-tint); color: var(--pine); border-radius: 999px;
  padding: 2px 10px; font-size: 14px; font-weight: 600; }
.jm-step { background: var(--c); color: #FFFFFF; display: flex; align-items: center;
  justify-content: center; font-stretch: 62%; font-weight: 800; font-size: 40px; }
.jm-p1 { --c: var(--gold); order: 2; } .jm-p1 .jm-step { height: 112px; }
.jm-p2 { --c: var(--silver); order: 1; } .jm-p2 .jm-step { height: 80px; }
.jm-p3 { --c: var(--bronze); order: 3; } .jm-p3 .jm-step { height: 56px; }

.jm-row { display: grid; grid-template-columns: 56px 1fr; gap: 0 18px; background: var(--card);
  border: 1px solid var(--rule); border-radius: 10px; padding: 18px 18px 10px; margin-top: 12px; }
.jm-rank { font-stretch: 62%; font-weight: 700; font-size: 40px; line-height: 0.9; color: var(--muted);
  font-variant-numeric: tabular-nums; }
.jm-fit { display: inline-block; font-weight: 700; font-size: 14px; color: var(--ink);
  background: linear-gradient(transparent 18%, var(--mark) 18%, var(--mark) 88%, transparent 88%);
  padding: 0 6px; margin: 0 0 4px -6px; }
.jm-skills { font-size: 14px; color: var(--muted); margin: 0 0 6px; }
.jm-apply-row { display: flex; align-items: center; gap: 12px; margin: 10px 0 2px; }
.jm-apply { background: var(--pine); color: #FFFFFF !important; text-decoration: none !important;
  font-weight: 700; font-size: 14px; border-radius: 8px; padding: 6px 14px; }
.jm-apply:hover { background: var(--pine-dark); }
.jm-apply:focus-visible { outline: 3px solid var(--ink); outline-offset: 2px; }
.jm-posted { font-size: 14px; color: var(--muted); }
.jm-empty { background: var(--card); border-radius: 10px; padding: 18px; margin-top: 12px; }

[data-testid="stExpander"] details { border: none; border-left: 2px solid var(--rule); border-radius: 0; }
[data-testid="stExpander"] summary { font-size: 14px; color: var(--muted); padding-left: 10px; }

.jm-foot { border-top: 2px solid var(--ink); margin-top: 48px; padding-top: 14px;
  font-size: 14px; color: var(--muted); }
.jm-foot a { color: var(--pine); }

@media (max-width: 860px) {
  .jm-hero-grid { grid-template-columns: 1fr; gap: 28px; }
  .jm-headline { font-size: 34px; }
  .jm-steps { grid-template-columns: 1fr; }
  .jm-podium { flex-direction: column; align-items: stretch; gap: 10px; }
  .jm-p1, .jm-p2, .jm-p3 { order: 0; }
  .jm-step { height: 36px !important; font-size: 22px; border-radius: 0 0 10px 10px; }
  .jm-row { grid-template-columns: 40px 1fr; gap: 0 12px; }
}
@media (prefers-reduced-motion: reduce) { .jm-preview { transform: none; } }
</style>
"""

METHOD_TILES = {
    "dense+llm": "**AI review**  \nMost accurate: an AI ranks the top 20",
    "dense": "**Meaning match**  \nInstant: similar meaning, any wording",
    "bm25": "**Keyword match**  \nInstant: shared words only",
}
METHOD_HELP = {
    "dense+llm": "Finds the 15 jobs closest in meaning to your resume, then an AI reads each job's "
                 "requirements, experience and skills and rates your fit out of 10, with a reason "
                 "and any gaps. "
                 "Takes up to a minute.",
    "dense": "Ranks jobs whose descriptions mean something similar to your resume, "
             "even when the words differ.",
    "bm25": "Ranks jobs that share the most words with your resume. Misses jobs "
            "described differently.",
}
RANKED_BY = {"dense+llm": "AI review", "dense": "meaning match", "bm25": "keyword match"}


@st.cache_resource(show_spinner="Loading job postings. The first visit takes about a minute.",
                   max_entries=1)
def load_service(data_version: str):
    """Built once per version of the job file, so the daily refresh shows up without a restart."""
    return MatchService.from_env()


def data_version() -> str:
    p = jobs_path()
    return f"{p}:{p.stat().st_mtime_ns}" if p.exists() else str(p)


def read_upload(file) -> str:
    if file.name.lower().endswith(".pdf"):
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(file).pages)
    return file.read().decode("utf-8", errors="ignore")


def load_sample(name: str):
    text = (RESUMES / SAMPLES[name]).read_text()
    st.session_state["resume"] = text.replace("SAMPLE PERSONA (made up for evaluation)\n", "")


def profile_sentence(p: dict) -> str:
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


def matching_skills(profile: dict | None, row: dict, limit: int = 5) -> list[str]:
    """Skills from the resume profile that the job's text mentions (whole-word match)."""
    if not profile or not profile.get("skills"):
        return []
    text = f" {row.get('skills', '')} {row.get('title', '')} {row.get('description', '')} ".lower()
    found = []
    for skill in profile["skills"]:
        s = str(skill).strip()
        if s and re.search(r"(?<![a-z0-9])" + re.escape(s.lower()) + r"(?![a-z0-9])", text):
            found.append(s)
    return found[:limit]


def missing_line(r: dict) -> str:
    gaps = [g for g in (r.get("missing") or []) if g]
    if not gaps or r.get("llm_score") is None:
        return ""
    return f'<div class="jm-missing">Gaps: {escape("; ".join(gaps))}</div>'


def chips(skills: list[str]) -> str:
    if not skills:
        return ""
    return '<div class="jm-chips">' + "".join(
        f'<span class="jm-chip">{escape(s)}</span>' for s in skills) + "</div>"


def years_label(r: dict) -> str:
    raw = str(r.get("min_years", "")).strip()
    if raw in ("", "nan"):
        return ""
    n = int(float(raw))
    return "Open to freshers" if n == 0 else f"Needs {n}+ year{'s' if n > 1 else ''}"


def meta_line(r: dict) -> str:
    loc = str(r.get("location") or "")
    remote = "Remote" if r.get("remote") and "remote" not in loc.lower() else ""
    return "".join(f"<span>{escape(str(m))}</span>"
                   for m in (r.get("company") or "", loc, remote, r.get("experience_level"),
                             years_label(r)) if m)


def apply_link(r: dict) -> str:
    url = str(r.get("apply_url") or "")
    if not url.startswith("http"):
        return ""
    posted = str(r.get("posted_at") or "")
    when = f'<span class="jm-posted">Posted {escape(posted)}</span>' if posted else ""
    return (f'<div class="jm-apply-row"><a class="jm-apply" href="{escape(url)}" target="_blank" '
            f'rel="noopener">Apply</a>{when}</div>')


def podium(rows: list[dict], profile: dict | None) -> str:
    places = []
    for i, r in enumerate(rows[:3], start=1):
        score = r.get("llm_score")
        sc = f'<div class="jm-score">Fit {score:.0f} out of 10</div>' if score is not None else ""
        why = (f'<div class="jm-why">{escape(r["reason"])}</div>'
               if r.get("reason") and score is not None else "")
        places.append(
            f'<div class="jm-place jm-p{i}"><div class="jm-card">'
            f'<div class="jm-title">{escape(r["title"])}</div>'
            f'<div class="jm-meta">{meta_line(r)}</div>{sc}{why}{missing_line(r)}'
            f'{chips(matching_skills(profile, r, 4))}{apply_link(r)}</div>'
            f'<div class="jm-step">{i}</div></div>')
    return f'<div class="jm-podium">{"".join(places)}</div>'


def result_row(i: int, r: dict, profile: dict | None) -> str:
    score = r.get("llm_score")
    fit = f'<div class="jm-fit">Fit {score:.0f} out of 10</div>' if score is not None else ""
    why = f'<div class="jm-why">{escape(r["reason"])}</div>' if r.get("reason") and score is not None else ""
    found = matching_skills(profile, r)
    asked = str(r.get("skills") or "").strip() or ", ".join(skills_in(r.get("description", "")))
    extra = chips(found) if found else (
        f'<div class="jm-skills">Skills asked for: {escape(asked[:180])}</div>' if asked else "")
    return (f'<div class="jm-row"><div class="jm-rank">{i}</div><div>'
            f'<div class="jm-title">{escape(r["title"])}</div>'
            f'<div class="jm-meta">{meta_line(r)}</div>{fit}{why}{missing_line(r)}{extra}'
            f'{apply_link(r)}</div></div>')


def tester_id() -> str:
    """A random id per browser session, so one tester's votes can be grouped. Not personal."""
    if "tester" not in st.session_state:
        st.session_state["tester"] = uuid.uuid4().hex[:8]
    return st.session_state["tester"]


def _on_vote(key: str, run_id: str, method: str, rank: int, r: dict):
    value = st.session_state.get(key)
    send_feedback({"type": "vote", "run_id": run_id, "tester": tester_id(), "method": method,
                   "rank": rank, "job_id": r.get("job_id"), "title": r.get("title"),
                   "company": r.get("company"), "ai_score": r.get("llm_score"),
                   "vote": "cleared" if value is None else ("up" if value == 1 else "down")})


def vote_widget(run_id: str, method: str, rank: int, r: dict):
    key = f"vote-{run_id}-{rank}"
    st.markdown('<div class="jm-vote">Good match for you?</div>', unsafe_allow_html=True)
    st.feedback("thumbs", key=key, on_change=_on_vote, args=(key, run_id, method, rank, r))


def overall_form(run_id: str, method: str):
    st.markdown('<div class="jm-h" style="margin-top:30px">Help improve JobMatch</div>',
                unsafe_allow_html=True)
    if st.session_state.get(f"sent-{run_id}"):
        st.success("Thank you. Your feedback was saved.")
        return
    with st.form(f"overall-{run_id}", border=True):
        useful = st.select_slider("How useful was this shortlist?", options=[1, 2, 3, 4, 5],
                                  value=3, format_func=lambda v: {1: "1 Not useful", 3: "3 Okay",
                                                                  5: "5 Very useful"}.get(v, str(v)))
        apply = st.radio("Would you apply to any of these jobs?", ["Yes", "Maybe", "No"],
                         index=None, horizontal=True)
        comment = st.text_area("What was wrong, missing or surprising?", height=90,
                               placeholder="For example: jobs too senior, wrong city, "
                                           "missed my ML projects, too slow.")
        name = st.text_input("Your name (optional)")
        st.caption("We save your answers, votes and the jobs shown. Your resume is not saved.")
        if st.form_submit_button("Send feedback", type="primary"):
            ok = send_feedback({"type": "overall", "run_id": run_id, "tester": tester_id(),
                                "method": method, "usefulness": useful, "would_apply": apply or "",
                                "comment": comment.strip(), "name": name.strip()})
            st.session_state[f"sent-{run_id}"] = True
            if not ok:
                st.warning("Saved on this server, but it could not reach the feedback sheet.")
            st.rerun()


# ---------------------------------------------------------------- page
st.markdown(CSS, unsafe_allow_html=True)
svc = load_service(data_version())
llm_on = svc.llm_enabled
meta = live_meta()
DATA_LABEL = f"live {meta['updated_at'][:10]}" if meta else "sample"
if meta:
    facts = (f'<span class="jm-fact">{svc.n_jobs} open roles at {meta["companies"]} companies</span>'
             f'<span class="jm-fact">Updated {escape(meta["updated_at"][:10])}</span>'
             '<span class="jm-fact">Tested on 119 labelled pairs</span>')
    source_note = (f'Jobs come from the public job boards of {meta["companies"]} companies, refreshed '
                   f'daily (last update {escape(meta["updated_at"])}), filtered to India or remote and '
                   'non-senior roles. The evaluation numbers come from a fixed 2023–24 LinkedIn sample.')
else:
    facts = (f'<span class="jm-fact">{svc.n_jobs} LinkedIn postings</span>'
             '<span class="jm-fact">3 ways to match</span>'
             '<span class="jm-fact">Tested on 119 labelled pairs</span>')
    source_note = ('Job postings are a 2023–24 LinkedIn sample, so they are for demonstration, '
                   'not live openings.')

st.markdown(f"""
<div class="jm-hero"><div class="jm-hero-grid">
  <div>
    <div class="jm-brand">JobMatch</div>
    <div class="jm-headline">Find the jobs worth applying to.</div>
    <div class="jm-lede">Paste your resume. An AI reads open job postings, picks the ones that fit
      your role, level and skills, and tells you why each one made the list.</div>
    <div class="jm-facts">{facts}</div>
  </div>
  <div aria-hidden="true">
    <div class="jm-preview">
      <div class="jm-preview-top"><div class="jm-medal">1</div><div>
        <div class="jm-title">Data Scientist</div>
        <div class="jm-meta"><span>The Washington Post</span><span>Entry level</span></div></div></div>
      <div class="jm-why">Entry-level data science role that lines up with your analytics skills.</div>
      <div class="jm-fit">Fit 7 out of 10</div>
      <div class="jm-chips"><span class="jm-chip">Python</span><span class="jm-chip">SQL</span>
        <span class="jm-chip">Machine learning</span></div>
    </div>
    <div class="jm-preview-under">What each result looks like.</div>
  </div>
</div></div>
<div class="jm-steps">
  <div class="jm-stepcard"><div class="jm-stepnum">1</div><div class="jm-steptitle">Add your resume</div>
    <div class="jm-steptext">Upload a PDF, paste the text, or try a sample.</div></div>
  <div class="jm-stepcard"><div class="jm-stepnum">2</div><div class="jm-steptitle">Choose how to match</div>
    <div class="jm-steptext">AI review is the most accurate; the others are instant.</div></div>
  <div class="jm-stepcard"><div class="jm-stepnum">3</div><div class="jm-steptitle">Get your shortlist</div>
    <div class="jm-steptext">Your top 3 on a podium, each with its reason and your matching skills.</div></div>
</div>
""", unsafe_allow_html=True)

left, right = st.columns([1.25, 1], gap="large")

with left:
    st.markdown('<div class="jm-h">1. Add your resume</div>'
                '<div class="jm-sub">No resume handy? Try a sample.</div>', unsafe_allow_html=True)
    cols = st.columns(len(SAMPLES))
    for col, name in zip(cols, SAMPLES):
        col.button(name, key=f"sample-{name}", on_click=load_sample, args=(name,),
                   use_container_width=True)
    with st.container(border=True):
        upload = st.file_uploader("Upload a PDF or text file", type=["pdf", "txt"])
        if upload is not None and st.session_state.get("upload_id") != upload.file_id:
            st.session_state["upload_id"] = upload.file_id
            st.session_state["resume"] = read_upload(upload)
        resume = st.text_area("Or paste it here", key="resume", height=230,
                              placeholder="Education, skills, projects, internships, "
                                          "and the roles you want.")

with right:
    st.markdown('<div class="jm-h">2. Choose how to match</div>', unsafe_allow_html=True)
    methods = ["dense+llm", "dense", "bm25"] if llm_on else ["dense", "bm25"]
    method = st.radio("How to match", methods, format_func=METHOD_TILES.get,
                      label_visibility="collapsed")
    st.caption(METHOD_HELP[method])
    if not llm_on:
        st.caption("AI review is off on this copy because no Groq API key is set.")
    k = st.select_slider("Jobs to show", options=[3, 5, 7, 10], value=5)
    remote_only = st.checkbox("Remote jobs only")
    st.markdown('<div class="jm-h" style="margin-top:14px">3. Get your shortlist</div>',
                unsafe_allow_html=True)
    go = st.button("Find jobs", type="primary", disabled=not (resume or "").strip(),
                   use_container_width=True)
    if not (resume or "").strip():
        st.caption("Add a resume or pick a sample to start.")

if go:
    t0 = time.monotonic()
    with st.status("Reading your resume", expanded=False) as status:
        if llm_on:
            svc.profile(resume)  # cached, so match() below reuses it
        status.update(label="AI is reviewing the 15 closest jobs" if method == "dense+llm"
                      else "Ranking jobs")
        res = svc.match(resume, method=method, k=k, remote_only=remote_only)
        secs = time.monotonic() - t0
        status.update(label=f"Done in {secs:.0f} seconds", state="complete")
    run_id = uuid.uuid4().hex[:10]
    st.session_state["run"] = {"id": run_id, "res": res, "method": method}
    p = res.profile or {}
    send_feedback({"type": "run", "run_id": run_id, "tester": tester_id(), "method": method,
                   "jobs_shown": len(res.results), "seconds": round(secs, 1),
                   "remote_only": remote_only, "target_roles": p.get("target_roles", []),
                   "level": p.get("experience_level", ""),
                   "ai_fallback": bool(res.trace.get("fallback")), "data": DATA_LABEL})

run = st.session_state.get("run")
if run:
    res, method, run_id = run["res"], run["method"], run["id"]
    if res.profile:
        st.markdown('<div class="jm-h" style="margin-top:22px">How your resume was read</div>'
                    f'<div class="jm-read-box">{profile_sentence(res.profile)}</div>',
                    unsafe_allow_html=True)

    if not res.results:
        st.markdown('<div class="jm-empty">No jobs match with remote only switched on. '
                    'Switch it off to see jobs in any location.</div>', unsafe_allow_html=True)
    top, rest = res.results[:3], res.results[3:]
    ranked_by = ("meaning match, because the AI review failed this time"
                 if method == "dense+llm" and res.trace.get("fallback") else RANKED_BY[method])
    if top:
        st.markdown(f'<div class="jm-results"><div class="jm-h">Your top 3, ranked by '
                    f'{ranked_by}</div>{podium(top, res.profile)}</div>',
                    unsafe_allow_html=True)
        for col, (i, r) in zip(st.columns(3), enumerate(top, start=1)):
            with col:
                vote_widget(run_id, method, i, r)
        for i, r in enumerate(top, start=1):
            with st.expander(f"Full posting for place {i}: {r['title']}"):
                st.markdown(format_description(r["description"]) or "This posting has no description in the dataset.")
    if rest:
        st.markdown('<div class="jm-h" style="margin-top:26px">Also worth a look</div>',
                    unsafe_allow_html=True)
    for i, r in enumerate(rest, start=4):
        st.markdown(result_row(i, r, res.profile), unsafe_allow_html=True)
        vote_widget(run_id, method, i, r)
        with st.expander("Read the full posting"):
            st.markdown(format_description(r["description"]) or "This posting has no description in the dataset.")

    if method == "dense+llm":
        calls = len(res.trace.get("tool_calls", []))
        note = (f"The AI looked up details {calls} time{'s' if calls != 1 else ''} before ranking."
                if calls else "The AI rated each job on its requirements, experience and skills.")
        if res.trace.get("fallback"):
            err = str(res.trace.get("error", "unknown"))
            note = ("The AI review is busy right now (free usage limit reached), so these are "
                    "in meaning-match order. Try again in a minute or two."
                    if "429" in err or "rate limit" in err.lower() else
                    "The AI review failed this time, so these are in meaning-match order. "
                    f"Reason: {err[:160]}")
        st.caption(note)

    if res.results:
        overall_form(run_id, method)

with st.expander("How it works"):
    st.markdown(
        "1. An AI turns your resume into a short profile: target roles, skills, level and location.\n"
        "2. Every job and your profile are turned into vectors that capture meaning "
        "(MiniLM embeddings, searched with FAISS), and the 15 closest jobs are kept (20 in the evaluation).\n"
        "3. For each of those 15, only the parts that matter are kept: what the role is, the "
        "must-have requirements and experience, the tech skills and the good-to-haves. Company "
        "pitch and perks are left out. An LLM (gpt-oss-120b on Groq, or gpt-oss-20b when it is busy) rates your fit with each "
        "out of 10, mostly on the must-haves, and names any gaps.\n\n"
        "Tested on 119 hand-labelled resume and job pairs, AI review put 3.3 relevant jobs in "
        "the top 5 on average, against 1.8 for keyword matching.")

st.markdown(f'<div class="jm-foot">Built by Kshitij Verma. '
            f'<a href="{REPO}">Code, tests and evaluation on GitHub</a>. {source_note}</div>',
            unsafe_allow_html=True)
