"""JobMatch web app: paste or upload a resume, get ranked jobs with reasons.

Run locally:  streamlit run app.py
Needs data/jobs.csv (see README). Set GROQ_API_KEY for LLM extraction and re-ranking;
without it the app still works with BM25 and embedding search.
"""
import streamlit as st

from jobmatch.service import MatchService

st.set_page_config(page_title="JobMatch", page_icon="🔎", layout="wide")


@st.cache_resource(show_spinner="Loading jobs and building the search index...")
def load_service():
    return MatchService.from_env()


def read_upload(file) -> str:
    if file.name.lower().endswith(".pdf"):
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(file).pages)
    return file.read().decode("utf-8", errors="ignore")


svc = load_service()
n_jobs, llm_on = svc.n_jobs, svc.llm_enabled

st.title("🔎 JobMatch")
st.caption(f"Semantic job search for students: {n_jobs} postings · BM25 baseline, "
           "embedding search, and LLM re-ranking with tool use")

left, right = st.columns([2, 1])
with left:
    upload = st.file_uploader("Upload your resume (PDF or TXT)", type=["pdf", "txt"])
    resume = st.text_area("...or paste it here", height=200,
                          value=read_upload(upload) if upload else "")
with right:
    methods = ["dense+llm", "dense", "bm25"] if llm_on else ["dense", "bm25"]
    labels = {"dense+llm": "Embeddings + LLM re-rank", "dense": "Embeddings only",
              "bm25": "Keyword (BM25) baseline"}
    method = st.radio("Method", methods, format_func=labels.get)
    k = st.slider("Results", 3, 10, 5)
    remote_only = st.checkbox("Remote only")
    if not llm_on:
        st.info("Add a GROQ_API_KEY to enable LLM profile extraction and re-ranking.")

if st.button("Find matches", type="primary", disabled=not resume.strip()):
    with st.spinner("Matching..."):
        res = svc.match(resume, method=method, k=k, remote_only=remote_only)
    rows = res.results

    if res.profile:
        with st.expander("What the LLM understood from your resume", expanded=False):
            st.json(res.profile)

    if not rows:
        st.warning("No matches with these filters.")
    for i, r in enumerate(rows, start=1):
        with st.container(border=True):
            head = f"**{i}. {r['title']}** · {r['company']}"
            st.markdown(head)
            meta = [r["location"], "Remote" if r["remote"] else "", r["experience_level"]]
            st.caption(" · ".join(m for m in meta if m))
            if r.get("reason"):
                score = r.get("llm_score")
                st.markdown(f"**Why:** {r['reason']}" + (f"  \n**Fit score:** {score:.0f}/10" if score is not None else ""))
            if r.get("skills"):
                st.markdown(f"**Skills:** {r['skills'][:200]}")
            with st.expander("Description"):
                st.write(r["description"][:2000] or "No description in this dataset.")

    if res.trace.get("tool_calls") or res.trace.get("fallback"):
        with st.expander("Agent trace (tool calls)"):
            st.json(res.trace)
