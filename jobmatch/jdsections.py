"""Pull the parts of a job description that matter for matching.

Postings mix company pitch ("About us", benefits, mission, EEO text) with the job itself.
This splits a description by its headings and keeps four things for the AI reviewer:
  - role: what the job is and what you will do
  - must_have: requirements, experience and qualifications
  - nice_to_have: good-to-have / bonus / preferred items
  - tech_skills / nice_skills: tools and technologies named in those parts
Everything about the company, perks and legal text is dropped.
"""
from __future__ import annotations

import re

from .textfmt import _JAMMED

# Checked in this order: "About the role" is a role heading even though it starts with "About".
_KINDS = [
    ("role", r"about (the )?role|about team .{0,8}role|^the role|role overview|responsibilit|"
             r"what you.{0,4}(ll|will) (do|be doing|drive|work on)|^the job|on the job|"
             r"job description|the opportunity|impact you|leave your mark|roles? .{0,3}expectations|"
             r"position overview|your day|day to day|what the job|role description|duties"),
    ("nice_to_have", r"good to have|nice to have|bonus|preferred (qualification|skill|experience)|"
                     r"^plus|added advantage|it.s a plus"),
    ("must_have", r"requirement|qualification|looking for|what we look|who you are|ideal candidate|"
                  r"what you.{0,4}(ll |will )?bring|what you.{0,4}(ll|will) need|experience you|"
                  r"must|you should apply|signals we look|preferred candidate|skills|you have|"
                  r"you are|about you|eligibility|what it takes|thrive"),
    ("drop", r"about|who we are|why |benefit|perk|what we offer|culture|reward|inclusion|diversity|"
             r"equal opportunit|eeo|mission|life at|life as|how we care|trusted by|investor|"
             r"compliance|what you can expect|^we are|what is |tea on|commitment|things we care|"
             r"compensation|salary|location|how to apply|hiring process|interview process"),
]
_KIND_RES = [(k, re.compile(p, re.I)) for k, p in _KINDS]
# Headings that one-line postings glue onto the next word ("QualificationsInterpersonal skills")
_MARK = re.compile(r"(Company Description|About (?:Us|the Company|the Role)|Role Description|"
                   r"Job Description|(?:Key |Major |Duties and )?Responsibilities|"
                   r"(?:Minimum |Basic |Preferred |Required )?Qualifications|Requirements|"
                   r"Nice to Have|Good to Have|Preferred Skills|Required Skills|Benefits|"
                   r"What We Offer|What You.ll Do|What You.ll Bring|What We.re Looking For)")
_BULLET = re.compile(r"^\s*(?:[-•*●▪◦·]|\d+[.)])\s+")

TECH = [
    "Python", "SQL", "Java", "JavaScript", "TypeScript", "Golang", "Rust", "C++", "C#",
    "Scala", "Kotlin", "Swift", "Bash", "Excel", "Google Sheets", "Power BI", "Tableau", "Looker",
    "Metabase", "Pandas", "NumPy", "scikit-learn", "PyTorch", "TensorFlow", "Keras", "Hugging Face",
    "Transformers", "LLMs", "RAG", "LangChain", "LlamaIndex", "NLP", "Computer Vision",
    "Machine Learning", "Deep Learning", "Statistics", "A/B testing", "Spark", "PySpark", "Hadoop",
    "Airflow", "dbt", "Kafka", "Snowflake", "BigQuery", "Redshift", "Databricks", "PostgreSQL",
    "MySQL", "MongoDB", "Redis", "Elasticsearch", "React", "Next.js", "Node.js", "Vue", "Angular",
    "HTML", "CSS", "Django", "Flask", "FastAPI", "Spring", "REST", "GraphQL", "gRPC", "Docker",
    "Kubernetes", "AWS", "GCP", "Azure", "Terraform", "Linux", "Git", "CI/CD", "Figma", "Jira",
    "Salesforce", "HubSpot", "Mixpanel", "Amplitude", "Google Analytics", "Power Automate",
    "Power Apps", "SAP", "Product Management", "Data Analysis", "Data Visualization",
]
_TECH_RES = [(t, re.compile(r"(?<![\w+#.])" + re.escape(t) + r"(?![\w+#])",
                            0 if len(t) <= 2 else re.I)) for t in TECH]
_TECH_RES = [(t, re.compile(r"(?<![\w+#.])LLMs?(?![\w+#])")) if t == "LLMs" else (t, rx)
             for t, rx in _TECH_RES]


def _kind(heading: str) -> str | None:
    h = heading.strip().strip("*:?-–— ").lower()
    for kind, rx in _KIND_RES:
        if rx.search(h):
            return kind
    return None


def _is_heading(line: str) -> bool:
    s = line.strip()
    if s.startswith("**") and s.endswith("**"):
        return True
    if _BULLET.match(s) or not s or len(s) > 70 or len(s.split()) > 8:
        return False
    return s.endswith((":", "?", "-")) or _kind(s) is not None and not s.endswith(".")


def split_sections(text: str) -> dict[str, list[str]]:
    """Return {"intro", "role", "must_have", "nice_to_have", "other", "drop"} -> list of lines."""
    text = (text or "").replace("&nbsp;", " ").replace("&amp;", "&")
    if text.count("\n") < 3:  # one-line postings: restore headings and bullets first
        text = _MARK.sub(lambda m: f"\n**{m.group(1)}**\n", text)
        text = _JAMMED.sub(".\n", text)
    out: dict[str, list[str]] = {k: [] for k in
                                 ("intro", "role", "must_have", "nice_to_have", "other", "drop")}
    current = "intro"
    for raw in text.split("\n"):
        line = raw.strip()
        if not line:
            continue
        if _is_heading(line):
            current = _kind(line) or ("other" if current == "intro" else current)
            continue
        out[current].append(_BULLET.sub("", line).strip("* "))
    return out


def _clip(lines: list[str], limit: int) -> str:
    text = "; ".join(lines)
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " ..."


def skills_in(text: str) -> list[str]:
    return [t for t, rx in _TECH_RES if rx.search(text or "")]


def extract(text: str, role_chars: int = 200, must_chars: int = 380,
            nice_chars: int = 120) -> dict:
    """The reviewer's view of one job description."""
    s = split_sections(text)
    role, must, nice = s["role"], s["must_have"], s["nice_to_have"]
    if not role and not must:  # no usable headings: use the text minus company/perks sections
        role = s["intro"] + s["other"]
    elif not role:
        role = s["other"]
    tech = skills_in(" ".join(role + must))
    nice_skills = [t for t in skills_in(" ".join(nice)) if t not in tech]
    card = {"role": _clip(role, role_chars), "must_have": _clip(must, must_chars),
            "nice_to_have": _clip(nice, nice_chars), "tech_skills": tech,
            "nice_skills": nice_skills}
    return {k: v for k, v in card.items() if v}
