"""Resume -> structured profile (JSON), and profile -> search query."""
from __future__ import annotations

from .llm import ChatClient, chat_json

PROFILE_KEYS = {
    "target_roles": list,
    "skills": list,
    "years_experience": (int, float),
    "seniority": str,
    "preferred_locations": list,
    "open_to_remote": bool,
    "summary": str,
}

SYSTEM = """You extract a candidate profile from a resume for job matching.
Return only JSON with exactly these keys:
- target_roles: list of 2-4 job titles this person is realistically suited for
- skills: list of up to 15 concrete skills or tools (no soft skills)
- years_experience: number of years of full-time work (internships count as 0.25 each); 0 for students
- seniority: one of "intern", "entry", "mid", "senior"
- preferred_locations: list of cities or countries mentioned or implied; [] if none
- open_to_remote: true unless the resume says otherwise
- summary: one sentence describing the candidate
Use only facts from the resume. Do not invent skills."""


def validate_profile(data: dict) -> None:
    for key, typ in PROFILE_KEYS.items():
        if key not in data:
            raise KeyError(f"missing key '{key}'")
        if not isinstance(data[key], typ):
            raise TypeError(f"'{key}' has the wrong type")
    if data["seniority"] not in {"intern", "entry", "mid", "senior"}:
        raise ValueError("seniority must be intern, entry, mid or senior")


def extract_profile(client: ChatClient, resume_text: str) -> dict:
    return chat_json(client, [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": resume_text[:8000]},
    ], validate=validate_profile)


def profile_to_query(profile: dict) -> str:
    """The text we search with: roles and skills carry the most signal."""
    parts = [" ".join(profile.get("target_roles", [])),
             " ".join(profile.get("skills", [])),
             profile.get("seniority", ""),
             profile.get("summary", "")]
    return " ".join(p for p in parts if p)
