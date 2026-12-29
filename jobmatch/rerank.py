"""LLM re-ranker that can call tools.

The retriever gives ~20 candidates. The LLM sees a card for each with only the parts of the
description that matter (see jdsections.py): the role, must-have requirements and experience,
tech skills and good-to-haves. Company pitch, perks and legal text are left out. It may call:
  - get_job_details(job_id): read those same sections at full length
  - filter_jobs(...): check which candidates are remote / in a location / at a level
and then returns a ranked list with a 0-10 fit score and a one-line reason per job.
If anything goes wrong, we fall back to the retriever's order, so the app never breaks.
"""
from __future__ import annotations

import json
import time

import pandas as pd

from .jdsections import extract
from .llm import ChatClient, chat_json, parse_json

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_job_details",
            "description": "Return the role, must-have and good-to-have sections of one job "
                           "at full length.",
            "parameters": {
                "type": "object",
                "properties": {"job_id": {"type": "string"}},
                "required": ["job_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "filter_jobs",
            "description": "Return the subset of the given job_ids that match all filters given.",
            "parameters": {
                "type": "object",
                "properties": {
                    "job_ids": {"type": "array", "items": {"type": "string"}},
                    "remote_only": {"type": "boolean"},
                    "location_contains": {"type": "string"},
                    "experience_levels": {"type": "array", "items": {"type": "string"},
                                          "description": "e.g. Internship, Entry level, Associate"},
                },
                "required": ["job_ids"],
            },
        },
    },
]

SYSTEM = """You are a careful job-matching assistant. You get a candidate profile and candidate
jobs. Each job shows only what matters: the role, its must-have requirements (experience,
degree, skills), the tech skills it names, and good-to-have items. Rate each job for this
candidate on a 0-10 scale:
- Must-haves decide most of the score. Count how many the candidate clearly meets.
- Experience: if the job asks for more years than the candidate has, score 3 or lower.
- Tech skills: reward skills the candidate has actually used; a missing core tool costs points.
- Good-to-haves only add a little on top; never let them outweigh a missed must-have.
- The role should match what the candidate is aiming for (e.g. analyst, ML, product).
9-10: meets nearly every must-have. 6-8: meets most, small gaps. 3-5: real gaps.
0-2: wrong field or clearly too senior.
Use the tools only if a card is cut off and you cannot judge. Reply with only JSON:
{"ranking": [{"job_id": "j12", "score": 7, "reason": "one short sentence on the fit",
              "missing": ["SQL", "2 years in analytics"]}]}
score is a whole number from 0 to 10. missing lists up to 3 must-haves the candidate lacks
(an empty list if none). Use plain double-quoted JSON strings with no line breaks inside.
Include every candidate job_id exactly once, best first."""

MAX_TOOL_ROUNDS = 5


def _years(row) -> dict:
    value = str(row.get("min_years", "")).strip()
    return {} if value in ("", "nan", "None") else {"min_years_experience": int(float(value))}


def job_card(row) -> dict:
    """What the reviewer reads: the job, its requirements and skills, nothing about the company."""
    card = {"job_id": row["job_id"], "title": row["title"], "location": row["location"],
            "remote": bool(row["remote"]), "level": row["experience_level"], **_years(row),
            **extract(row["description"])}
    listed = str(row.get("skills", "") or "").strip()
    if listed and listed != "nan" and "tech_skills" not in card:
        card["tech_skills"] = listed[:200]
    return card


def run_tool(name: str, args: dict, jobs: pd.DataFrame, allowed: set[str],
             detail_chars: int = 1500) -> dict:
    if name == "get_job_details":
        jid = str(args.get("job_id", ""))
        if jid not in allowed:
            return {"error": f"unknown job_id {jid}"}
        row = jobs.loc[jid]
        part = max(200, detail_chars // 3)
        return {"job_id": jid, "title": row["title"], **_years(row),
                **extract(row["description"], role_chars=part, must_chars=part * 2,
                          nice_chars=part)}
    if name == "filter_jobs":
        ids = [str(i) for i in args.get("job_ids", []) if str(i) in allowed]
        sub = jobs.loc[ids]
        if args.get("remote_only"):
            sub = sub[sub["remote"]]
        loc = args.get("location_contains")
        if loc:
            sub = sub[sub["location"].str.contains(loc, case=False, regex=False)]
        levels = args.get("experience_levels")
        if levels:
            wanted = {lv.lower() for lv in levels}
            sub = sub[sub["experience_level"].str.lower().isin(wanted)]
        return {"job_ids": list(sub.index)}
    return {"error": f"unknown tool {name}"}


def _validate(data: dict, allowed: set[str]) -> list[dict]:
    ranking = data["ranking"]
    if not isinstance(ranking, list):
        raise TypeError("ranking must be a list")
    seen, out = set(), []
    for item in ranking:
        jid = str(item.get("job_id"))
        if jid in allowed and jid not in seen:
            score = float(item.get("score", 0))
            missing = item.get("missing") or []
            if not isinstance(missing, list):
                missing = [missing]
            out.append({"job_id": jid, "score": max(0.0, min(10.0, score)),
                        "reason": str(item.get("reason", ""))[:300],
                        "missing": [str(m)[:80] for m in missing if str(m).strip()][:3]})
            seen.add(jid)
    if not out:
        raise ValueError("no valid job_ids in ranking")
    return out


def _flatten_tool_history(messages: list[dict]) -> list[dict]:
    """Turn tool calls and tool results into plain text.

    Some providers reject a no-tools request whose history contains tool calls, and models that
    just used tools may try to call one again ("tool choice is none, but model called a tool").
    """
    looked_up = [m["content"] for m in messages if m.get("role") == "tool"]
    base = [m for m in messages
            if m.get("role") in ("system", "user") or (m.get("role") == "assistant"
                                                        and not m.get("tool_calls"))]
    if looked_up:
        base.append({"role": "user", "content": "Information you looked up with tools:\n"
                     + "\n".join(looked_up)})
    return base


def rerank(client: ChatClient, profile: dict, candidate_ids: list[str],
           jobs: pd.DataFrame, use_tools: bool = True, max_rounds: int = MAX_TOOL_ROUNDS,
           detail_chars: int = 1500, time_budget: float | None = None) -> tuple[list[dict], dict]:
    """Returns (ranking, trace). trace records tool calls and whether we fell back.

    max_rounds, detail_chars and time_budget (seconds) trade thoroughness for speed: the web
    app uses tighter values than the evaluation so a visitor is not kept waiting.
    """
    deadline = time.monotonic() + time_budget if time_budget else None
    jobs = jobs.set_index("job_id", drop=False)
    allowed = set(candidate_ids)
    cards = [job_card(jobs.loc[j]) for j in candidate_ids]
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": json.dumps({"candidate": profile, "jobs": cards})},
    ]
    trace = {"tool_calls": [], "fallback": False}

    try:
        data = None
        if use_tools:
            for _ in range(max_rounds):
                if deadline and time.monotonic() > deadline:
                    trace["time_budget_hit"] = True
                    break
                try:
                    reply = client.chat(messages, tools=TOOLS)
                except Exception as err:
                    # e.g. the provider rejects a malformed tool call (HTTP 400). Keep what the
                    # model has seen so far and ask for the ranking without tools instead.
                    trace["tool_error"] = str(err)[:200]
                    break
                if not reply.tool_calls:
                    try:
                        data = parse_json(reply.content)
                        _validate(data, allowed)
                    except (ValueError, KeyError, TypeError):
                        data = None  # ask once more below, without tools
                        messages.append({"role": "assistant", "content": reply.content or ""})
                    break
                messages.append({"role": "assistant", "content": reply.content or "",
                                 "tool_calls": [{"id": c.id, "type": "function",
                                                 "function": {"name": c.name, "arguments": c.arguments}}
                                                for c in reply.tool_calls]})
                for call in reply.tool_calls:
                    try:
                        args = json.loads(call.arguments or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    result = run_tool(call.name, args, jobs, allowed, detail_chars)
                    trace["tool_calls"].append({"tool": call.name, "args": args})
                    messages.append({"role": "tool", "tool_call_id": call.id,
                                     "content": json.dumps(result)})
        if data is None:  # no tools, a tool error, or the model kept calling tools
            messages = _flatten_tool_history(messages)
            messages.append({"role": "user", "content": "Now give the final ranking JSON. "
                             "Do not call any tools; reply with only the JSON."})
            data = chat_json(client, messages, validate=lambda d: _validate(d, allowed))
        ranking = _validate(data, allowed)
    except Exception as err:  # never break the app: fall back to retrieval order
        trace["fallback"] = True
        trace["error"] = str(err)[:200]
        ranking = []

    ranked = {r["job_id"] for r in ranking}
    for jid in candidate_ids:  # any job the model skipped keeps its retrieval position
        if jid not in ranked:
            ranking.append({"job_id": jid, "score": None, "reason": "not ranked by the LLM",
                            "missing": []})
    return ranking, trace
