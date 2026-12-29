"""Offline tests: tiny made-up jobs, a hashing 'embedder' and a scripted fake LLM.
They check the plumbing (retrieval, tool calls, validation, fallback, metrics), not quality."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import HashingVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jobmatch.data import normalise, _skills_to_text  # noqa: E402
from jobmatch.evaluate import evaluate, label_pool, precision_at_k  # noqa: E402
from jobmatch.llm import Reply, ToolCall, parse_json  # noqa: E402
from jobmatch.pipeline import Matcher  # noqa: E402

RAW = pd.DataFrame([
    ["1", "Machine Learning Intern", "Acme AI", "Bengaluru, India", True, "Internship", "Python, PyTorch, LLMs", "Build LLM pipelines and evaluate model outputs in Python."],
    ["2", "Senior Backend Engineer", "Bank Co", "London, UK", False, "Mid-Senior level", "Java, Kubernetes", "Own payment microservices. 8+ years required."],
    ["3", "Associate Product Manager", "Shopify-like", "Remote", True, "Entry level", "User research, SQL, A/B testing", "Run user interviews, write specs and define metrics."],
    ["4", "Data Analyst", "Retail Ltd", "Mumbai, India", False, "Entry level", "SQL, Power BI, Excel", "Build dashboards and analyse sales data."],
    ["5", "LLM Engineer (New Grad)", "AgentWorks", "Remote", True, "Entry level", "Python, prompt engineering, RAG, vector databases", "Build retrieval-augmented generation and agent tools."],
    ["6", "Marketing Manager", "FMCG Inc", "Delhi, India", False, "Mid-Senior level", "Brand, campaigns", "Lead brand campaigns."],
], columns=["job_id", "title", "company_name", "location", "remote_allowed",
            "formatted_experience_level", "skills_desc", "description"])

MAPPING = {"job_id": "job_id", "title": "title", "company": "company_name", "location": "location",
           "remote": "remote_allowed", "experience_level": "formatted_experience_level",
           "skills": "skills_desc", "description": "description"}

_hv = HashingVectorizer(n_features=512, alternate_sign=False, norm="l2")


def fake_embed(texts):
    return _hv.transform(texts).toarray().astype("float32")


class FakeLLM:
    """Scripted replies: profile JSON for extraction; a tool call then a fenced ranking for re-ranking."""

    def __init__(self, ranking_ids=("5", "1", "3")):
        self.ranking_ids = ranking_ids
        self.rerank_turn = 0
        self.calls = []

    def chat(self, messages, tools=None, json_mode=False, temperature=0.0):
        self.calls.append({"tools": bool(tools), "json_mode": json_mode})
        if not tools:  # profile extraction
            return Reply(json.dumps({
                "target_roles": ["ML Engineer", "AI Engineer"], "skills": ["Python", "LLMs", "RAG"],
                "years_experience": 0.25, "seniority": "intern", "preferred_locations": ["India"],
                "open_to_remote": True, "summary": "Final-year student building LLM pipelines."}))
        self.rerank_turn += 1
        if self.rerank_turn == 1:
            return Reply(None, [ToolCall("c1", "get_job_details", json.dumps({"job_id": "5"})),
                                ToolCall("c2", "filter_jobs", json.dumps({"job_ids": ["1", "2", "5"], "remote_only": True}))])
        ranking = [{"job_id": j, "score": 9 - i, "reason": "good fit"} for i, j in enumerate(self.ranking_ids)]
        ranking.append({"job_id": "999", "score": 10, "reason": "hallucinated id"})
        return Reply("```json\n" + json.dumps({"ranking": ranking}) + "\n```")


class BrokenLLM(FakeLLM):
    def chat(self, messages, tools=None, json_mode=False, temperature=0.0):
        if tools:
            raise RuntimeError("API down")
        return super().chat(messages, tools, json_mode, temperature)


@pytest.fixture
def jobs():
    return normalise(RAW, MAPPING)


def test_normalise_and_skills(jobs):
    assert list(jobs.columns)[:3] == ["job_id", "title", "company"]
    assert jobs.loc[0, "remote"] is True or bool(jobs.loc[0, "remote"])
    assert _skills_to_text("['Python', 'SQL']") == "Python, SQL"


def test_bm25_and_dense_find_relevant_jobs(jobs):
    m = Matcher(jobs, fake_embed)
    resume = "Student: Python, LLMs, RAG, prompt engineering, vector databases. Want ML / LLM engineer roles."
    for method in ("bm25", "dense"):
        top = [r["job_id"] for r in m.match(resume, method=method, k=3).results]
        assert "5" in top, (method, top)
        assert "6" not in top[:2]


def test_llm_rerank_uses_tools_and_drops_bad_ids(jobs):
    llm = FakeLLM()
    m = Matcher(jobs, fake_embed, llm)
    res = m.match("any resume", method="dense+llm", k=5, n_candidates=6)
    ids = [r["job_id"] for r in res.results]
    assert ids[:3] == ["5", "1", "3"]
    assert "999" not in ids
    assert len(ids) == len(set(ids)) == 5
    assert {c["tool"] for c in res.trace["tool_calls"]} == {"get_job_details", "filter_jobs"}
    assert res.trace["fallback"] is False


def test_rerank_falls_back_when_llm_fails(jobs):
    m = Matcher(jobs, fake_embed, BrokenLLM())
    res = m.match("python llm rag", method="dense+llm", k=3, n_candidates=6)
    assert res.trace["fallback"] is True
    assert len(res.results) == 3  # still returns retrieval order


def test_parse_json_handles_fences_and_chatter():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Sure! Here it is: {"a": 2} hope that helps') == {"a": 2}
    with pytest.raises(ValueError):
        parse_json("")


def test_metrics_and_label_pool(jobs):
    runs = {"bm25": {"r1": ["2", "5", "1"]}, "dense+llm": {"r1": ["5", "1", "3"]}}
    labels = pd.DataFrame({"resume_id": ["r1"] * 3, "job_id": ["5", "1", "2"], "relevant": [1, 1, 0]})
    table = evaluate(runs, labels, k=3).set_index("method")
    assert table.loc["bm25", "precision@3"] == pytest.approx(0.667, abs=1e-3)
    assert table.loc["dense+llm", "precision@3"] == pytest.approx(0.667, abs=1e-3)
    assert table.loc["dense+llm", "MRR"] == 1.0 and table.loc["bm25", "MRR"] == 0.5
    assert precision_at_k(["a", "b"], {"a"}, k=5) == 0.2
    pool = label_pool(runs, jobs, depth=3)
    assert sorted(pool["job_id"]) == ["1", "2", "3", "5"]


class ChattyLLM(FakeLLM):
    """Final tool-turn reply is prose, so the re-ranker must ask again for JSON."""

    def chat(self, messages, tools=None, json_mode=False, temperature=0.0):
        if tools:
            return Reply("I think job 5 is best, then 1.")
        if json_mode and any("final ranking" in str(m.get("content")) for m in messages):
            return Reply(json.dumps({"ranking": [{"job_id": "1", "score": 8, "reason": "ok"}]}))
        return super().chat(messages, tools, json_mode, temperature)


def test_rerank_recovers_from_prose_reply(jobs):
    res = Matcher(jobs, fake_embed, ChattyLLM()).match("python llm", method="dense+llm", k=3, n_candidates=6)
    assert res.trace["fallback"] is False
    assert res.results[0]["job_id"] == "1"


class ToolRejectingLLM(ChattyLLM):
    """The provider rejects the model's tool call (Groq returns HTTP 400 for invalid tool args)."""

    def chat(self, messages, tools=None, json_mode=False, temperature=0.0):
        if tools:
            raise RuntimeError("Error code: 400 - tool call validation failed")
        return super().chat(messages, tools, json_mode, temperature)


def test_rerank_continues_without_tools_when_tool_call_rejected(jobs):
    res = Matcher(jobs, fake_embed, ToolRejectingLLM()).match("python llm", method="dense+llm", k=3, n_candidates=6)
    assert res.trace["fallback"] is False and "400" in res.trace["tool_error"]
    assert res.results[0]["job_id"] == "1" and res.results[0]["reason"]


class AlwaysToolsThenGarbageLLM(ChattyLLM):
    """With tools it returns prose that never parses; without tools it answers properly."""

    def chat(self, messages, tools=None, json_mode=False, temperature=0.0):
        if tools:
            return Reply("not json")
        if json_mode and any("final ranking" in str(m.get("content")) for m in messages) \
                and any(m.get("role") == "assistant" for m in messages):
            return Reply("still not json")  # the with-tools attempt fails completely
        return super().chat(messages, tools, json_mode, temperature)


def test_pipeline_retries_without_tools_after_fallback(jobs):
    res = Matcher(jobs, fake_embed, AlwaysToolsThenGarbageLLM()).match("python llm", method="dense+llm", k=3, n_candidates=6)
    assert res.trace["retried_without_tools"] is True
    assert res.trace["fallback"] is False and res.trace["first_error"]
    assert res.results[0]["job_id"] == "1"


def test_flatten_tool_history_removes_tool_messages():
    from jobmatch.rerank import _flatten_tool_history
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]},
            {"role": "tool", "tool_call_id": "c1", "content": '{"job_id": "5"}'}]
    out = _flatten_tool_history(msgs)
    assert [m["role"] for m in out] == ["system", "user", "user"]
    assert '"job_id": "5"' in out[-1]["content"]


class TrackingLLM(FakeLLM):
    def chat(self, messages, tools=None, json_mode=False, temperature=0.0):
        if not tools and any(m.get("role") == "tool" or m.get("tool_calls") for m in messages):
            raise RuntimeError("Error code: 400 - Tool choice is none, but model called a tool")
        if tools:  # always ask for more tools, so the loop runs out of rounds
            return Reply(None, [ToolCall("c", "get_job_details", json.dumps({"job_id": "1"}))])
        if json_mode and any("final ranking" in str(m.get("content")) for m in messages):
            return Reply(json.dumps({"ranking": [{"job_id": "2", "score": 7, "reason": "ok"}]}))
        return super().chat(messages, tools, json_mode, temperature)


def test_final_request_after_max_tool_rounds_has_no_tool_history(jobs):
    res = Matcher(jobs, fake_embed, TrackingLLM()).match("python llm", method="dense+llm", k=3, n_candidates=6)
    assert res.trace["fallback"] is False and not res.trace.get("retried_without_tools")
    assert len(res.trace["tool_calls"]) == 5 and res.results[0]["job_id"] == "2"


def test_interactive_limits_cap_tool_rounds_and_detail_length(jobs):
    from jobmatch.rerank import run_tool
    res = Matcher(jobs, fake_embed, TrackingLLM(),
                  rerank_options={"max_rounds": 2, "detail_chars": 20, "time_budget": 30}).match(
        "python llm", method="dense+llm", k=3, n_candidates=6)
    assert len(res.trace["tool_calls"]) == 2 and res.trace["fallback"] is False
    j = jobs.set_index("job_id", drop=False)
    detail = run_tool("get_job_details", {"job_id": "1"}, j, {"1"}, 600)
    assert "description" not in detail and len(detail.get("role", "")) <= 210


def test_web_app_rates_in_one_request_without_tools(jobs):
    from jobmatch.service import INTERACTIVE_RERANK
    res = Matcher(jobs, fake_embed, TrackingLLM(), rerank_options=INTERACTIVE_RERANK).match(
        "python llm", method="dense+llm", k=3, n_candidates=6)
    assert res.trace["tool_calls"] == [] and res.trace["fallback"] is False


def test_time_budget_stops_tool_rounds(jobs):
    res = Matcher(jobs, fake_embed, TrackingLLM(),
                  rerank_options={"time_budget": 0.0001}).match(
        "python llm", method="dense+llm", k=3, n_candidates=6)
    assert res.trace.get("time_budget_hit") or len(res.trace["tool_calls"]) <= 1
    assert res.results[0]["job_id"] == "2"


class GarbageJsonLLM(FakeLLM):
    def chat(self, messages, tools=None, json_mode=False, temperature=0.0):
        if json_mode and any("ranking" in str(m.get("content")) for m in messages):
            return Reply("not json at all")
        return super().chat(messages, tools, json_mode, temperature)


def test_web_app_settings_fall_back_cleanly_when_ai_fails(jobs):
    from jobmatch.service import INTERACTIVE_RERANK
    res = Matcher(jobs, fake_embed, GarbageJsonLLM(), rerank_options=INTERACTIVE_RERANK).match(
        "python llm", method="dense+llm", k=3, n_candidates=6)
    assert res.trace["fallback"] is True and len(res.results) == 3


class GroqJsonRejectLLM(FakeLLM):
    """Mimics Groq: JSON mode raises 400 json_validate_failed with failed_generation."""
    def __init__(self, failed_generation):
        super().__init__()
        self.failed_generation = failed_generation
        self.plain_calls = 0

    def chat(self, messages, tools=None, json_mode=False, temperature=0.0):
        is_rank = any("ranking" in str(m.get("content")) for m in messages)
        if is_rank and json_mode:
            err = RuntimeError("Error code: 400 - Failed to validate JSON. Please adjust your prompt.")
            err.body = {"error": {"code": "json_validate_failed",
                                  "failed_generation": self.failed_generation}}
            raise err
        if is_rank:
            self.plain_calls += 1
            return Reply('Here you go: {"ranking": [{"job_id": "3", "score": 8, "reason": "fits"}]}')
        return super().chat(messages, tools, json_mode, temperature)


def test_uses_rejected_generation_when_it_parses(jobs):
    from jobmatch.service import INTERACTIVE_RERANK
    llm = GroqJsonRejectLLM('```json\n{"ranking": [{"job_id": "2", "score": 9, "reason": "ok"}]}\n```')
    res = Matcher(jobs, fake_embed, llm, rerank_options=INTERACTIVE_RERANK).match(
        "python llm", method="dense+llm", k=3, n_candidates=6)
    assert res.trace["fallback"] is False and res.results[0]["job_id"] == "2"
    assert res.results[0]["llm_score"] == 9 and llm.plain_calls == 0


def test_asks_again_without_json_mode_when_rejected_text_is_broken(jobs):
    from jobmatch.service import INTERACTIVE_RERANK
    llm = GroqJsonRejectLLM('{"ranking": [{"job_id": "2", "score": 0-10')
    res = Matcher(jobs, fake_embed, llm, rerank_options=INTERACTIVE_RERANK).match(
        "python llm", method="dense+llm", k=3, n_candidates=6)
    assert res.trace["fallback"] is False and res.results[0]["job_id"] == "3"
    assert llm.plain_calls == 1


def test_rate_limited_model_hands_over_to_fallback(monkeypatch):
    from jobmatch.llm import OpenAICompatibleClient

    class RateLimit(Exception):
        status_code = 429

    calls = []

    class FakeCompletions:
        def create(self, **kw):
            calls.append(kw["model"])
            if kw["model"] == "big":
                raise RateLimit("Rate limit reached for model big")
            msg = type("M", (), {"content": '{"ok": 1}', "tool_calls": None})
            return type("R", (), {"choices": [type("C", (), {"message": msg})]})

    client = OpenAICompatibleClient(model="big", api_key="x", fallback_models=["small"],
                                    max_retries=0)
    client.client = type("O", (), {"chat": type("Ch", (), {"completions": FakeCompletions()})})
    assert client.chat([{"role": "user", "content": "hi"}]).content == '{"ok": 1}'
    assert calls == ["big", "small"] and client.last_model == "small"


def test_repeat_search_uses_cached_result(jobs):
    from jobmatch.service import MatchService
    llm = TrackingLLM()
    svc = MatchService(Matcher(jobs, fake_embed, llm))
    first = svc.match("python llm engineer", method="dense+llm", k=3)
    n = len(llm.calls) if hasattr(llm, "calls") else None
    second = svc.match("python  llm engineer", method="dense+llm", k=3)
    assert [r["job_id"] for r in first.results] == [r["job_id"] for r in second.results]
    if n is not None:
        assert len(llm.calls) == n
