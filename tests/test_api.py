"""API tests: run offline with a fake embedder and a fake LLM."""
import os

import pytest
from fastapi.testclient import TestClient

from jobmatch.data import normalise
from jobmatch.pipeline import Matcher
from jobmatch.service import MatchService, ProfileCache
from test_pipeline import MAPPING, RAW, FakeLLM, fake_embed

RESUME = "Final-year student. Python, PyTorch, LLMs, RAG, prompt engineering. Looking for ML or LLM engineer roles."


@pytest.fixture
def client(tmp_path, monkeypatch):
    path = tmp_path / "jobs.csv"
    normalise(RAW, MAPPING).to_csv(path, index=False)
    monkeypatch.setenv("JOBS_PATH", str(path))
    monkeypatch.setenv("JOBMATCH_FAKE_EMBED", "1")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    import api
    with TestClient(api.app) as c:
        yield c


def use_fake_llm(client):
    svc = client.app.state.service
    client.app.state.service = MatchService(Matcher(svc.matcher.jobs, fake_embed, FakeLLM()))


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["jobs"] == 6 and r.json()["llm_enabled"] is False


def test_match_dense_without_llm(client):
    r = client.post("/match", json={"resume_text": RESUME, "method": "dense", "k": 3})
    assert r.status_code == 200
    body = r.json()
    assert len(body["results"]) == 3 and body["results"][0]["retrieval_score"] is not None


def test_llm_method_without_key_returns_503(client):
    r = client.post("/match", json={"resume_text": RESUME, "method": "dense+llm"})
    assert r.status_code == 503


def test_validation_errors(client):
    assert client.post("/match", json={"resume_text": "too short"}).status_code == 422
    assert client.post("/match", json={"resume_text": RESUME, "method": "magic"}).status_code == 422
    assert client.post("/match", json={"resume_text": RESUME, "k": 99}).status_code == 422


def test_llm_match_and_profile_cache(client):
    use_fake_llm(client)
    r = client.post("/match", json={"resume_text": RESUME, "method": "dense+llm", "k": 3})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["tool_calls"] >= 1 and body["results"][0]["reason"]
    assert all(j["job_id"] != "999" for j in body["results"])
    client.post("/match", json={"resume_text": RESUME + "   ", "method": "dense"})
    cache = client.get("/health").json()["profile_cache"]
    assert cache == {"hits": 1, "misses": 1}  # same resume (whitespace aside) -> one LLM call


def test_remote_only_filter(client):
    r = client.post("/match", json={"resume_text": RESUME, "method": "bm25", "k": 5, "remote_only": True})
    assert r.status_code == 200 and all(j["remote"] for j in r.json()["results"])


def test_profile_cache_evicts_oldest():
    c = ProfileCache(max_size=2)
    for t in ["a", "b", "c"]:
        c.get_or_compute(t, lambda x: {"t": x})
    c.get_or_compute("a", lambda x: {"t": x})
    assert c.misses == 4 and c.hits == 0
