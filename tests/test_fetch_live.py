"""Offline tests for the live-jobs fetcher, using small payloads shaped like each API."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "fetch_live_jobs", Path(__file__).parent.parent / "scripts/fetch_live_jobs.py")
F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)

ASHBY = {"jobs": [
    {"id": "a1", "title": "Data Scientist, Evaluations", "location": "Delhi", "isRemote": False,
     "isListed": True, "descriptionPlain": "Build evals.\nWork with LLMs.", "applyUrl": "https://x/apply",
     "publishedAt": "2026-12-20T10:00:00Z", "secondaryLocations": [{"location": "Bengaluru"}]},
    {"id": "a2", "title": "Senior Software Engineer", "location": "India", "isRemote": False, "isListed": True},
    {"id": "a3", "title": "Account Executive", "location": "Remote (US)", "isRemote": True, "isListed": True},
    {"id": "a4", "title": "Talent Partner", "location": "Remote", "isRemote": True, "isListed": True},
    {"id": "a5", "title": "Hidden role", "location": "Delhi", "isListed": False},
]}
LEVER = [{"id": "l1", "text": "Product Analyst - Intern", "categories": {"location": "Bangalore, Karnataka",
          "allLocations": ["Bangalore, Karnataka"]}, "openingPlain": "Join us.",
          "lists": [{"text": "What you will do", "content": "<li>Write SQL</li><li>Build dashboards</li>"}],
          "hostedUrl": "https://jobs.lever.co/x/l1", "createdAt": 1766000000000, "workplaceType": "onsite"}]
GREENHOUSE = {"jobs": [{"id": 7, "title": "Accounting Analyst", "location": {"name": "Bengaluru"},
               "content": "&lt;p&gt;Close the books.&lt;/p&gt;&lt;ul&gt;&lt;li&gt;Excel&lt;/li&gt;&lt;/ul&gt;",
               "absolute_url": "https://stripe.com/jobs/7", "updated_at": "2026-12-22T00:00:00Z"}]}


def test_parsers_and_filters():
    rows = (F.parse_ashby(ASHBY, "Sarvam AI") + F.parse_lever(LEVER, "Meesho")
            + F.parse_greenhouse(GREENHOUSE, "Stripe"))
    df = F.build(rows)
    titles = set(df["title"])
    assert titles == {"Data Scientist, Evaluations", "Talent Partner", "Product Analyst - Intern",
                      "Accounting Analyst"}  # senior, US-remote and unlisted roles are dropped
    ds = df[df.title == "Data Scientist, Evaluations"].iloc[0]
    assert ds.location == "Delhi, Bengaluru" and ds.apply_url == "https://x/apply" and ds.posted_at == "2026-12-20"
    intern = df[df.title == "Product Analyst - Intern"].iloc[0]
    assert intern.experience_level == "Internship" and "- Write SQL" in intern.description
    gh = df[df.title == "Accounting Analyst"].iloc[0]
    assert "Close the books." in gh.description and "- Excel" in gh.description
    assert list(df.columns) == F.COLUMNS


def test_keep_rules():
    assert F.keep("ML Intern", "Bengaluru, India", False)
    assert not F.keep("Staff Engineer", "Bengaluru", False)
    assert F.keep("Backend Engineer", "Remote", True)
    assert not F.keep("Backend Engineer", "Remote - USA", True)
    assert not F.keep("Backend Engineer", "London", False)


def test_student_focus_drops_mid_level_titles():
    assert not F.keep("Data Scientist III", "Bangalore", False)
    assert not F.keep("Software Engineer 2, Applied AI", "Remote - India", True)
    assert not F.keep("Manager - Accounts", "Mumbai", False)
    assert F.keep("Associate Product Manager", "Bengaluru", False)
    assert F.keep("Product Manager", "Delhi HQ", False)
    assert F.keep("Software Engineer", "India", False)
    assert F.keep("Data Analyst Intern", "Bengaluru", False)


def test_jobs_asking_three_plus_years_are_dropped():
    rows = F.parse_ashby({"jobs": [
        {"id": "x1", "title": "Data Insights Specialist", "location": "Bangalore", "isListed": True,
         "descriptionPlain": "Minimum requirements\n- 3-8+ years experience in Data Analysis"},
        {"id": "x2", "title": "Growth Analyst", "location": "Bangalore", "isListed": True,
         "descriptionPlain": "- 0-1 years of experience in analytics"}]}, "Acme")
    df = F.build(rows)
    assert list(df.title) == ["Growth Analyst"]
    assert df.iloc[0].experience_level == "Entry level" and str(df.iloc[0].min_years) == "0"
