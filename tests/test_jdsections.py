from jobmatch.jdsections import extract, skills_in, split_sections
from jobmatch.rerank import job_card
import pandas as pd

LIVE = """About Acme

We are a fast-growing fintech with great perks.

What you'll do

- Build dashboards in Tableau
- Analyse funnels with SQL

What we're looking for

- 0-1 years of experience in analytics
- Strong Python and SQL

Good to have

- Exposure to dbt or Airflow

Benefits

- Free lunch and health insurance
"""


def test_keeps_job_parts_and_drops_company():
    card = extract(LIVE)
    assert "Tableau" in card["role"] and "fintech" not in str(card)
    assert "Python" in card["must_have"] and "dbt" in card["nice_to_have"]
    assert "lunch" not in str(card)
    assert set(card["tech_skills"]) >= {"Python", "SQL", "Tableau"}
    assert set(card["nice_skills"]) == {"dbt", "Airflow"}


def test_one_line_posting_with_glued_headings():
    text = ("Company DescriptionAcme makes machines. Role DescriptionYou will run campaigns. "
            "QualificationsSalesforce experienceStrong communication")
    sec = split_sections(text)
    assert sec["must_have"] and "Salesforce" in " ".join(sec["must_have"])
    assert not any("machines" in line for line in sec["role"] + sec["must_have"])


def test_no_headings_falls_back_to_text():
    assert "role" in extract("Analyse data with Excel and report weekly.")


def test_skill_words_are_whole_words():
    assert skills_in("We use Spark and LLM agents") == ["LLMs", "Spark"] or \
        set(skills_in("We use Spark and LLM agents")) == {"Spark", "LLMs"}
    assert "Java" not in skills_in("JavaScript only")


def test_card_has_no_company_pitch():
    row = pd.Series({"job_id": "j1", "title": "Data Analyst Intern", "company": "Acme",
                     "location": "Bengaluru", "remote": False, "experience_level": "Internship",
                     "skills": "", "description": LIVE, "min_years": 1})
    card = job_card(row)
    assert card["min_years_experience"] == 1 and "must_have" in card
    assert "snippet" not in card and "fintech" not in str(card)
