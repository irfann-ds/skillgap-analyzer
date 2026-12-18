"""Job-description parsing and fetching (offline; semantic layer covered by eval/evaluate_jobs.py)."""

import pytest

from skillgap.analyze import analyze
from skillgap.jobfetch import JobFetchError, _check_url, html_to_text, parse_job_page
from skillgap.jobparse import JobParser, _extra_terms, classify_heading, line_level, split_sections
from skillgap.matcher import AliasMatcher, HybridMatcher

JD = """Data Engineer
About us
We are a cloud company running on Kubernetes and AWS.
Requirements
- Strong SQL and Python
- Pipelines with tools such as Airflow or Dagster
- Docker is a plus
Nice to have
- Terraform, GitHub Actions
Benefits
- Machine learning course budget
"""


@pytest.fixture(scope="module")
def parser():
    return JobParser(semantic=None)


@pytest.mark.parametrize("heading, level", [
    ("Requirements", "must"), ("You Might Be a Good Fit If You Have", "must"), ("Your profile:", "must"),
    ("Nice to have", "nice"), ("Preferred qualifications", "nice"), ("Bonus points", "nice"),
    ("About us", "skip"), ("About Anthropic", "skip"), ("What we offer", "skip"), ("Benefits", "skip"),
    ("About the role", "must"), ("Apply for this job", "skip"),
])
def test_classify_heading(heading, level):
    assert classify_heading(heading) == level


def test_line_overrides():
    assert line_level("Docker is a plus", "must") == "nice"
    assert line_level("Fluent English is required", "nice") == "must"
    assert line_level("Base salary 80,000 EUR plus equity", "must") == "skip"


def test_sections_ignore_company_and_benefits(parser):
    req = parser.parse(JD)
    assert req.skills == {"sql": "must", "python": "must", "docker": "nice", "ci-cd": "nice"}
    assert "kubernetes" not in req.skills and "cloud" not in req.skills      # only in "About us"
    assert "machine-learning" not in req.skills                              # only in benefits
    assert "git" not in req.skills                                           # 'GitHub Actions' is CI/CD
    assert req.extra_terms == {"Airflow": "must", "Dagster": "must"}
    assert req.sections == [("About us", "skip"), ("Requirements", "must"), ("Nice to have", "nice"), ("Benefits", "skip")]


def test_extra_terms_need_tool_names():
    known = set()
    assert _extra_terms("Hands-on use of tools (e.g. AlphaFold, RFdiffusion, Rosetta)", known) == ["AlphaFold", "RFdiffusion", "Rosetta"]
    assert _extra_terms("Benchmarks and evals for design tasks (capabilities and safety)", known) == []
    assert _extra_terms("Model data in our warehouse (dbt, Snowflake, BigQuery)", known) == ["dbt", "Snowflake", "BigQuery"]
    assert _extra_terms("Applied AI Engineer (Molecular Design)", known) == []


def test_word_forms_are_not_typos():
    assert "prompt-engineering" not in AliasMatcher().match("Protect against prompt injection")


def test_analyze_against_job(parser):
    job = parser.parse(JD)
    report = analyze("Built Airflow pipelines in Python and SQL. Docker for deployment.", job,
                     HybridMatcher(use_semantic=False))
    matched = {r.name for r in report.matched}
    missing = {r.name for r in report.missing}
    assert {"Python", "SQL", "Airflow", "Docker"} <= matched
    assert {"Dagster", "CI/CD"} <= missing
    assert report.must_have_coverage == (3, 4)


def test_json_ld_job_posting():
    page = """<html><head><script type="application/ld+json">
    {"@context":"https://schema.org","@type":"JobPosting","title":"ML Engineer",
     "hiringOrganization":{"@type":"Organization","name":"Acme"},
     "description":"&lt;h3&gt;Requirements&lt;/h3&gt;&lt;ul&gt;&lt;li&gt;PyTorch&lt;/li&gt;&lt;li&gt;Docker&lt;/li&gt;&lt;/ul&gt;"}
    </script></head><body>Cookie banner</body></html>"""
    job = parse_job_page(page)
    assert (job.title, job.company, job.source) == ("ML Engineer", "Acme", "json-ld")
    assert job.text.splitlines() == ["Requirements", "• PyTorch", "• Docker"]


def test_html_to_text_keeps_structure():
    assert html_to_text("<p>Intro</p><ul><li>One</li><li>Two</li></ul>").splitlines() == ["Intro", "• One", "• Two"]


@pytest.mark.parametrize("url", ["http://localhost:8501", "http://127.0.0.1/admin", "http://192.168.1.1", "ftp://example.com"])
def test_blocks_private_and_odd_urls(url):
    with pytest.raises(JobFetchError):
        _check_url(url)
