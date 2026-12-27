"""Job-description parsing and fetching (offline; semantic layer covered by eval/evaluate_jobs.py)."""

import io
import json
from pathlib import Path

import pytest
import requests
from urllib3 import HTTPResponse
from urllib3.exceptions import ProtocolError

from skillgap.analyze import analyze
from skillgap.jobfetch import JobFetchError, _check_url, fetch_job, html_to_text, parse_job_page
from skillgap.jobparse import JobParser
from skillgap.matcher import AliasMatcher, HybridMatcher
from skillgap.sections import classify_heading, line_level
from skillgap.tools import find_listed_tools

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
    ("About us", "skip"), ("About Anthropic", "skip"), ("What we offer", "skip"), ("Benefits", "skip"), ("What’s in it for you", "skip"),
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
    assert req.extra_terms == {"Airflow": "must", "Dagster": "must", "Terraform": "nice"}
    assert req.sections == [("About us", "skip"), ("Requirements", "must"), ("Nice to have", "nice"), ("Benefits", "skip")]


def test_extra_terms_need_tool_names():
    known = set()
    assert find_listed_tools("Hands-on use of tools (e.g. AlphaFold, RFdiffusion, Rosetta)", known) == ["AlphaFold", "RFdiffusion", "Rosetta"]
    assert find_listed_tools("Benchmarks and evals for design tasks (capabilities and safety)", known) == []
    assert find_listed_tools("Model data in our warehouse (dbt, Snowflake, BigQuery)", known) == ["dbt", "Snowflake", "BigQuery"]
    assert find_listed_tools("Applied AI Engineer (Molecular Design)", known) == []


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


def test_tools_named_alone_or_ambiguous(parser):
    def terms(line, title=""):
        return parser.parse(f"Requirements\n- {line}", title).extra_terms
    assert terms("Experience with Kafka") == {"Kafka": "must"}
    assert terms("Written software in Python or Go") == {"Go": "must"}
    assert terms("Own our Go-to-market plan and spark new ideas") == {}
    assert terms("Go the extra mile and Excel at teamwork") == {}
    assert terms("Distributed systems", "Senior Backend Engineer (Go)") == {"Go": "must"}


def test_topics_are_not_tools(parser):
    def terms(line):
        return parser.parse(f"Requirements\n- {line}").extra_terms
    assert terms("Strong foundation in ML basics (Evaluation, Training, Problem Decomposition)") == {}
    assert terms("Experimentation (A/B testing, power analysis) and metrics, including Consumption, ARR, and Churn") == {}
    assert terms("Training systems (e.g., PyTorch or JAX), including containerization, orchestration, and GPU acceleration") == {"JAX": "must"}


def test_employer_name_is_not_a_tool(parser):
    req = parser.parse("Requirements\n- Integrate models into Datadog's products\n- Share work on Datadog\nAbout Datadog\nWe monitor.")
    assert "Datadog" not in req.extra_terms


def test_plus_applies_to_its_own_clause(parser):
    req = parser.parse("Requirements\n- Deep Python knowledge; experience with Docker is a plus\n- You know SQL. Kubernetes is a plus.")
    assert req.skills == {"python": "must", "docker": "nice", "sql": "must", "kubernetes": "nice"}


def test_ambiguous_tool_in_resume_needs_capitals(parser):
    job = parser.parse("Requirements\n- Python or Go")
    m = HybridMatcher(use_semantic=False)
    assert "Go" in {r.name for r in analyze("I go to work and use Python", job, m).missing}
    assert "Go" in {r.name for r in analyze("Services written in Golang", job, m).matched}


def test_headings_found_in_real_ads():
    assert classify_heading("Your responsibilities") == "must"
    assert classify_heading("Equal Opportunity at Acme:") == "skip"
    assert classify_heading("The interview process") == "skip"


def test_html_list_items_with_paragraphs():
    assert html_to_text("<ul><li><p>One</p></li><li><p>Two</p></li></ul>").split("\n")[0] == "• One"


@pytest.mark.parametrize("heading", ["You should apply if:", "You should apply if you", "Apply if you have"])
def test_apply_if_opens_the_requirements(heading):
    assert classify_heading(heading) == "must"
    assert classify_heading("How to apply") == classify_heading("Apply for this job") == "skip"


def test_ideally_in_brackets_is_about_the_example(parser):
    req = parser.parse("Requirements\n- Docker, cloud infrastructure (ideally AWS) and CI/CD")
    assert set(req.skills.values()) == {"must"}


def test_programming_language_is_not_r(parser):
    assert "r-lang" not in parser.parse("Requirements\n- Deep knowledge of a programming language").skills


def _fake_site(monkeypatch, pages):
    """Serve `pages` ({url: redirect target or page text}) and record what was requested."""
    asked = []

    def get(url, **kwargs):
        assert kwargs["allow_redirects"] is False
        asked.append(url)
        resp = requests.Response()
        target = pages[url]
        if target.startswith(("http", "/")):
            resp.status_code = 302
            resp.headers["location"] = target
            resp.raw = io.BytesIO(b"")
        else:
            resp.status_code = 200
            resp.raw = HTTPResponse(io.BytesIO(target.encode()), preload_content=False)
        return resp

    monkeypatch.setattr("skillgap.jobfetch.requests.get", get)
    return asked


def test_redirect_to_private_address_is_blocked(monkeypatch):
    asked = _fake_site(monkeypatch, {"http://93.184.215.14/job": "http://127.0.0.1/admin"})
    with pytest.raises(JobFetchError, match="private"):
        fetch_job("http://93.184.215.14/job")
    assert asked == ["http://93.184.215.14/job"]


def test_normal_redirect_is_followed(monkeypatch):
    page = "<html><body><article><p>" + "We need a Python developer. " * 50 + "</p></article></body></html>"
    _fake_site(monkeypatch, {"http://93.184.215.14/job": "/jobs/1", "http://93.184.215.14/jobs/1": page})
    assert "Python developer" in fetch_job("http://93.184.215.14/job").text


def test_endless_redirect_stops(monkeypatch):
    _fake_site(monkeypatch, {"http://93.184.215.14/job": "/job"})
    with pytest.raises(JobFetchError, match="too many"):
        fetch_job("http://93.184.215.14/job")


def test_example_shows_matched_and_missing_skills():
    m = HybridMatcher(use_semantic=False)
    job = JobParser(alias=m.alias).parse(Path("samples/job.txt").read_text(encoding="utf-8"))
    report = analyze(Path("samples/resume.txt").read_text(encoding="utf-8"), job, m)
    assert {"pytorch", "sql", "docker"} <= {r.skill_id for r in report.matched}
    assert {"kubernetes", "extra:Snowflake"} <= {r.skill_id for r in report.missing}
    assert not {"java", "extra:Tableau"} & {r.skill_id for r in report.matched + report.missing}


def test_looking_for_section_is_kept_after_a_skipped_one():
    job = JobParser().parse("About the team\nWe build things.\nWhat we’re looking for\n- Python and Docker")
    assert {"python", "docker"} <= job.skills.keys()


def test_heading_with_emoji_ends_a_skipped_section():
    job = JobParser().parse("About us\nWe build things.\n🚀 What you bring\n- Python and Docker")
    assert {"python", "docker"} <= job.skills.keys()


def test_employer_and_customers_are_not_tools():
    text = ("At Figma, we build design tools.\nMore than 50,000 companies (including OpenAI, Coinbase, and Ramp) use it.\n"
            "Requirements\n- React and Snowflake\n- You know Figma, GitLab and Grafana")
    job = JobParser().parse(text, company="Grafana Labs")
    assert set(job.extra_terms) == {"React", "Snowflake"}


@pytest.mark.parametrize("title, body", [
    ("We're sorry… the job you are trying to apply for has been filled", "We believe in food. " * 40),
    ("Careers | Open Roles", "We embrace diverse perspectives. " * 40),
    ("Job Detail", "Our products move your data to the cloud. " * 15),   # far too short for a job ad
])
def test_page_without_a_job_is_rejected(monkeypatch, title, body):
    page = f"<html><head><title>{title}</title></head><body><article><h2>Who are we</h2><p>{body}</p></article></body></html>"
    _fake_site(monkeypatch, {"http://93.184.215.14/job": page})
    with pytest.raises(JobFetchError, match="job ad"):
        fetch_job("http://93.184.215.14/job")


def test_customer_names_are_not_tools():
    job = JobParser().parse("Requirements\n- Python, Kafka\nAbout our product\n"
                            "Notable customers include Cloudflare, Nvidia and Salesforce.\n"
                            "The best companies run on Brex, including DoorDash, Coinbase and Zoom.")
    assert set(job.extra_terms) == {"Kafka"}


def test_company_heading_with_emoji_is_skipped():
    assert classify_heading("🚀 About WRITER") == "skip"


def test_twice_escaped_html_is_read():
    assert html_to_text("&amp;lt;p&amp;gt;Intro&amp;lt;/p&amp;gt;&amp;lt;ul&amp;gt;&amp;lt;li&amp;gt;One&amp;lt;/li&amp;gt;&amp;lt;/ul&amp;gt;") == "Intro\n• One"


def test_employer_is_not_a_skill_to_have():
    job = JobParser().parse("Requirements\n- You like GitLab and Python", company="GitLab")
    assert set(job.skills) == {"python"}


def test_departments_and_conferences_are_not_tools():
    job = JobParser().parse("Requirements\n- Work with teams such as Product, Marketing, RevOps and Legal\n"
                            "- Papers at venues such as NeurIPS, ICML and CVPR\n- Follow us on LinkedIn and X\n- Skills in React, .NET, and CI/CD")
    assert set(job.extra_terms) == {"React", ".NET"}


@pytest.mark.parametrize("url", [
    "https://job-boards.greenhouse.io/acme/jobs/123",
    "https://www.acme.com/careers/job?gh_jid=123",
])
def test_greenhouse_job_is_read_from_its_api(monkeypatch, url):
    asked = []

    def get(url, **kwargs):
        asked.append(url)
        resp = requests.Response()
        resp.status_code = 200
        resp._content = json.dumps({"title": "Data Engineer", "company_name": "Acme",
                                    "content": "&lt;p&gt;" + "We need Python. " * 30 + "&lt;/p&gt;"}).encode()
        return resp

    monkeypatch.setattr("skillgap.jobfetch.requests.get", get)
    monkeypatch.setattr("skillgap.jobfetch._check_url", lambda u: u)
    job = fetch_job(url)
    assert (job.title, job.company) == ("Data Engineer", "Acme")
    assert job.text.startswith("We need Python.")
    assert asked == ["https://boards-api.greenhouse.io/v1/boards/acme/jobs/123"]


def test_ad_pasted_without_bullets_keeps_its_skills(parser):
    ad = Path("samples/job.txt").read_text(encoding="utf-8")
    with_bullets, without = parser.parse(ad), parser.parse(ad.replace("- ", ""))
    assert without.skills == with_bullets.skills
    assert without.extra_terms == with_bullets.extra_terms


def test_short_lines_without_bullets_keep_their_level(parser):
    req = parser.parse("Requirements\nPython\nDocker is a plus\nSQL\nNice to have\nExperience with Kubernetes\nTerraform\n"
                       "About GitLab\nWe use Java")
    assert req.skills == {"python": "must", "docker": "nice", "sql": "must", "kubernetes": "nice"}
    assert req.extra_terms == {"Terraform": "nice"}


@pytest.mark.parametrize("url", ["https://[bad", "https://a..b.com/job", "http://" + "a" * 70 + ".com"])
def test_malformed_link_gets_a_friendly_error(url):
    with pytest.raises(JobFetchError):
        fetch_job(url)


def test_connection_lost_while_reading_gets_a_friendly_error(monkeypatch):
    class Broken(io.BytesIO):
        def read(self, *args, **kwargs):
            raise ProtocolError("Connection broken")

    resp = requests.Response()
    resp.status_code = 200
    resp.raw = Broken()
    monkeypatch.setattr("skillgap.jobfetch.requests.get", lambda url, **kwargs: resp)
    with pytest.raises(JobFetchError, match="Could not open"):
        fetch_job("http://93.184.215.14/job")


def test_job_title_on_the_first_line_is_not_a_requirement(parser):
    req = parser.parse("Machine Learning Engineer\nRequirements\nPython\nSQL")
    assert set(req.skills) == {"python", "sql"}
