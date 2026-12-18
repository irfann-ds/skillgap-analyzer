"""Candidate corrections to the requirements read from a job ad."""

import pytest

from skillgap.analyze import analyze
from skillgap.jobedit import SKIP, apply_rows, resolve_skill, to_rows
from skillgap.jobparse import JobParser
from skillgap.matcher import HybridMatcher
from skillgap.taxonomy import load_skills

JD = """Requirements
- Strong SQL and Python
- Pipelines with tools such as Airflow or Dagster
Nice to have
- Docker
"""


@pytest.fixture
def job():
    return JobParser(semantic=None).parse(JD)


def edited(job, changes=None, add=()):
    changes = changes or {}
    return apply_rows(job, [(n, changes.get(n, lvl)) for n, lvl, _ in to_rows(job)] + list(add))


def test_every_skill_name_resolves_to_itself():
    for s in load_skills().values():
        assert resolve_skill(s.name) == s.id


def test_no_edits_changes_nothing(job):
    same = edited(job)
    assert (same.skills, same.extra_terms, same.evidence) == (job.skills, job.extra_terms, job.evidence)
    assert not same.added


def test_remove_and_change_level(job):
    new = edited(job, {"SQL": SKIP, "Docker": "must", "Dagster": SKIP})
    assert "sql" not in new.skills and new.skills["docker"] == "must"
    assert new.extra_terms == {"Airflow": "must"}
    assert "sql" in job.skills   # original untouched


def test_add_known_alias_and_unknown_tool(job):
    new = edited(job, add=[("sklearn", "nice"), ("  Snowflake  ", None)])
    assert new.skills["scikit-learn"] == "nice"
    assert new.extra_terms["Snowflake"] == "must"
    assert new.added == {"scikit-learn", "Snowflake"}


def test_duplicates_keep_must_and_are_not_marked_added(job):
    new = edited(job, add=[("python", "nice"), ("airflow", "nice")])
    assert new.skills["python"] == "must"
    assert new.extra_terms == job.extra_terms
    assert not new.added


@pytest.mark.parametrize("name", [None, "", "  ", "-", "/", float("nan")])
def test_blank_rows_are_ignored(job, name):
    assert edited(job, add=[(name, "must")]).extra_terms == job.extra_terms


def test_score_follows_edits(job):
    m = HybridMatcher(use_semantic=False)
    resume = "Built services in Python. Data stored in Snowflake."
    before = analyze(resume, job, m)
    after = analyze(resume, edited(job, {"Dagster": SKIP, "Airflow": SKIP}, [("Snowflake", "must")]), m)
    assert before.must_have_coverage == (1, 4)
    assert after.must_have_coverage == (2, 3)
    assert after.score > before.score


def test_everything_removed(job):
    empty = apply_rows(job, [])
    assert not empty.skills and not empty.extra_terms
    assert analyze("Python", empty, HybridMatcher(use_semantic=False)).score == 0
