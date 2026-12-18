"""Let the candidate correct the requirements read from a job ad.

The page shows the requirements as rows (skill name, level). `to_rows` builds
them, `apply_rows` turns the edited rows back into a JobRequirements.
"""

from __future__ import annotations

import re
from typing import Iterable

from .jobparse import JobRequirements
from .taxonomy import Skill, load_skills

SKIP = "skip"   # the candidate says the job does not need this


def _key(name: str) -> str:
    """'Scikit Learn', 'scikit-learn' and 'scikitlearn' are the same name."""
    return re.sub(r"[\s\-_./]+", "", name.lower())


def resolve_skill(name: str, skills: dict[str, Skill] | None = None) -> str | None:
    """Skill id for a typed name or alias, or None if the taxonomy does not know it.

    No fuzzy matching: a wrong guess ('OpenAPI' -> OpenAI) is worse here than
    keeping the candidate's own words.
    """
    skills = skills or load_skills()
    name = name.strip()
    for s in skills.values():
        if name in s.cs_aliases or _key(name) == _key(s.name):
            return s.id
    for s in skills.values():
        if _key(name) in {_key(a) for a in s.aliases}:
            return s.id
    return None


def to_rows(job: JobRequirements) -> list[tuple[str, str, str]]:
    """(name, level, job-ad sentence), must-haves first."""
    skills = load_skills()
    rows = [(skills[s].name, lvl, job.evidence[s].evidence if s in job.evidence else "")
            for s, lvl in job.skills.items()]
    rows += [(t, lvl, "Listed by name in the ad") for t, lvl in job.extra_terms.items()]
    return sorted(rows, key=lambda r: r[1] != "must")


def apply_rows(job: JobRequirements, rows: Iterable[tuple[str | None, str | None]]) -> JobRequirements:
    """A new JobRequirements holding exactly the given (name, level) rows.

    Rows without a usable name or marked SKIP are dropped, a missing level means
    'must', and if a skill is listed twice, 'must' wins.
    """
    out = JobRequirements(title=job.title, sections=list(job.sections))
    terms = {_key(t): t for t in job.extra_terms}   # keep the ad's spelling
    for name, level in rows:
        name = " ".join(name.split()) if isinstance(name, str) else ""
        level = level if isinstance(level, str) else "must"
        if level == SKIP or not re.search(r"\w", name):
            continue
        skill_id = resolve_skill(name)
        if skill_id:
            target, item = out.skills, skill_id
            if skill_id in job.evidence:
                out.evidence[skill_id] = job.evidence[skill_id]
        else:
            target, item = out.extra_terms, terms.setdefault(_key(name), name)
        if target.get(item) != "must":
            target[item] = level
        if item not in job.skills and item not in job.extra_terms:
            out.added.add(item)
    return out
