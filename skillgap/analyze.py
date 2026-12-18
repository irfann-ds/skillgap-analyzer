"""Compare a resume against a job (or a preset role) and produce a skill-gap report."""

from __future__ import annotations

from dataclasses import dataclass, field

from .jobparse import JobRequirements
from .matcher import AliasMatcher, HybridMatcher, Match
from .taxonomy import WEIGHTS, Role, load_role, load_skills

EXTRA_CATEGORY = "Other tools named in the job"


@dataclass
class SkillResult:
    skill_id: str
    name: str
    category: str
    level: str               # "must" | "nice"
    match: Match | None      # None = missing
    required_by: str = ""    # the job-ad sentence that asked for it


@dataclass
class GapReport:
    role: str
    score: float                              # weighted coverage, 0-100
    must_have_coverage: tuple[int, int]       # (found, total)
    matched: list[SkillResult] = field(default_factory=list)
    missing: list[SkillResult] = field(default_factory=list)
    other_skills: list[Match] = field(default_factory=list)   # found, but not asked for


def find_terms(text: str, terms: list[str]) -> dict[str, Match]:
    """Look for job-specific tool names (outside the taxonomy) in the resume,
    with the same alias + typo rules as layer 1."""
    if not terms:
        return {}
    from .taxonomy import Skill

    adhoc = {
        t: Skill(id=t, name=t, category=EXTRA_CATEGORY, description=t, aliases=(t,), semantic=False)
        for t in terms
    }
    return AliasMatcher(adhoc).match(text)


def analyze(text: str, target: Role | str | JobRequirements,
            matcher: HybridMatcher | None = None) -> GapReport:
    job = target if isinstance(target, JobRequirements) else None
    role = job.as_role() if job else (load_role(target) if isinstance(target, str) else target)
    matcher = matcher or HybridMatcher()
    skills = load_skills()
    found = matcher.match(text)

    results: list[SkillResult] = []
    for skill_id, level in role.requirements.items():
        sk = skills[skill_id]
        asked = job.evidence[skill_id].evidence if job and skill_id in job.evidence else ""
        results.append(SkillResult(skill_id, sk.name, sk.category, level, found.get(skill_id), asked))

    if job and job.extra_terms:
        extra_found = find_terms(text, list(job.extra_terms))
        for term, level in job.extra_terms.items():
            results.append(SkillResult(f"extra:{term}", term, EXTRA_CATEGORY, level, extra_found.get(term)))

    got = sum(WEIGHTS[r.level] for r in results if r.match)
    total = sum(WEIGHTS[r.level] for r in results)
    must = [r for r in results if r.level == "must"]

    order = {"must": 0, "nice": 1}
    key = lambda r: (order[r.level], r.category == EXTRA_CATEGORY, r.category, r.name.lower())  # noqa: E731
    matched = sorted((r for r in results if r.match), key=key)
    missing = sorted((r for r in results if not r.match), key=key)
    other = sorted((m for sid, m in found.items() if sid not in role.requirements),
                   key=lambda m: skills[m.skill_id].name)

    return GapReport(
        role=role.name,
        score=round(100 * got / total, 1) if total else 0.0,
        must_have_coverage=(sum(1 for r in must if r.match), len(must)),
        matched=matched,
        missing=missing,
        other_skills=other,
    )
