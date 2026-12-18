"""Compare a resume against a role and produce a skill-gap report."""

from __future__ import annotations

from dataclasses import dataclass, field

from .matcher import HybridMatcher, Match
from .taxonomy import Role, load_role, load_skills


@dataclass
class SkillResult:
    skill_id: str
    name: str
    category: str
    level: str               # "must" | "nice"
    match: Match | None      # None = missing


@dataclass
class GapReport:
    role: str
    score: float                              # weighted coverage, 0-100
    must_have_coverage: tuple[int, int]       # (found, total)
    matched: list[SkillResult] = field(default_factory=list)
    missing: list[SkillResult] = field(default_factory=list)
    other_skills: list[Match] = field(default_factory=list)   # found, but not needed for this role


def analyze(text: str, role: Role | str, matcher: HybridMatcher | None = None) -> GapReport:
    role = load_role(role) if isinstance(role, str) else role
    matcher = matcher or HybridMatcher()
    skills = load_skills()
    found = matcher.match(text)

    matched, missing = [], []
    got = total = 0
    for skill_id, level in role.requirements.items():
        sk = skills[skill_id]
        res = SkillResult(skill_id, sk.name, sk.category, level, found.get(skill_id))
        weight = role.weight(skill_id)
        total += weight
        if res.match:
            got += weight
            matched.append(res)
        else:
            missing.append(res)

    must = [s for s in role.requirements if role.requirements[s] == "must"]
    order = {"must": 0, "nice": 1}
    missing.sort(key=lambda r: (order[r.level], r.category, r.name))
    matched.sort(key=lambda r: (order[r.level], r.category, r.name))
    other = sorted((m for sid, m in found.items() if sid not in role.requirements),
                   key=lambda m: skills[m.skill_id].name)

    return GapReport(
        role=role.name,
        score=round(100 * got / total, 1) if total else 0.0,
        must_have_coverage=(sum(1 for s in must if s in found), len(must)),
        matched=matched,
        missing=missing,
        other_skills=other,
    )
