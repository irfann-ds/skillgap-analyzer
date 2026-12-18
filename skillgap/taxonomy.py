"""Load the shared skill taxonomy and role definitions."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

DATA_DIR = Path(__file__).parent / "data"
WEIGHTS = {"must": 2, "nice": 1}


@dataclass(frozen=True)
class Skill:
    id: str
    name: str
    category: str
    description: str
    aliases: tuple[str, ...] = ()
    cs_aliases: tuple[str, ...] = ()
    semantic: bool = True
    examples: tuple[str, ...] = ()
    implies: tuple[str, ...] = ()


@dataclass(frozen=True)
class Role:
    id: str
    name: str
    requirements: dict[str, str] = field(default_factory=dict)  # skill id -> must|nice

    def weight(self, skill_id: str) -> int:
        return WEIGHTS[self.requirements[skill_id]]


@lru_cache(maxsize=1)
def load_skills() -> dict[str, Skill]:
    raw = yaml.safe_load((DATA_DIR / "skills.yaml").read_text(encoding="utf-8"))
    skills: dict[str, Skill] = {}
    for item in raw["skills"]:
        if item["id"] in skills:
            raise ValueError(f"Duplicate skill id: {item['id']}")
        skills[item["id"]] = Skill(
            id=item["id"],
            name=item["name"],
            category=item["category"],
            description=item["description"],
            aliases=tuple(item.get("aliases", [])),
            cs_aliases=tuple(item.get("cs_aliases", [])),
            semantic=item.get("semantic", True),
            examples=tuple(item.get("examples", [])),
            implies=tuple(item.get("implies", [])),
        )
    for sk in skills.values():
        bad = [i for i in sk.implies if i not in skills]
        if bad:
            raise ValueError(f"{sk.id} implies unknown skills: {bad}")
    return skills


def list_roles() -> dict[str, str]:
    """Role id -> display name."""
    out = {}
    for path in sorted((DATA_DIR / "roles").glob("*.yaml")):
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        out[path.stem] = raw["name"]
    return out


def load_role(role_id: str) -> Role:
    raw = yaml.safe_load((DATA_DIR / "roles" / f"{role_id}.yaml").read_text(encoding="utf-8"))
    skills = load_skills()
    unknown = [s for s in raw["skills"] if s not in skills]
    if unknown:
        raise ValueError(f"Role {role_id} references unknown skills: {unknown}")
    bad = {s: lvl for s, lvl in raw["skills"].items() if lvl not in WEIGHTS}
    if bad:
        raise ValueError(f"Role {role_id} has invalid levels: {bad}")
    return Role(id=role_id, name=raw["name"], requirements=dict(raw["skills"]))
