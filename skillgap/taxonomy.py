"""Load the shared skill taxonomy."""

from __future__ import annotations

from dataclasses import dataclass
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
