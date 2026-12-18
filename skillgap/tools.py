"""Recognise well-known tools that are not part of the skill taxonomy."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import yaml

from .taxonomy import Skill

PATH = Path(__file__).parent / "data" / "tools.yaml"
CATEGORY = "tool"
# 'Go' and 'Golang', 'Spark' and 'Apache Spark' are one tool; the short name is shown.
_SAME = {"Golang": "Go", "Apache Spark": "Spark", "Ruby on Rails": "Rails", "GitHub Copilot": "Copilot"}


@lru_cache
def load_tools() -> tuple[dict[str, tuple[str, ...]], frozenset[str]]:
    """({name: all spellings}, ambiguous names)."""
    data = yaml.safe_load(PATH.read_text(encoding="utf-8"))
    tools: dict[str, tuple[str, ...]] = {}
    for entry in data["tools"]:
        name, aliases = next(iter(entry.items())) if isinstance(entry, dict) else (entry, [])
        tools[name] = (name, *aliases)
    return tools, frozenset(data["ambiguous"])


def tool_skill(term: str, category: str = CATEGORY) -> Skill:
    """Matcher entry for a tool name: its known spellings, or just the name itself."""
    tools, ambiguous = load_tools()
    aliases = list(tools.get(term, ()))
    for full, short in _SAME.items():
        if short == term:
            aliases += tools[full]
    if term in ambiguous:
        return Skill(id=term, name=term, category=category, description=term,
                     aliases=tuple(aliases), cs_aliases=(term,), semantic=False)
    return Skill(id=term, name=term, category=category, description=term,
                 aliases=tuple(aliases) or (term,), semantic=False)


@lru_cache
def _patterns():
    from .matcher import _alias_pattern

    tools, ambiguous = load_tools()
    clear = [(_SAME.get(name, name), _alias_pattern(a, False)) for name, al in tools.items() for a in al]
    unsure = [(name, re.compile(rf"(?<![\w+#&.-]){name}(?![\w+#&-])")) for name in sorted(ambiguous)]
    return clear, unsure


def find_tools(line: str, other_tech: bool = False) -> list[str]:
    """Tools named in a line. `other_tech`: the line also names a taxonomy technology."""
    clear, unsure = _patterns()
    hits = []   # (start, end, name)
    for name, pat in clear:
        hits += [(m.start(), m.end(), name) for m in pat.finditer(line)]
    context = other_tech or bool(hits)
    maybe = [(m.start(), m.end(), name) for name, pat in unsure for m in pat.finditer(line)]
    in_brackets = [h for h in maybe if re.search(r"[(,/]\s*$", line[:h[0]]) and re.match(r"\s*[),/]", line[h[1]:])
                   and "(" in line[:h[0]]]
    # 'Ruby or Go': two of them side by side confirm each other
    paired = [h for a, b in zip(sorted(maybe), sorted(maybe)[1:]) for h in (a, b)
              if re.fullmatch(r"\s*(,|/|,?\s*(or|and))\s*", line[a[1]:b[0]])]
    hits += maybe if context else in_brackets + paired

    hits.sort(key=lambda h: h[0] - h[1])   # longest first: 'React Native' is not 'React'
    taken: list[tuple[int, int, str]] = []
    for s, e, name in hits:
        if any(s >= a and e <= b for a, b, _ in taken):
            continue
        if re.match(r"['’]s\b", line[e:]):   # "Datadog's products": the employer, not a tool to know
            continue
        taken.append((s, e, name))
    return list(dict.fromkeys(name for _, _, name in sorted(taken)))
