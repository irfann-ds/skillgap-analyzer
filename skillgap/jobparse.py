"""Turn the text of a job ad into a list of required skills.

Uses the same matcher as resumes, but without `implies`: an ad that asks for
PyTorch asks for PyTorch, so no extra requirements are invented.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .matcher import AliasMatcher, Match, SemanticMatcher
from .sections import line_level, split_clauses, split_sections
from .taxonomy import load_skills
from .tools import find_listed_tools, find_tools

JD_SEMANTIC_THRESHOLD = 0.55  # chosen on the dev ads in eval/jobs.yaml


@dataclass
class JobRequirements:
    title: str
    skills: dict[str, str] = field(default_factory=dict)  # skill id -> level
    evidence: dict[str, Match] = field(default_factory=dict)
    extra_terms: dict[str, str] = field(default_factory=dict)  # tools outside the taxonomy -> level
    sections: list[tuple[str, str]] = field(default_factory=list)
    added: set[str] = field(default_factory=set)  # what the candidate added by hand


# 'More than 50,000 companies (including OpenAI and Ramp)': customers, not skills
_CUSTOMERS = re.compile(r"\b(companies|customers|clients|brands|investors)\b(\W+| run on \w+, | at [^.;,]{0,30} )"
                        r"(like|such as|including|include)\b[^.;)]*", re.I)

_URL = re.compile(r"https?://\S+")


class JobParser:
    def __init__(self, alias: AliasMatcher | None = None, semantic: SemanticMatcher | None = None,
                 threshold: float = JD_SEMANTIC_THRESHOLD):
        self.skills = load_skills()
        self.alias = alias or AliasMatcher(self.skills)
        self.semantic = semantic
        self.threshold = threshold
        self._known = {a.lower() for s in self.skills.values() for a in (*s.aliases, *s.cs_aliases)}
        self._known |= {s.name.lower() for s in self.skills.values()}
        # products like Python or Docker, not concepts like RAG or statistics
        self._named_tech = {a.lower() for s in self.skills.values() if not s.semantic
                            for a in (*s.aliases, *s.cs_aliases)}

    def _tools_in(self, line: str, employers: str) -> list[str]:
        """Tool names outside the taxonomy: well-known ones, then unknown ones in lists."""
        in_taxonomy = self.alias.match(line, fuzzy=False)
        other_tech = any(not self.skills[s].semantic or s in ("sql", "cloud") for s in in_taxonomy)
        found = find_tools(line, other_tech)
        for term in find_listed_tools(line, self._known, self._named_tech):
            if not find_tools(term, other_tech=True) and not self.alias.match(term, fuzzy=False):
                found.append(term)
        return [t for t in dict.fromkeys(found) if not re.search(rf"\b{re.escape(t.lower())}\b", employers)]

    def _names_skill(self, line: str) -> bool:
        return bool(self.alias.match(line, fuzzy=False) or find_tools(line))

    def parse(self, text: str, title: str = "", company: str = "") -> JobRequirements:
        req = JobRequirements(title=title)
        sections = split_sections(text, self._names_skill)
        req.sections = [(h, lvl) for h, lvl, _ in sections]
        lines: list[tuple[str, str]] = [
            (part, line_level(part, lvl)) for _, lvl, lns in sections if lvl != "skip"
            for ln in lns for part in split_clauses(_CUSTOMERS.sub("", _URL.sub("", ln)))
        ]
        lines = [(ln, lvl) for ln, lvl in lines if lvl != "skip"]

        # 'About Datadog': the employer's own name is not a tool the candidate must know
        about = [h for h, lvl, _ in sections if re.match(r"about\b", h, re.I)]
        names = re.findall(r"(?:\bAt|\b(?:do|work|working|life|Life) at) ([A-Z]\w+)", text)
        names += re.findall(r"^About ([A-Z]\w+):?$", "\n".join(about), re.M)
        own_names = " | ".join([company, *names]).lower()
        employers = " | ".join([own_names, *about]).lower()

        def record(skill_id: str, level: str, m: Match):
            if req.skills.get(skill_id) != "must":
                req.skills[skill_id] = level
                req.evidence[skill_id] = m

        for ln, lvl in lines:
            for sid, m in self.alias.match(ln).items():
                if not re.search(rf"\b{re.escape(m.term.lower())}\b", own_names):
                    record(sid, lvl, m)
            for term in self._tools_in(ln, employers):
                if req.extra_terms.get(term) != "must":
                    req.extra_terms[term] = lvl
        for term in self._tools_in(title, employers):   # 'Senior Backend Engineer (Go)'
            req.extra_terms[term] = "must"

        if self.semantic is not None and lines:
            level_of = dict(lines)
            body = "\n".join(ln for ln, _ in lines)
            for sid, m in self.semantic.scores(body, skip=req.skills).items():
                if m.score >= self.threshold:
                    lvl = next((l for ln, l in level_of.items() if m.evidence in ln), "must")
                    record(sid, lvl, m)
        return req
