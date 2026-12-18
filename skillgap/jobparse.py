"""Turn job-description text into a list of required skills.

1. Split the text into sections by its headings and label each section:
   must (requirements, responsibilities), nice (preferred, bonus) or skip
   (about the company, benefits, salary, legal text).
2. Lines can override their section: "... is a plus" -> nice, "required" -> must.
3. Find taxonomy skills in the must/nice lines with the same matcher used for
   resumes (aliases + fuzzy + semantic), but without `implies`: a job asking
   for PyTorch asks for PyTorch, we should not invent extra requirements.
4. Collect skill-like terms that are not in the taxonomy (e.g. "Snowflake",
   "Airflow") from explicit lists, so jobs outside our 40 skills still work.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .matcher import AliasMatcher, Match, SemanticMatcher, _is_keyword_list
from .taxonomy import Role, load_skills

JD_SEMANTIC_THRESHOLD = 0.55  # stricter than resumes (0.425); best F1 on eval/jobs.yaml dev split

_SKIP = re.compile(
    r"\b(benefits?|perks|what we offer|we offer|our offer|compensation|salary|pay range|logistics|"
    r"equal (employment )?opportunit|eeo|diversity|accommodation|how to apply|application process|"
    r"why (join|us|work)|how we'?re different|our (values|culture|mission|story)|life at|"
    r"privacy|visa|location|working hours|wir bieten|deine vorteile|über uns|apply|job alert|"
    r"come work with us|join us|share this job)\b", re.I)
_LINE_SKIP = re.compile(
    r"\b(salary|compensation|on target earnings|equity|401\(?k\)?|paid time off|parental leave|"
    r"equal opportunity|regardless of|background check|visa sponsorship|recruiters? (will )?only|"
    r"required field|cookie|apply even if|every single qualification)", re.I)
_ABOUT_COMPANY = re.compile(r"^(about|who we are|company|über)\b(?!.*\b(role|position|job|you|team you|opportunity)\b)", re.I)
_NICE = re.compile(
    r"\b(nice[- ]to[- ]haves?|preferred|bonus|bonus points|plus|desirable|ideally|extra credit|"
    r"would be great|good to have|not required|optional|strong candidates may also|"
    r"wünschenswert|von vorteil|pluspunkt)\b", re.I)
_MUST = re.compile(
    r"\b(requirements?|required|qualifications?|must[- ]haves?|you have|you bring|what you bring|"
    r"who you are|about you|your profile|skills|experience|good fit|responsibilit|what you('| wi)ll do|"
    r"the role|your role|tasks|you will|key duties|anforderungen|dein profil|ihr profil|aufgaben)\b", re.I)
_LINE_NICE = re.compile(
    r"\b(nice[- ]to[- ]have|is a (big )?plus|are a (big )?plus|a plus\b|bonus|preferred|ideally|"
    r"desirable|would be (great|nice|helpful)|not required|optional|familiarity with|exposure to|"
    r"von vorteil|wünschenswert)", re.I)
_LINE_MUST = re.compile(r"\b(required|must have|must be|essential|mandatory|proven|strong (experience|knowledge|proficiency))\b", re.I)

_GENERIC = {
    "experience", "knowledge", "skills", "ability", "understanding", "communication", "english",
    "german", "teamwork", "problem solving", "degree", "bachelor", "master", "phd", "years",
    "etc", "others", "similar", "equivalent", "and more", "the like", "frameworks", "tools",
    "languages", "databases", "platforms", "libraries", "other", "related field", "computer science",
    "mathematics", "physics", "engineering", "written", "verbal", "spoken",
}


@dataclass
class JobRequirements:
    title: str
    skills: dict[str, str] = field(default_factory=dict)        # skill id -> must|nice
    evidence: dict[str, Match] = field(default_factory=dict)    # skill id -> where it was found
    extra_terms: dict[str, str] = field(default_factory=dict)   # term -> must|nice (not in taxonomy)
    sections: list[tuple[str, str]] = field(default_factory=list)  # (heading, must|nice|skip)
    added: set[str] = field(default_factory=set)   # skill ids / terms the candidate added by hand

    def as_role(self) -> Role:
        return Role(id="job", name=self.title or "This job", requirements=dict(self.skills))


# ------------------------------------------------------------------ sections
def _is_heading(line: str) -> bool:
    s = line.strip()
    if not s or s[0] in "-•*–" or len(s) > 70:
        return False
    if s.endswith(":") and len(s.split()) <= 10:
        return True
    words = s.split()
    return len(words) <= 10 and not s.endswith((".", ",", ";")) and s[0].isupper() and not re.search(r"\d{2,}", s)


def classify_heading(heading: str) -> str:
    h = heading.strip().rstrip(":")
    if _NICE.search(h):
        return "nice"
    if _SKIP.search(h) or _ABOUT_COMPANY.search(h):
        return "skip"
    if _MUST.search(h):
        return "must"
    return "unknown"


def split_sections(text: str) -> list[tuple[str, str, list[str]]]:
    """[(heading, level, lines)]. Text before the first heading is 'must' (often the summary)."""
    sections: list[tuple[str, str, list[str]]] = [("(intro)", "must", [])]
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if _is_heading(line):
            level = classify_heading(line)
            if level == "unknown":
                # Unrecognised heading: keep the previous section's level, unless that was skip
                prev = sections[-1][1]
                level = "must" if prev == "skip" and not _looks_like_company_blurb(line) else prev
                level = "must" if level == "unknown" else level
            sections.append((line, level, []))
        else:
            sections[-1][2].append(line)
    return [s for s in sections if s[2]]


def _looks_like_company_blurb(heading: str) -> bool:
    return bool(re.search(r"\b(company|us|our|we)\b", heading, re.I))


def line_level(line: str, section_level: str) -> str:
    if _LINE_SKIP.search(line):
        return "skip"
    if _LINE_NICE.search(line):
        return "nice"
    if _LINE_MUST.search(line):
        return "must"
    return section_level


# ------------------------------------------------------------------ extra terms
_LIST = re.compile(r"\(([^()]{3,200})\)|\b(?:e\.g\.?|eg\.|such as|like|including|incl\.?)\s*:?\s*([^.;()]{3,200})", re.I)
# "dashboards in Looker or Tableau", "built with React and Next.js"
_NAMED_SEQ = re.compile(r"\b(?:in|with|using|via|on)\s+([A-Z][\w.+#-]*(?:\s*(?:,|/|\bor\b|\band\b)\s*[A-Z][\w.+#-]*)+)")


def _tool_like(term: str, known: set[str]) -> bool:
    """AlphaFold, dbt-core, C++, GPT-4: internal capitals, digits or symbols."""
    return term.lower() in known or bool(re.search(r"[a-z][A-Z]|[A-Z]{2,}|\d|[.+#]", term[1:] if len(term) > 1 else term))


def _proper(term: str, known: set[str]) -> bool:
    """Tool names are capitalised mid-sentence; generic topics ('benchmarks') are not."""
    return term[0].isupper() or _tool_like(term, known)


def _split_items(fragment: str) -> list[str]:
    fragment = re.sub(r"^\s*(e\.g\.?|eg\.|i\.e\.?|such as|like|including)\s*,?\s*", "", fragment, flags=re.I)
    items = []
    for c in re.split(r",|/|;|\||\bor\b|\band\b|\betc\b", fragment):
        term = c.strip(" .:()-•*\"'")
        if term:
            items.append(term)
    return items


def _extra_terms(line: str, known: set[str]) -> list[str]:
    """Tool names from explicit lists, e.g. '(AlphaFold, RFdiffusion, Rosetta)'.

    A list only counts when it has 2+ items and at least half of them look like
    tool names; then all its short items are taken (so 'Rosetta' rides along
    with 'AlphaFold'). Lists of topics like '(benchmarks, safety)' are ignored.
    """
    lists = [m.group(1) or m.group(2) for m in _LIST.finditer(line)]
    lists += [m.group(1) for m in _NAMED_SEQ.finditer(line)]
    if _is_keyword_list(line):
        lists.append(line.split(":", 1)[-1])
    out: list[str] = []
    for frag in lists:
        items = [t for t in _split_items(frag) if len(t.split()) <= 3 and re.match(r"^[A-Za-z][\w.+#\- ]*$", t)]
        n_proper = sum(_proper(t, known) for t in items)
        if len(items) < 2 or n_proper < 2 or n_proper * 2 < len(items):
            continue
        for t in items:
            low = t.lower()
            if low in known or low in _GENERIC or re.search(r"\b(years?|experience|knowledge|ability|skills?)\b", low):
                continue
            if t[0].islower() and not _tool_like(t, known) and len(t.split()) > 1:
                continue   # lowercase phrases; single lowercase words like 'dbt' may ride along
            out.append(t)
    return out


# ------------------------------------------------------------------ main entry
class JobParser:
    def __init__(self, alias: AliasMatcher | None = None, semantic: SemanticMatcher | None = None,
                 threshold: float = JD_SEMANTIC_THRESHOLD):
        self.skills = load_skills()
        self.alias = alias or AliasMatcher(self.skills)
        self.semantic = semantic
        self.threshold = threshold
        self._known = {a.lower() for s in self.skills.values() for a in (*s.aliases, *s.cs_aliases)}
        self._known |= {s.name.lower() for s in self.skills.values()}

    def parse(self, text: str, title: str = "") -> JobRequirements:
        req = JobRequirements(title=title)
        sections = split_sections(text)
        req.sections = [(h, lvl) for h, lvl, _ in sections]
        lines: list[tuple[str, str]] = [
            (ln, line_level(ln, lvl)) for _, lvl, lns in sections if lvl != "skip" for ln in lns
        ]
        lines = [(ln, lvl) for ln, lvl in lines if lvl != "skip"]

        def record(skill_id: str, level: str, m: Match):
            if req.skills.get(skill_id) != "must":     # must wins over nice
                req.skills[skill_id] = level
                req.evidence[skill_id] = m

        for ln, lvl in lines:
            for sid, m in self.alias.match(ln).items():
                record(sid, lvl, m)
            for term in _extra_terms(ln, self._known):
                key = term if term.isupper() or any(ch.isupper() for ch in term[1:]) else term.capitalize()
                if not self.alias.match(term, fuzzy=False):   # skip terms the taxonomy already covers
                    if req.extra_terms.get(key) != "must":
                        req.extra_terms[key] = lvl

        if self.semantic is not None and lines:
            level_of = {}
            for ln, lvl in lines:
                level_of[ln] = lvl
            body = "\n".join(ln for ln, _ in lines)
            for sid, m in self.semantic.scores(body, skip=req.skills).items():
                if m.score >= self.threshold:
                    lvl = next((l for ln, l in level_of.items() if m.evidence in ln), "must")
                    record(sid, lvl, m)
        return req
