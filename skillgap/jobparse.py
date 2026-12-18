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
from .tools import find_tools

JD_SEMANTIC_THRESHOLD = 0.55  # stricter than resumes (0.5); best F1 on eval/jobs.yaml dev split

_SKIP = re.compile(
    r"\b(benefits?|perks|what we offer|we offer|our offer|compensation|salary|pay range|logistics|"
    r"equal (employment )?opportunity|equal (employment )?opportunities|eeo|diversity|accommodation|how to apply|application process|"
    r"why (join|us|work)|why (you|you.ll|you should)\b.*\b(join|love|work)|interview|hiring process|salary ranges?|how we'?re different|our (values|culture|mission|story)|life at|"
    r"privacy|visa|location|working hours|wir bieten|deine vorteile|über uns|apply|job alert|"
    r"come work with us|join us|^join|share this job)\b", re.I)
_LINE_SKIP = re.compile(
    r"\b(salary|compensation|on target earnings|equity|401\(?k\)?|paid time off|parental leave|"
    r"equal opportunity|regardless of|background check|visa sponsorship|recruiters? (will )?only|"
    r"required field|cookie|apply even if|every single qualification)", re.I)
_ABOUT_COMPANY = re.compile(r"^(about|who we are|company|über)\b(?!.*\b(role|position|job|you|team you|opportunity)\b)", re.I)
_NICE = re.compile(
    r"\b(nice[- ]to[- ]haves?|preferred|bonus|bonus points|plus|desirable|ideally|extra credit|"
    r"would be great|good to have|not required|optional|strong candidates may also|"
    r"wünschenswert|von vorteil|pluspunkt)\b", re.I)
# Checked before _SKIP: 'You should apply if' opens the requirements, 'How to apply' does not.
_MUST_FIRST = re.compile(r"\b(you should apply|apply if|(great|good|right) (fit|match)|you.ll be great)\b", re.I)
_MUST = re.compile(
    r"\b(requirements?|required|qualifications?|must[- ]haves?|you have|you bring|what you bring|"
    r"who you are|about you|your profile|skills|experience|good fit|responsibilit(y|ies)|what you('| wi)ll do|"
    r"the role|your role|tasks|you will|key duties|anforderungen|dein profil|ihr profil|aufgaben)\b", re.I)
_LINE_NICE = re.compile(
    r"\b(nice[- ]to[- ]have|is a (big )?plus|are a (big )?plus|a plus\b|bonus|preferred|ideally|"
    r"desirable|would be (great|nice|helpful)|not required|optional|familiarity with|exposure to|"
    r"von vorteil|wünschenswert)", re.I)
_LINE_MUST = re.compile(r"\b(required|must have|must be|essential|mandatory|proven|strong (experience|knowledge|proficiency))\b", re.I)

_CLAUSE = re.compile(r";\s+|(?<=[\w)+#]\.)(?<!e\.g\.)(?<!i\.e\.)(?<!incl\.)\s+(?=[A-Z])")

_GENERIC = {
    "rest", "devops", "sre", "ai", "ml", "ui", "ux", "api", "apis", "saas",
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
    if _MUST_FIRST.search(h):
        return "must"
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
    # 'cloud infrastructure (ideally AWS)': only the example is optional
    if _LINE_NICE.search(re.sub(r"\((ideally|preferably)\b[^)]*\)", "", line, flags=re.I)):
        return "nice"
    if _LINE_MUST.search(line):
        return "must"
    return section_level


# ------------------------------------------------------------------ extra terms
_LIST = re.compile(r"\(([^()]{3,200})\)|\b(?:e\.g\.?|eg\.|such as|like|including|incl\.?)\s*:?\s*([^.;()]{3,200})", re.I)
# "dashboards in Looker or Tableau", "built with React and Next.js"
_NAMED_SEQ = re.compile(r"\b(?:in|with|using|via|on)\s+([A-Z][\w.+#-]*(?:\s*(?:,|/|\bor\b|\band\b)\s*[A-Z][\w.+#-]*)+)")


def _distinctive(term: str, named_tech: set[str]) -> bool:
    """Clearly a product name: a known technology, or capitals/symbols inside the
    word (AlphaFold, RFdiffusion, C++). Plain acronyms (ARR, CRR) do not count."""
    if re.fullmatch(r"[A-Z]{2,}s", term):   # plural acronym: PDFs, KPIs
        return False
    return term.lower() in named_tech or bool(find_tools(term, other_tech=True)) \
        or bool(re.search(r"[a-z][A-Z]|[A-Z]{2,}[a-z]|[+#]", term))


def _tool_like(term: str, known: set[str]) -> bool:
    """AlphaFold, dbt-core, C++, GPT-4: internal capitals, digits or symbols."""
    return term.lower() in known or bool(re.search(r"[a-z][A-Z]|[A-Z]{2,}|\d|[.+#]", term[1:] if len(term) > 1 else term))


def _proper(term: str, known: set[str]) -> bool:
    """Tool names are capitalised mid-sentence; generic topics ('benchmarks') are not."""
    return term[0].isupper() or _tool_like(term, known)


def _split_items(fragment: str) -> list[str]:
    fragment = re.sub(r"^\s*(e\.g\.?|eg\.|i\.e\.?|such as|like|including)\s*,?\s*", "", fragment, flags=re.I)
    fragment = re.sub(r"\bA/B[- ](tests?|testing)\b", "", fragment, flags=re.I)
    items = []
    for c in re.split(r",|/|;|\||\bor\b|\band\b|\betc\b", fragment):
        term = re.sub(r"^.*\b(?:like|such as)\s+", "", c).strip(" .:()-•*\"'")   # 'frameworks like X'
        if term:
            items.append(term)
    return items


def _extra_terms(line: str, known: set[str], named_tech: set[str] = frozenset()) -> list[str]:
    """Tool names from explicit lists, e.g. '(AlphaFold, RFdiffusion, Rosetta)'.

    A list only counts when at least half of its items (and 2+) look like names and
    at least one clearly is a product. Then its other capitalised items are taken too
    ('Rosetta' rides along with 'AlphaFold'). Lists of topics like '(Training,
    Evaluation)' have no clear product name and are ignored.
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
        if not any(_distinctive(t, named_tech) for t in items):
            continue
        for t in items:
            low = t.lower()
            if low in known or low in _GENERIC or re.search(r"\b(years?|experience|knowledge|ability|skills?)\b", low):
                continue
            if not all(w[0].isupper() or _tool_like(w, known) for w in t.split()) and not find_tools(t):
                continue   # 'GPU acceleration', 'orchestration': a topic, not a name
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
        # Named technologies (Python, Docker, ...) as opposed to concepts (RAG, statistics).
        self._named_tech = {a.lower() for s in self.skills.values() if not s.semantic for a in (*s.aliases, *s.cs_aliases)}

    def _tools_in(self, line: str, employers: str) -> list[str]:
        """Tool names outside the taxonomy: well-known ones, then unknown ones in lists."""
        in_taxonomy = self.alias.match(line, fuzzy=False)
        found = find_tools(line, other_tech=any(not self.skills[s].semantic or s in ("sql", "cloud") for s in in_taxonomy))
        for term in _extra_terms(line, self._known, self._named_tech):
            if not find_tools(term, other_tech=True) and not self.alias.match(term, fuzzy=False):
                found.append(term)
        return [t for t in dict.fromkeys(found) if not re.search(rf"\b{re.escape(t.lower())}\b", employers)]

    def parse(self, text: str, title: str = "") -> JobRequirements:
        req = JobRequirements(title=title)
        sections = split_sections(text)
        req.sections = [(h, lvl) for h, lvl, _ in sections]
        # Judge each clause by itself: in 'Deep Python; Slurm is a plus' only Slurm is optional.
        lines: list[tuple[str, str]] = [
            (part, line_level(part, lvl)) for _, lvl, lns in sections if lvl != "skip"
            for ln in lns for part in _CLAUSE.split(ln) if part.strip()
        ]
        lines = [(ln, lvl) for ln, lvl in lines if lvl != "skip"]

        # 'About Datadog': the employer's own name is not a tool the candidate must know
        employers = " | ".join(h for h, lvl, _ in sections if re.match(r"about\b", h, re.I)).lower()

        def record(skill_id: str, level: str, m: Match):
            if req.skills.get(skill_id) != "must":     # must wins over nice
                req.skills[skill_id] = level
                req.evidence[skill_id] = m

        for ln, lvl in lines:
            for sid, m in self.alias.match(ln).items():
                record(sid, lvl, m)
            for term in self._tools_in(ln, employers):
                if req.extra_terms.get(term) != "must":
                    req.extra_terms[term] = lvl
        for term in self._tools_in(title, employers):   # 'Senior Backend Engineer (Go)'
            req.extra_terms[term] = "must"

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
