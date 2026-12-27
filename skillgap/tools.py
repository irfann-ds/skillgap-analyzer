"""Find tool names that are not part of the skill taxonomy.

`find_tools` knows the names in tools.yaml. `find_listed_tools` picks up unknown
ones from lists such as "(AlphaFold, RFdiffusion, Rosetta)".
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import yaml

from .matcher import alias_pattern, is_keyword_list
from .taxonomy import Skill

PATH = Path(__file__).parent / "data" / "tools.yaml"
CATEGORY = "tool"
# 'Go' and 'Golang', 'Spark' and 'Apache Spark' are one tool; the short name is shown.
_SAME = {"Golang": "Go", "Apache Spark": "Spark", "Ruby on Rails": "Rails", "GitHub Copilot": "Copilot"}

_LIST = re.compile(r"\(([^()]{3,200})\)|\b(?:e\.g\.?|eg\.|such as|like|including|incl\.?)\s*:?\s*([^.;()]{3,200})", re.I)
# "dashboards in Looker or Tableau", "built with React and Next.js"
_NAMED_SEQ = re.compile(r"\b(?:in|with|using|via|on)\s+([A-Z][\w.+#-]*(?:\s*(?:,|/|\bor\b|\band\b)\s*[A-Z][\w.+#-]*)+)")

_GENERIC = {
    "rest", "devops", "sre", "ai", "ml", "ui", "ux", "api", "apis", "saas",
    "experience", "knowledge", "skills", "ability", "understanding", "communication", "english",
    "german", "teamwork", "problem solving", "degree", "bachelor", "master", "phd", "years",
    "etc", "others", "similar", "equivalent", "and more", "the like", "frameworks", "tools",
    "languages", "databases", "platforms", "libraries", "other", "related field", "computer science",
    "mathematics", "physics", "engineering", "written", "verbal", "spoken",
    # already covered by the CI/CD skill, or pieces of 'TCP/IP', 'Pub/Sub', 'BS/MS'
    "ci", "cd", "ip", "sub", "ms", "bs",
    # departments and fields
    "product", "design", "marketing", "sales", "security", "finance", "legal", "data", "cloud", "software",
    "it", "infrastructure", "networking", "testing", "build", "partners", "support", "operations", "hr",
    "people", "customer success", "account management", "revops", "devrel", "infosec", "secops", "devsecops",
    "data engineering", "software engineer", "software engineering", "iaas", "paas", "erp", "crm", "iot",
    # companies, not their products
    "google", "microsoft", "meta", "amazon", "nvidia", "anthropic",
    # research conferences
    "neurips", "icml", "iclr", "cvpr", "iccv", "eccv", "corl", "icra", "iros", "rss", "acl", "emnlp", "naacl",
    "sigir", "kdd", "aaai", "jmlr", "tmlr", "recsys", "pldi", "popl", "icse", "www",
    # 'follow us on LinkedIn and X', regions, and other words that are not tools
    "linkedin", "x", "apac", "emea", "latam", "pub", "production", "manufacturing", "configure",
    "computer engineering", "electrical engineering",
}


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
    tools, ambiguous = load_tools()
    clear = [(_SAME.get(name, name), alias_pattern(a, False)) for name, al in tools.items() for a in al]
    unsure = [(name, re.compile(rf"(?<![\w+#&.-]){name}(?![\w+#&-])")) for name in sorted(ambiguous)]
    return clear, unsure


def find_tools(line: str, other_tech: bool = False) -> list[str]:
    """Tools named in a line. `other_tech`: the line also names a taxonomy technology."""
    clear, unsure = _patterns()
    hits = []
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


def _distinctive(term: str, named_tech: set[str]) -> bool:
    """Clearly a product name: a known technology, or capitals/symbols inside the
    word (AlphaFold, RFdiffusion, C++). Plain acronyms (ARR, CRR) do not count."""
    if re.fullmatch(r"[A-Z]{2,}s", term):   # plural acronym: PDFs, KPIs
        return False
    return term.lower() in named_tech or bool(find_tools(term, other_tech=True)) \
        or bool(re.search(r"[a-z][A-Z]|[A-Z]{2,}[a-z]|[+#]", term))


def _tool_like(term: str, known: set[str]) -> bool:
    """AlphaFold, dbt-core, C++, GPT-4: internal capitals, digits or symbols."""
    inner = term[1:] if len(term) > 1 else term
    return term.lower() in known or bool(re.search(r"[a-z][A-Z]|[A-Z]{2,}|\d|[.+#]", inner))


def _proper(term: str, known: set[str]) -> bool:
    """Tool names are capitalised mid-sentence; generic topics ('benchmarks') are not."""
    return term[0].isupper() or _tool_like(term, known)


def _split_items(fragment: str) -> list[str]:
    fragment = re.sub(r"^\s*(e\.g\.?|eg\.|i\.e\.?|such as|like|including)\s*,?\s*", "", fragment, flags=re.I)
    fragment = re.sub(r"\bA/B[- ](tests?|testing)\b", "", fragment, flags=re.I)
    items = []
    for c in re.split(r",|/|;|\||\bor\b|\band\b|\betc\b", fragment):
        term = re.sub(r"^.*\b(?:like|such as)\s+", "", c).lstrip(" :()-•*\"'").rstrip(" .:()-•*\"'")   # 'frameworks like X'
        if term:
            items.append(term)
    return items


def find_listed_tools(line: str, known: set[str], named_tech: set[str] = frozenset()) -> list[str]:
    """Tool names from explicit lists, e.g. '(AlphaFold, RFdiffusion, Rosetta)'.

    A list only counts when at least half of its items (and 2+) look like names and
    at least one clearly is a product. Then its other capitalised items are taken too
    ('Rosetta' rides along with 'AlphaFold'). Lists of topics like '(Training,
    Evaluation)' have no clear product name and are ignored.
    """
    lists = [m.group(1) or m.group(2) for m in _LIST.finditer(line)]
    lists += [m.group(1) for m in _NAMED_SEQ.finditer(line)]
    if is_keyword_list(line):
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
            if low in known or low in _GENERIC or re.fullmatch(r"[A-Z]{2,}s", t):
                continue
            if re.search(r"\b(years?|experience|knowledge|ability|skills?)\b", low):
                continue
            if not all(w[0].isupper() or _tool_like(w, known) for w in t.split()) and not find_tools(t):
                continue   # 'GPU acceleration', 'orchestration': a topic, not a name
            out.append(t)
    return out
