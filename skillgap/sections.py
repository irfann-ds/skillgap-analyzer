"""Split a job ad into sections and decide which parts are requirements.

Levels: must, nice, or skip (company info, benefits, legal text).
"""

from __future__ import annotations

import re
from typing import Callable

_SKIP = re.compile(
    r"\b(benefits?|perks|what['’]s in it for you|what we offer|we offer|our offer|compensation|salary|pay range|logistics|"
    r"equal (employment )?opportunity|equal (employment )?opportunities|eeo|"
    r"diversity|accommodation|how to apply|application process|"
    r"why (join|us|work)|why (you|you.ll|you should)\b.*\b(join|love|work)|"
    r"interview|hiring process|salary ranges?|how we'?re different|our (values|culture|mission|story)|life at|"
    r"privacy|visa|location|working hours|wir bieten|deine vorteile|über uns|apply|job alert|"
    r"come work with us|join us|^join|share this job)\b", re.I)
_LINE_SKIP = re.compile(
    r"\b(salary|compensation|on target earnings|equity|401\(?k\)?|paid time off|parental leave|"
    r"equal opportunity|regardless of|background check|visa sponsorship|recruiters? (will )?only|"
    r"% discount|required field|cookie|apply even if|every single qualification)", re.I)
_ABOUT_COMPANY = re.compile(
    r"^(about|who we are|company|über)\b(?!.*\b(role|position|job|you|team you|opportunity)\b)", re.I)
_NICE = re.compile(
    r"\b(nice[- ]to[- ]haves?|preferred|bonus|bonus points|plus|desirable|ideally|extra credit|"
    r"would be great|good to have|not required|optional|strong candidates may also|"
    r"wünschenswert|von vorteil|pluspunkt)\b", re.I)
# Checked before _SKIP: 'You should apply if' opens the requirements, 'How to apply' does not.
_MUST_FIRST = re.compile(r"\b(you should apply|apply if|(great|good|right) (fit|match)|you.ll be great)\b", re.I)
_MUST = re.compile(
    r"\b(requirements?|required|qualifications?|must[- ]haves?|you have|you bring|what you bring|"
    r"who you are|(what|who) we[’']re looking for|about you|your profile|skills|experience|good fit|responsibilit(y|ies)|"
    r"what you('| wi)ll do|"
    r"the role|your role|tasks|you will|key duties|anforderungen|dein profil|ihr profil|aufgaben)\b", re.I)
_LINE_NICE = re.compile(
    r"\b(nice[- ]to[- ]have|is a (big )?plus|are a (big )?plus|a plus\b|bonus|preferred|ideally|"
    r"desirable|would be (great|nice|helpful)|not required|optional|familiarity with|exposure to|"
    r"von vorteil|wünschenswert)", re.I)
_LINE_MUST = re.compile(
    r"\b(required|must have|must be|essential|mandatory|proven|"
    r"strong (experience|knowledge|proficiency))\b", re.I)

# Pictographs that open a heading ('🚀 What you bring'); arrows and coloured shapes are bullets.
_EMOJI = re.compile("^[\U0001F300-\U0001F448\U0001F44A-\U0001F533\U0001F540-\U0001FAFF\uFE0F\u200D\\s]+")

_CLAUSE = re.compile(r";\s+|(?<=[\w)+#]\.)(?<!e\.g\.)(?<!i\.e\.)(?<!incl\.)\s+(?=[A-Z])")


def _is_heading(line: str) -> bool:
    s = _EMOJI.sub("", line.strip())
    if not s or s[0] in "-•*–" or len(s) > 70:
        return False
    if s.endswith(":") and len(s.split()) <= 10:
        return True
    words = s.split()
    return len(words) <= 10 and not s.endswith((".", ",", ";")) and s[0].isupper() and not re.search(r"\d{2,}", s)


def classify_heading(heading: str) -> str:
    h = _EMOJI.sub("", heading.strip()).rstrip(":")
    if _NICE.search(h):
        return "nice"
    if _MUST_FIRST.search(h):
        return "must"
    if _SKIP.search(h) or _ABOUT_COMPANY.search(h):
        return "skip"
    if _MUST.search(h):
        return "must"
    return "unknown"


def split_sections(text: str, names_skill: Callable[[str], bool]) -> list[tuple[str, str, list[str]]]:
    """Return (heading, level, lines) per section.

    An unknown heading keeps the level of the section before it. Text copied from a web page
    often loses its bullets, and then short items look like headings. So a line that names a
    skill is an item, and without any bullets an unknown line is one too. The first line is
    left out: it is usually the job title.
    """
    has_bullets = bool(re.search(r"^\s*[-•*–]", text, re.M))
    sections: list[tuple[str, str, list[str]]] = [("(intro)", "must", [])]
    for i, raw in enumerate(text.strip().splitlines()):
        line = raw.strip()
        if not line:
            continue
        level = classify_heading(line) if _is_heading(line) else None
        if i > 0 and level not in (None, "skip") and not line.endswith(":"):
            if names_skill(line) or (level == "unknown" and not has_bullets):
                level = None
        if level:
            if level == "unknown":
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


def split_clauses(line: str) -> list[str]:
    """In 'Deep Python; Slurm is a plus' only Slurm is optional, so judge them apart."""
    return [part for part in _CLAUSE.split(line) if part.strip()]
