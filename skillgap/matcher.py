"""Hybrid skill matcher.

Layer 1 (AliasMatcher): exact alias phrases, then fuzzy matching for typos.
    Fast, precise and fully explainable.
Layer 2 (SemanticMatcher): sentence embeddings compare resume sentences with
    skill descriptions, for skills described in other words. Only runs for
    skills layer 1 did not find, and only for skills marked semantic: true.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from rapidfuzz import fuzz

from .extract import chunk
from .taxonomy import Skill, load_ambiguous, load_skills

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_THRESHOLD = 0.5    # best F1 on real + synthetic dev resumes, see eval/README.md
FUZZY_MIN_LEN = 7         # shorter aliases are too easy to confuse ("rag" vs "rat")
FUZZY_CUTOFF = 90


@dataclass(frozen=True)
class Match:
    skill_id: str
    method: str  # alias, fuzzy, implied or semantic
    score: float
    term: str
    evidence: str


_SEP = r"[\s\-_./]?"
_LEFT = r"(?<![\w+#&])"
_RIGHT = r"(?![\w+#&])"

# Text that only looks like the language R: accounts receivable (A/R), R&D, SAP R/3, 'I.R.S.',
# 'Sanford R.', H&R Block, 'R esponsible' (a word broken by PDF extraction). And 'GitHub
# Copilot' is an AI assistant, not Git.
_LOOKALIKE = re.compile(r"\b[A-Z]/R\b|\bR/([A-Z]\b|\d)|\w-R\b|\bR-\d|\bR\s*&\s*[DR]\b|\bH\s*&\s*R\b|"
                        r"\b[A-Z]\.\s?R\b|\bR\.\s?[A-Z]\.|\b[A-Z][a-z]{2,},? R\.(?!\s*$)|\b[A-Z][a-z]{2,} R\.|"
                        r"\bR (?=e(?!nviron|xper|cosys|ssential|quivalent|specially)[a-z]{3,})|\bGitHub (?=Copilot)")


def hide_lookalikes(line: str) -> str:
    """Blank out the lookalikes, keeping the length so positions still fit."""
    return _LOOKALIKE.sub(lambda m: " " * len(m.group()), line)


def fits_context(alias: str, line: str) -> bool:
    """Is an ambiguous name ('R', 'CNN', 'helm') used as the skill in this line?"""
    needed, banned = load_ambiguous().get(alias, ("", ""))
    if banned and re.search(banned, line, re.I):
        return False
    return len(line.split()) <= 2 or bool(re.search(needed, line, re.I))


def alias_pattern(alias: str, case_sensitive: bool) -> re.Pattern:
    tokens = [t for t in re.split(r"[\s\-_]+", alias.strip()) if t]
    body = _SEP.join(re.escape(t) for t in tokens)
    return re.compile(_LEFT + body + _RIGHT, 0 if case_sensitive else re.IGNORECASE)


class AliasMatcher:
    def __init__(self, skills: dict[str, Skill] | None = None):
        self.skills = skills or load_skills()
        self._patterns: list[tuple[str, str, re.Pattern]] = []
        self._fuzzy: list[tuple[str, str]] = []
        self._known = {a.lower() for s in self.skills.values() for a in (*s.aliases, *s.cs_aliases)}
        for s in self.skills.values():
            for a in s.aliases:
                self._patterns.append((s.id, a, alias_pattern(a, False)))
                # One-word names only: in phrases a typo is usually another word
                # ('app development' is not 'api development').
                if len(a) >= FUZZY_MIN_LEN and " " not in a:
                    self._fuzzy.append((s.id, a.lower()))
            for a in s.cs_aliases:
                self._patterns.append((s.id, a, alias_pattern(a, True)))

    def match(self, text: str, fuzzy: bool = True) -> dict[str, Match]:
        found: dict[str, Match] = {}
        lines = chunk(text, min_words=1)
        for line in lines:
            hits = []   # (start, end, skill_id, alias)
            visible = hide_lookalikes(line)
            for skill_id, alias, pat in self._patterns:
                for m in pat.finditer(visible):
                    if fits_context(alias, visible):
                        hits.append((m.start(), m.end(), skill_id, alias))
            # Longest match wins: 'GitHub Actions' is CI/CD, not a mention of 'GitHub' (git)
            hits.sort(key=lambda h: h[0] - h[1])
            taken: list[tuple[int, int]] = []
            for start, end, skill_id, alias in hits:
                if any(start >= a and end <= b for a, b in taken):
                    continue
                taken.append((start, end))
                if skill_id not in found:
                    found[skill_id] = Match(skill_id, "alias", 1.0, alias, line)
        if fuzzy:
            for line in lines:
                words = re.findall(r"[\w+#./-]+", line.lower())
                for skill_id, alias in self._fuzzy:
                    if skill_id in found:
                        continue
                    for word in words:
                        if word in self._known or word[0] != alias[0]:   # another term, or another word
                            continue
                        if alias.startswith(word) or word.startswith(alias):
                            continue   # 'prompt' vs 'prompting': another word, not a typo
                        score = fuzz.ratio(alias, word)
                        if score >= FUZZY_CUTOFF:
                            found[skill_id] = Match(skill_id, "fuzzy", score / 100, alias, line)
                            break
        return found


def add_implied(found: dict[str, Match], skills: dict[str, Skill]) -> dict[str, Match]:
    """PyTorch proves Python, etc. Keeps the evidence of the skill that implied it."""
    queue = list(found.values())
    while queue:
        m = queue.pop()
        for implied in skills[m.skill_id].implies:
            if implied not in found:
                found[implied] = Match(implied, "implied", m.score, f"via {skills[m.skill_id].name}", m.evidence)
                queue.append(found[implied])
    return found


def is_keyword_list(sentence: str) -> bool:
    """'Skills: Python, SQL, Docker, ...' lines belong to layer 1; embeddings of
    keyword soup match almost everything a little."""
    parts = [p for p in re.split(r"[,|;•·]", sentence) if p.strip()]
    return len(parts) >= 4 and sum(len(p.split()) for p in parts) / len(parts) <= 3


def may_mean(skill: Skill, sentence: str) -> bool:
    """'Techniques for prompt resolution' sounds like prompt engineering to the
    model, but says nothing about AI. `needs` names the words that must be there."""
    return bool(re.search(skill.needs, sentence, re.I))


class SemanticMatcher:
    """Lazy-loads the embedding model on first use (~90 MB download once)."""

    def __init__(self, skills: dict[str, Skill] | None = None, model_name: str = DEFAULT_MODEL):
        self.skills = skills or load_skills()
        self.model_name = model_name
        self._model = None
        self._skill_ids: list[str] = []
        self._skill_emb = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
            usable = [s for s in self.skills.values() if s.semantic]
            # one row per phrasing; a skill's score is its best phrasing
            texts, owners = [], []
            for s in usable:
                for t in (f"{s.name}: {s.description}", *s.examples):
                    texts.append(t)
                    owners.append(s.id)
            self._owners = owners
            self._skill_ids = [s.id for s in usable]
            self._skill_emb = self._model.encode(texts, normalize_embeddings=True, convert_to_tensor=True)

    def scores(self, text: str, skip: Iterable[str] = ()) -> dict[str, Match]:
        """Best-scoring resume sentence for every semantic skill not in `skip`.

        Returns all candidates with their scores; the caller applies the threshold,
        so the same scores can be reused when tuning it.
        """
        self._load()
        sentences = [c for c in chunk(text, min_words=4) if not is_keyword_list(c)]
        if not sentences:
            return {}
        emb = self._model.encode(sentences, normalize_embeddings=True, convert_to_tensor=True)
        sim = emb @ self._skill_emb.T          # cosine similarity (vectors are normalised)
        for j, skill_id in enumerate(self._owners):
            for i, sentence in enumerate(sentences):
                if not may_mean(self.skills[skill_id], sentence):
                    sim[i, j] = -1
        best_score, best_idx = sim.max(dim=0)  # best sentence per phrasing
        skip = set(skip)
        out: dict[str, Match] = {}
        for j, skill_id in enumerate(self._owners):
            if skill_id in skip:
                continue
            score = float(best_score[j])
            if skill_id not in out or score > out[skill_id].score:
                out[skill_id] = Match(skill_id, "semantic", score, self.skills[skill_id].name,
                                      sentences[int(best_idx[j])])
        return out


class HybridMatcher:
    def __init__(self, threshold: float = DEFAULT_THRESHOLD, use_semantic: bool = True):
        self.skills = load_skills()
        self.threshold = threshold
        self.use_semantic = use_semantic
        self.alias = AliasMatcher(self.skills)
        self.semantic = SemanticMatcher(self.skills) if use_semantic else None

    def match(self, text: str) -> dict[str, Match]:
        found = add_implied(self.alias.match(text), self.skills)
        if self.semantic is not None:
            for skill_id, m in self.semantic.scores(text, skip=found).items():
                if m.score >= self.threshold:
                    found[skill_id] = m
            found = add_implied(found, self.skills)
        return found
