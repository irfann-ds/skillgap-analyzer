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
from .taxonomy import Skill, load_skills

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_THRESHOLD = 0.5    # best F1 on real + synthetic dev resumes, see eval/README.md
FUZZY_MIN_LEN = 7         # shorter aliases are too easy to confuse ("rag" vs "rat")
FUZZY_CUTOFF = 90


@dataclass(frozen=True)
class Match:
    skill_id: str
    method: str       # "alias" | "fuzzy" | "implied" | "semantic"
    score: float      # 1.0 for alias, 0-1 for fuzzy/semantic
    term: str         # the alias that matched, or the skill name for semantic
    evidence: str     # the resume sentence it came from


# ---------------------------------------------------------------- layer 1
_SEP = r"[\s\-_./]?"
_LEFT = r"(?<![\w+#&])"
_RIGHT = r"(?![\w+#&])"


def _alias_pattern(alias: str, case_sensitive: bool) -> re.Pattern:
    tokens = [t for t in re.split(r"[\s\-_]+", alias.strip()) if t]
    body = _SEP.join(re.escape(t) for t in tokens)
    return re.compile(_LEFT + body + _RIGHT, 0 if case_sensitive else re.IGNORECASE)


class AliasMatcher:
    def __init__(self, skills: dict[str, Skill] | None = None):
        self.skills = skills or load_skills()
        self._patterns: list[tuple[str, str, re.Pattern]] = []
        self._fuzzy: list[tuple[str, str, int]] = []
        self._known = {a.lower() for s in self.skills.values() for a in (*s.aliases, *s.cs_aliases)}
        for s in self.skills.values():
            for a in s.aliases:
                self._patterns.append((s.id, a, _alias_pattern(a, False)))
                if len(a) >= FUZZY_MIN_LEN and len(a.split()[0]) > 1:   # 'r programming' is too close to 'programming'
                    self._fuzzy.append((s.id, a.lower(), len(a.split())))
            for a in s.cs_aliases:
                self._patterns.append((s.id, a, _alias_pattern(a, True)))

    def match(self, text: str, fuzzy: bool = True) -> dict[str, Match]:
        found: dict[str, Match] = {}
        lines = chunk(text, min_words=1)
        for line in lines:
            hits = []   # (start, end, skill_id, alias)
            for skill_id, alias, pat in self._patterns:
                for m in pat.finditer(line):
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
                for skill_id, alias, n in self._fuzzy:
                    if skill_id in found:
                        continue
                    for i in range(len(words) - n + 1):
                        gram = " ".join(words[i:i + n])
                        if gram in self._known:   # a real term for another skill, not a typo
                            continue
                        if alias.startswith(gram) or gram.startswith(alias) or alias.endswith(gram):
                            continue   # 'prompt' vs 'prompting', 'studio' vs 'rstudio': another word, not a typo
                        score = fuzz.ratio(alias, gram)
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


def _is_keyword_list(sentence: str) -> bool:
    """'Skills: Python, SQL, Docker, ...' lines belong to layer 1; embeddings of
    keyword soup match almost everything a little."""
    parts = [p for p in re.split(r"[,|;•·]", sentence) if p.strip()]
    return len(parts) >= 4 and sum(len(p.split()) for p in parts) / len(parts) <= 3


# ---------------------------------------------------------------- layer 2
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
        sentences = [c for c in chunk(text, min_words=4) if not _is_keyword_list(c)]
        if not sentences:
            return {}
        emb = self._model.encode(sentences, normalize_embeddings=True, convert_to_tensor=True)
        sim = emb @ self._skill_emb.T          # cosine similarity (vectors are normalised)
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


# ---------------------------------------------------------------- hybrid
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
