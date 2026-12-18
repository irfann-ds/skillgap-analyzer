# Skill-extraction evaluation

`dataset.yaml` holds 14 **synthetic** resumes with hand-labelled skills
(ids from `skillgap/data/skills.yaml`). Seven are `dev` (used to tune the
semantic threshold and the taxonomy), seven are `test` (held out: only used
to report the numbers below; no fixes were made from test errors).

```bash
.venv/bin/python -m eval.evaluate            # threshold sweep + comparison table
.venv/bin/python -m eval.evaluate --errors   # every false positive / negative
```

## Results (2026-12-18, all-MiniLM-L6-v2, threshold 0.425)

| Held-out test set (7 resumes, 52 skills) | Precision | Recall | F1 |
|---|---|---|---|
| Aliases only | 100.0% | 65.4% | 79.1% |
| Layer 1: aliases + fuzzy + implies | 100.0% | 75.0% | 85.7% |
| **Hybrid (layer 1 + semantic)** | 92.6% | 96.2% | **94.3%** |

## Caveats

- The resumes were written by the same person (an LLM) who wrote the taxonomy,
  so they are likely easier than real ones. Treat these numbers as an upper bound.
- 14 resumes is small: one error moves a score by ~1-2 points.
- Next step: add 20+ anonymised real resumes (never commit personal data) and
  re-run. Keep the dev/test split and only fix issues found on dev.
