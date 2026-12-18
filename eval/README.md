# Evaluation

Two labelled sets, both **synthetic** and split into `dev` (used for tuning)
and `test` (held out, used to report numbers).

| Set | What it checks | Run |
|---|---|---|
| `dataset.yaml` (14 resumes) | which skills are found in a resume | `.venv/bin/python -m eval.evaluate [--errors]` |
| `jobs.yaml` (6 job ads) | which skills a job asks for, at what level, plus tool names outside the taxonomy | `.venv/bin/python -m eval.evaluate_jobs [--errors]` |

## Resume skills (2026-12-18, all-MiniLM-L6-v2, threshold 0.425)

| Held-out test (7 resumes, 52 skills) | Precision | Recall | F1 |
|---|---|---|---|
| Aliases only | 100.0% | 61.5% | 76.2% |
| Layer 1: aliases + fuzzy + implies | 100.0% | 73.1% | 84.4% |
| **Hybrid (layer 1 + semantic)** | 92.6% | 96.2% | **94.3%** |

## Job-description requirements (2026-12-18, semantic threshold 0.55)

| Held-out test (3 job ads) | Precision | Recall | F1 |
|---|---|---|---|
| Taxonomy skills found | 100.0% | 82.6% | 90.5% |
| Must / nice level correct | | | 94.7% accuracy |
| Tool names outside the taxonomy | 100.0% | 88.9% | 94.1% |

Before the last round of fixes the test numbers were: skills F1 88.4%, tool
names F1 80.0%. Those fixes were made after looking at test errors (a general
fuzzy-matching bug, "prompt injection" read as "prompting", and two labelling
inconsistencies), so the numbers above are slightly optimistic.

## Caveats

- All resumes and job ads were written by the same author as the taxonomy (an
  LLM), so they are likely easier than real ones. Treat the numbers as an upper bound.
- The sets are small: one error moves a score by 1-4 points.
- Next: add 20+ anonymised real resumes and 10+ real job ads (never commit
  personal data), keep the dev/test split, and only fix issues found on dev.
