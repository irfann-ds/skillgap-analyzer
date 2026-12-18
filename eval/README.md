# Evaluation

Two synthetic sets, plus **real job ads** and **real resumes**, split into `dev` (used for
tuning) and held-out parts (used to report numbers).

| Set | What it checks | Run |
|---|---|---|
| `dataset.yaml` (14 resumes) | which skills are found in a resume | `.venv/bin/python -m eval.evaluate [--errors]` |
| `jobs.yaml` (6 job ads) | which skills a job asks for, at what level, plus tool names outside the taxonomy | `.venv/bin/python -m eval.evaluate_jobs [--errors]` |
| `real_resumes.yaml` (10 real resumes) | the same as `dataset.yaml`, on real resumes | `.venv/bin/python -m eval.evaluate_real_resumes [--errors]` |
| `real_jobs.yaml` (24 real job ads) | the same, on ads from public job boards | `.venv/bin/python -m eval.evaluate_jobs --real [--errors]` |

## Real resumes (2026-12-19)

10 anonymised resumes from a CC0 collection (see `real_resumes.yaml`). "Before" is
commit a50112b.

| | Precision before | after | Recall before | after | F1 before | after |
|---|---|---|---|---|---|---|
| dev (5, tuned on) | 75.6% | 100.0% | 100.0% | 100.0% | 86.1% | 100.0% |
| **test (5, scored once after the changes)** | 72.5% | 90.3% | 96.7% | 93.3% | 82.9% | **91.8%** |

- The old semantic threshold (0.425, tuned on synthetic resumes) gave people skills
  they did not have. It is now 0.5. That costs a little recall on the synthetic set.
- On the real test resumes the semantic layer now adds nothing over names and typos.
  It still helps on synthetic resumes that describe skills without naming them.
- Known mistakes left alone: other meanings of short names ("AWS" = Action Word
  Script, "S3" = service no. 3), "Java Script", "test cases" not counted as testing.
- These resumes are mostly older IT and analyst ones, with little AI/LLM work.
- `private_resumes.yaml` (git-ignored) adds your own files to the report.

## Synthetic resumes (2026-12-19, all-MiniLM-L6-v2, threshold 0.5)

| Held-out test (7 resumes, 52 skills) | Precision | Recall | F1 |
|---|---|---|---|
| Aliases only | 100.0% | 61.5% | 76.2% |
| Layer 1: aliases + fuzzy + implies | 100.0% | 73.1% | 84.4% |
| **Hybrid (layer 1 + semantic)** | 100.0% | 86.5% | **92.8%** |

## Real job ads (2026-12-19)

24 ads from 21 companies (Greenhouse, Lever, Ashby and company career sites),
labelled by hand from the text before the parser saw them. "Before" is the parser
as of commit a50112b. The honest estimate is **fresh 2**: nothing was changed
because of it.

| 6 ads each | Skills F1 before | after | Tool names F1 before | after |
|---|---|---|---|---|
| dev (tuned on) | 93.8% | 97.0% | 66.7% | 100.0% |
| test (read while labelling) | 87.5% | 93.9% | 56.4% | 97.0% |
| fresh 1 (bugs found here were fixed) | 74.4% | 96.0% | 24.0% | 100.0% |
| **fresh 2 (never used for a change)** | 93.1% | **91.5%** | 57.9% | **96.8%** |

Fresh 2 after: skills precision 87.1%, recall 96.4%; must/nice level 88.9%.

- Biggest bug found: headings like "You should apply if" were taken for an
  application footer, so the whole requirements section was ignored.
- Known mistakes left alone on purpose: "familiarity with" always lowers a skill
  to nice-to-have, "A/B test design" counts as software testing, and semantic
  matches on vague lines ("uses AI tools").
- The ad text is not in the repo (it belongs to the companies). It is fetched into
  `eval/real_jobs_text/` (git-ignored); ads that went offline are skipped, so the
  numbers will drift over time.

## Synthetic job ads (2026-12-19, semantic threshold 0.55)

| Held-out test (3 job ads) | Precision | Recall | F1 |
|---|---|---|---|
| Taxonomy skills found | 100.0% | 87.0% | 93.0% |
| Must / nice level correct | | | 95.0% accuracy |
| Tool names outside the taxonomy | 100.0% | 100.0% | 100.0% |

Before the last round of fixes the test numbers were: skills F1 88.4%, tool
names F1 80.0%. Those fixes were made after looking at test errors (a general
fuzzy-matching bug, "prompt injection" read as "prompting", and two labelling
inconsistencies), so the numbers above are slightly optimistic.

## Caveats

- The resumes and synthetic job ads were written by the same author as the taxonomy (an
  LLM), so they are likely easier than real ones. Treat the numbers as an upper bound.
- The sets are small: one error moves a score by 1-4 points.
- Labels for the real ads and resumes were also made by that LLM, not checked by a person.
- Next: add more real resumes for AI and data roles, with permission (never commit
  personal data), keep the dev/test split, and only fix issues found on dev.
