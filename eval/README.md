# Evaluation

Two synthetic sets, plus **real job ads** and **real resumes**, split into `dev` (used for
tuning) and held-out parts (used to report numbers).

| Set | What it checks | Run |
|---|---|---|
| `dataset.yaml` (14 resumes) | which skills are found in a resume | `.venv/bin/python -m eval.evaluate [--errors]` |
| `jobs.yaml` (6 job ads) | which skills a job asks for, at what level, plus tool names outside the taxonomy | `.venv/bin/python -m eval.evaluate_jobs [--errors]` |
| `real_resumes.yaml` (10 real resumes) | the same as `dataset.yaml`, on real resumes | `.venv/bin/python -m eval.evaluate_real_resumes [--errors]` |
| `real_jobs.yaml` (24 real job ads) | the same, on ads from public job boards | `.venv/bin/python -m eval.evaluate_jobs --real [--errors]` |

## Larger check (2026-12-19)

The labelled sets are small, so the app was also run on many more documents, and the skills
it showed were judged from the sentence behind each one. This measures precision only: it
does not count missed skills. Unclear cases are left out of the percentages.

**Round 1, to find problems:** 200 resumes from the CC0 collection `opensporks/resumes`
(100 IT, 100 other) and 220 job ads from 51 companies. No crashes. Of the 224 skills found
in resumes, 154 were right, 48 wrong and 22 unclear (76%). The main causes, now fixed:

- Typo matching on phrases ("voice mail systems" read as "ML systems"). It now only covers
  single names that start with the same letter.
- Lookalikes: MCP (Microsoft Certified Professional), TS/SCI, "I.R.S.", SAP R/3.
- Matches by meaning with nothing about the skill in the sentence ("techniques for prompt
  resolution"). Most skills now need a relevant word (`needs` in `skills.yaml`).
- Closed jobs and job lists read as ads, a skipped "What we're looking for" section, and
  the employer's own name or its customers listed as tools.

**Round 2, to measure:** 139 unused resumes and 117 ads from 61 other companies, with the
code frozen first.

| | Right | Wrong | Unclear | Precision |
|---|---|---|---|---|
| Resumes, old version | 123 | 26 | 11 | 83% |
| **Resumes, new version** | 120 | 9 | 5 | **93%** |
| Ads, by name (random 100 of 525) | 91 | 9 | | 91% |
| Ads, by meaning (all 28) | 20 | 5 | 3 | 80% |
| Ads, other tool names (random 100 of 516) | 84 | 16 | | 84% |

- The fixes cost the new version about three correct skills in resumes ("AB Testing", for example).
- Round 2 showed a few more job-ad bugs (very short pages, customer names, "GitHub Copilot"
  counted as Git). They were fixed afterwards, so the ad numbers are from before those fixes.
- Known mistake left alone: company descriptions inside the requirements.
- Both resume sets are mostly older IT, engineering and business resumes.

**Round 3, at scale:** 2,132 resumes from the same collection (all kinds of jobs) and
27,231 ads from 252 companies. 1,000 resumes and 23,628 ads were used to find problems; the
other 1,132 resumes and 3,603 ads (other companies) were opened only after the code was
frozen. No crashes. Main causes of mistakes, now fixed:

- Short names with another meaning: "A/R" read as R, AWS (welding society), GCP (clinical
  practice), CNN (the news), "dalle" (Italian) as DALL-E. The `ambiguous` list in
  `skills.yaml` says which words a line must have, or must not have.
- "Statistics" meaning plain figures ("monthly sales statistics").
- The employer's own product, departments, conferences and "follow us on LinkedIn" listed
  as skills or tools.
- Links to Greenhouse jobs on company sites. These are now read from Greenhouse's public
  API: of 399 links, 384 could be read instead of 364.

| Unseen documents | Checked | Right | Precision |
|---|---|---|---|
| Resumes, old version | all 319 | 219 | 69% |
| **Resumes, new version** | all 265 | 220 | **83%** |
| Ads, by name | random 150 of 6,749 | 138 | 92% |
| Ads, by meaning | random 120 of 267 | 103 | 86% |
| Ads, other tool names | random 150 of 8,093 | 127 | 85% |

- These resumes are from all kinds of jobs, so they are harder than round 2 (mostly IT),
  where the score was 93%. 8 of 10 have no skill from the list at all.
- Some mistakes seen here were fixed afterwards. The table is from before those fixes, and
  these documents no longer count as unseen.
- Known mistakes left alone: "statistics" in some other everyday uses, names like
  "Sobayo, R.", "Multi-Modal Project Management System", company descriptions inside the
  requirements, and "fine-tuning" without any AI word.

## Real resumes (2026-12-19)

The tables below were measured before the larger check. Scores after it: test resumes 93.3%
(precision 93.3%, recall 93.3%), fresh 2 ads 94.7% for skills and 96.8% for tool names,
synthetic resumes 88.2%, synthetic ads 90.5%. The stricter matching lowers recall on the
synthetic sets, which describe many skills without naming them.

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
