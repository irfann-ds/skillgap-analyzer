# SkillGap Analyzer

See how well your resume fits a real job ad: which of the required skills it shows,
which are missing, and the exact sentence behind each result.

![The result: match score, missing skills and matched skills with evidence](docs/result.jpg)

## What it does

1. **Add a job ad.** Paste the text, or give a link. Links work with most company career
   pages (Greenhouse, Lever, Ashby and similar). LinkedIn and Indeed need a login, so
   paste the text for those.
2. **Check the skills it read.** You can change a skill between must-have and
   nice-to-have, leave one out, or add one that was missed.
3. **Upload your resume** (PDF or DOCX).
4. **Get the result:** a match score, matched and missing skills, and the sentence from
   the resume or job ad that each one is based on.

![The table of skills read from the job ad](docs/job-skills.jpg)

To see it without your own files, choose **Try an example**: it uses a made-up job ad
and resume.

## Privacy

Your resume is processed on the computer that runs the app: your own if you run it
yourself, or the hosting server if you use an online version. The app does not save it
and does not send it to any other service. If you use a job link, the app downloads that
page. Greenhouse jobs are read from Greenhouse's public API.

## How it works

| Step | Approach |
|---|---|
| Read the job ad | Structured job data on the page if there is any, otherwise the main text |
| Find what is required | Headings and wording decide must-have, nice-to-have or ignored (benefits, company info) |
| Match skills by name | Aliases (*sklearn* = scikit-learn), typos in single names, and skills that imply others (PyTorch → Python) |
| Match skills by meaning | A small language model (`all-MiniLM-L6-v2`, runs locally) for skills that are described but not named |
| Score | Share of required skills found, with must-haves counting double |

The app knows 40 skills, focused on AI, data and backend work
([skills.yaml](skillgap/data/skills.yaml)), and over 100 common tools
([tools.yaml](skillgap/data/tools.yaml)). Other tools are picked up when a job ad lists them.

## Run it

Needs Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The language model (about 90 MB) is downloaded the first time you run an analysis.

## How accurate is it?

**Large check.** I ran the app on 2,132 public resumes and 27,231 job ads from 252
companies. It never crashed. Part of the documents were used to find and fix mistakes. The
rest were opened only after the code was frozen, to compare the old and new versions:

| Of the skills the app shows, how many are right? | Before | After |
|---|---|---|
| 1,132 unseen resumes from all kinds of jobs (all skills checked: 319 before, 265 after) | 69% | 83% |
| Unseen job ads, skills matched by name (150 checked) | | 92% |
| Unseen job ads, skills matched by meaning (120 checked) | | 86% |
| Unseen job ads, other tool names (150 checked) | | 85% |

In an earlier round on 139 resumes, mostly from IT and business, 93% were right.

**Small labelled sets.** These also count the skills the app misses (F1 combines both):

| | F1 |
|---|---|
| Skills in real resumes (5 resumes) | 93.3% |
| Skills in real job ads (6 ads) | 94.7% |
| Other tool names in real job ads (6 ads) | 96.8% |

The answers were judged by an AI assistant, not checked by a second person, and few of the
resumes are from data or AI roles. Method, all results and known mistakes: [eval/README.md](eval/README.md).

## Known limits

- It checks whether a skill is mentioned, not how good you are at it.
- Short names can be misread when they have another meaning.
- "Familiarity with ..." is always treated as nice-to-have.
- Scanned PDFs do not work, because they contain no text.
- It is built for English. German resumes work partly; German job ads are untested.

## Project layout

```
app.py             the Streamlit page
skillgap/          reading files and job ads, matching, scoring
  data/            skills and tools the app knows
docs/              screenshots
samples/           the made-up job ad and resume for the example
eval/              labelled test data and accuracy scripts
tests/             automated tests
```

Run the tests with `python -m pytest`, and the accuracy checks with
`python -m eval.evaluate_jobs --real` and `python -m eval.evaluate_real_resumes`.
