"""Measure requirement extraction from job descriptions on eval/jobs.yaml.

    python -m eval.evaluate_jobs            # threshold sweep on dev, report on test
    python -m eval.evaluate_jobs --errors   # list every mistake at the chosen threshold
    python -m eval.evaluate_jobs --real     # real ads (eval/real_jobs.yaml) at the app's threshold

Reports, micro-averaged:
  skills  - precision/recall/F1 of the taxonomy skills found (level ignored)
  level   - of the correctly found skills, how many got the right must/nice level
  extra   - precision/recall of tool names outside the taxonomy
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from eval.evaluate import Score
from skillgap.jobfetch import JobFetchError, fetch_job
from skillgap.jobparse import JD_SEMANTIC_THRESHOLD, JobParser
from skillgap.matcher import SemanticMatcher
from skillgap.taxonomy import load_skills

DATASET = Path(__file__).parent / "jobs.yaml"
REAL = Path(__file__).parent / "real_jobs.yaml"
REAL_TEXT = Path(__file__).parent / "real_jobs_text"
THRESHOLDS = [round(0.40 + 0.025 * i, 3) for i in range(11)]  # 0.40 .. 0.65


def add_real_text(jobs: list[dict]) -> list[dict]:
    """Fill in the ad text from the local cache, or fetch it. Skips ads that went offline."""
    REAL_TEXT.mkdir(exist_ok=True)
    kept = []
    for j in jobs:
        f = REAL_TEXT / f"{j['id']}.txt"
        if not f.exists():
            try:
                f.write_text(fetch_job(j["url"]).text, encoding="utf-8")
            except JobFetchError as e:
                print(f"Skipped {j['id']}: {e}")
                continue
        j["text"] = f.read_text(encoding="utf-8")
        kept.append(j)
    return kept


def load(path: Path = DATASET) -> list[dict]:
    jobs = yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"]
    skills = load_skills()
    for j in jobs:
        bad = (set(j["must"]) | set(j["nice"])) - set(skills)
        if bad:
            raise ValueError(f"{j['id']} has labels not in the taxonomy: {bad}")
        if set(j["must"]) & set(j["nice"]):
            raise ValueError(f"{j['id']} labels a skill as both must and nice")
    return jobs


def split_found(j, r):
    """Predicted skills and extra terms, without the ones labelled debatable."""
    maybe = {m.lower() for m in j.get("maybe", [])}
    return ({s: lvl for s, lvl in r.skills.items() if s not in maybe},
            {t for t in r.extra_terms if t.lower() not in maybe})


def evaluate(jobs, results):
    skills, extra = Score(), Score()
    level_ok = level_n = 0
    for j in jobs:
        r = results[j["id"]]
        gold = {s: "must" for s in j["must"]} | {s: "nice" for s in j["nice"]}
        pred, extra_found = split_found(j, r)
        skills.tp += len(gold.keys() & pred.keys())
        skills.fp += len(pred.keys() - gold.keys())
        skills.fn += len(gold.keys() - pred.keys())
        for s in gold.keys() & pred.keys():
            level_n += 1
            level_ok += gold[s] == pred[s]
        g_extra = {t.lower() for t in j["extra"]}
        p_extra = {t.lower() for t in extra_found}
        extra.tp += len(g_extra & p_extra)
        extra.fp += len(p_extra - g_extra)
        extra.fn += len(g_extra - p_extra)
    return skills, (level_ok / level_n if level_n else 1.0), extra


def report(jobs, final, errors: bool) -> None:
    for name, which in (("DEV", "dev"), ("TEST (held out)", "test"), 
                        ("FRESH 1 (unseen until its bugs were fixed)", "fresh1"),
                        ("FRESH 2 (never used for any change)", "fresh2")):
        split = [j for j in jobs if j["split"] == which]
        if not split:
            continue
        s, lvl, ex = evaluate(split, final)
        print(f"{name} [{len(split)} jobs]")
        print("  " + s.row("skills"))
        print(f"  {'must/nice level accuracy':<34} {lvl:5.1%}")
        print("  " + ex.row("extra tool names"))
        print()

    if errors:
        for j in jobs:
            r = final[j["id"]]
            gold = {s: "must" for s in j["must"]} | {s: "nice" for s in j["nice"]}
            found, extra_found = split_found(j, r)
            lines = []
            for s in sorted(found.keys() - gold.keys()):
                m = r.evidence[s]
                lines.append(f"  FP {s:<18} {r.skills[s]} via {m.method} {m.score:.2f} <- {m.evidence[:80]}")
            for s in sorted(gold.keys() - found.keys()):
                lines.append(f"  FN {s:<18} ({gold[s]})")
            for s in sorted(gold.keys() & found.keys()):
                if gold[s] != r.skills[s]:
                    lines.append(f"  LEVEL {s:<15} got {r.skills[s]}, want {gold[s]} <- {r.evidence[s].evidence[:70]}")
            g_extra = {t.lower() for t in j["extra"]}
            for t in sorted(extra_found):
                if t.lower() not in g_extra:
                    lines.append(f"  EXTRA-FP {t}")
            for t in j["extra"]:
                if t.lower() not in {x.lower() for x in r.extra_terms}:
                    lines.append(f"  EXTRA-FN {t}")
            if lines:
                print(f"--- {j['id']} ({j['split']})")
                print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--errors", action="store_true")
    ap.add_argument("--real", action="store_true")
    args = ap.parse_args()

    if args.real:
        jobs = add_real_text(load(REAL))
        parser = JobParser(semantic=SemanticMatcher())
        print(f"Real job ads, threshold {JD_SEMANTIC_THRESHOLD}\n")
        report(jobs, {j["id"]: parser.parse(j["text"], title=j["title"]) for j in jobs}, args.errors)
        return

    jobs = load()
    dev = [j for j in jobs if j["split"] == "dev"]
    test = [j for j in jobs if j["split"] == "test"]
    semantic = SemanticMatcher()

    print("Alias layer only (no semantic):")
    p0 = JobParser(semantic=None)
    res0 = {j["id"]: p0.parse(j["text"]) for j in jobs}
    for name, split in (("dev", dev), ("test", test)):
        s, lvl, ex = evaluate(split, res0)
        print(f"  {name:<5}" + s.row("skills") + f"  level acc={lvl:5.1%}")

    print("\nThreshold sweep on DEV (alias + semantic):")
    best_t, best_f1 = None, -1.0
    for t in THRESHOLDS:
        p = JobParser(semantic=semantic, threshold=t)
        res = {j["id"]: p.parse(j["text"]) for j in dev}
        s, lvl, _ = evaluate(dev, res)
        print("  " + s.row(f"t={t:.3f}") + f"  level acc={lvl:5.1%}")
        if s.f1 > best_f1 + 1e-9:
            best_t, best_f1 = t, s.f1
    print(f"\nBest dev threshold: {best_t}. Reported at the app's {JD_SEMANTIC_THRESHOLD}.\n")

    parser = JobParser(semantic=semantic)
    final = {j["id"]: parser.parse(j["text"]) for j in jobs}
    report(jobs, final, args.errors)


if __name__ == "__main__":
    main()
