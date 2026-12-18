"""Measure requirement extraction from job descriptions on eval/jobs.yaml.

    python -m eval.evaluate_jobs            # threshold sweep on dev, report on test
    python -m eval.evaluate_jobs --errors   # list every mistake at the chosen threshold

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
from skillgap.jobparse import JobParser
from skillgap.matcher import SemanticMatcher
from skillgap.taxonomy import load_skills

DATASET = Path(__file__).parent / "jobs.yaml"
THRESHOLDS = [round(0.40 + 0.025 * i, 3) for i in range(11)]  # 0.40 .. 0.65


def load() -> list[dict]:
    jobs = yaml.safe_load(DATASET.read_text(encoding="utf-8"))["jobs"]
    skills = load_skills()
    for j in jobs:
        bad = (set(j["must"]) | set(j["nice"])) - set(skills)
        if bad:
            raise ValueError(f"{j['id']} has labels not in the taxonomy: {bad}")
        if set(j["must"]) & set(j["nice"]):
            raise ValueError(f"{j['id']} labels a skill as both must and nice")
    return jobs


def evaluate(jobs, results):
    skills, extra = Score(), Score()
    level_ok = level_n = 0
    for j in jobs:
        r = results[j["id"]]
        gold = {s: "must" for s in j["must"]} | {s: "nice" for s in j["nice"]}
        pred = r.skills
        skills.tp += len(gold.keys() & pred.keys())
        skills.fp += len(pred.keys() - gold.keys())
        skills.fn += len(gold.keys() - pred.keys())
        for s in gold.keys() & pred.keys():
            level_n += 1
            level_ok += gold[s] == pred[s]
        g_extra = {t.lower() for t in j["extra"]}
        p_extra = {t.lower() for t in r.extra_terms}
        extra.tp += len(g_extra & p_extra)
        extra.fp += len(p_extra - g_extra)
        extra.fn += len(g_extra - p_extra)
    return skills, (level_ok / level_n if level_n else 1.0), extra


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--errors", action="store_true")
    args = ap.parse_args()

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
    print(f"\nBest dev threshold: {best_t}\n")

    parser = JobParser(semantic=semantic, threshold=best_t)
    final = {j["id"]: parser.parse(j["text"]) for j in jobs}
    for name, split in (("DEV", dev), ("TEST (held out)", test)):
        s, lvl, ex = evaluate(split, final)
        print(f"{name} [{len(split)} jobs]")
        print("  " + s.row("skills"))
        print(f"  {'must/nice level accuracy':<34} {lvl:5.1%}")
        print("  " + ex.row("extra tool names"))
        print()

    if args.errors:
        for j in jobs:
            r = final[j["id"]]
            gold = {s: "must" for s in j["must"]} | {s: "nice" for s in j["nice"]}
            lines = []
            for s in sorted(r.skills.keys() - gold.keys()):
                m = r.evidence[s]
                lines.append(f"  FP {s:<18} {r.skills[s]} via {m.method} {m.score:.2f} <- {m.evidence[:80]}")
            for s in sorted(gold.keys() - r.skills.keys()):
                lines.append(f"  FN {s:<18} ({gold[s]})")
            for s in sorted(gold.keys() & r.skills.keys()):
                if gold[s] != r.skills[s]:
                    lines.append(f"  LEVEL {s:<15} got {r.skills[s]}, want {gold[s]} <- {r.evidence[s].evidence[:70]}")
            g_extra = {t.lower() for t in j["extra"]}
            for t in r.extra_terms:
                if t.lower() not in g_extra:
                    lines.append(f"  EXTRA-FP {t}")
            for t in j["extra"]:
                if t.lower() not in {x.lower() for x in r.extra_terms}:
                    lines.append(f"  EXTRA-FN {t}")
            if lines:
                print(f"--- {j['id']} ({j['split']})")
                print("\n".join(lines))


if __name__ == "__main__":
    main()
