"""Measure skill-extraction accuracy on the labelled resumes in eval/dataset.yaml.

    python -m eval.evaluate                 # compare configurations, tune on dev, report on test
    python -m eval.evaluate --errors        # also list every false positive / false negative

Metrics are micro-averaged over all (resume, skill) pairs:
    precision = of the skills we reported, how many were right
    recall    = of the skills the resume really has, how many we found
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import yaml

from skillgap.matcher import DEFAULT_THRESHOLD, AliasMatcher, SemanticMatcher, add_implied
from skillgap.taxonomy import load_skills

DATASET = Path(__file__).parent / "dataset.yaml"
THRESHOLDS = [round(0.30 + 0.025 * i, 3) for i in range(17)]  # 0.30 .. 0.70


@dataclass
class Score:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 1.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def row(self, name: str) -> str:
        return f"{name:<34} P={self.precision:5.1%}  R={self.recall:5.1%}  F1={self.f1:5.1%}  (tp={self.tp} fp={self.fp} fn={self.fn})"


def load_dataset() -> list[dict]:
    data = yaml.safe_load(DATASET.read_text(encoding="utf-8"))["resumes"]
    skills = load_skills()
    for r in data:
        unknown = set(r["labels"]) - set(skills)
        if unknown:
            raise ValueError(f"{r['id']} has labels not in the taxonomy: {unknown}")
    return data


def score(resumes, predictions) -> Score:
    s = Score()
    for r in resumes:
        gold, pred = set(r["labels"]), set(predictions[r["id"]])
        s.tp += len(gold & pred)
        s.fp += len(pred - gold)
        s.fn += len(gold - pred)
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--errors", action="store_true", help="list false positives and negatives")
    args = ap.parse_args()

    data = load_dataset()
    dev = [r for r in data if r["split"] == "dev"]
    test = [r for r in data if r["split"] == "test"]

    skills = load_skills()
    alias = AliasMatcher()
    exact = {r["id"]: alias.match(r["text"], fuzzy=False) for r in data}
    layer1 = {r["id"]: add_implied(alias.match(r["text"], fuzzy=True), skills) for r in data}

    semantic = SemanticMatcher()
    candidates = {r["id"]: semantic.scores(r["text"], skip=layer1[r["id"]]) for r in data}

    def hybrid(t: float) -> dict[str, dict]:
        return {
            rid: add_implied(
                {**layer1[rid], **{k: m for k, m in candidates[rid].items() if m.score >= t}}, skills)
            for rid in layer1
        }

    print("Threshold sweep on DEV (layer 1 + semantic):")
    best_t, best_f1 = None, -1.0
    for t in THRESHOLDS:
        s = score(dev, hybrid(t))
        print("  " + s.row(f"t={t:.3f}"))
        if s.f1 > best_f1:
            best_t, best_f1 = t, s.f1
    print(f"\nBest threshold on this dev set: {best_t}. Reported at the app's {DEFAULT_THRESHOLD},"
          " which was chosen on real resumes as well.\n")
    best_t = DEFAULT_THRESHOLD

    for name, split in (("DEV", dev), ("TEST (held out)", test)):
        print(f"{name}  [{len(split)} resumes, {sum(len(r['labels']) for r in split)} labelled skills]")
        print("  " + score(split, exact).row("Aliases only (no fuzzy/implies)"))
        print("  " + score(split, layer1).row("Layer 1: aliases + fuzzy"))
        print("  " + score(split, hybrid(best_t)).row(f"Hybrid (threshold {best_t})"))
        print()

    if args.errors:
        final = hybrid(best_t)
        for r in data:
            gold, pred = set(r["labels"]), set(final[r["id"]])
            fps, fns = pred - gold, gold - pred
            if not (fps or fns):
                continue
            print(f"--- {r['id']} ({r['split']})")
            for sid in sorted(fps):
                m = final[r["id"]][sid]
                print(f"  FP {sid:<18} via {m.method} {m.score:.2f} '{m.term}' <- {m.evidence[:90]}")
            for sid in sorted(fns):
                c = candidates[r["id"]].get(sid)
                hint = f"best semantic {c.score:.2f} <- {c.evidence[:70]}" if c else "no semantic candidate"
                print(f"  FN {sid:<18} {hint}")


if __name__ == "__main__":
    main()
