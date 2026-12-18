"""Measure skill matching on real resumes, at the app's settings.

    python -m eval.evaluate_real_resumes [--errors]

Uses eval/real_resumes.yaml, plus eval/private_resumes.yaml if you have one
(git-ignored; entries need `path` to a PDF/DOCX and split: private).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import requests
import yaml

from eval.evaluate import Score
from skillgap.extract import extract_text
from skillgap.jobfetch import html_to_text
from skillgap.matcher import HybridMatcher
from skillgap.taxonomy import load_skills

HERE = Path(__file__).parent
TEXT = HERE / "real_resumes_text"
ROWS = "https://datasets-server.huggingface.co/rows"


def load_text(r: dict) -> str:
    if "path" in r:
        p = Path(r["path"]).expanduser()
        return extract_text(p.read_bytes(), p.name)
    f = TEXT / f"{r['id']}.txt"
    if not f.exists():
        TEXT.mkdir(exist_ok=True)
        resp = requests.get(ROWS, timeout=30, params={
            "dataset": "opensporks/resumes", "config": "default", "split": "train", "offset": r["row"], "length": 1})
        resp.raise_for_status()
        row = resp.json()["rows"][0]["row"]
        if str(row["ID"]) != r["id"]:
            raise ValueError(f"Row {r['row']} is no longer resume {r['id']}: the dataset changed.")
        lines = html_to_text(row["Resume_html"]).splitlines()
        f.write_text("\n".join(re.sub(r"\s+", " ", ln).strip() for ln in lines if ln.strip()), encoding="utf-8")
    return f.read_text(encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--errors", action="store_true")
    args = ap.parse_args()

    resumes = []
    for name in ("real_resumes.yaml", "private_resumes.yaml"):
        if (HERE / name).exists():
            resumes += yaml.safe_load((HERE / name).read_text(encoding="utf-8"))["resumes"]
    known = set(load_skills())
    for r in resumes:
        if bad := (set(r["labels"]) | set(r["maybe"])) - known:
            raise ValueError(f"{r['id']} has labels not in the taxonomy: {bad}")

    layers = {"Layer 1 only": HybridMatcher(use_semantic=False), "Hybrid (the app)": HybridMatcher()}
    for split in dict.fromkeys(r["split"] for r in resumes):
        group = [r for r in resumes if r["split"] == split]
        print(f"\n{split.upper()} [{len(group)} resumes]")
        for name, matcher in layers.items():
            total, notes = Score(), []
            for r in group:
                found = matcher.match(load_text(r))
                gold, pred = set(r["labels"]), found.keys() - set(r["maybe"])
                total.tp += len(gold & pred)
                total.fp += len(pred - gold)
                total.fn += len(gold - pred)
                for s in sorted(pred - gold):
                    m = found[s]
                    notes.append(f"    {r['id']} FP {s} via {m.method} {m.score:.2f} [{m.term}] <- {m.evidence[:110]}")
                notes += [f"    {r['id']} FN {s}" for s in sorted(gold - pred)]
            print("  " + total.row(name))
        if args.errors:   # of the last layer: what the app shows
            print("\n".join(notes))


if __name__ == "__main__":
    main()
