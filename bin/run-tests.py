#!/usr/bin/env python
"""Regression suite: re-scan the frozen fixtures and compare to expected output.

    # run the suite (exits non-zero if anything fails)
    pixscan_env/bin/python bin/run-tests.py

    # regenerate expectations from CURRENT output, then hand-trim & verify
    pixscan_env/bin/python bin/run-tests.py --bless

Each test's "expect" block asserts ONLY the fields it lists; everything else
(score exactness, meta, ...) is ignored. matchedFaces is compared as a set keyed
by person, and 'score' is checked against 'minScore' (tolerant), never pinned.
"""
import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from server import scan as S                    # noqa: E402
from server.config import load_people           # noqa: E402
from server.refindex import RefIndex            # noqa: E402

FIXTURES = os.path.join(ROOT, "tests", "fixtures")
SUITE = os.path.join(ROOT, "tests", "testSuite1.json")
IMG_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")


def list_fixtures():
    files = []
    for ext in IMG_EXTS:
        files += glob.glob(os.path.join(FIXTURES, ext))
    return sorted(files)


def compare_matched(actual_list, expected_list):
    errs = []
    actual_by = {f["person"]: f for f in actual_list}
    exp_persons = {e["person"] for e in expected_list}
    act_persons = set(actual_by)
    for miss in sorted(exp_persons - act_persons):
        errs.append(f"missing expected person: {miss}")
    for extra in sorted(act_persons - exp_persons):
        errs.append(f"unexpected person matched: {extra}")
    for e in expected_list:
        a = actual_by.get(e["person"])
        if a is None:
            continue
        for k, v in e.items():
            if k == "person":
                continue
            if k == "minScore":
                if a["score"] < v:
                    errs.append(f"{e['person']}: score {a['score']} < minScore {v}")
            elif k == "maxScore":
                if a["score"] > v:
                    errs.append(f"{e['person']}: score {a['score']} > maxScore {v}")
            elif a.get(k) != v:
                errs.append(f"{e['person']}.{k}: {a.get(k)!r} != {v!r}")
    return errs


def compare(actual, expect):
    """Return list of human-readable failure strings ([] means pass)."""
    errs = []
    for key, val in expect.items():
        if key == "matchedFaces":
            errs += compare_matched(actual.get("matchedFaces", []), val)
        elif key == "flags":
            if set(actual.get("flags", [])) != set(val):
                errs.append(f"flags {actual.get('flags')} != {val}")
        elif actual.get(key) != val:
            errs.append(f"{key}: {actual.get(key)!r} != {val!r}")
    return errs


def bless(people, index, threshold):
    tests = []
    for fp in list_fixtures():
        out = S.scan(fp, os.path.basename(fp), people, index, threshold)
        tests.append({
            "file": os.path.basename(fp),
            "expect": {
                "overallDateRange": out["overallDateRange"],
                "detectedFaces": out["detectedFaces"],
                "unmatchedFaces": out["unmatchedFaces"],
                "matchedFaces": [
                    {"person": r["person"], "reference": r["reference"],
                     "relevance": r["relevance"],
                     "minScore": round(max(0.0, r["score"] - 0.07), 2)}
                    for r in out["matchedFaces"]
                ],
                "flags": out["flags"],
            },
        })
    with open(SUITE, "w") as f:
        json.dump({"threshold": threshold, "tests": tests}, f, indent=2)
        f.write("\n")
    print(f"Blessed {len(tests)} fixture(s) -> {os.path.relpath(SUITE, ROOT)}")
    print("Review/trim by hand, then commit it (fixture images stay git-ignored).")


def run(people, index):
    with open(SUITE) as f:
        suite = json.load(f)
    threshold = suite.get("threshold", S.DEFAULT_THRESHOLD)
    npass = nfail = 0
    for t in suite["tests"]:
        name = t["file"]
        fp = os.path.join(FIXTURES, name)
        if not os.path.exists(fp):
            print(f"FAIL  {name}  (fixture file missing from tests/fixtures/)")
            nfail += 1
            continue
        errs = compare(S.scan(fp, name, people, index, threshold), t["expect"])
        if errs:
            nfail += 1
            print(f"FAIL  {name}")
            for e in errs:
                print(f"        - {e}")
        else:
            npass += 1
            print(f"PASS  {name}")
    print(f"\n{npass} passed, {nfail} failed  (threshold {threshold})")
    return nfail


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bless", action="store_true",
                    help="regenerate the suite from current output")
    ap.add_argument("--config", default=os.path.join(ROOT, "config", "people.yaml"))
    ap.add_argument("--index", default=os.path.join(ROOT, "data", "refs.npz"))
    ap.add_argument("--threshold", type=float, default=S.DEFAULT_THRESHOLD,
                    help="only used by --bless; run mode reads threshold from the suite")
    args = ap.parse_args()

    people = load_people(args.config)
    index = RefIndex.load(args.index)

    if args.bless:
        bless(people, index, args.threshold)
        return
    sys.exit(1 if run(people, index) else 0)


if __name__ == "__main__":
    main()
