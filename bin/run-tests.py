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


DEFAULT_CENTER_TOL = 0.08   # model drift moves a center by ~0.01; a flip, by ~0.3+


def face_center(actual, person):
    """Normalized (cx, cy) of `person`'s best-scoring face, or None.

    Read off actual["faces"] (detection-level, has the bbox) rather than
    matchedFaces (person-level, doesn't). Same best-score-wins rule scan() uses,
    so this lands on the same face matchedFaces reported.
    """
    cand = [f for f in actual.get("faces", []) if f.get("person") == person]
    if not cand:
        return None
    f = max(cand, key=lambda f: f["score"])
    w = actual["imageSize"]["width"]
    h = actual["imageSize"]["height"]
    x1, y1, x2, y2 = f["bbox"]
    return ((x1 + x2) / 2 / w, (y1 + y2) / 2 / h)


def compare_matched(actual, expected_list):
    errs = []
    actual_by = {f["person"]: f for f in actual.get("matchedFaces", [])}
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
            if k in ("person", "centerTol"):
                continue
            if k == "minScore":
                if a["score"] < v:
                    errs.append(f"{e['person']}: score {a['score']} < minScore {v}")
            elif k == "maxScore":
                if a["score"] > v:
                    errs.append(f"{e['person']}: score {a['score']} > maxScore {v}")
            elif k == "center":
                # WHERE the face is, normalized to imageSize. Tolerant like
                # minScore -- never pinned. This is the only assertion that can
                # catch a broken EXIF transpose on an Orientation 2/3/4 photo,
                # where the dimensions DON'T swap so imageSize looks correct and
                # the box is silently flipped. See IMG_1198 in the suite.
                got = face_center(actual, e["person"])
                tol = e.get("centerTol", DEFAULT_CENTER_TOL)
                if got is None:
                    errs.append(f"{e['person']}: no face bbox to take a center from")
                elif abs(got[0] - v[0]) > tol or abs(got[1] - v[1]) > tol:
                    errs.append(f"{e['person']}: center ({got[0]:.3f}, {got[1]:.3f}) "
                                f"!= ({v[0]:.3f}, {v[1]:.3f}) +/- {tol}")
            elif k == "score":
                # Would fall through to the exact != below and pin a float. It'd
                # likely even pass here, then fail on another machine: scores move
                # by hundredths across a library upgrade, a CPU, or an added
                # reference photo. That's model drift, not float wobble, and it is
                # what minScore's -0.07 buffer exists to absorb. Refuse the key
                # rather than let it rot the suite quietly.
                errs.append(f"{e['person']}: 'score' pins an exact float and will "
                            f"drift across machines -- use minScore/maxScore instead")
            elif a.get(k) != v:
                errs.append(f"{e['person']}.{k}: {a.get(k)!r} != {v!r}")
    return errs


def compare(actual, expect):
    """Return list of human-readable failure strings ([] means pass)."""
    errs = []
    for key, val in expect.items():
        if key == "matchedFaces":
            errs += compare_matched(actual, val)
        elif key == "flags":
            if set(actual.get("flags", [])) != set(val):
                errs.append(f"flags {actual.get('flags')} != {val}")
        elif actual.get(key) != val:
            errs.append(f"{key}: {actual.get(key)!r} != {val!r}")
    return errs


def bless(people, index, threshold):
    # Carry human-authored keys (_why, ...) across a regeneration. `expect` is
    # machine-derived and SHOULD be rewritten -- that's the point of --bless --
    # but the prose saying why a fixture exists is not recoverable from a scan,
    # so re-blessing must not silently delete it. Keyed by filename; a fixture
    # deleted from tests/fixtures/ still drops out of the suite, as it should.
    prior = {}
    if os.path.exists(SUITE):
        with open(SUITE) as f:
            prior = {t["file"]: {k: v for k, v in t.items() if k != "expect"}
                     for t in json.load(f).get("tests", [])}

    tests = []
    kept = 0
    for fp in list_fixtures():
        name = os.path.basename(fp)
        out = S.scan(fp, name, people, index, threshold)
        carried = prior.get(name, {})
        kept += len(carried) - (1 if "file" in carried else 0)
        tests.append({
            **carried,                       # _why et al, from the previous suite
            "file": name,
            "expect": {
                # imageSize + center are what pin the EXIF-orientation handling.
                # Blessing MUST emit them or a regenerated suite silently drops
                # the only assertions that catch a broken exif_transpose().
                "imageSize": out["imageSize"],
                "overallDateRange": out["overallDateRange"],
                "detectedFaces": out["detectedFaces"],
                "unmatchedFaces": out["unmatchedFaces"],
                "matchedFaces": [
                    {"person": r["person"], "reference": r["reference"],
                     "relevance": r["relevance"],
                     "minScore": round(max(0.0, r["score"] - 0.07), 2),
                     "center": [round(c, 3) for c in face_center(out, r["person"])]}
                    for r in out["matchedFaces"]
                ],
                "flags": out["flags"],
            },
        })
    with open(SUITE, "w") as f:
        json.dump({"threshold": threshold, "tests": tests}, f, indent=2)
        f.write("\n")
    if kept:
        print(f"Carried {kept} human-authored key(s) forward from the previous suite.")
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
