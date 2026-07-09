#!/usr/bin/env python
"""Scan image(s) against the reference index LOCALLY (no server needed).

    # summary line per image:
    pixscan_env/bin/python bin/scan.py population/

    # full JSON:
    pixscan_env/bin/python bin/scan.py population/IMG_2510.jpeg --json

    # calibration: show every face's best match + score, ignoring threshold,
    # so you can pick a good --threshold against faces you can identify by eye.
    pixscan_env/bin/python bin/scan.py population/ --debug

    # batch a whole folder to a JSONL file (one JSON record per line):
    pixscan_env/bin/python bin/scan.py population/ --out data/results.jsonl
"""
import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from server import faces                        # noqa: E402
from server import scan as S                    # noqa: E402
from server.config import load_people           # noqa: E402
from server.refindex import RefIndex            # noqa: E402

IMG_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")


def iter_images(path):
    if os.path.isdir(path):
        for ext in IMG_EXTS:
            yield from sorted(glob.glob(os.path.join(path, ext)))
    else:
        yield path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="image file(s) or folder(s)")
    ap.add_argument("--threshold", type=float, default=S.DEFAULT_THRESHOLD)
    ap.add_argument("--index", default=os.path.join(ROOT, "data", "refs.npz"))
    ap.add_argument("--config", default=os.path.join(ROOT, "config", "people.yaml"))
    ap.add_argument("--json", action="store_true", help="print full JSON per image")
    ap.add_argument("--out", help="write one JSON record per line (JSONL) to this file")
    ap.add_argument("--debug", action="store_true",
                    help="show every face's best match+score, ignoring threshold")
    args = ap.parse_args()

    people = load_people(args.config)
    index = RefIndex.load(args.index)

    out_file = None
    if args.out:
        d = os.path.dirname(args.out)
        if d:
            os.makedirs(d, exist_ok=True)
        out_file = open(args.out, "w")

    n = 0
    for p in args.paths:
        for img in iter_images(p):
            name = os.path.basename(img)

            if args.debug:
                dets, (w, h) = faces.detect(img)
                print(f"\n{name}  ({w}x{h}, {len(dets)} face(s))")
                for i, d in enumerate(dets):
                    label, score = index.match(d.embedding, -1.0)  # best regardless
                    hit = "MATCH" if score >= args.threshold else "  -  "
                    print(f"   face{i}  area={d.area_frac:6.3f}  "
                          f"best={label:16s} score={score:5.3f}  [{hit}]")
                continue

            out = S.scan(img, name, people, index, args.threshold)
            n += 1

            if out_file:
                out_file.write(json.dumps(out) + "\n")  # JSONL: compact, one per line

            # Console: pretty JSON only when --json AND not batching to a file;
            # otherwise a compact progress line (also the progress view while --out runs).
            if args.json and not out_file:
                print(json.dumps(out, indent=2))
            else:
                names = ", ".join(
                    f"{r['person']}/{r['reference'].split('_')[-1]}"
                    f"({r['relevance'][:4]},{r['score']})"
                    for r in out["matchedFaces"]) or "-"
                flags = (" " + ",".join(out["flags"])) if out["flags"] else ""
                print(f"{name:24s} date={str(out['overallDateRange'] or '?'):11s} "
                      f"faces={out['detectedFaces']}/{out['unmatchedFaces']}u "
                      f"-> {names}{flags}")

    if out_file:
        out_file.close()
        print(f"\n{n} record(s) -> {args.out}")


if __name__ == "__main__":
    main()
