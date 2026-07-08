#!/usr/bin/env python
"""(Re)build the reference face index from reference/<label>/ folders.

    pixscan_env/bin/python bin/build-refs.py
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from server.config import load_people          # noqa: E402
from server.refindex import build              # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", default=os.path.join(ROOT, "reference"))
    ap.add_argument("--config", default=os.path.join(ROOT, "config", "people.yaml"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "refs.npz"))
    args = ap.parse_args()

    people = load_people(args.config)
    print(f"Config: {len(people)} labels across "
          f"{len(set(m['person'] for m in people.values()))} people.\n")
    print(f"Embedding reference faces from {args.reference} ...")
    E, labels, skipped, ignored = build(args.reference, args.out,
                                        allowed_labels=set(people))

    indexed_labels = set(labels)
    print(f"\nIndexed {len(labels)} face(s) across {len(indexed_labels)} label(s) "
          f"-> {args.out}")

    # Surface mismatches between folders and the config so they get fixed early.
    missing_dir = set(people) - indexed_labels
    if ignored:
        print(f"\n[info] ignored folder(s) not in people.yaml: {sorted(ignored)}")
    if missing_dir:
        print(f"[warn] labels in people.yaml but no usable photos: {sorted(missing_dir)}")
    if skipped:
        print(f"\nSkipped {len(skipped)} file(s):")
        for fp, why in skipped:
            print(f"  - {os.path.relpath(fp, ROOT)}: {why}")


if __name__ == "__main__":
    main()
