"""Build and query the reference face index.

The index is just a matrix of L2-normalized reference embeddings plus a parallel
list of their labels. Matching a face = one matrix-vector product (cosine sims),
then take the best if it clears a threshold.
"""
from __future__ import annotations

import glob
import os

import numpy as np

from . import faces

IMG_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")


def build(reference_dir: str, out_path: str, allowed_labels=None,
          verbose: bool = True):
    """Scan reference/<label>/*.jpg, embed one face per file, save an .npz index.

    If `allowed_labels` is given, folders whose name isn't in it are ignored
    (so people.yaml stays the single source of truth and stray/scratch folders
    like `tmp` can't pollute the index).

    Returns (embeddings, labels, skipped, ignored_dirs).
    """
    embs, labels, skipped, ignored = [], [], [], []
    label_dirs = sorted(d for d in glob.glob(os.path.join(reference_dir, "*"))
                        if os.path.isdir(d))
    for d in label_dirs:
        label = os.path.basename(d)
        if allowed_labels is not None and label not in allowed_labels:
            ignored.append(label)
            continue
        files = []
        for ext in IMG_EXTS:
            files += glob.glob(os.path.join(d, ext))
        for fp in sorted(files):
            dets, _ = faces.detect(fp)
            if not dets:
                skipped.append((fp, "no face detected"))
                continue
            # References should be single-subject; if not, take the largest face.
            best = max(dets, key=lambda x: x.area_frac)
            embs.append(best.embedding)
            labels.append(label)
            if verbose:
                extra = f"  (+{len(dets) - 1} extra face(s) ignored)" if len(dets) > 1 else ""
                print(f"  {label:24s} {os.path.basename(fp)}{extra}")

    if not embs:
        raise SystemExit(
            "No reference faces found. Add photos under reference/<label>/ first.")

    E = np.vstack(embs).astype(np.float32)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.savez(out_path, embeddings=E, labels=np.array(labels))
    return E, labels, skipped, ignored


class RefIndex:
    """Loaded reference index; answers match(embedding, threshold)."""

    def __init__(self, embeddings: np.ndarray, labels):
        self.E = embeddings.astype(np.float32)     # (N, 512), normalized
        self.labels = list(labels)

    @classmethod
    def load(cls, path: str) -> "RefIndex":
        z = np.load(path, allow_pickle=True)
        return cls(z["embeddings"], [str(x) for x in z["labels"]])

    def match(self, emb: np.ndarray, threshold: float):
        """Return (label, score) if best cosine sim >= threshold, else (None, score)."""
        sims = self.E @ emb.astype(np.float32)
        i = int(np.argmax(sims))
        score = float(sims[i])
        return (self.labels[i], score) if score >= threshold else (None, score)
