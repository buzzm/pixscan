"""Core orchestration: a photo -> identities + relevance + derived date + flags.

This layer is intentionally LLM-free. The FastAPI app (app.py) wraps this and
adds the optional VLM era cross-check on top.
"""
from __future__ import annotations

from collections import Counter

from . import faces
from .dating import humanize, intersect


def _relevance(area_frac: float, max_area: float) -> str:
    """A face that's big relative to the largest face (and not tiny) is 'primary'."""
    if max_area <= 0:
        return "secondary"
    if area_frac >= 0.5 * max_area and area_frac >= 0.01:
        return "primary"
    return "secondary"


DEFAULT_THRESHOLD = 0.42  # calibrated: sits between true Alex (0.49) and cousin (0.37)

# Identifies the matching engine in each record's meta block. buffalo_l has no clean
# version, so we name the pack + the recognition net that actually makes the embedding.
MODEL_ID = "insightface/buffalo_l (ArcFace w600k_r50)"


def scan(source, filename: str, people: dict, index,
         threshold: float = DEFAULT_THRESHOLD) -> dict:
    dets, (w, h) = faces.detect(source)
    max_area = max((d.area_frac for d in dets), default=0.0)

    detections = []      # one entry per detected face, in detector order
    per_person = {}      # person -> best record (dedupe multiple faces of one person)
    unmatched = 0

    for d in dets:
        face = {
            "bbox": [round(v, 1) for v in d.bbox],  # pixels, see imageSize note below
            "detScore": round(d.det_score, 3),
            "relevance": _relevance(d.area_frac, max_area),
            "person": None,                         # stays null if nothing matched
            "reference": None,
            "score": None,
        }
        detections.append(face)

        label, score = index.match(d.embedding, threshold)
        # meta is None when the face matched nothing, or matched a label that
        # exists in reference/ but was never declared in people.yaml.
        meta = people.get(label) if label is not None else None
        if meta is None:
            unmatched += 1
            continue

        face["person"] = meta["person"]
        face["reference"] = label                  # the life-stage label it matched
        face["score"] = round(score, 3)

        rec = {
            "person": meta["person"],
            "reference": label,
            "dateRange": humanize(meta["range"]),  # that label's known window
            "relevance": face["relevance"],
            "score": face["score"],
        }
        prev = per_person.get(meta["person"])
        if prev is None or rec["score"] > prev["score"]:
            per_person[meta["person"]] = rec

    # Highest-scoring identity first.
    matched = sorted(per_person.values(), key=lambda r: r["score"], reverse=True)

    # overallDateRange = intersection of the matched labels' ranges (latest start,
    # earliest end). Recomputed from the deduped set so it reflects what we report.
    label_ranges = [people[r["reference"]]["range"] for r in matched]
    date_rng = intersect(label_ranges)

    flags = []
    if label_ranges and date_rng is None:
        # People whose life-stage windows can't overlap shouldn't be in one photo:
        # almost always a bad match or a mislabeled reference.
        flags.append("date_conflict")
    if not matched and dets:
        flags.append("faces_but_no_match")
    if not dets:
        flags.append("no_faces")
    # Two distinct faces claiming one identity. A real photo usually has each
    # person once, so this is normally a false positive (a sibling or cousin
    # clearing the threshold) -- the exceptions being collage/album-page scans,
    # photos-of-photos, and mirrors. per_person keeps only the best-scoring of
    # the two, so without this flag the losing face would vanish silently.
    if any(n > 1 for n in Counter(
            f["person"] for f in detections if f["person"]).values()):
        flags.append("duplicate_identity")

    return {
        "meta": {"model": MODEL_ID, "matchThreshold": threshold},
        "file": filename,
        # Post-EXIF-orientation dimensions: faces.load_bgr() transposes before
        # detecting, so bbox coords live in THIS space, not the stored pixel
        # grid. Anything normalizing the boxes (e.g. MWG regions) must divide
        # by these, and declare them as the dimensions it applied to.
        "imageSize": {"width": w, "height": h},
        "overallDateRange": humanize(date_rng),
        "detectedFaces": len(dets),
        "unmatchedFaces": unmatched,
        "matchedFaces": matched,
        "faces": detections,
        "flags": flags,
    }
