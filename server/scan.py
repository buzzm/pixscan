"""Core orchestration: a photo -> identities + relevance + derived date + flags.

This layer is intentionally LLM-free. The FastAPI app (app.py) wraps this and
adds the optional VLM era cross-check on top.
"""
from __future__ import annotations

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

    per_person = {}      # person -> best record (dedupe multiple faces of one person)
    unmatched = 0

    for d in dets:
        label, score = index.match(d.embedding, threshold)
        if label is None:
            unmatched += 1
            continue
        meta = people.get(label)
        if meta is None:
            # In reference/ but missing from people.yaml -> can't use it.
            unmatched += 1
            continue
        rec = {
            "person": meta["person"],
            "reference": label,                    # the life-stage label it matched
            "dateRange": humanize(meta["range"]),  # that label's known window
            "relevance": _relevance(d.area_frac, max_area),
            "score": round(score, 3),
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

    return {
        "meta": {"model": MODEL_ID, "matchThreshold": threshold},
        "file": filename,
        "overallDateRange": humanize(date_rng),
        "detectedFaces": len(dets),
        "unmatchedFaces": unmatched,
        "matchedFaces": matched,
        "flags": flags,
    }
