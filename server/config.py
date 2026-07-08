"""Load config/people.yaml into {label: {person, range}}."""
from __future__ import annotations

import yaml


def load_people(path: str) -> dict:
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    out = {}
    for label, meta in (data.get("labels") or {}).items():
        meta = meta or {}
        rng = meta.get("range")
        if not rng or len(rng) != 2:
            raise ValueError(f"label '{label}' needs range: [start_year, end_year]")
        out[label] = {
            "person": meta.get("person", label),
            "range": (int(rng[0]), int(rng[1])),
        }
    return out
