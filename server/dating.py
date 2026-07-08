"""Derive a photo's date by intersecting the date ranges of who's in it."""
from __future__ import annotations


def intersect(ranges):
    """ranges: list of (start, end). Return (start, end), or None if they don't
    all overlap (which is itself a useful 'something's wrong' signal)."""
    if not ranges:
        return None
    start = max(r[0] for r in ranges)
    end = min(r[1] for r in ranges)
    return (start, end) if start <= end else None


def humanize(rng):
    """(2003, 2006) -> '2003-2006'; (2004, 2004) -> '2004'; None -> None."""
    if rng is None:
        return None
    s, e = rng
    return str(s) if s == e else f"{s}-{e}"
