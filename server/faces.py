"""Face detection + embedding via InsightFace (buffalo_l / ArcFace).

The model is loaded lazily and once, then reused. Embeddings are L2-normalized,
so a plain dot product between two of them is their cosine similarity.
"""
from __future__ import annotations

import contextlib
import io
import os
import threading
import warnings
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps

# InsightFace calls np.linalg.lstsq without rcond= (harmless FutureWarning).
warnings.filterwarnings("ignore", message="`rcond` parameter will change",
                        category=FutureWarning)

_APP = None
_LOCK = threading.Lock()
_DET_SIZE = (640, 640)


def get_app():
    """Lazily construct the (heavy) InsightFace analyzer, once."""
    global _APP
    if _APP is None:
        with _LOCK:
            if _APP is None:
                # InsightFace prints a wall of "find model" lines to stdout on
                # load; swallow it unless PIXSCAN_VERBOSE is set.
                sink = (contextlib.nullcontext() if os.environ.get("PIXSCAN_VERBOSE")
                        else contextlib.redirect_stdout(io.StringIO()))
                from insightface.app import FaceAnalysis
                with sink:
                    app = FaceAnalysis(name="buffalo_l",
                                       providers=["CPUExecutionProvider"])
                    app.prepare(ctx_id=-1, det_size=_DET_SIZE)
                _APP = app
    return _APP


def load_bgr(source) -> np.ndarray:
    """Load `source` (path, bytes, or PIL.Image) into an HxWx3 uint8 BGR array.

    EXIF orientation is honored so sideways scans aren't mis-detected.
    """
    if isinstance(source, Image.Image):
        img = source
    elif isinstance(source, (bytes, bytearray)):
        img = Image.open(io.BytesIO(source))
    else:
        img = Image.open(source)
    img = ImageOps.exif_transpose(img).convert("RGB")
    rgb = np.asarray(img)
    return rgb[:, :, ::-1].copy()  # RGB -> BGR (what InsightFace expects)


@dataclass
class DetectedFace:
    bbox: tuple          # (x1, y1, x2, y2) in pixels
    det_score: float     # detector confidence
    embedding: np.ndarray  # 512-d, L2-normalized
    area_frac: float     # bbox area / image area (used for primary/secondary)


def detect(source):
    """Return (list[DetectedFace], (width, height))."""
    img = load_bgr(source)
    h, w = img.shape[:2]
    faces = get_app().get(img)
    out = []
    for f in faces:
        x1, y1, x2, y2 = (float(v) for v in f.bbox)
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        out.append(DetectedFace(
            bbox=(x1, y1, x2, y2),
            det_score=float(f.det_score),
            embedding=np.asarray(f.normed_embedding, dtype=np.float32),
            area_frac=(area / float(w * h)) if w * h else 0.0,
        ))
    return out, (w, h)
