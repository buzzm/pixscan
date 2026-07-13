# pixscan

Extract **identity** ("who is in this photo") and **date relevance** ("roughly when")
from an image file and emit the information in text or JSON

## Overview

- **Identity** comes from a dedicated **face-recognition** model, not an LLM. You supply a
  small set (6-8) of *reference photos* organized into directories by person and life stage.
  The name of the directory is actually not important but it certainly helps
  when reviewing the overall collection.  For example, we have pictures of `Dave` as
  baby, a child, and an adult.  We create three directories `Dave-Baby`, `Dave-Child`,
  and `Dave-Adult` and place 6-8 JPEGs from each period in each.  The pictures should
  contain only `Dave` (to minimize confusion and focus the reference) and from several
  angles and lighting environments.
  
- **Dating is derived from collective identity.** Each directory of reference pictures
  carries a known date range (e.g. `Dave-Child` → 2000–2008).  Later, if 2 or more people
  are identified in a sample photo and each matched to a reference set, the photo's date is the
  *intersection* of the ranges of everyone identified in it — tighter the more people are present.
  For example, if a photo matches `Dave-Child` (date range 2000-2008) and `Steve-Child`
  (date range 2006-2014), then the "collared" date range for the photo must be 2006-2008.

- The declaration of the reference directories and the date range associated with each is
  in `config/people.yaml`, a file you edit.

- If you want/need finer granularity, you can create more reference sets with narrower
  date ranges e.g. `Dave-PreTeen', `Dave-Teen', `Dave-Twenties', `Dave-Adult'.  On a practical
  basis, reference sets narrower than 5 years probably do not make sense.  Again, the
  name of the directory is not important; Dave's adult pictures could exist in
  folder `ABC123`.
  

## Where it runs

pixscan is a single, self-contained Python program with **no server, no network, and no
LLM**. You run it on whatever machine holds the photos:

```
reference/  +  config/people.yaml
      │  bin/build-refs.py
      ▼
  data/refs.npz  ──▶  bin/scan.py  ──▶  JSON per photo
      ▲                    ▲
 (portable index)     samplePhoto.jpg
```

The whole face pipeline runs on **CPU** — it isn't GPU-bound — so "the machine with the
photos" and "the machine that does the work" are the same machine. Porting to another
laptop means copying the code, `config/people.yaml`, and the **image-free** `data/refs.npz`
(embeddings + labels only — no photos travel), recreating `pixscan_env`, then pointing
`bin/scan.py` at that laptop's own population of photos.

> Earlier drafts split this into a FastAPI server + thin client across two laptops. That
> was only needed to keep a GPU-hungry LLM on one machine. With identity handled by a
> lightweight CPU face model and dating derived from it, the split became unnecessary and
> was dropped. Some names in the tree (e.g. the `server/` module dir, and
> `fastapi`/`requests` in `requirements.txt`) are harmless leftovers.

## Installation

```bash
python3 -m venv pixscan_env                        # one dedicated virtual env
pixscan_env/bin/pip install -r requirements.txt
```

> [!WARNING]
> **Not all of pixscan lives in this project folder.** On first run, InsightFace silently
> downloads the `buffalo_l` model pack (~275 MB) into a **dot-directory in your home
> folder** — `~/.insightface/models/buffalo_l/`, *outside* this repo and outside
> `pixscan_env/`. Silent and automatic, so it's easy to miss.

So pixscan's resources actually live in three places:

| Location | What | Notes |
|---|---|---|
| `pixscan_env/` (in repo) | the Python libraries | large; git-ignored |
| `data/refs.npz` (in repo) | your generated face index | tiny; git-ignored |
| `~/.insightface/` (in `$HOME`) | the downloaded model pack | ~275 MB; **outside the project** |

Practical consequences: to *fully* remove pixscan you must also delete `~/.insightface`;
to set it up on an offline machine, copy `~/.insightface` across (otherwise the first run
re-downloads it, which needs internet once).

## Layout

```
config/people.yaml      # label -> real person + date range  (you maintain this)
reference/<label>/*.jpg  # your labeled reference photos       (you supply these)
server/                  # face matching, dating, scan orchestration (module dir; legacy name)
bin/                     # build-refs.py, scan.py, run-tests.py
data/                    # generated index (git-ignored)
tests/                   # regression suite (fixtures git-ignored)
```

## How it works under the hood (what the scripts actually do)

**There is no training and there are no learned "weights" in this project.** The face
model (`buffalo_l`, an InsightFace/ArcFace network) is downloaded pre-trained and frozen.
We never fine-tune it. All we do is *run* it to turn each face into a fixed 512-number
"fingerprint" (an **embedding**), then compare fingerprints with plain arithmetic. That
is why a handful of reference photos "just works" with no training step.

### The libraries doing the work (what each `import` is for)

| import (in code) | package | role in pixscan |
|---|---|---|
| `from insightface.app import FaceAnalysis` | **insightface** | the face engine: finds faces and turns each into a 512-d embedding. Downloads the `buffalo_l` model pack on first use. |
| *(implicit, used by insightface)* | **onnxruntime** | the runtime that actually executes the model files. The `buffalo_l` models are `.onnx` files; onnxruntime runs them on CPU (`CPUExecutionProvider`). |
| `import numpy as np` | **numpy** | holds embeddings as arrays and does the match math (a dot product). Also the *storage* format for the index — see ".npz" below. |
| `from PIL import Image, ImageOps` | **Pillow (PIL)** | opens JP/PNG bytes into pixels and applies EXIF rotation so sideways scans aren't mis-read. We hand InsightFace a NumPy array in **BGR** channel order (what it expects). |
| `import yaml` | **pyyaml** | parses `config/people.yaml` into `{label: {person, range}}`. |

Everything lives in one venv, `pixscan_env/`. (`requirements.txt` still lists
`fastapi`/`uvicorn`/`requests` from the abandoned client-server design — unused, trimmable.)

### What `buffalo_l` actually is, and where it lives

`buffalo_l` is not one file — it's a **model pack** InsightFace downloads to
`~/.insightface/models/buffalo_l/` (~275 MB, unzipped from a one-time GitHub download).
Inside are several `.onnx` neural-network files, each a frozen pre-trained model:

| file | job | we use it? |
|---|---|---|
| `det_10g.onnx` | **detector** (SCRFD): finds face boxes + 5 keypoints | yes — locate faces |
| `w600k_r50.onnx` | **recognizer** (ArcFace ResNet-50, trained on WebFace600K): outputs the 512-d embedding | yes — the fingerprint |
| `2d106det.onnx`, `1k3d68.onnx` | facial landmarks (2D/3D) | come along; unused by us |
| `genderage.onnx` | gender + age estimate | comes along; a possible future dating signal |

`faces.get_app()` (in `server/faces.py`) loads this pack **once** and reuses it — that's
the ~20 s startup cost you saw. `app.get(image)` returns one object per detected face; we
read `.bbox` (box), `.det_score` (detector confidence), and `.normed_embedding` (the
512-d fingerprint, already scaled to unit length so a dot product = cosine similarity).

### Step 0 — Activate the python environment
`source pixscan_env/bin/activate`

### Step 1 — build the reference index  (`bin/build-refs.py` → `server/refindex.build`)

```
reference/<label>/*.jpg  ──▶  detect face ──▶  512-d embedding ──▶  data/refs.npz
        (you supply)          (det_10g)         (w600k_r50)          (the "index")
```

- Walks each folder under `reference/`. **`config/people.yaml` is the source of truth**:
  a folder is only used if its name is a declared label there. Stray folders (e.g.
  `tmp/`) are ignored — a safe parking spot for pics you're not ready to use.
- For each photo it detects faces and keeps **one embedding per photo** — the *largest*
  face (references should be single-subject; watch the build log for
  `+N extra face(s) ignored`, which means a reference had extra people and you may want
  to crop it).

The last four lines of `build()` are where the index file is written. Annotated:

```python
E = np.vstack(embs).astype(np.float32)
#   embs is a Python list of N separate (512,) arrays (one per reference photo).
#   np.vstack glues them into ONE (N, 512) matrix — N rows, each a fingerprint.
#   .astype(float32) stores each number in 4 bytes instead of 8 (float64). Half the
#   size, and 32-bit precision is far more than face matching needs.

os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
#   Make sure the data/ directory exists before writing into it (no-op if it does).

np.savez(out_path, embeddings=E, labels=np.array(labels))
#   Write TWO named arrays into one file: the (N,512) matrix as "embeddings" and the
#   parallel list of N label strings as "labels". Row i of embeddings belongs to
#   labels[i]. See ".npy / .npz" below for why this produces a .zip.

return E, labels, skipped, ignored
#   skipped = reference photos with no detectable face; ignored = folders not in
#   people.yaml. build-refs.py prints both so problems surface immediately.
```

Result on the current set: `16 face(s) across 6 label(s) -> data/refs.npz`.

### Why NumPy "makes a zip file" — the `.npy` / `.npz` formats

This trips everyone up. NumPy has two on-disk formats:

- **`.npy`** — NumPy's own binary format for **one** array: a short text header recording
  `dtype` (e.g. `float32`), `shape` (e.g. `(16, 512)`), and byte order, followed by the
  raw array bytes. Self-describing; loads back with zero guessing.
- **`.npz`** — a way to put **several** named `.npy` arrays in **one** file. And the
  container NumPy chose for that is… a plain **ZIP archive**. So `data/refs.npz` is
  literally a zip you could `unzip` to reveal `embeddings.npy` and `labels.npy`. The
  keyword names we passed (`embeddings=`, `labels=`) become the entry names inside.
  `np.savez` stores them **uncompressed** (fast; the bytes are already compact floats).
  `np.savez_compressed` would DEFLATE them — not worth it here.

So NumPy isn't "making a zip" for its own sake; **ZIP is just the bundling format for a
multi-array `.npz`.** Reading it back (`server/refindex.py`):

```python
z = np.load(path, allow_pickle=True)   # opens the .npz (lazy: arrays load on access)
z["embeddings"]                        # the (N,512) float32 matrix
z["labels"]                            # the N label strings
```

`allow_pickle=True` is a safety belt for the string/object `labels` array; the numeric
`embeddings` never needs it.

### Step 2 — scan a photo against the index  (`server/scan.py`, driven by `bin/scan.py`)

For each photo:

1. **Detect + embed** every face (same frozen model).
2. **Match** — one line of arithmetic in `RefIndex.match`:
   ```python
   sims = self.E @ emb        # (N,512) matrix · (512,) vector = (N,) similarities
   i = int(np.argmax(sims))   # index of the best-matching reference
   ```
   Because every fingerprint is unit-length, each entry of `sims` is the **cosine
   similarity** (1.0 = identical direction, 0 = unrelated). `@` is NumPy's matrix
   multiply, so all N comparisons happen in one shot.
3. **Threshold**: accept only if the best score ≥ **0.42**
   (`server/scan.py:DEFAULT_THRESHOLD`). Below it, the face is "unmatched" (a stranger).
   0.42 was calibrated against known photos — real matches scored 0.49–0.78, a look-alike
   cousin 0.37, strangers 0.10–0.21; 0.42 sits in the gap. Re-tune with
   `bin/scan.py --debug` (prints every face's raw score) if you change the reference set.
4. **Relevance**: a face that's large relative to the biggest face in the shot is
   `primary`, otherwise `secondary` (`area_frac` = box area ÷ image area).
5. **Date**: look up the date range of each matched *label* and **intersect** them. Two
   people narrow the window; ranges that can't overlap raise a `date_conflict` flag
   (usually a bad match or mislabel).

The matched label → real `person` (via `people.yaml`), so multiple life-stage labels
collapse to one identity in the output.

### The scan record — two views of the same faces

A record carries **both** a person-level and a face-level view. Neither is derivable from
the other, and they answer different questions:

- **`matchedFaces`** — *who is in this photo*: one entry per **person**, best-scoring face
  wins. Life-stage labels collapse here, so someone matched via both `Dave-Child` and
  `Dave-Adult` is still just one `Dave`.
- **`faces`** — one entry per **detection**, in detector order, carrying the pixel `bbox`
  and either the identity it matched or `null`. This is the view you need to *locate* a
  face rather than merely name it (e.g. to write face regions back into the photo's own
  metadata), and it's the only place an **unmatched** face appears as anything more than a
  count.

```json
{
  "meta": {"model": "insightface/buffalo_l (ArcFace w600k_r50)", "matchThreshold": 0.42},
  "file": "IMG_0991.jpg",
  "imageSize": {"width": 576, "height": 640},
  "overallDateRange": "1999-2004",
  "detectedFaces": 2,
  "unmatchedFaces": 1,
  "matchedFaces": [
    {"person": "Alex", "reference": "Alex-Toddler", "dateRange": "1999-2004",
     "relevance": "primary", "score": 0.697}
  ],
  "faces": [
    {"bbox": [119.1, 194.3, 282.8, 401.1], "detScore": 0.762, "relevance": "primary",
     "person": "Alex", "reference": "Alex-Toddler", "score": 0.697},
    {"bbox": [305.9, 166.5, 472.8, 362.5], "detScore": 0.688, "relevance": "primary",
     "person": null, "reference": null, "score": null}
  ],
  "flags": []
}
```

> [!IMPORTANT]
> **`bbox` coordinates are relative to `imageSize`, not to the file's stored pixel grid.**
> `faces.load_bgr()` applies `exif_transpose()` *before* detection, so a sideways scan is
> stood upright first and the boxes land in that upright space — which for a portrait
> photo is **transposed** versus how the pixels sit in the file. So don't normalize a
> `bbox` against dimensions you read out of the file yourself; divide by `imageSize`, and
> if you're writing the boxes somewhere, declare `imageSize` as the dimensions they apply
> to.

### Flags — when a result needs a second look

Every scan record carries a **`flags`** array. An empty `flags: []` means "nothing
unusual." A non-empty one is pixscan telling you the result deserves human attention.
There are four:

| flag | when it fires | what it usually means |
|---|---|---|
| `date_conflict` | 2+ people matched, but their reference date ranges have **no overlap** (the intersection is empty, so `overallDateRange` is `null`) | almost always a **false-positive match**, or a **wrong date range** in `people.yaml` — the identified people literally could not have shared a photo |
| `duplicate_identity` | 2+ **distinct faces** in one photo matched the **same person** | usually a **false-positive match** — a sibling or cousin clearing the threshold against a real person's reference set. Legitimately fires on collage/album-page scans, photos-of-photos, and mirrors |
| `faces_but_no_match` | faces were detected, but **none** cleared the match threshold | everyone in the shot is a stranger / not in your reference set — *or* a real person is present but under-referenced (too few or poor reference photos) |
| `no_faces` | the detector found **no faces at all** | a landscape, an object, a document, or a scan too degraded to detect — nothing to identify |

**The `date_conflict` case, concretely** — the situation is a genuine impossibility, not a
guess:

```
Dave-Child   2000 ───────────── 2008
Steve-Child                          2012 ───────────── 2020
                       (no overlap)
```

If one photo matches both `Dave-Child` (2000–2008) and `Steve-Child` (2012–2020), those
windows can't intersect — a child of 2000–2008 and a child of 2012–2020 were never the
same age at the same time, so they can't appear together. Rather than emit a
confidently-wrong "collared" date, pixscan sets `overallDateRange: null` and raises
`date_conflict`. It's a valuable tripwire pointing at *something upstream being wrong* —
most often a face that matched the wrong person, or a date range in `people.yaml` that
needs correcting.

**The `duplicate_identity` case, concretely** — an ordinary photograph contains each
person exactly once, so two separate faces both resolving to `Dave` means one of them is
wrong. The likely culprit is a **family resemblance**: the whole calibration gap is narrow
— the look-alike cousin scored **0.37**, only 0.05 below the 0.42 cutoff — so a sibling
clearing the threshold against Dave's reference set is entirely plausible, and in a family
archive it's the single most likely way a match goes wrong. This matters because
`matchedFaces` is deduped per person and
**keeps only the higher-scoring face** — so without the flag, the losing face would vanish
silently and the record would be indistinguishable from a clean one:

```
faces:        [Dave @ 0.66]   [Dave @ 0.51]    ← two different humans
matchedFaces: [Dave @ 0.66]                    ← the 0.51 is simply gone
flags:        ["duplicate_identity"]           ← ...but the tripwire fires
```

The `faces` array is what makes this recoverable: it holds every detection, so you can see
both claims and their boxes and decide which one is the impostor. (The honest exceptions —
where two Daves in one image are *correct* — are collage or album-page scans, a picture
hanging on the wall behind the subject, and mirrors.)

Because flags are just data in the JSON (and appear on the console summary line too), a
batch run is easy to triage: pull every record whose `flags` is non-empty into a review
pile and let the clean ones flow straight through.

### Resources created (so you know what's disk vs. downloaded vs. generated)

| Path | Created by | What it is |
|---|---|---|
| `pixscan_env/` | `python -m venv` + pip | the Python env + heavy libs |
| `~/.insightface/models/buffalo_l/` | first `FaceAnalysis()` call | the downloaded frozen model pack (~275 MB) |
| `reference/<label>/*.jpg` | **you** | input photos you curate (git-ignored) |
| `config/people.yaml` | **you** | truth table: label → person + date range |
| `data/refs.npz` | `bin/build-refs.py` | the generated index (fingerprint matrix + labels) |

### Reference-set guidance

6–8 **varied** photos per label beats many near-identical ones. Because matching takes the
*best* fingerprint across a person's references, variety (angle, lighting, expression,
glasses) raises recall — but a single bad/wrong-person reference can cause false matches,
so curate. Span the age range *within* a stage (a 3- vs 9-year-old differ a lot). Re-run
`bin/build-refs.py` after any change.

## Running it
`scan.py` can read both a directory or an individual file name.  *Only JPG and PNG files
will be scanned if the target argument is a directory.*
```bash
pixscan_env/bin/python bin/build-refs.py               # (re)build data/refs.npz
pixscan_env/bin/python bin/scan.py myDirectory/          # scan, summary per photo
pixscan_env/bin/python bin/scan.py myDirectory/ --json   # full JSON per photo
pixscan_env/bin/python bin/scan.py path/to/IMG.JPG --json   # full JSON for just IMG.JPG
pixscan_env/bin/python bin/scan.py myDirectory/ --debug  # raw scores for tuning
```

To run on another laptop: copy the repo + `config/people.yaml` + `data/refs.npz` there,
recreate `pixscan_env` (`python -m venv pixscan_env && pixscan_env/bin/pip install -r
requirements.txt`), and point `bin/scan.py` at that machine's own photo population.

## Testing

A small regression suite guards against silently breaking matching when you add
references, change the threshold, or upgrade a library. It is **golden-file testing**:
the known-correct answer for each test image is frozen in `tests/testSuite1.json`, and
`bin/run-tests.py` re-scans each image and compares.

```bash
pixscan_env/bin/python bin/run-tests.py          # run the suite (exit 0 = all pass)
pixscan_env/bin/python bin/run-tests.py --bless  # regenerate expectations from output
```

### Layout

```
tests/
  fixtures/         # frozen test images  (git-ignored — personal photos stay local)
  testSuite1.json   # filenames + expected answers  (no image data; committable)
bin/run-tests.py    # the runner: re-scan, compare, print PASS/FAIL, exit non-zero on fail
```

The **fixtures** are just the specific image files a test runs against. They must stay
**unchanged** once their expected answer is recorded — re-cropping a fixture would move
its correct answer and fail the test for the wrong reason. They live in their own folder
and are git-ignored; only the expectations JSON is committable.

### How a test is judged

`testSuite1.json` looks like:

```json
{
  "threshold": 0.42,
  "tests": [
    { "file": "IMG_0009.jpg",
      "_why": "free-text note; the runner ignores unknown keys, so document your fixtures here",
      "expect": {
        "imageSize": {"width": 640, "height": 432},
        "overallDateRange": "1999-2001",
        "detectedFaces": 3, "unmatchedFaces": 0,
        "matchedFaces": [
          {"person": "Buzz", "reference": "Buzz-Adult",   "relevance": "primary",
           "minScore": 0.74, "center": [0.475, 0.229]},
          {"person": "Paul", "reference": "Paul-Toddler", "relevance": "primary",
           "minScore": 0.62, "center": [0.244, 0.512]},
          {"person": "Alex", "reference": "Alex-Toddler", "relevance": "primary",
           "minScore": 0.57, "center": [0.749, 0.503]}
        ],
        "flags": []
      }
    }
  ]
}
```

Four rules keep tests robust instead of brittle:

1. **Subset match** — each `expect` block asserts *only* the fields it lists. Anything not
   mentioned (e.g. `meta`) is ignored, so environmental noise never fails a test.
2. **`minScore`, not exact score** — a face's `score` is checked as *"≥ minScore"*, never
   pinned to an exact value. Scores drift slightly whenever you add a reference photo;
   that's normal, not a regression. (`--bless` sets `minScore` ≈ actual − 0.07.) This is
   **enforced**: writing a bare `score` into an `expect` block is rejected outright, even
   when the value is correct. It would pass on the machine you wrote it on and then fail on
   the next one — scores move by hundredths across a library upgrade or a different CPU,
   and a test that pins one is a slow leak, not a guard.
3. **Order-independent identities** — `matchedFaces` is compared as a *set keyed by
   `person`*: every expected person must appear (right `reference`/`relevance`, score
   above `minScore`) and no unexpected person may. Array order is irrelevant.
4. **`center` is a tolerance band, not a pinned box** — *where* a person's face is, as
   `(cx, cy)` normalized to `imageSize`, checked to within ±0.08 (override per-person with
   `centerTol`). Same spirit as `minScore`: model drift moves a center by ~0.01, whereas a
   botched rotation moves it by ~0.3. Wide gap, so the test is sensitive to the bug and
   deaf to the noise. Taken from `faces[]` (which has the bbox), not `matchedFaces` (which
   doesn't).

`"threshold"` at the top pins the match cutoff so runs are deterministic; you can keep
several suites at different thresholds (e.g. a stricter `testSuite_strict.json`).

### Why `imageSize` and `center` are asserted — the EXIF-orientation trap

These two exist to guard one specific bug, and it's worth understanding because it fails
*silently*: no crash, no exception, no out-of-range value — just face rectangles landing on
the wrong part of the photo.

`faces.load_bgr()` calls `exif_transpose()` before detection, so every `bbox` is in
**upright** space. Delete that call and the boxes are still emitted, still normalized, still
perfectly legal 0–1 coordinates — just wrong. What catches it depends entirely on the
orientation, and **no single assertion covers every case**:

| EXIF Orientation | dims swap? | caught by |
|---|---|---|
| 6, 8 (rotate 90° either way) | **yes** — 3088×2316 → 2316×3088 | `imageSize` |
| 3 (180°) | **no** — identical either way | **`center` only** |
| 2, 4, 5, 7 (mirrored) | mostly no | `center`, and only if the face is off-axis — **known gap** |
| 1 / absent | n/a — transpose is a no-op | nothing to catch |

The 180° case is the nasty one and the reason `center` exists. Flip a photo 180°, and
`imageSize`, `person`, `score` *and* `flags` all come out **byte-identical** to the correct
run. Only the box moves, point-reflected. A suite asserting everything *except* geometry
goes fully green on a build that mislocates every face it finds.

> [!TIP]
> **Don't assume identity catches it.** A face survives rotation better than you'd expect:
> a 180°-flipped face still matched at **0.675**, comfortably above the 0.42 threshold. So
> "we still found Buzz" proves nothing about whether we found him *in the right place*.

**If you add an orientation fixture, put the face off-centre.** A 180° flip maps a center
`(cx, cy)` to `(1−cx, 1−cy)` — so a face near the middle of the frame maps almost onto
itself, and the assertion has nothing to bite on.

### What the fixtures cover

Fixtures aren't interchangeable; each earns its place by exercising a path nothing else
reaches. The non-obvious ones:

| fixture | what only it covers |
|---|---|
| `IMG_1197.jpeg` | **Orientation=6** (portrait iPhone). Dimensions swap → `imageSize` bites. |
| `IMG_1198.jpeg` | **Orientation=3** (180°). Dimensions *don't* swap → only `center` bites. Face deliberately off to the left. |
| `IMG_1182.jpeg` | **Zero faces** (guitar strings). The only fixture with `detectedFaces: 0`, so the only one exercising the empty-detection path: `max_area` falling back to its `0.0` default, the per-face loop never running, `intersect([])` → `None`, and the `no_faces` flag. Remove `default=0.0` from `scan()`'s `max()` and this fixture raises `ValueError` — which in a 1000-photo batch is a **crash**, not a bad record. Your corpus is guaranteed to contain landscapes, documents and blank album backs. |
| `IMG_3775.jpg`, `Photo 6.JPG` | Faces detected but matching **nobody** → `faces_but_no_match`. |

### The `--bless` workflow

Authoring expectations by hand is tedious, so `--bless` writes `testSuite1.json` from the
*current* scan output of every image in `tests/fixtures/`. The intended loop is:

1. Drop new known-answer images into `tests/fixtures/`.
2. `bin/run-tests.py --bless` to generate a first-cut suite.
3. **Eyeball it** — confirm each expectation matches ground truth you actually know, trim
   anything you don't want asserted.
4. Commit the JSON. From then on, plain `bin/run-tests.py` guards those answers.

Blessing records *what the code currently does* — so only bless when you've verified the
current output is correct, otherwise you're freezing a bug as the expected answer.

**What survives a bless, and what doesn't.** The split is: `expect` is machine-derived and
gets **rewritten**; everything else on a test entry is human-authored and is **carried
forward**, keyed by filename. So your `_why` notes survive a regeneration — they aren't
recoverable from a scan, and losing them silently would be worse than useless.

`expect` genuinely is rebuilt from scratch, though, so a hand-trimmed `minScore` *is* reset
to `actual − 0.07`. If you've deliberately loosened one, re-trim it after blessing.

Blessing emits `imageSize` and `center` — it has to, or a regenerated suite would silently
drop the only assertions guarding the orientation path (see above) and go green on a build
that mislocates every face box.

> [!WARNING]
> **`--bless` scans whatever is sitting in `tests/fixtures/`, and freezes its answer as
> ground truth.** Drop a stray image in that folder and the next bless quietly enshrines
> whatever the scanner happened to say about it — no review, no prompt. Keep the folder
> clean: it is the fixture *set*, not a scratch directory.
