# reference/ — your labeled training faces

Create one folder per **label** (person at a life stage) and drop a handful of clear
face photos of that person-at-that-stage inside. The folder name must match a key under
`labels:` in `config/people.yaml`.

```
reference/
  person1_baby/    IMG_001.jpg  IMG_002.jpg ...
  person1_child/   scan_014.jpg ...
  person2_adult/   ...
```

Tips for good matches:
- 3–10 photos per label is plenty; more helps a little.
- Prefer images where the face is reasonably large, front-ish, and in focus.
- One person per reference photo is ideal (avoid group shots as references).
- The actual image files are git-ignored on purpose — they never get committed.

When you add/rename labels here, keep `config/people.yaml` in sync, then rebuild the
index with `bin/build-refs.py`.
