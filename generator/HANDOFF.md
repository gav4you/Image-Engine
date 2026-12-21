# Handoff: generator work in progress (2026-12-21)

The session that wrote this ran out of credit and is handing over to a fresh
one. Read this first, then fold what is still true into `README.md` and
delete this file before PR #3 leaves draft.

## Where things stand

- Branch `claude/upbeat-volta-s8dvqn`, draft PR #3 into `test/image-roundtrip`.
  PR #1 (`test/image-roundtrip` → `main`) belongs to the owner and stays
  open; do not merge it.
- d731d7e (typeface rebuild, glyph checks, per-word moves) passed CI, and its
  CI scores matched local runs exactly: Student 4.193 MAE / 88.8% text
  recall, Teacher 5.320 / 96.3%, Rabbi 3.693 / 96.5%, Staff 5.078 / 92.4%;
  prototypes 19.531 / 26.222. The README describes that commit.
- The commit that adds this file brings two changes that the README does
  not cover yet:
  1. **Seeded colour split** (`segment.split_component`). `cv2.kmeans` with
     k-means++ draws from OpenCV's process-wide generator, so a page built
     second in a process (as `run_all.py` does) got different containers
     from the same page built alone. It now resets the seed per call and
     takes 10 attempts. This moves every page's numbers a little (see below);
     the committed numbers in the README came from the old, order-dependent
     behaviour.
  2. **Raster growth** (`segment.grow_rasters`, called in `build.py` after
     the last `reach_edges`). Teacher's hero photo stopped at y=306, but its
     soft fade runs under the row of tiles to y≈363, so the page colour
     showed as a white band (about 0.45 MAE). Each raster side now moves
     outward while most uncovered pixels beyond it still differ from the
     plate by more than 12; lines mostly covered by containers are crossed
     without counting; a side stops at solid containers ahead covering half
     of it, at its holder's edge, or after 64 px. Inpainted glyph pixels never
     count as residue. Grown boxes are merged (`merge_boxes`, gap 0) and
     small containers now inside a picture are dropped again.

## Measurements (local, same Chrome 158.0.8127.88, 1536×864, DPR 1)

| Run | Student | Teacher | Rabbi | Staff |
|---|---|---|---|---|
| d731d7e via run_all (order-dependent seed) | 4.193 / 88.8 | 5.320 / 96.3 | 3.693 / 96.5 | 5.078 / 92.4 |
| growth, order-dependent seed, each page alone | 4.165 / 88.8 | 4.854 / 96.3 | 3.664 / 96.5 | 5.086 / 91.4 |
| seed reset per call, 3 attempts, no growth | 4.332 / 92.3 | 5.329 / 96.3 | 3.704 / 96.5 | 5.109 / 91.4 |
| main-axis start instead of k-means++, no growth | 4.971 / 88.3 | 5.325 / 96.3 | 3.693 / 96.5 | 4.954 / 92.4 |
| seed reset per call, 10 attempts, no growth | 4.328 / 91.8 | 5.341 / 96.3 | 3.687 / 96.5 | 5.109 / 91.4 |
| **seed reset, 10 attempts, growth (this commit)** | **4.313 / 91.8** | **4.884 / 96.3** | **3.646 / 96.5** | **5.097 / 91.4** |

MAE / text recall %. The colour split alone swings Student and Staff by up
to 0.6 MAE: some components (Student's lower content area, Staff's card
row) have two near-equal k-means optima, and even 30 attempts land on
different ones for different seeds (measured on saved plates). The split
decides whether cards survive as containers.

## Findings this round (not in the README yet)

- **Second word-nudge pass with the rebuilt fonts** (tried, dropped): MAE
  −0.065 (Student) and −0.09 (Teacher), but Teacher's recall fell
  96.3 → 93.5% and word offsets grew (0.54 → 0.84 px).
- **Kerning learned from the picture** (measured, not built): letter-pair
  means explain only 9–17% of neighbouring letters' offset variance
  (leave-one-out); rms offset 0.30 px. Not worth it.
- **Lettering error budget** (absolute alpha error per letter, rebuilt
  glyphs only): actual 0.076 / 0.085 (Student / Teacher); shape variation
  between instances of one character, after alignment, 0.063 / 0.064. One
  glyph per character is close to its limit. Tracing the outline at a lower
  coverage level (bolder) is worse: LEVEL 0.45 / 0.40 / 0.35 gave Student
  4.201 / 4.306 / 4.555 and Teacher 5.371 / 5.547 / 5.829 against 0.5's
  4.193 / 5.320.
- **'M' is the worst letter** (about 3× the average error per letter). The
  picture's M is about 10% narrower than IESans's, and IESans's advance is
  kept, so the following letter starts too far right. M400 and M500 are also
  rejected by the glyph check, because the template window catches a sliver
  of the next letter (parts 2 vs 1, IoU 0.39). Learning advance widths from
  the picture (registration search is only ±1 px, too narrow for this) and
  clipping the template at the next letter's claim would address both.
- Remaining error by region on d731d7e (MAE units): text 2.37 / 2.88 / 2.14 /
  3.27; box edges 0.69 / 1.04 / 0.50 / 0.57; rasters 0.34 / 0.23 / 0.29 /
  0.49; the rest 0.79 / 1.17 / 0.76 / 0.75 (Student / Teacher / Rabbi /
  Staff). Raster growth removes most of Teacher's "rest" excess.

## Next steps, in order

1. Check that CI reproduces the last row (it builds with `run_all.py`; with
   the seed reset, page order no longer matters), and record the CI numbers.
   Raster growth alone, with the same seed: MAE −0.015 / −0.457 / −0.041 /
   −0.012, recall unchanged on all four pages. Add a unit test for
   `grow_rasters` (a fade strip under a row of cards grows; a card face with
   text does not; a solid card ahead stops it). Update the README: results
   table, "what changed the score", CI paragraph, files table, known
   failures.
2. Make the colour split's choice robust instead of seed-luck: e.g. among
   candidate splits (k-means++ seeds, main-axis start), keep the one whose
   connected parts a plane explains best, or keep the component whole when
   the candidates disagree. Measure all four pages.
3. Learn advance widths per character from the picture; fix the M sliver.
4. Split a trailing icon off an OCR word box (Teacher's "24 >" is read as
   "24" with a 36 px box; the chevron is erased and "24" stretched).
5. Typeface size classes (templates per size band), task #22.

## Open questions for the owner (unanswered)

Text over photos: keep it in the picture or as live DOM text? May MI-GAN
(MIT, 28 MB ONNX) be downloaded and tested? Add the font setting to
`visual/run.py`? Also: the ForX v0.17 zip (never arrived), Hebrew/RTL scope,
10–20 labelled samples, whether a cloud vision model is allowed, and whether
the other Drive DorShav pictures (1672×941) may be used as test pages.

## Rules that still apply

`AGENTS.md`; Rabbi and Staff only as labelled holdouts; pages go to
`visual-results/generator/` and are not committed; push only to this branch;
commit trailers and PR footer as before; no model names in pushed text; draft
PRs; never skip tests or push empty commits. Run at most two browser builds
at a time (four plus Tesseract got processes killed for memory). ONNX or
safetensors weights only; check licences first.
