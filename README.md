# Image-Engine

This repository tests DorShav dashboard prototypes against their supplied designs.
It also checks whether decoded color and transparency survive a PNG round trip.

- [30 original HTML files](html/) cover Student v01–v25 and Teacher v01–v05. The sequence follows the archived filenames. Several internal page titles are stale.
- [Reference images](fixtures/source-of-truth/) include Student, Teacher, Rabbi and Staff. The two Student reference files have the same bytes. Rabbi and Staff have no corresponding HTML series in this test.
- [Visual tests and CSS](visual/) render the entire history and apply changes to separate copies of Student v25 and Teacher v05.
- [Other fixtures](fixtures/) preserve earlier captures for historical review. Phone screenshots with browser controls have different framing from the desktop designs.

## Automatic CSS refinement

The [card optimizer](visual/automatic.md) uses the archived renders and the reference image to generate and test new CSS. It produces a separate `-auto.html` for each successful dashboard along with the rules, trial history and a per-card report. The earlier `-preview.html` files remain available for comparison.

## Inspect a run

Open **DorShav visual tests** under the pull request checks. The summary shows all 30 scores. Download the **visual-results** artifact within 14 days to inspect the screenshots and JSON records. Each passing candidate produces a standalone HTML preview. Open it locally, then use **Mobile view** to switch out of the scaled desktop reference layout. The dashboards use fictional examples and have no live accounts.

## Reproduce the checks

Use Python 3.12 in a fresh environment with Chrome or Chromium installed, or install Playwright Chromium as shown here. Run from the repository root.

```sh
python -m pip install -r visual/requirements.txt
python -m playwright install chromium
python -m unittest -v test_png
python -m unittest discover -s visual -v
python check_images.py fixtures
python visual/run.py
python visual/optimize.py
```

The visual runner prefers the system Chrome, then Chromium, then Playwright's bundled browser. The hosted runner uses Ubuntu 24.04. Browser builds and installed fonts can vary. Check `environment.json` before comparing runs. Use an empty `visual-results/` directory for a new run.
