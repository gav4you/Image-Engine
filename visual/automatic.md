# Automatic card refinement

The optimizer takes a working HTML dashboard, its target design and its earlier renders. It discovers the lower cards, estimates corrections, renders each proposal in Chrome and exports a separate preview only if the combined result passes. The original HTML and the previous preview are left intact.

## Run

Run the commands from the [repository setup](../README.md) through `python visual/run.py` first. Use the same browser build and environment for both stages.

```sh
python visual/optimize.py
```

To repeat just one role or adjust the search budget, use `python visual/optimize.py --role Teacher --passes 8`. The default budget is ten passes. The pass limit accepts values from 1 to 12. A short budget can end before the smallest steps. The GitHub workflow runs both roles on each pull request to main.

## How a correction is learned

1. **Identify the cards.** The browser reads the live DOM of each archive version. Each visible panel with a direct heading has a name, bounds, content groups, computed text styles and controls. The optimizer selects full panels inside the configured lower-card band and rejects overlapping regions and ambiguous titles.
2. **Look for stronger earlier examples.** For each component, compare its fixed present-day rectangle to the same coordinates in previous renders of that role. Exclude pages with script or asset failures. Require matching heading text and an overlap of at least 60% of the larger card. If an earlier render scored better, try its measured typography on the current DOM. At most three distinct sets of bounded changes are tested. A historical score alone cannot select a rule.
3. **Estimate displacement.** Slide the rendered heading and content patches across the reference within eight pixels, first on a two-pixel grid and then at one-pixel resolution. Prefer shorter displacements on ties. Apply each estimate as editable CSS before first paint. Every candidate gets a fresh browser context to keep paint order consistent.
4. **Refine against the current winner.** Test both directions for horizontal and vertical motion, heading size and letter spacing, and label and detail sizes. Movement steps shrink from four pixels to two to one. Limit total movement to ten pixels per axis, font size changes to three pixels and spacing changes to one pixel. Stop after a full unit-step pass with no improvements or at the configured budget. This is a local search, with no guarantee of a global optimum.
5. **Reject regressions.** The objective is mean absolute RGB error in the whole card. Each accepted step must reduce it by at least 0.02 on the 0–255 scale. A candidate cannot move its container, increase measured clipping or sibling overlap, or lose reachable controls. Non-overlapping cards can be tested together. If a group of edits changes protected pixels, the engine rejects that render and retries promising proposals in smaller batches. A retry counts as a new measurement in the trace. The winners must reproduce their individually measured scores when combined.
6. **Replay independently.** Load the combined HTML twice in fresh contexts. Both frames must reproduce the optimized image exactly. Reload the starting preview and compare it with the earlier baseline. Reject any pixel change outside the card rectangles, any individual card regression or a failure to improve the whole page. Require matching mobile screenshots at 320, 360 and 390 CSS pixels, plus the browser interaction checks. Click every action within the cards, verify the corresponding dialog title and focus return, and toggle each checkbox twice.

## Search behavior in previews

The original Enter handler opens the results dialog on keydown. Chrome can then activate the newly focused close button on the same keystroke. The old content-only test could read the text inside a hidden dialog. Generated previews cancel that default action in the existing search handler. Tests require a visible dialog with the correct title and exact course result after two animation frames. They also wait for each dialog close event before starting the next interaction. This behavior fix is applied before the CSS search. The archived HTML remains unchanged.

## Evidence in visual-results

| File suffix | Contents |
|---|---|
| `-preview.html` | Starting preview with the previously validated heading, shortcut and mobile rules |
| `-auto.html` | Standalone preview with the new CSS inline |
| `-auto.css` | Only the generated changes, scoped to the desktop DOM of this version |
| `-auto.png` | Verified desktop screenshot |
| `-search.json` | Source hashes, geometry, historical candidates, each proposal, rejection reasons, accepted rules and final checks |
| `automatic.md` | Full-page and per-card scores for this run |

The adaptive step uses the existing HTML structure. It cannot invent missing screens, assets or application behavior. New layouts need matching DOM adapters, reference regions and interaction checks. Scores are measured on the same designs used for search. Mobile checks exercise Chrome at simulated widths and do not establish physical-device compatibility. No training weights or private research documents are needed.
