# Intelligent correction R&D — checkpoint 1

This extends the automatic optimizer without changing any original HTML, reference,
or CSS preview. Original objective remains mean absolute RGB error (0–255).
The guided mode classifies residuals as **hypotheses**, not proven CSS causes.

- 1×, 2× and 4× box-filter residual measurements; bounded alignment hypotheses.
- Rank the complete existing corrective strategy set per card. No option is skipped.
- Persistent, versioned aggregate memory of measured, selected and rejected strategies.
  It records only successful validated runs; cached measurements do not increment evidence.
  Reproducibility requires the starting memory, recorded in search trace.
- Bounded cache (16 exact CSS states in a fixed input/browser search) avoids duplicate
  rendering. Independent final replay and mobile/interaction checks never use the cache.
- All prior safeguards remain. Guided proposal ordering can converge to a different
  local minimum, so passing original-preview gates alone is not grounds for promotion.

Run on a fresh result directory after `python visual/run.py`:

```sh
python visual/benchmark.py
```

The benchmark runs legacy and guided search on the same reference, preview and browser,
preserves legacy evidence in visual-results/legacy, and emits benchmark.json.
Promotion requires both sets of guards to pass, no full-frame or individual card
regression relative to legacy, and no increase in actual search renders.
The run fails the promotion gate if either role misses this standard; this is
intentional. Nothing is automatically merged or applied to original files.

For isolated guided exploration: `python visual/optimize.py --strategy guided --memory visual-results/correction-memory.json`.
The CLI default remains legacy. Run either in a fresh or explicitly copied result
directory; optimizer outputs of identical names are overwritten.

## Evidence at this checkpoint

- Recovered prior accepted checkpoint: PR #1, commit 11ed7bba93979714f549d93f00f843ace5dc9ecf.
- Recalculated archived RGB error: Student 19.534149 original → 17.896471 preview →
  15.993398 automatic; Teacher 26.221052 → 24.861269 → 20.138056.
- Independently verified original hashes, exact derivative patch bytes, protected
  pixels and all three mobile screenshot pairs in the old run.
- All 24 local unit tests pass. Three synthetic held-out translation fixtures
  each recover an exact image match with 18 actual search renders rather than 26
  (30.77% fewer renders); these fixtures are not evidence of real-world speedup.
- Browser executable unavailable in current local workspace. Actual guided
  dashboard quality and efficiency are pending live CI benchmark.

## Next phase

If guided is not promotion-eligible, compare diagnostics and traces to understand
why; keep the legacy result as the reference. Improve causal diagnosis and
candidate ranking before broadening the patch space. Colors, imagery, backgrounds,
container positions, additional UI types and physical devices remain out of scope
for this initial increment. Use unseen original designs as independent tests
before asserting portability.
