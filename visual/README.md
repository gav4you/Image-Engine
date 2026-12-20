# DorShav visual comparison

[First passing run](https://github.com/gav4you/Image-Engine/actions/runs/50601892214) · [All 30 original scores](baseline.md) · [Student CSS](student.css) · [Teacher CSS](teacher.css)

## What changed

| Preview | Full-frame error | Heading error | Shortcut band error | Reduction in full-frame error |
|---|---:|---:|---:|---:|
| Student v25 | 19.534 → 17.896 | 29.106 → 14.318 | 25.252 → 12.949 | 8.38% |
| Teacher v05 | 26.221 → 24.861 | 31.738 → 22.930 | 32.228 → 23.909 | 5.19% |

Each number is the mean absolute difference over red, green and blue channels on a 0–255 scale. A score of zero means identical RGB pixels. The percentages describe the relative drop in this error. The measurements cover a single desktop size and the same references used to select the CSS. They cannot establish visual equivalence, usability or performance on other devices.

The Student shortcut labels sat about 10 pixels too low. Shrinking the image boxes from 59 × 49 to 49 × 40 pixels and adjusting padding and label spacing brought both rows closer to the reference. Teacher buttons previously centered each icon and label together, which raised the icons above two-line labels. A consistent image height and a separate, centered label area let every icon start at the same height.

The desktop greeting moved 4 pixels left for Student and 6 pixels left for Teacher. Both moved 3 pixels up. Student letter spacing changed to −1.2 pixels. The [exploratory run](https://github.com/gav4you/Image-Engine/actions/runs/50601168532) tried 23 settings per heading. That run failed repeatability and Teacher phone fit. Subsequent runs apply fixed rules before rendering each independent page.

## How to read the evidence

1. **Inputs.** `originals.json` records SHA-256 values for the 30 HTML files and five design uploads. The Student target is `21320(7).webp` and the Teacher target is `21325(7).webp`. Keep these files unchanged.
2. **Capture.** Headless Chrome at 1536 × 864, device scale 1, sRGB, English (US) and UTC. Requests from the pages are blocked. Wait for fonts, image decoding and two animation frames. The reference stays at native size. The initial passing run used Chrome 158.0.8127.88 on Linux.
3. **Regional scores.** `run.py` defines disjoint bands covering the entire frame. The heading is a separate diagnostic inside the hero. The Teacher shortcut band also contains the weekly summary. Full-frame error uses every pixel once.
4. **Repeatability.** Render original twice, candidate twice, then original twice. Each load starts in a new browser context. All four originals must match pixel for pixel and the two candidates must match. A fresh original tests reversibility by omission of the stylesheet.
5. **Acceptance.** Each targeted region must improve by at least 0.25 channel units and the full frame must improve. This is an engineering threshold chosen for these trials. Any pixel change outside the allowed paint regions fails. Mobile uses layout and interaction checks because a matched mobile design was unavailable.
6. **Shadow check.** [An earlier run](https://github.com/gav4you/Image-Engine/actions/runs/50601590107) caught a one-level color change at y = 190 beneath the Student heading. The heading score still ends at y = 189. Its allowed paint region includes the extra shadow row. Hiding both headings while preserving layout must eliminate every difference outside the shortcut band. Both roles passed this independent check.
7. **Interaction checks.** Test six actions and their dialog headings, focus return, search, the mobile menu, mode changes and horizontal fit at 320, 360 and 390 CSS pixels. Check that the view switch clears all panels. The original Teacher page measured 328 pixels at a 320-pixel viewport. A flexible grid and a wrapping weekly summary brought it to 320. Both previews place the mode switch below the panels.

## Findings from the archive

Student v11 had the lowest original full-frame error (18.823), but its view switch failed during initialization. Student v15 had the lowest score among Student originals without a recorded load error (19.082). Teacher v04 led the Teacher series (25.909). Both new previews improved on those scores. Only the latest originals and previews received the full set of control checks.

Student v06–v13 place the switch after the script that sets its click handler. The runner compares each original with a temporary copy that moves only the button before the script. See `order_trial` in `history.json` for each pair. The archived error remains visible in the results.

## Remaining differences

The lower cards have the highest remaining mean error among the measured bands in both previews. Teacher v04 scored 25.834 on this band and v05 scored 27.612. Measure the individual cards before selecting another change. This run covers Chrome with simulated viewport changes. Physical Android, iOS, other browser engines and real services are outside its scope.
