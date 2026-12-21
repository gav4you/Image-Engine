# Image-to-website generator

This folder holds an R&D generator that turns a picture of a website (the
ChatGPT-made DorShav dashboards in `fixtures/source-of-truth/`) into one
self-contained HTML page. Text and controls are real DOM: text is live text
in embedded fonts and surfaces are CSS boxes. Only pictorial regions, such as
photos, avatars and icons, are cropped from the picture as images. The
reference images are only read.

Status: **built, static-validated (unit tests) and browser-rendered.** Not
owner-reviewed, owner-approved or production-authorized. The output is a
pixel-faithful static page at 1536×864, not a responsive layout.

## Run it

You need Python 3.12 or later, Chrome or Chromium, and Tesseract 5
(`apt-get install tesseract-ocr`). Run from the repository root.

```sh
python -m pip install -r generator/requirements.txt
python -m unittest discover -s generator -v
python generator/run_all.py [--reader ppocr]   # all four references + prototypes
python generator/build.py DESIGN.webp --out DIR [--title TEXT] [--holdout] [--reader ppocr]
python generator/evaluate.py PAGE.html REFERENCE.webp [--ocr]
python generator/ocrbench.py OUT.json --synthetic 22 [PAGE.html ...]   # text readers
```

`--reader` picks the text reader for the build: `tesseract` (the default)
or `ppocr`, PP-OCRv6 through RapidOCR. The requirements install RapidOCR
3.10.1, whose wheel carries the PP-OCRv6 small models, and onnxruntime to
run them on the CPU, so nothing is downloaded at build time. Scoring always
reads with Tesseract, whichever reader built the page.

`run_all.py` writes one folder per design to `visual-results/generator/`.
Each folder holds `index.html`, `render.png`, `plate.png` (text removed),
`containers.png` (boxes only), `diff.png` and `report.json`. The run also
writes `summary.md` and `summary.json` and screenshots of the two prototypes.
It fails if a generated page misses its regression limits: MAE ≤ 10, text
recall ≥ 75% and raster coverage ≤ 40%. The limits leave room for browser
and font differences between machines. The **Image-to-website generator**
workflow runs the tests and `run_all.py` on every pull request. It uploads the
folder as the `generator-results` artifact, kept for 14 days.

Rabbi and Staff are held out. They are built only as **engine test
artifacts**, to measure the generator on designs it was not tuned on. Those
pages say so in their title and description and carry `noindex`. They are not
role builds.

## How it works

The generator works by analysis by synthesis. Every estimate is checked by
drawing it in the same headless Chrome that scores the page.

1. **Read text** (`ocr.py`). Tesseract runs on the picture at 2× scale in
   grey and in inverted grey. Adaptive-Otsu and Sauvola passes add only
   confident words of four letters or more. With `--reader ppocr`, PP-OCRv6
   reads the lines instead. Its per-character boxes split each line into
   words at spaces and at separator symbols (•, ·, |, →, › and the like),
   which it otherwise glues to the word before. Each word's line-height box
   is then snapped to its glyphs. The background comes from the box's own
   border, not a wider region whose edge could fall on a button's rim. Each
   ink component goes to the nearest word or separator on its line, and a
   word keeps those within 0.6 of a character's width of its box. Either
   way, each word's glyph mask, ink box, ink colour and background colour
   are measured from pixels.
2. **Verify words** (`textfit.py`). Each word is drawn with canvas
   `fillText` and correlated with the design's own glyph coverage. Icons read
   as text ("eee" from a dot grid, "B" from a notes icon, "afl]" from a bar
   chart) fail the check and stay in the picture.
3. **Remove text** (`segment.py`). Verified glyphs are inpainted (Telea),
   leaving the *plate*.
4. **Find containers.** An edge map splits the plate into flat components.
   Each component's fill is fitted as a solid colour, a two-stop linear
   gradient or, for strips, a multi-stop gradient from a median colour
   profile. Shapes are fitted as rounded rectangles with per-corner radii;
   clean shapes keep their full bounds, so circles stay circles. Box edges
   snap to where the median edge profile changes, and a one-pixel ring
   becomes a border. A `box-shadow` is fitted with an erf model when the
   surround allows. Headers and sidebars grow along their own colour, follow
   soft gradients and jump to the frame edge past avatars. Smaller pieces of
   the same surface join the strip. Containers nest by containment.
5. **Find images.** The containers are rendered and the residual against
   the plate marks pictorial regions. Inside containers only textured residue
   counts. Regions merge only when the union adds little empty area, then
   reach across the edge band to the nearest container edge. Each region is a
   lossless WebP crop of the plate.
6. **Fit text.** Canvas metrics at 100px give size, letter spacing, word
   spacing, pen position and baseline analytically. Size and baseline are
   character-weighted medians over words, so an icon read as "Q" cannot
   inflate a line. Each weight is drawn over the text-free plate in the
   line's colours and compared with the design after a 2px Gaussian blur.
   The closest weight wins, and a lighter one within 3% of it is preferred.
   Each word is then centred on its own ink box in the design. Its letter
   spacing may move up to 0.04em from the line's towards the word's width,
   and no word comes nearer its neighbour than 0.25em, about a space.
   Whole-page renders then refine all lines at once: ±1px offsets, ±4% size,
   letter spacing and half-pixel moves. Words are placed from their boxes
   again after every change, so a size change cannot push them into each
   other.
7. **Write the page** (`emit.py`). Every element is absolutely positioned
   inside its innermost container, so the DOM nests like the design. Text
   paints above images and boxes. Each word is a span at its own offset;
   the spaces stay in the text, so a line still selects and copies as one
   line.

Fonts are Lato 2.015 subsets renamed **IESans**, because Lato has a Reserved
Font Name under the OFL. `fonts/build_fonts.py` rebuilds them from the system
Lato. See `fonts/OFL.txt` for the licence. Embedded fonts keep scores
reproducible: with system fonts the same page drifted by up to 1.28 MAE.

## Scoring contract

Scores use the capture contract of `visual/run.py`, with text rendering
pinned:

- headless Chrome at a 1536×864 viewport, device scale factor 1, en-US, UTC
- reduced motion, service workers blocked, every network request aborted
- `--disable-gpu --force-color-profile=srgb`, plus `--disable-lcd-text` and
  a fontconfig file that draws text unhinted and in greyscale
- capture after fonts, decoded images and two animation frames
- each evaluation in a fresh browser context

The last rule matters. The two prototypes declare the same font family with
different files. In a reused context the Teacher prototype scored 26.608
instead of 26.225.

Pinned text rendering matters too. Chrome draws text as the system's font
configuration says. The GitHub runner's, Ubuntu's defaults, asks for
subpixel (LCD) antialiasing and slight hinting. The container these
numbers come from assigns greyscale and no hinting. Under the runner's
settings, the generated pages' text gets orange and blue fringes, the text
colour score rises from about 2 to about 8 ΔE00, and the build itself
changes, because it draws text in the browser to verify and fit words.
With those settings copied into a fontconfig file here, the code before
the pin built pages byte-identical to the runner's, with the same scores
(Student 6.039 instead of 5.703). So the settings explain the whole gap
between CI and local numbers for generated pages; CPU differences played
no part. The browser now gets a fontconfig file that keeps the system's
fonts and assigns unhinted greyscale text, and `--disable-lcd-text` covers
systems without fontconfig. Under the runner's settings the pages are then
byte-identical to the ones built here.

- **MAE:** mean absolute RGB error (0–255) against the reference.
- **Raster coverage:** share of the frame whose topmost painted layer is an
  image (`img`, canvas, video or `url()` background). It is sampled with
  `elementsFromPoint` on a 4px grid, so any page can be scored this way.
- **Text recall:** share of the reference's OCR words that the render's OCR
  finds with the same text at an overlapping place (IoU ≥ 0.3). It always
  uses the two-pass OCR it was defined with.
- **Word scores after Design2Code** ([Si et al. 2024](https://arxiv.org/abs/2403.03163),
  reimplemented from the paper). The OCR words of the
  reference and of the render are paired one-to-one with the
  Jonker-Volgenant algorithm (scipy's `linear_sum_assignment`). Pairs need a
  character Dice similarity of at least 0.5 and centres within 10% of the
  page width, and the nearer word wins among repeats.
  - **Matched text area:** the paired words' ink area over all words' ink
    area, on both sides. Design2Code calls this Block-Match.
  - **Text offset:** the mean centre offset of paired words in pixels, the
    larger of x and y. This is Design2Code's Position, in pixels.
  - **Text colour ΔE00:** the mean CIEDE2000 difference between paired
    words' ink colours.

  In the paper's human study, Block-Match, Position and Color each predicted
  which page people preferred (logistic coefficients 0.74, 0.76 and 0.35).
  Text similarity did not (−0.35), so it is reported only in `report.json`
  as `text_dice`.

## Results

Measured 2026-12-21 in headless Chrome for Testing 158.0.8127.88. Other
tools: Playwright 1.55.0, Tesseract 5.3.4, Python 3.13, viewport 1536×864 at
1×. The source is this branch on top of `test/image-roundtrip` at 91ed03c.
The references are unchanged (`sha256sum -c fixtures/SHA256SUMS` passes).

| Page | Kind | MAE | Raster coverage | Text recall | Matched text area | Text offset | Text colour ΔE00 | DOM text chars |
|---|---|---|---|---|---|---|---|---|
| Student `21320(7).webp` | generated | **5.703** | 29.5% | **89.2%** | 95.8% | **0.67 px** | **2.20** | 945 |
| Teacher `21325(7).webp` | generated | **6.710** | 29.8% | **93.8%** | 94.0% | **0.69 px** | **2.38** | 1186 |
| Rabbi `21326(1).webp` | engine test artifact (holdout) | **5.512** | 32.4% | **94.5%** | 93.8% | **0.82 px** | **2.07** | 878 |
| Staff `21327(1).webp` | engine test artifact (holdout) | **6.505** | 31.6% | **87.0%** | 95.5% | **0.83 px** | **2.31** | 1310 |
| Student v25 | hand-made prototype | 19.535 | 7.3% | 48.4% | 94.0% | 14.48 px | 4.91 | 1081 |
| Teacher Go v05 | hand-made prototype | 26.225 | 22.8% | 32.6% | 94.4% | 13.46 px | 5.11 | 1284 |

The word scores (see the scoring contract) agree with MAE and text recall.
The generated pages' words sit under a pixel from the reference's words and
differ in colour by about 2 ΔE00. The prototypes' words are 13–15 px away
and about 5 ΔE00 off. Matched text area hardly separates the pages
(94–96%): it counts a word as matched anywhere within 154 px, and the
prototypes carry nearly the same words in roughly the same places.

The CI run on the hosted ubuntu-24.04 runner uses the same Chrome build
(158.0.8127.88), Tesseract and Python packages, with Python 3.12. Since the
text rendering was pinned (b870b65), it builds the four pages byte for byte
as here and scores them exactly as in the table above. Its prototype scores
are 19.531 and 26.222.

Before the pin, the runner drew text its own way (see below). Before the
weight change (67e386c), after it (6030f0f) and after the word step
(e53569e; 0c1cf1d and fe83401 scored the same) it measured:

| Page | MAE | Text recall |
|---|---|---|
| Student | 7.424 → 6.935 → 6.039 | 90.2% → 90.7% → 89.7% |
| Teacher | 8.074 → 7.738 → 6.929 | 88.8% → 87.2% → 92.6% |
| Rabbi | 6.626 → 6.258 → 5.826 | 86.9% → 89.0% → 95.9% |
| Staff | 7.870 → 7.346 → 6.808 | 81.2% → 81.6% → 85.5% |

The prototypes scored 19.534 and 26.221 MAE on CI in those runs.

Each machine reproduces its own numbers exactly. Until the text rendering
was pinned (see the scoring contract), the runner drew text with subpixel
antialiasing and slight hinting, so it built slightly different pages:
Teacher's had 42 containers and 125 images on CI, and 43 and 121 here.
Copying the runner's font settings here reproduced its pages byte for byte,
so CPU differences played no part. With the pin, both machines build the
same pages. The prototypes still differ by a few thousandths of MAE
between the machines, because some of their characters, such as "✓", fall
back to system fonts that differ. The regression limits leave room for
such differences.

The `visual/` optimiser's best CSS refinements of the prototypes score
15.99 (Student) and 20.14 (Teacher). On the two roles with prototypes, the
generated pages have 3.4 to 3.9 times lower MAE and 1.8 to 2.9 times the
text recall. The holdouts score in the same range as Student and Teacher.
Up to the weight step described below, the method was tuned on those two
pages only.

The cost is raster coverage. About 30% of each generated frame is image,
against 7% and 23% for the prototypes. The hero photograph alone is about
25% of the frame. The rest is course thumbnails, avatars and icons.

A page builds in 21–26 s: OCR 2–4 s, segmentation 3 s, images 0.5 s, text
fitting 9–11 s and evaluation 5–8 s. Each page is 0.9–1.0 MB because the
images are lossless and the fonts are embedded. A page has 27–43 containers,
78–131 images and 74–119 text elements.

### What changed the score during this R&D (Student)

| Step | MAE | Raster |
|---|---|---|
| Earlier iterations: containers and text, then images from the residual, owner-aware grouping, page colour by truncated L1, edge band | 14.72 → 7.513 | 32.6% |
| Smooth residue inside a container no longer glues an icon to the whole card | 7.535 | 32.5% |
| Header grown as a multi-stop gradient to the frame edge (first version: white gap above the hero, search box without its ring) | 8.290 | 28.3% |
| Duplicate strips removed, larger surfaces block growth, images reach container edges, edge snapping with circle-aware shape fit | 7.218 | 29.5% |
| Icon-like tokens rejected ("eee", lone letters, "\|", unbalanced brackets) | 7.212 | 29.5% |
| Weight chosen by blurred error over the plate, lighter on a near-tie; the render refinement no longer changes weight | 6.717 | 29.5% |
| Each word centred on its own ink box, letter spacing within 0.04em of the line's, word gaps of at least 0.25em | 5.703 | 29.5% |

The last step lowered MAE on all four pages: Teacher 7.921 → 7.472, Rabbi
6.475 → 6.038 and Staff 7.610 → 7.114. Text recall moved between −1.5 and
+0.7 points per page. On CI, MAE fell by 0.34–0.52 on every page and text
recall moved between −1.6 and +2.1 points. Most heading weights are now visibly closer to the
picture: "Good Morning, Daniel" was 500 and is now 900, and "Continue your
Torah journey" was 700 and is now 400. The step is not a clean holdout
result. Its failure was first seen on Rabbi headings, and the variants
(blur 1px, 2px or 0.1em, tolerance 0%, 3% or 6%, with and without weight
refinement) were scored on all four pages. All of them gave a mean MAE
between 6.825 and 6.860. The 2px blur comes from that diagnosis. Dropping
the weight steps and the 3% tolerance are what Student and Teacher favour
on text recall.

The word step lowered MAE and raised text recall on all four pages:

| Page | MAE | Text recall |
|---|---|---|
| Student | 6.717 → 5.703 | 88.7% → 89.2% |
| Teacher | 7.472 → 6.710 | 92.2% → 93.8% |
| Rabbi | 6.038 → 5.512 | 92.4% → 94.5% |
| Staff | 7.114 → 6.505 | 85.5% → 87.0% |

On CI, MAE fell by 0.43–0.90 on every page, and text recall rose by 3.9–6.9
points on Teacher, Rabbi and Staff and fell by 1.0 point on Student.

A single font cannot follow the pictures' lettering along a whole line.
Fitting each word on its own, before refinement, lowered the text error by
10–22% per page in an offline comparison over all four pages. That
comparison, and the merged words the first two versions produced (below),
were looked at on all four pages, so this is not a clean holdout result
either. The two limits were set once and not tuned: 0.25em is about the
width of the IESans space (0.256em). Changing either limit made at least one
score worse. Without the letter-spacing step (0em), MAE rose by 0.28–0.48
and text recall fell below the line fit's on all four pages. A 0.08em limit
left MAE within 0.01 and lowered recall on Student and Teacher, by 1.6 and
0.8 points. A 0.15em gap lowered MAE by a further 0.04–0.16 but lowered
recall on three pages, Teacher's by 3.3 points. A 0.35em gap pushed words
along their lines and raised MAE above the line fit's on three pages.

Tried and removed:

- **Photo-block detection** before the residual. It either swallowed cards
  (80% raster) or missed photo edges (MAE 14).
- **Owner rules on page-level fragments.** They broke the hero into
  pieces (MAE 13.4).
- **Choosing the weight by unblurred error.** It lowered MAE as much
  (Student 6.721) but favoured thin weights. The pictures' letters never
  line up exactly with IESans, and a thin stroke that misses costs less
  than a correct one that misses. Bold headings such as Rabbi's "My
  Personal Learning" came out at 400, and Student's text recall fell to
  86.6%.
- **Weight steps in the render refinement.** Page error has the same bias.
  Once weights came from the blurred fit, the steps no longer helped: the
  four pages' mean MAE was 6.835 with them and 6.825 without.
- **Free letter spacing per word.** Fitting each word's letter spacing to
  its width lowered the four pages' mean MAE from 6.835 to 6.298, but word
  gaps closed and some words stopped reading at all. Text recall fell
  2.4–6.9 points per page. OCR read "MyPersonal", "18Graded" and
  "StaffOperation".
- **Words placed before refinement.** Centring words with the line's
  spacing, with offsets fixed before refinement and no gap limit, gave a
  mean MAE of 6.461, but neighbouring words closed up ("Can you", "How does"
  and "Keep our" read as one word) and text recall fell 1.1–3.4 points.
- **Accepting every word from the adaptive OCR passes.** They read digits
  and fragments from icons and photo texture. MAE improved slightly on
  Student but got worse on both holdouts.

## Text-reading benchmark

The text-recall score compares Tesseract with itself, so it cannot say how
well the engine reads. `ocrbench.py` scores readers against exact answers:
it renders HTML pages and takes each visible word's text and box from the
DOM, so no hand labels are needed. A word counts as read when a reader
returns the same text at the same place. Line CER is the edit distance
between each true line and the reader's words inside it.

`--synthetic N` adds generated dashboards with a header, cards, buttons and
figures in eleven system fonts (Lato, Inter, DejaVu Sans and Serif,
Liberation Sans and Serif, FreeSans, Carlito, Caladea, Bitstream Charter
and JetBrains Mono); every third page is dark. Measured 2026-12-21 in the
same browser on 22 synthetic pages and 6 DorShav-style pages (the four
generated pages and the two prototypes), with Tesseract 5.3.4 and RapidOCR
3.10.1, whose bundled PP-OCRv6 small models ran on onnxruntime 1.32.0 on
the CPU:

| Reader | Synthetic: words read | Synthetic: line CER | DorShav: words read | DorShav: precision | DorShav: line CER |
|---|---|---|---|---|---|
| Tesseract, psm 3 at 1× | 77.2% | 18.6% | 81.1% | 76.5% | 13.8% |
| Tesseract, two passes (`tess2`, the recall metric's reader) | 81.4% | 17.2% | 92.3% | 86.6% | 5.1% |
| Tesseract, four passes (`tess4`, what `build.py` reads) | 87.6% | 11.0% | 93.8% | 86.5% | 3.5% |
| PP-OCRv6 small (`ppv6`) | **99.7%** | **0.15%** | 95.8% | 94.2% | 2.3% |
| PP-OCRv6 as `build.py --reader ppocr` reads (`ppocr`) | **99.7%** | 0.16% | **95.9%** | **94.5%** | **2.2%** |

The `ppocr` row is the same reading after the build's separator split and
glyph snapping (next section). The benchmark counts a word as in place
when one box's centre falls inside the other, so the tighter boxes
barely move these scores. They matter in the build.

Each reader took about 0.5–2.5 s a page. Tesseract loses whole strips of
light text on coloured headers and buttons, and reads icons as words.
RapidOCR's older PP-OCRv3 bundle read the synthetic pages' letters well
(0.8% line CER) but ran English words together ("FoundationsofService") and
found 90.1% of all words. The four generated pages carry the generator's own
text, which came from Tesseract, so they favour it. On the two hand-made
prototypes alone, PP-OCRv6 read 96.9% and 97.5% of the words and `tess4`
92.8% of each.

### PP-OCRv6 as the build's reader

`--reader ppocr` builds from PP-OCRv6's reading. The first attempt, using
its boxes as they come, made every page worse (Rabbi MAE 5.512 → 7.775).
Over 715 words both readers found on the four pages, PP-OCRv6's boxes are
line-height, start a median 0.14 character widths right of the ink (up to
0.52 at the 95th percentile) and end between 0.36 short and 0.57 past it.
Its lines also glue separators to words. After the separator split and the
glyph snapping described above, its boxes and Tesseract's measured ink
boxes agree on the words both read, with a median IoU of 1.00 on all four
pages. Building with each reader:

| Page | MAE, Tesseract → PP-OCRv6 | Text recall |
|---|---|---|
| Student | 5.703 → **5.385** | 89.2% → 88.1% |
| Teacher | 6.710 → **6.666** | 93.8% → **94.2%** |
| Rabbi | **5.512** → 5.853 | 94.5% → 94.5% |
| Staff | 6.505 → **6.143** | 87.0% → **88.9%** |

Tesseract stays the default. The switch needed a lower MAE on every page
and no lower text recall, and Rabbi and Student miss it.

Rabbi's whole loss is its photo heading: the tiles of "Good Morning, Rabbi"
account for all 0.34. With Tesseract, two of its words had loose boxes,
failed verification and stayed in the photo. With PP-OCRv6 they become live
text, as the headings of the other three pages already did with either
reader.

On Student, the slightly different plate made the box finder merge the
three lower cards into one gradient box: 33 containers instead of 40, and
raster coverage of 33.2% instead of 29.5%.

A hybrid that took Tesseract's box wherever both readers found a word was
never better than PP-OCRv6 alone (Rabbi 5.868, Staff 6.259), so it was
removed.

The fixes were diagnosed on Rabbi, a holdout: "Home" drawn as tall as its
button, and the glued separators of "Torah • Guidance • Community •
Growth". The Rabbi and Staff rows are therefore not clean holdout results.
PP-OCRv6 reads Latin-script languages, Chinese and Japanese, but not Hebrew.

## Known failures

- **Icons read as text survive** when the reading is a real word or
  correlates well. Staff's bar-chart icon becomes the text "all" and
  Teacher's question icon becomes "ol". The search shortcut "⌘K" is read as
  "38K" or "36K" on Student, Teacher and Staff.
- **Mixed-weight lines get one weight.** "**Learn:** Module 3, Lesson 2" is
  drawn in a single weight, so the line is too wide and its two parts
  overlap. The same happens in other "label: value" rows.
- **White text on a coloured button can go unread.** With slightly hinted
  greyscale text, Tesseract read neither word of the round-trip test's
  "Continue learning" on a blue pill. Pinned rendering avoids it in the
  tests and scores, but pictures of hinted text can still hit it.
- **Small light-grey text is dropped** when its synthesis correlation is
  low, for example Teacher's "2h", "4h", "6h", "18" and "AM". It stays in
  the picture (a raster) instead of becoming text. A word next to such a
  remnant can run into it: Teacher's "11:00" now reads "11:00AM".
- **The lettering is approximate.** The pictures have no real font. Each
  word now sits on its own box, but glyph shapes and the spacing inside
  words still differ, so letter-level error remains in every line. Text is
  still about two thirds of each page's MAE. Its lowercase is also smaller
  than the pictures' at the same overall height, so bold headings need
  IESans Black (900) to carry the same ink.
- **Heavy headings can have touching letters.** IESans Bold and Black are
  wider than the pictures' bold lettering, so the fit tightens letter
  spacing, down to its limit of −0.12em, and some letters touch. OCR then misses a few
  headings whose weight is right, such as Rabbi's "Upcoming Appointments"
  and Teacher's "Feedback".
- **Text over photos becomes live text over a smeared photo.** Telea
  inpainting cannot rebuild a photograph under removed letters, and IESans
  is not the pictures' lettering. Keeping Rabbi's photo heading in the
  picture cost 0.34 less MAE than rebuilding it, and every page has such a
  heading. Leaving text in the picture would break the rule that text is
  real DOM. The intended fix is a photo inpainting model (see *Ideas from
  other projects*).
- **The box finder is sensitive to the plate.** A few changed words can
  merge or split containers. With the PP-OCRv6 reader, Student's three
  lower cards became one gradient box.
- **Soft shadows are rarely fitted.** Most cards get none, and the halo is
  left as page colour or picked up by a nearby image.
- **Icons are images**, not SVG or an icon font, and photos are lossless
  crops, so pages are large (~0.9 MB).
- **The layout is fixed.** Absolute positions at 1536×864 reproduce the
  picture, not a responsive site. Each word is placed on its own, so
  editing one word does not move the rest of its line. Turning the container tree into flex/grid
  layout is the next step.
- **The Rabbi seventh tile reads "My Learning".** The owner's manual says
  "Beis Midrash". The generator follows the picture, and the holdout page is
  not a role build.

## Ideas from other projects

Two web surveys on 2026-12-21 looked for the most used open projects in
these areas:

- screenshot-to-code generators and their benchmarks
- UI screen parsing
- OCR engines
- inpainting
- raster-to-vector tracing
- image-comparison metrics

No code was copied. Two ideas are in this branch:

- **Per-character boxes** from [RapidOCR](https://github.com/RapidAI/RapidOCR)
  (Apache-2.0): the `--reader ppocr` path.
- **Word scores** from the [Design2Code](https://arxiv.org/abs/2403.03163)
  benchmark, reimplemented from the paper: matched text area, text offset and
  text colour ΔE00.

Candidates for next steps, most useful first. Each licence must be checked
before adoption:

1. **A photo inpainting model.** [MI-GAN](https://github.com/Picsart-AI-Research/MI-GAN)
   offers a pre-generated ONNX pipeline; [LaMa](https://github.com/advimman/lama)
   is larger. Either would let text over the hero photo become live text
   without Telea's smear. Telea would stay for flat surfaces.
2. **Flex layout from the container tree.** LayoutCoder (ISSTA 2025)
   projects element boxes onto both axes and splits at the widest gaps into
   nested rows and columns, without an LLM. That would address the fixed
   layout.
3. **Icons as SVG.** [vtracer](https://github.com/visioncortex/vtracer) 1.0
   traces bitmaps from Python (`convert_pixels`). Matching icons against open
   icon sets first would give exact shapes, and pages would shrink.
4. **Hebrew.** PP-OCRv6 does not read it, but Tesseract's `heb` and
   `script/Hebrew` models do. Lines in Hebrew script could go to Tesseract.
5. **A perceptual score** next to MAE, such as
   [NVIDIA FLIP](https://github.com/NVlabs/flip).
6. **Voting across readers.** Pair words across Tesseract, PP-OCRv6 and a
   third recogniser, then vote per character.

Set aside:

- LLM generators such as [screenshot-to-code](https://github.com/abi/screenshot-to-code):
  they need a cloud model.
- Vision-language OCR models: the surveyed ones are slow without a GPU.
- Detectors built on Ultralytics YOLOv8: AGPL-3.0.

## Files

| File | Role |
|---|---|
| `build.py` | pipeline and CLI for one or more designs |
| `run_all.py` | all references, prototype scores, summary, regression limits |
| `ocr.py` | Tesseract passes, PP-OCRv6 reader (separator split, glyph snapping), plausibility filter, glyph measurement, line grouping |
| `segment.py` | plate, components, fills, shapes, snapping, growth, shadows, image regions |
| `textfit.py` | canvas metrics, word verification, analytic text fit, render refinement |
| `emit.py` | nested absolutely positioned HTML with embedded fonts and images, per-word placement |
| `render.py` | headless Chrome under the capture contract |
| `evaluate.py` | MAE, raster coverage, text recall, Design2Code-style word scores (CIEDE2000) |
| `ocrbench.py` | text-reading benchmark against DOM ground truth |
| `test_generator.py` | synthetic-image unit tests and a render → rebuild round trip |
| `fonts/` | IESans WOFF2 subsets (OFL 1.1) and the script that builds them |
