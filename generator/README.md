# Image-to-website generator

This folder holds an R&D generator that turns a picture of a website (the
ChatGPT-made DorShav dashboards in `fixtures/source-of-truth/`) into one
self-contained HTML page. Text and controls are real DOM: text is live text
in embedded fonts and surfaces are CSS boxes. Only pictorial regions, such as
photos, avatars and icons, are cropped from the picture as images. The
reference images are only read.

[`proof/`](../proof/README.md) counts the faults that a person sees in its pages, on designs
it wasn't made for. The pixel error below doesn't show those.

Status: **built, static-validated (unit tests) and browser-rendered.** Not
owner-reviewed, owner-approved or production-authorized. The output is a
pixel-faithful static page as large as the picture (1536×864 for the DorShav
designs), not a responsive layout.

## Run it

You need Python 3.12 or later, Chrome or Chromium, and Tesseract 5
(`apt-get install tesseract-ocr`). Run from the repository root.

```sh
python -m pip install -r generator/requirements.txt
python -m unittest discover -s generator -v
python generator/run_all.py [--reader textreader]   # all four references + prototypes
python generator/build.py DESIGN.webp --out DIR [--title TEXT] [--holdout] [--reader textreader] [--stock-fonts]
python generator/evaluate.py PAGE.html REFERENCE.webp [--ocr]
python generator/ocrbench.py OUT.json --synthetic 22 [PAGE.html ...]   # text readers
```

`--reader` picks the text reader for the build: `textreader` (the default),
`ppocr`, PP-OCRv6 through RapidOCR, or `tesseract`. The requirements install
[text-reader](https://github.com/gav4you/text-reader) (Apache-2.0) at a fixed
commit, with its ONNX models, RapidOCR 3.10.1, whose wheel carries the
PP-OCRv6 small models, and onnxruntime to run them on the CPU, so nothing is
downloaded at build time. Scoring always
reads with Tesseract, whichever reader built the page. `--stock-fonts`
keeps IESans as it is instead of rebuilding the design's lettering (step 7
below).

Generated pages go to `visual-results/generator/` and are not committed.
Run at most two builds at a time: four browser builds plus Tesseract at
once ran a 2026-12-21 container out of memory.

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

1. **Read text** (`ocr.py`). text-reader returns words with line-height
   boxes that end at the middle of the outer letters. Words are cut at
   separator symbols, and each box is widened by 0.18 of its height and
   snapped to the glyphs in it. Over a photograph the usual ink level can
   take in sky or stone, so stricter levels are tried until the ink is as
   wide as the reader's box. A line ruled under a heading, and an ornament
   standing on it, is not the heading's ink and stays in the picture. A doubtful reading of one or two characters
   is an icon and is left out. A sign beside a number belongs to the text
   ("<5", "p < 0.05", "0.5 - 1.5", "8 | 3"), and so does a dash or "="
   between two words and a long dash after one. A dot or an angle counts
   where it stands midway between two words at the size it has in type
   ("Torah • Guidance", "Home › Charts"), and "©" beside a word. The same
   marks elsewhere are icons, bullets, legends and dividers.

   text-reader's line finders pass over a lone number in a small badge, so
   `again.py` finds such places from the picture's flat colours, cuts each
   out and gives it to the three recognisers that text-reader consists of,
   twice each. A number counts when five of the six readings agree, three of
   them are at least 95% sure and no other is over 60% sure. Each
   character must be one piece of ink, and the digits as high as each other,
   on one line and shaped like digits, so that "3.14" is not read as "14",
   "2⁵" as "25" or the initials "OO" as "00". A stray word of
   four letters or more on a flat ground is read the same way. The same six
   readings turn a short number down that text-reader took from an arrow, a
   ring of people or Hebrew letters. With `--reader tesseract`, Tesseract runs on
   the picture at 2× scale in grey and in inverted grey, and adaptive-Otsu
   and Sauvola passes add only confident words of four letters or more. With
   `--reader ppocr`, PP-OCRv6 reads the lines instead. Its per-character boxes split each line into
   words at spaces and at separator symbols (•, ·, |, →, › and the like),
   which it otherwise glues to the word before. Each word's line-height box
   is then snapped to its glyphs. The background comes from the box's own
   border, not a wider region whose edge could fall on a button's rim. Each
   ink component goes to the nearest word or separator on its line, and a
   word keeps those within 0.6 of a character's width of its box. Snapped
   boxes are not measured again, because that would add the line below or
   bright sky to them. With every reader, each word's glyph mask, ink box, ink colour and background colour
   are measured from pixels. A glyph mask is made of whole connected glyph
   components: one that is mostly inside the word's box is taken whole, so
   a comma's tail below the box goes too, and one that is mostly outside,
   such as an unread period or a neighbour's edge, stays. "&" and "+" read
   between two words of the same height on one line are kept as words.

   The underline of a link and the line through an old price (`rules.py`)
   lie in the word's box too. They made the word look taller, got into its
   traced letters and then went out of the picture with it. So an even line
   of one colour, about 3% to 20% of the word's height thick, that spans at
   least 80% of the width under a word or 97% through it, is taken off before
   anything else measures the letters. The feet of "22" and "LEE" or the bars
   of "44" can look the same, so letters may not stand on an underline without
   going on below it, and a word whose every character has a bar has no strike. One digit alone
   has a strike only where the line goes on past it on both sides. It must end where its words end: a
   border or a chart's line runs on and stays. An underlined word is then
   read once more, without its line; where that finds nothing, the first
   reading stays. A struck word is not, because where the
   line crosses the letters the cleaned picture is worse: "8" came out as "0"
   more often.
2. **Verify words** (`textfit.py`). Each word is drawn with canvas
   `fillText` and correlated with the design's own glyph coverage. Many
   icons read as text ("B" from a notes icon, "afl]" from a bar chart) fail
   the check and stay in the picture. A word of two characters or more that
   text-reader is at least 95% sure of is kept even if the check fails,
   because with that reader the check only cost real words ("Program" in a
   ring, "AM" in light grey). Capitals that run up the picture, like the
   "NEW" on the rim of a round badge, stay in the picture: drawn as a line of
   text they would stand across it and push the next word away. Turned words
   of two letters, or with small letters, a "J" or a "Q", are not noticed,
   nor are many in narrow typefaces or turned by less than about 80 degrees.
3. **Remove text** (`segment.py`). Verified glyphs are inpainted (Telea),
   leaving the *plate*. A straight line that runs past a word above and below
   it is the side of a box beside it (`sides_beside`): it stays whole, and its
   colour does not run into the place where the word was. A word's own glyphs
   leave out such a side too (`ocr.py`), or it would open the box's outline,
   also when it is a thin pale line inside the reader's box (`box_side`).
4. **Find containers.** Boxes come from the plate in two ways. Both are
   free of chance, so a picture always gives the same boxes.
   - *Flat surfaces.* An edge map splits the plate into flat components.
     Edges inside removed text do not count, since the inpainting made them
     up. A component that leaked through a hole in an outline is cut at its
     narrow necks, and a cut stays only where an edge backs it. Colour alone
     never cuts, so a gradient stays whole, and no gradient runs on past
     the pixels it was measured on. Each fill is a
     solid colour, a two-stop linear gradient or a multi-stop gradient from
     a median colour profile.
   - *Drawn outlines.* Closed outlines in the shape of a rounded rectangle
     are boxes too: a white field on a white page shows only by its thin
     border, and a pale card by a faint step. A row of boxes with closed gaps
     is not one box. The end of a soft shadow can close too: a line is over
     at once and a shadow fades, which tells a border from it. Where a much
     fainter outline runs within 24px around a sharp one, it is the end of
     the card's shadow and is dropped. A frame drawn
     around the whole page is a box, and photos lie in it as on the page.
     Headers and sidebars inside it stop at its line. A small circle with a
     line running into it is judged by what lies past its own line.
   - *Shadows.* A white card on white may have no outline that closes. Towards
     such a box the page gets a little darker with every pixel, and then there
     is a step. Such steps in straight lines on both sides and below are a box
     (`shadowed`). Where its top can't be seen it is taken to be as far above its
     content as the content is from its side.

   Tiles of one colour that stand close together are found with an outline around
   all of them. Where the surface around them shows in a gap at least 2px wide,
   that outline is no box (`drop_groups`), unless only its own corners are round.
   Other parts are one surface that lines
   divide, such as the head and the body of a card or a sidebar. They get the box
   they make up together (`whole_cards`), and its colour is seen through them.

   Box edges settle where the edge profile changes, and corner radii follow
   from how much of each corner the box leaves free, where the box stands out
   by at least 12 levels; fainter boxes keep the outline's rougher radii. A
   card keeps the border it shares with its header or table rows, and only
   the line between the parts stays. Single sides can have borders of their
   own (a line under a header, a coloured bar down a card). A bright line that
   lies between two rows of pixels gets its own width and colour on each side,
   or it would look heavy on one side and lost on another. No side of a ring
   is straight, so its line is measured across, all the way round. A `box-shadow`
   is fitted with an erf model against the colour of the page or of the card
   underneath. Headers and sidebars grow along their own colour, follow soft
   gradients and jump to the frame edge past avatars. Containers nest by
   containment, and a button with an icon half becomes the button with the
   half on top. A photo across the top of a card hides the card there. If it is
   as wide as the card, within 6px on each side, and lies right on top of it,
   the card begins at the photo's top and the photo is cut to it
   (`take_in_photos`).

   Last, the page is drawn with boxes only and the pixels beside each side of a
   box are compared with the plate (`correct_edges`). An edge in a picture can be
   softer than one in CSS, or have a faint line that is not the same on every
   side. A side may move by up to 2px and take up to two lines of 1px, a border
   and an inset shadow, where that is clearly better and no more than a tenth of
   the side gets worse. The page is drawn again, and changes that did not help are undone.
5. **Find images.** The containers are rendered and the residual against
   the plate marks pictorial regions. Inside containers only textured residue
   counts. Outside them a large soft area that no fill comes close to, such
   as a sky, belongs to the photo. Regions merge only when the union adds
   little empty area. Neighbouring pixels of a photo nearly always differ a
   little, those of a drawn surface don't. So where such pixels fill a rectangle,
   apart from boxes on top of it, the regions in it are one photo (`photos`), as
   long as the rest of the picture isn't that noisy too. A photo that lies across
   the edge of a box stays in pieces, one for each surface. Each
   side then reaches across the edge band, up to 7px, to the edge it faces:
   the near edge of a box beyond it, the frame, or a side of the box that
   holds it. Boxes beside the region and cards lying on top of it do not
   count. This runs again once patch boxes are added. Last, a side moves on,
   up to 64px, while most uncovered pixels beyond it still differ from the
   plate: a photo can fade out under a row of cards, and the fade has no
   texture of its own. Removed text does not count, and cards ahead that
   span half the side stop it. Each region is a lossless WebP crop of the
   plate, with the boxes that lie on top of it taken out, so a button on a
   photo is not there twice. An icon lies the other way round: its crop also
   holds the colour of its button. It becomes clear where it shows just what
   lies beneath it (`lift`), so the button's own colour is seen, and can be
   changed. Pictures with an area above 100 by 100
   pixels are left as they are, and so are most photos with a plain margin, but
   a few small ones are made clear too and would fade on another colour. A
   picture that lies over an earlier one also stays as it is. A photo with boxes
   or words on it becomes a box with a background picture, and they stand in it
   (`hold_photos`).
   The page is then drawn with boxes and images and compared with the plate
   once more. A thin line that runs along a card, the edge of a photo beside
   one or a line that a box covers is still missing there. Each such place
   (`touch_ups`) gets a small image in the box that is seen there, clear where
   nothing is wrong. A straight line of even colour is drawn by CSS instead
   (`as_line`), up to 4px thick. A place that takes up more than a quarter of its box is
   left alone, so a box whose fill is off stays a box.
6. **Fit text.** Canvas metrics at 100px give size, letter spacing, word
   spacing, pen position and baseline analytically. Size and baseline are
   character-weighted medians over words, so an icon read as "Q" cannot
   inflate a line. Where a line seems to go on in another text size and one
   of the two sizes is a number's ("2,300 +3%", "SB ADMIN" with a raised
   "2"), it is also drawn cut in two or three ("ONLY 12 LEFT"), and a cut
   stays if it leaves at most 70% of the error. The heights alone don't show it: a "/" is taller in
   Poppins, and Playfair's digits are lower. The parts are written side by
   side, so they are read and copied in their order. Each weight is drawn over the text-free plate in the
   line's colours and compared with the design after a 2px Gaussian blur.
   The closest weight wins, and a lighter one within 3% of it is preferred.
   A line may have two weights, as in "**Learn:** Module 3": every word is
   also drawn alone at each weight, the line is cut in two at the gap where
   two weights at least 200 apart lower the error most, and the cut is kept
   if it lowers it enough. After a label that ends in ":" 8% is enough,
   beside a number 15%, anywhere else 28%.
   The fit is done twice. After the first, the width of each character in
   the design is learned from the ink widths of all words on the page: one
   ratio to IESans's width per character, solved by robust least squares
   with a prior that keeps rare characters near IESans. The page's fonts are
   set to those widths ("M" comes out at 0.86 to 0.91 on the four pages)
   and the lines are fitted again.
   Each word is then centred on its own ink box in the design. Its letter
   spacing may move up to 0.04em from the line's towards the word's width,
   and no word comes nearer its neighbour than 0.25em, about a space.
   Whole-page renders then refine all lines at once: ±1px offsets, ±4% size,
   letter spacing and half-pixel moves. Words are placed from their boxes
   again after every change, so a size change cannot push them into each
   other. Then every word gets its own fine move. The page is drawn without
   text, with only the odd words and with only the even words of each line.
   Each word is cut from its render and laid over the other render. The
   search tries moves Chrome can draw: 1/8px steps across, whole pixels
   down (Chrome snaps text to whole pixels vertically, even under
   transforms), and ±3% size about the word's centre, keeping its baseline.
   A move is kept only if the word's own window improves once all moves are
   drawn together. Two rounds run.
7. **Tell the typefaces apart, then rebuild the lettering** (`typeface.py`).
   A page can set its menu, headings and text in different typefaces at one
   weight. Lines that draw their shared letters differently are put in
   groups, and each group gets a face of its own. The faces are numbered
   within the CSS weights: 412 is weight 400, the second typeface, at the
   third of the narrower widths. An image model drew the
   pictures' text: Lato-like, but not any real font. Each letter it drew is
   a sample of the typeface it had in mind. The page's characters are read
   back from the browser with their pen positions, baselines, sizes and
   weights. The picture's ink coverage around each one (alpha against the
   plate) is averaged per character and weight on a grid in font units.
   Each sample is first registered to the running average (1/8px steps
   across, 1/4px down), and samples that still disagree by 2.5 times the
   median are dropped. The blur that the pixels add is partly undone, so the
   thin bar of a serif "e" is not lost. Each average is traced at half
   coverage, or where that breaks a hairline, at 0.4, 0.3 or 0.22; one that fails the checks below is tried again unsharpened, and
   against an IESans glyph up to a fifth smaller or larger. The IESans
   glyph is first laid on the average where it overlaps best, up to 0.14em
   away: a letter drawn once keeps the picture's offset from the page's
   pen. Only parts lying at least a quarter on that glyph are kept, because
   ink beside it belongs to a neighbour, and specks under 8% of the largest
   part go too. The traced outline replaces the IESans one. The learned advance
   widths, kerning and all other glyphs stay, so the layout does not move, and the
   text stays live DOM text. Large characters (12px or more) count even
   when they appear only once.

   A traced glyph is checked against its character. It is rejected, and the
   character keeps IESans, when it overlaps the IESans glyph by less than
   0.35 (intersection over union), has a different number of parts or too
   few holes, has less than 0.35 of or more than twice its area, lies more
   than 1.5px (4% of the size in large text) above or below its baseline, or
   if a digit's holes and shape fit another digit better. Digits are
   held to more, because a misread number drawn like the picture would look
   right: the holes of every digit must sit where that digit has them, and a
   "2", "3", "4" or "5" must have its ink on the right side. Tried with each
   digit drawn cleanly as each other one, in IESans and more than 20 other
   fonts, none gets through. Blurred like 11 to 16px print, about 1 in 100
   still does. Every drawn letter and digit is also held against all others on
   the page and against IESans's (`misread`). One that looks more like another
   letter than like its own is not traced, so the letter that was read is what
   the page shows. Tried on 20,600 letters of 40 pages with made-up
   misreadings of look-alikes, it catches 97% of those that happen once on a
   page, 82% that happen twice and 73% that happen three times, because then
   they speak for each other. It also doubts 3.0% of the letters that were
   read right; those are drawn plainly. A page with little text has few other
   letters to compare with: on drawn pages of two lines 42 of 557 misreadings
   got through although each happened once. The report lists all of them under
   `looks_like_another`.
   Letters that differ only in height ("c" and "C"), and "I" and "l", count as
   one. A digit never counts as a letter: of 784 mix-ups such as "O" for "0" or
   "l" for "1", drawn at 11 to 44px, 16 got through. Where two or three
   samples disagree (median registered error above 0.02), the first that is
   sound is used alone, or IESans if they are digits. A hanging "J" can put a whole line's baseline too
   low, so the baseline is judged against the face's other letters. Without
   the checks, in Teacher's
   "24" the picture's letters sit closer together than the page's, so the
   "2" was averaged from the picture's "4" and the "4" from the chevron
   beside it, and "Grading" read "Cırading" because the "G" took in the
   next letter's stem. Text recall on Teacher fell from 93.9% to 91.1%.
   Without the baseline check, Student's "Thu, Jan 9" lost its comma, which
   was traced from the foot of the "u" and drawn against it. Every other
   accepted character lies within 1.46px of its baseline.

   One set of letters per face still mixes lines: a picture draws the same
   typeface a little thicker in one line and a little wider in the next. So
   each line gets a small font of its own, named "L1", "L2" and so on, with
   letters traced from that line alone. A letter that can't be traced there
   keeps the face's, and one that isn't in the line's font falls back to
   IESans. Every tracing is thinned until it holds as much ink as the picture
   has there; before, letters came out up to 40% too heavy. The gaps between
   the design's letters go into the line's font as kerning, and each word
   starts where its first letter does. Ligatures are off, because they would
   undo both.

   For that the letters must first be found (`place`). The page spaces a
   word evenly, and in a serif typeface a letter can stand several pixels
   from there, on its neighbour. So all letters of a word are laid on its ink
   at once, each up to 0.45em from the page's place and up to a third
   narrower or wider (a round capital a half wider), and the arrangement wins that leaves the least
   ink unexplained. Uneven gaps cost a little. Two letters part in the
   blank column between them, where there is one. Capitals that go on smaller
   after a word's first letter ("Seven Paths" in small capitals) are measured,
   and where every word of a line does it, its font holds each capital in both
   sizes. The text stays "SEVEN", and the font picks the smaller one after
   another capital, so the "O" of "(ONLINE)" and both of "T-SHIRTS" stay large. Words of another colour in a line, like code in a sentence, have
   letters of their own.
   A letter that is less than 85% as high here as the face's, by the measure of
   the line's other letters, is not used, since
   small print can lose a faint part ("y" without its tail is a "v"). Lines
   under 16px keep the face's digits, because the flag of a 12px "1" got lost.
   Where those come from a heading in another typeface, and IESans's own
   digits lie clearly better on the line's ink, the line has IESans's. So do
   the digits of a larger line that could not be traced.
   On two drawn pages with text of 10 to 14px in four typefaces, text-reader
   then read all 48 lines of the built page like the picture's, and the mean
   error fell from 0.80 and 0.75 to 0.52 and 0.48.
8. **Write the page** (`emit.py`). Every element is absolutely positioned
   inside its innermost container, so the DOM nests like the design. The
   parts of a line cut in step 6 stand in the container of the whole line,
   so a small "+3%" in a pill of its own still follows its number. Text
   paints above images and boxes. Each word is a span at its own offset;
   the spaces stay in the text, so a line still selects and copies as one
   line; where it was cut for another text size, each part is one. An underlined word is a `<u>` and a struck one an `<s>`, with the
   line at the design's height, thickness and colour. CSS can't place a
   `line-through`, so inside the `<s>` an underline is moved up through the
   word. An underline lies behind the letters, so a strike in a colour of
   its own is a thin strip on top of them instead.

Fonts are Lato 2.015 subsets renamed **IESans**, because Lato has a Reserved
Font Name under the OFL. `fonts/build_fonts.py` rebuilds them from the system
Lato. See `fonts/OFL.txt` for the licence. Embedded fonts keep scores
reproducible: with system fonts the same page drifted by up to 1.28 MAE.
The rebuilt fonts of step 7 are modified IESans, named **IEPage** in their
name tables, with IESans's copyright notice and the same licence. The page's
CSS still calls them IESans, and a CSS comment marks each rebuilt face.

## Scoring contract

Scores use the capture contract of `visual/run.py`, with text rendering
pinned:

- headless Chrome at a viewport of the picture's own size (1536×864 for the
  DorShav designs), device scale factor 1, en-US, UTC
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
  uses the two-pass OCR it was defined with. Its word filter now keeps "&"
  and "+" read between two words of a line (see step 1 under *How it
  works*), so they count too; that moved earlier pages' recall by up to 0.3
  points.
- **Word scores after Design2Code** ([Si et al. 2024](https://arxiv.org/abs/2403.03163),
  reimplemented from the paper). The OCR words of the
  reference and of the render are paired one-to-one with the
  Jonker-Volgenant algorithm (scipy's `linear_sum_assignment`). Pairs need a
  text similarity of at least 0.5 (difflib's `SequenceMatcher` ratio, the
  measure Design2Code uses) and centres within 10% of the page width, and
  the nearer word wins among repeats. A word may also stay unpaired.
  - **Matched text area:** the paired words' ink area over all words' ink
    area, on both sides. Design2Code calls this Block-Match.
  - **Text offset:** the mean centre offset of paired words in pixels, the
    larger of x and y. This is Design2Code's Position, in pixels.
  - **Text colour ΔE00:** the mean CIEDE2000 difference between paired
    words' ink colours.

  In the paper's human study, Block-Match, Position and Color each predicted
  which page people preferred (logistic coefficients 0.74, 0.76 and 0.35).
  Text similarity did not (−0.35), so it is reported only in `report.json`
  as `text_similarity`.

  Two fixes in this round changed these scores, so the table's word scores
  are not comparable with those of earlier commits. Without the unpaired
  option, the assignment had to give every word a partner. One word with no
  good partner then pushed a chain of others onto far, wrong ones, which
  raised Staff's offset from 0.88 to 7.58 px in one run. The similarity was
  a bag-of-letters Dice, which rated "Progress" and "3of5courses" 0.53
  alike; one such pair 137px apart moved Student's mean offset by 0.75px.
  The mean offset is still sensitive to single OCR slips: in one Staff run,
  the render's OCR read "Communications" with its neighbour as one wide
  word, 56px off centre, which alone added 0.3px.

## Results

The generated rows are the CI run of 7fa6075 on 2026-12-30 with Chrome
158.0.8127.88, viewport 1536×864 at 1×, read with text-reader. A local run
with Chrome 159.0.8154.112 gave the same MAE within 0.01. The prototype rows
are local. The
references are unchanged (`sha256sum -c fixtures/SHA256SUMS` passes).

| Page | Kind | MAE | Raster coverage | Text recall | Matched text area | Text offset | Text colour ΔE00 | DOM text chars |
|---|---|---|---|---|---|---|---|---|
| Student `21320(7).webp` | generated | **2.655** | 31.4% | **94.4%** | 99.2% | **0.17 px** | **2.15** | 969 |
| Teacher `21325(7).webp` | generated | **2.847** | 32.3% | **97.2%** | 98.9% | **0.55 px** | **2.38** | 1216 |
| Rabbi `21326(1).webp` | engine test artifact (holdout) | **2.385** | 34.0% | **97.2%** | 99.7% | **0.21 px** | **1.92** | 897 |
| Staff `21327(1).webp` | engine test artifact (holdout) | **2.901** | 33.4% | **95.7%** | 98.7% | **0.40 px** | **2.16** | 1330 |
| Student v25 | hand-made prototype | 19.535 | 7.3% | 48.0% | 93.7% | 14.12 px | 4.60 | 1081 |
| Teacher Go v05 | hand-made prototype | 26.225 | 22.8% | 32.1% | 94.4% | 13.44 px | 5.10 | 1284 |

**These scores do not mean the pages look right.** Every page passes the
regression limits while showing faults a person sees at once, some of which
change what the page says (see *Known failures*). Compare the pages by eye
as well.

The word scores (see the scoring contract) agree with MAE and text recall.
The generated pages' words sit on average about a pixel or less from the
reference's words and differ in colour by about 2 ΔE00. The prototypes' words are 13–15 px away
and about 5 ΔE00 off. Matched text area hardly separates the pages
(94–99%): it counts a word as matched anywhere within 154 px, and the
prototypes carry nearly the same words in roughly the same places.

The CI runs described here, on the hosted ubuntu-24.04 runner, used the same
Chrome build as the local runs of their time (158.0.8127.88), Tesseract and
Python packages, with Python 3.12. Since the
text rendering was pinned (b870b65), its generated pages have scored exactly
as local ones. Its prototype scores were 19.531 and 26.222.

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
generated pages have 5.6 and 6.7 times lower MAE than the prototypes and
2.0 and 3.0 times their text recall. The holdouts score in the same range
as Student and Teacher. Up to the weight step described below, the method
was tuned on those two pages only; see the next section for what was
looked at on the holdouts since.

The cost is raster coverage. About 32% of each generated frame is image,
against 7% and 23% for the prototypes. The hero photograph alone is about
25% of the frame. The rest is course thumbnails, avatars and icons.

With text-reader a page takes 59–74 s here with another job running beside
it, of which the reading is 22–36 s. The parts below were timed with
Tesseract, at 31–39 s a page here and 47–60 s on CI: OCR 2–3 s, segmentation 2.5–3 s, images 0.5 s,
text fitting 9–10 s, word moves 5–6 s, rebuilding the lettering 8–11 s and
evaluation 5–8 s. Each page is 1.2–1.5 MB because the images are lossless
and each line has its own embedded font; with one font for each typeface it
was 0.9–1.0 MB. Rebuilding the lettering with text-reader takes 37–73 s,
against about 11 s before. A page has 36–41 containers, 62–96 images and 75–113 text lines.

Splitting each page's error by region shows where the rest of the MAE is.
This was measured on d731d7e, before photos grew under cards, which removed
most of what Teacher had under "everything else".
At c36c56a, text pixels (where either the render's or the picture's letters differ from
the background, grown by 1px) carry 2.37, 2.88, 2.14 and 3.27 of the four
pages' MAE: 54–64% of it. The 3px bands along box edges carry 0.50–1.04,
images 0.23–0.49 and everything else 0.75–1.17. Of the text error, 0.06–0.23
lies where the picture has letters and the page has none: words that were
not read, or were read and then dropped.

### What changed the score in this round

| Step | Student | Teacher | Rabbi | Staff |
|---|---|---|---|---|
| Start: PR #2 as merged (8814bcb) | 5.703 / 89.3% | 6.710 / 93.5% | 5.512 / 94.5% | 6.505 / 87.1% |
| Per-word moves, connected glyph masks, in-line "&" and "+" | 5.155 / 92.9% | 6.155 / 93.9% | 5.123 / 94.5% | 5.880 / 90.0% |
| Image sides meet only the edges they face, again after patches | 4.947 / 92.3% | 6.146 / 93.9% | 4.414 / 95.2% | 5.835 / 89.5% |
| Rebuilt lettering | 4.110 / 89.3% | 5.233 / 91.1% | 3.645 / 96.5% | 4.965 / 89.5% |
| Broken rebuilt glyphs rejected (d731d7e) | 4.193 / 88.8% | 5.320 / 96.3% | 3.693 / 96.5% | 5.078 / 92.4% |
| Colour split seeded the same for every call | 4.328 / 91.8% | 5.341 / 96.3% | 3.687 / 96.5% | 5.109 / 91.4% |
| Photos grow under the cards on them (c36c56a) | 4.313 / 91.8% | 4.884 / 96.3% | 3.646 / 96.5% | 5.097 / 91.4% |
| Rebuilt glyphs off their baseline rejected | 4.314 / 92.3% | 4.884 / 96.3% | 3.646 / 96.5% | 5.097 / 91.4% |
| text-reader instead of Tesseract | 4.199 | 4.809 | 3.750 | 4.878 |
| Learned character widths | 4.069 | 4.649 | 3.620 | 4.858 |
| Tighter ink boxes over photos, two weights in a line | 4.039 / 92.3% | 4.653 / 95.9% | 3.582 / 96.5% | 4.633 / 91.4% |
| Narrow faces, typefaces told apart, sharper tracing, new glyph checks | 3.961 / 91.8% | 4.489 / 95.9% | 3.534 / 96.5% | 4.420 / 94.8% |
| Signs and dashes beside words are text, harder checks on digits | 3.961 / 91.8% | 4.474 / 95.1% | 3.628 / 96.5% | 4.420 / 94.8% |
| Boxes from edges and outlines instead of a colour split | 3.798 / 96.4% | 4.208 / 96.3% | 3.432 / 95.2% | 4.152 / 96.2% |
| Letters, thickness and gaps for each line | **3.088** / 93.9% | **3.369** / 97.2% | **2.720** / 97.2% | **3.247** / 95.7% |
| Touch-ups beside boxes, rings, cards without their shadow | **2.655** / 94.4% | **2.847** / 97.2% | **2.385** / 97.2% | **2.901** / 95.7% |

Each cell is MAE / text recall. The start row's recall is rescored with the
in-line "&" counted, which changes it by up to 0.3 points from the table at
91ed03c. Up to c36c56a MAE fell by 1.39–1.87 per page, 22–34%.
Text recall was not measured for every step.
In the step to edges and outlines the mean text offset grew on Teacher (0.68 to 1.16 px) and
Rabbi (0.49 to 0.87 px) and fell on the other two; the cause was not looked
for. In the step to letters for each line it fell on three
and rose on Staff (0.37 to 0.40 px). Student's text recall fell by 2.5
points there, while by the word score of `proof/` it lost no word.

Taken apart, the per-word moves did nearly all of the second row's gain.
The moves alone, with the old masks, gave 5.067, 6.180, 5.052 and 5.850. The
new masks alone gave 5.728, 6.870, 5.601 and 6.631, slightly worse, but they
were kept because they take whole glyphs (a comma's tail was left in the
photo before) and lower Student's raster coverage by 2.2 points with the
moves.

The edge rule fixed gaps between photos and the cards around them. Its
first version let a side walk on from one edge to the next. Teacher's
course thumbnail grew out of its card and under the card's fill (Teacher
6.155 → 6.462), so a side that already lies on an edge it faces now stays.

The rebuilt lettering lowered MAE by 0.77–0.91 on every page, but text
recall fell by 3.0 and 2.8 points on Student and Teacher. Looking at the
lost words showed broken glyphs (see step 7 under *How it works*): Teacher's
"24", "2" and "Grading" no longer read. The checks that reject such glyphs
turned down 16, 21, 7 and 17 of the 197–253 characters on Student, Teacher,
Rabbi and Staff. They cost 0.05–0.11 MAE and raised recall by 5.2 points on
Teacher and 2.9 on Staff; Student's moved by −0.5 and Rabbi's held. A glyph that draws a "4" for the
text "2" is wrong whatever it does to MAE. Some rejected glyphs are sound:
the pictures' "M" has upright legs, unlike IESans's, and overlaps it by
only 0.38–0.52, so it keeps IESans in a few weights. Of Student's lost
words, "has" was the logo on a photographed mug and "Q", "Y", "GF" and
"a5" were icons; "topics" and "service" sit next to dots left in the
plate, which were there before the lettering step.

Seeding the colour split bought repeatability, not a better score. Before,
OpenCV's random generator carried over from page to page, so a page built
second in a run got other containers than the same page built alone.

The boxes step replaced the colour split. MAE says little about boxes, since
it falls when a box is lost to an image, so the step was judged by the boxes
themselves: hand labels of the 120 boxes on the four designs, and the known
boxes of the 29 practice pages of the proof score (`proof/`), which are built
from open-source website templates. A box is right when every side is within
2px or it overlaps by 90%. All pages were read with text-reader.

| | Before | After |
|---|---|---|
| Boxes found, Student and Teacher (61), used for tuning | 27 | 55 |
| Boxes found, Rabbi and Staff (59) | 38 | 56 |
| Boxes right on the finished page, all four (120) | 59 | 86 |
| Boxes right on the finished page, 29 practice pages (297) | 178 | 257 |
| Pictures right, practice pages (255) | 231 | 234 |
| Blemishes, practice pages | 194 | 123 |
| Faults a person can see, practice pages | 310 | 208 |

The first two rows compare the page's containers with the labels. The others
come from the proof score, which looks at the finished page: a box that lies
hidden in another box of the same colour, or in a picture, does not count
there.

On seven pages of other real websites, which have dark photos, soft skies and
thin gold lines, the step did not help by this count: faults a person can see
rose from 156 to 173, and words right from 1094 to 1097 of 1137. Most of the
rise is on one page, where thin frame lines drawn too strong or too weak in
places are counted piece by piece (10 to 30 blemishes) while its mean error
fell from 4.33 to 3.69. Lost ornament lines and broken rings remained. The
method was tuned on the practice pages as well, so they are no holdout, and
Staff was looked at once near the end: a dash read on its search box's outline
had opened the outline, and the header was lost.

The next step looked at every fault left on those seven pages. Most had one
cause: images kept 6px clear of every box outline, so whatever ran along a
box was lost. Touch-ups (step 5) draw it. By the score of c323a19, all pages
built on that commit and on this step:

| Faults a person can see | Before | With touch-ups | The same pages without them |
|---|---|---|---|
| Seven pages of other websites | 151 | 66 | 141 |
| 29 practice pages | 196 | 65 | 177 |
| The four designs | 109 | 39 | 104 |

So most of the drop is the touch-ups' doing: they repair what is seen, not how
the page is built. The last column still has the touch-ups that CSS draws (297
of 1804 are straight lines). Words right stay the same (1886 of 1949 on the
practice pages, 759 of 783 on the four designs; 1100 to 1102 of 1137 on the
seven), pictures right go from 234 to 249 of 255 on the practice pages, and
boxes from 264 to 263 of 300 and from 105 to 104 of 120, partly
because touch-ups beside a box confuse the score: Teacher's sidebar is drawn
just as before and counts as lost. On the four designs
six cards that had included their shadow now end where they should.

The price is more image: on average 49.0% to 51.6% of the frame on the seven
pages and 29.5% to 32.8% on the four designs, up to 5 points on one page, in up
to 150 small pieces. (The practice pages went from 13.5% to 13.3%, but only
because one page had been mostly image.) Touch-ups hide a wrong border or
radius instead of correcting it, so a page that looks right can still hold a
box with a slightly wrong style. Nearly all of the CSS lines lie along the edge
of a box of the page, so its own border is what should be corrected next.

That was the next step, together with the boxes that were still missing: icon
images clear where they show their button, sides beside a word kept out of the
letters, small badges, tiles and rings, cards with a photo on top, and edges
that are off by a pixel or two (steps 3 to 5). Before is 7aaf626, both built
in full on 2026-12-30:

| | Before | Now | Before, no touch-ups | Now, no touch-ups |
|---|---|---|---|---|
| Boxes right, 29 practice pages | 263 of 300 | **278** | 264 | **280** |
| Boxes right, the four designs | 104 of 120 | **114** | 106 | **115** |
| Faults a person can see, practice pages | 58 | 57 | 165 | **153** |
| Faults a person can see, the four designs | 44 | 43 | 107 | **81** |
| Faults a person can see, seven other pages | 56 | 58 | 132 | **127** |

So the page is built better, and looks about the same: with touch-ups the
faults that can be seen hardly move, and on the seven pages there are two more
(short lines along an edge, on three pages; one page has one less). Words right
stay the same on every page. The mean error rises slightly, from 0.568 to 0.571,
from 2.704 to 2.766 and from 1.874 to 1.899, mostly because of the clear icon
images, and images cover a little less of the page (32.7% to 31.5% on the four
designs). Most of the 28 boxes still wrong with touch-ups (19) are inside a
picture. All these pages were used to
find and tune the rules, so they are no holdout.

A follow-up looked at the six boxes still wrong on the four designs and fixed
four: 118 of 120 are right now, with and without touch-ups. The two left are
white cards on white, whose edge is partly not there in the picture. On the
other pages boxes, words and pictures stay the same, and the faults that can be
seen go from 57 to 56, 43 to 44 and 58 to 58 (without touch-ups from 153 to
153, 81 to 81 and 127 to 126).

Then came 22 boxes still wrong on the practice pages: cards that only their
shadow shows, circles on a line, cards built from pieces in one colour, and
photos with content on top. 292 of 300 are right now, against 278 before (293
without touch-ups, 280 before), built in full on 2026-12-30 at d673347 and
with this change. No page has fewer words, boxes or pictures right. The faults
that can be seen go from 48 to 43 on the practice pages, 42 to 41 on the four
designs and 42 to 42 on the seven other pages (without touch-ups from 145 to
124, 79 to 82 and 110 to 110). The three more are all on Staff. Images cover
more of the practice pages, 15.5% against 13.9%, since a photo is now one whole
picture under its cards. Of the eight boxes left, five are inside a picture.
The built pages did not show that the first version joined tiles that stand
a few pixels apart; pages drawn for the purpose did.

Teacher's hero photo stopped at y=306, but its soft lower edge runs under
the row of tiles to y≈363, and the page colour showed there as a white band.
Growing the photo lowered Teacher's MAE by 0.457 and the other pages' by
0.012–0.041, left text recall as it was, and cost raster coverage: Teacher
went from 28.6% to 31.3% and Student from 30.7% to 30.9%.

None of these steps is a clean holdout result. The gap between Rabbi's
photo and its cards was found on Rabbi, which is how the third row's rule
came about. The lettering's settings were swept on Student and Teacher
only, but the step was built after looking at all four pages' errors. The
glyph checks were designed on Teacher, and their limits (overlap 0.4 or
0.5, disagreement 0.02) were chosen by scores on all four pages.

### What changed the score in earlier rounds (Student)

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

- **Rows of a list sharing their evidence for a weight.** Rabbi went from
  3.582 to 3.676 and Staff from 4.722 to 4.823, and Staff's "Draft" came out
  bold.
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
- **A second round of word moves with the rebuilt lettering.** MAE fell by
  0.065 (Student) and 0.09 (Teacher), but Teacher's text recall fell from
  96.3% to 93.5% and its word offset grew from 0.54 to 0.84 px.
- **Tracing the rebuilt letters bolder.** Coverage levels of 0.45, 0.40 and
  0.35 gave Student 4.201, 4.306 and 4.555 and Teacher 5.371, 5.547 and
  5.829, against 4.193 and 5.320 at half coverage.
- **Starting the colour split from the main colour axis** instead of
  k-means++. Without photo growth, Student got worse (4.971) and Staff
  better (4.954). With k-means++, 3 attempts instead of 10 gave 4.332,
  5.329, 3.704 and 5.109, also without photo growth.

Measured, not built: kerning learned from the picture. The mean offset of
each letter pair explains only 9–17% of the variance in neighbouring
letters' offsets (leave-one-out; rms offset 0.30 px).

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

### text-reader against the other two

Measured 2026-12-29 with text-reader at 81056243 (v0.3.0). On 12 new
synthetic pages (seeds 100–111, 1,840 words, not looked at before):

| Reader | Words read | Precision | Line CER |
|---|---|---|---|
| Tesseract, as the build reads | 87.88% | 99.39% | 11.04% |
| PP-OCRv6, as the build reads | 99.73% | 99.84% | 0.13% |
| text-reader, as the build reads | **99.95%** | **100%** | **0.01%** |

Reading is only half of it, so six of these pages (seeds 100–105, 951 words)
were also built with each reader, and the words of the built page's DOM
compared with the design's: 829 were right with Tesseract, 947 with PP-OCRv6
and all 951 with text-reader. `evaluate.py`'s MAE hardly shows this (mean
1.03, 0.96 and 0.95).

On the four DorShav pages PP-OCRv6 had the lower MAE before the last step above:
3.994, 4.530, 3.562 and 4.615, against 4.039, 4.653, 3.582 and 4.633. text-reader
is still the default, because it gets the words right: PP-OCRv6's pages
say "(ε)" for "(3)" and "StudentsModule", and leave "⌘K", "AM" and "+9%" in the
picture. That costs little MAE and changes what the page says.
text-reader is also slower: 22–36 s a page on two threads, against
0.5–2.5 s for the other two.

### Pages other than DorShav

Measured 2026-12-31 with `proof/`, which looks at every word of the built
page: it must be live text with the right letters, in its place and drawn
like the design's. All columns are read with text-reader. "First" is d577861,
"boxes" adds the boxes from edges, "letters" the letters of each line and the
touch-ups (08d9b2e), "marks" the marks between words and the second look at
badges (7aaf626; the boxes of a0297b9 changed no count), "now" the letters
where the design has them, lines under and through words, small capitals, and
numbers in another size than their line.

| Pages | First | Boxes | Letters | Marks | Now |
|---|---|---|---|---|---|
| 29 practice pages from open-source templates | 95.6% | 96.3% | 1886 of 1951 (96.7%) | 1920 (98.4%) | **1934 (99.1%)** |
| 7 bourbon-shop pages with serif lettering | 96.2% | 96.4% | 1103 of 1137 (97.0%) | 1102 (96.9%) | **1118 (98.3%)** |
| 4 dashboard designs | 97.1% | 97.2% | 763 of 783 (97.4%) | 773 (98.7%) | **775 (99.0%)** |

The first two columns come from an earlier version of the score, which counted
two words fewer and took some right dashes and dots for wrong ones. The words
still wrong, by what is wrong with them, before the last step and now:

| Fault | Practice | Bourbon shops | Dashboards |
|---|---|---|---|
| Left in the picture | 4 → 4 | 9 → 9 | 1 → 1 |
| Drawn badly | 16 → 7 | 16 → 5 | 2 → 1 |
| Moved | 7 → 2 | 9 → 3 | 2 → 2 |
| Missing | 0 → 0 | 1 → 1 | 0 → 0 |
| Misread | 2 → 2 | 0 → 1 | 1 → 1 |
| Another letter's shape | 0 → 0 | 0 → 0 | 3 → 2 |
| Wrong colour | 2 → 2 | 0 → 0 | 1 → 1 |
| *An icon read as text* | 1 → 1 | 0 → 0 | 0 → 0 |
| *On the page but not in the design* | 9 → 9 | 9 → 7 | 1 → 1 |

The last two rows are not part of the word counts above them. Faults a person
can see went from 56 to 43, 58 to 39 and 44 to 42, and the mean error from
0.570 to 0.547, 1.894 to 1.802 and 2.769 to 2.744.

Three pages lost a word or got one more fault: a damaged
place of 191 px on clean-blog-about, an "n" in "Participants" on Staff, and
"FURY" on ef-home, where the small "TM" beside it is now read as part of the
word by the score.

The letters of each line lowered the mean error on 38 of the 40 pages. It
rose on one-page-wonder-index (0.66 to 0.75) and resume-index (0.47 to 0.50),
where a right "g" and "O" in large headings were doubted and drawn plainly.
These pages were used to find and tune the fixes, so they don't show how
the generator does on designs it has never seen. Seven more pages of the
bourbon shops, and 30 of the templates, are kept unseen for that.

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

These builds predate the rebuilt lettering. Repeated on c36c56a
(2026-12-29), Tesseract → PP-OCRv6:

| Page | MAE | Text recall |
|---|---|---|
| Student | 4.313 → **4.096** | **91.8%** → 90.8% |
| Teacher | 4.884 → **4.730** | 96.3% → 96.3% |
| Rabbi | **3.646** → 3.747 | **96.5%** → 95.2% |
| Staff | 5.097 → **4.670** | **91.4%** → 90.5% |

Text recall is scored against Tesseract's own reading of the design,
misread icons included, so it favours Tesseract.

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

Seen in the pages described under *Results*, next to the designs. The regression limits
(MAE 10, text recall 75%, raster coverage 40%) catch none of them.

Faults that change what the page says:

- None known with the default reader. The reading was checked by eye on all
  four pages: every word is read correctly and no icon is read as text.
  `--reader tesseract` still reads icons as words ("all" from Staff's bar
  chart, "38K" for "⌘K") and `--reader ppocr` still reads "(3)" as
  "(ε)" and joins "StudentsModule".
- **A misread letter can still be hidden**, drawn like the picture's while the
  text is wrong. Of made-up misreadings about 3 in 100 get through where
  one happens once on a page, 18 in 100 where it happens twice and 27 in 100
  where it happens three times (see step 7), and about 8 in 100 on a page of
  only two lines. "c" for "C" and "I" for "l" always get through, because they
  are drawn alike.
- **Two digits far apart can be read as one number**: "7 9" in very small
  print came out as "79". That is text-reader's reading.
- **A minus with a space before its number is lost** ("− 40" gives "40"),
  because text-reader does not return it. It is still seen in the picture.
- **A crossed-out number can be misread, and its line missed.** Of 760 drawn
  words with a line under or through them, 725 kept it, none got the wrong
  kind, and 738 were read right (716 before). A small "8" under a strike can
  come out as "0": "$842.66" was read as "$042.66".
- **Short words often lose their line, or stay a picture.** In a test of 13
  numbers in six typefaces at 13 and 18 px, 133 of 156 underlines and 101 of 156
  strikes came back; the others are mostly "7", "$1" and "12". Of the 55 lost
  strikes 47 can't be read either, so they stay a picture with their line. Of
  858 old prices on two drawn pages, 814 became live text with their line, 28
  stayed a picture, ten were misread but kept the line, and six were live
  without it: "$656" and five misread ones ("$855" as "55"). One digit alone
  never gets an underline. A word with both lines keeps the strike only, and a line
  under a part of a word goes under all of it or is lost ("$50.00/mo" with the
  price struck).
- **Small capitals beside a word that is all small** ("New T-Shirts and
  Hats") are not recognised, because "AND" there has no larger letter. The
  line's letters are then traced from both sizes and look wrong.
- **A number in another size than its line is not always noticed.** On 14
  pages with small cents, raised figures, units and changes in %, 96 of
  101 such lines were cut. Of 109 lines of one size whose heights look like
  two, 9 were cut too, with little harm, since their parts stay side by side.
  An underline has a gap at each cut, and where a heading is cut only its
  larger part is the `h1`. Numbers further apart than about three quarters
  of their height were never
  one line, so "2,300" and a "+3%" far to its right can be copied in another
  order than they are seen.
- **A point between two "1"s in small print can nearly vanish.** Under 16px
  the digits are the page's own, whose "1" has feet, so "71.17" was read
  "7117" in the built page. Its live text is right.
- **A doubtful sign is not live text.** Under 75% sure for "<" and ">", or 90%
  for the others, it stays in the picture, and copied text lacks it. On a dark
  background that happens more often.
- **Some small text is still a picture**: a single letter in a badge or an
  avatar (Gentelella's "G"), because an icon there looks the same to the
  recognisers, and "CO" in resume-index's narrow address line. Of 3,000
  whole numbers drawn in badges in ten typefaces at 9 to 15 px, 2,455 were
  read right, 545 stayed a picture and none was read wrong; nearly all of
  those left have two digits or more, which touch or are under 8 px tall.
  Blurred and saved as JPEG they nearly all stay a picture. So do a number
  that reaches its badge's edge, one with a point, a sign or a raised digit
  ("3.14", "-7", "2⁵"), and most badges of one colour that stand within 4 px
  of each other.
- **A few badges can still give a wrong number**, where text-reader itself
  misses them. With letters set 0.5 to 1.5 px closer than normal, a point or
  a minus can melt into its digit: 16 of 900 such badges, "-4" as "4" among
  them, and none at normal spacing. Cyrillic letters shaped like digits, such as "З" and
  "б", were read as "3" and "6" in 40 of 300.
- **An icon that shows characters can count as text.** Of 4,910 icons from
  Bootstrap Icons and Font Awesome drawn in badges, two did, and both
  show what was read: the eBay and Hips logos.
- **Hebrew is not read.** Hebrew names stay in the picture. Where text-reader
  takes such letters for numbers ("77"), they are turned down.

Faults of lettering:

- **Spacing slips inside a word** where the design's letters fit IESans
  worst: Teacher's "Grading" in the sidebar has a gap after the "G", Rabbi's
  "Questions" one after the "Q", and the
  letters of Staff's "Operations" heading are set too wide.
- **Neighbouring labels can get different weights**, and lines of one font
  too: plain Liberation Sans comes out partly at 400 and partly at 500. Each piece of text is
  weighed on its own, so in Staff's "Staff Operations • Support • Coordinate
  • Deliver" the third is bolder than the others.
- **A doubted letter can stand out.** It is drawn in IESans where the line has
  no other of its kind: the "F" of a serif "FURY", the "Q" of "ACQUIRE", the
  "g" of a 92px "Page".
- **Small capitals need a whole line of them.** In a line where one word
  has them and another doesn't, all capitals are one size.
- **A comma is lost** between two words of one line on a bourbon-shop page.
- **A line in a typeface of its own can keep another's letters.** One short
  line that differs only a little is not split off, because unevenly set
  letters look just as different. Splitting it cost Teacher's "Grading" its
  "i".
- **Hebrew is not read.** A Hebrew name on a bourbon-shop page came out as
  "77".

Faults of shape:

- **Slivers of shadow stay as images.** Below some rows of cards a pale strip
  a few pixels high ends in a straight cut.
- **Cards in a row can get different shadows.** Each card's shadow is fitted
  on its own, and one next to a photo is often judged by less of its rim.
- **Small round marks are images.** Checkboxes, switches and other shapes
  under about 20px often are not found as boxes, unless they cast a shadow.
- **A field joined to its button can be missed.** Where a search field and
  its button share one outline, only the button is found.
- **Boxes over a photo in nearly its colour are missed**, such as a dark
  see-through menu bar on a dark photo.
- **A photo with a plain backdrop can be cut into pieces.** The backdrop and the
  dark areas pass for flat surfaces, so only the parts in between are
  pictures and straight seams show (the `clean-blog-contact` practice page).
  `photos` finds it whole only where nearly all of it has a photo's grain, and
  not at all in a picture that is noisy everywhere, such as a JPEG.
- **Cards with round corners a few pixels apart are joined** where their borders
  or shadows run together.
- **Thin outlined pills are missed.** A pill with a one-pixel line whose ends
  are half circles stays a picture or loses its line.
- **A full-page glow is one image.** Where no gradient comes close to the
  background (a radial glow, soft blobs of colour), the whole page becomes a
  picture.
- **Faint strips inside a page frame are missed.** A header or sidebar within
  about 10 levels of the frame's colour is drawn in the frame's colour.
- **A pale card with a darker panel just inside it can be dropped** as if it
  were the panel's shadow. This took a card within 7 levels of the page.

Causes and limits:

- **A mixed-weight line has two parts at most**, and a cut without a colon
  or number to support it needs strong evidence, so some may be missed.
- **White text on a coloured button can go unread.** With slightly hinted
  greyscale text, Tesseract read neither word of the round-trip test's
  "Continue learning" on a blue pill. Pinned rendering avoids it in the
  tests and scores, but pictures of hinted text can still hit it.
- **With the other two readers, small light-grey text is dropped** when its
  synthesis correlation is low, for example Teacher's "2h", "18" and "AM". It
  stays in the picture.
- **The lettering is still approximate.** Rebuilt glyphs follow the
  pictures' letters, but a line has one shape for each character, a
  character drawn once keeps that one drawing's offset, and
  characters that fail the glyph checks everywhere keep IESans.
  Each character has one learned width for all weights, so the spacing
  inside words still differs a little.
  Text was 54–64% of each page's remaining MAE on d731d7e.
  One shape per character is close to its limit: per letter, the mean alpha
  error is 0.076 (Student) and 0.085 (Teacher), and the pictures' own
  letters vary by 0.063 and 0.064 after alignment.
- **With `--reader tesseract`, an icon inside a word's box is erased and the
  word stretched over it.** Tesseract reads Teacher's "24 >" as "24" with a box over the chevron. The
  chevron is taken out of the background as part of the word, and "24" is
  spread across the box, drawn as "2 4".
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
- **The word-offset score is sensitive to single OCR slips.** One wide
  merged word in the render's reading can move a page's mean offset by
  0.3px (see the scoring contract).
- **Icons are images**, not SVG or an icon font, and photos are lossless
  crops, so pages are large (~0.9 MB).
- **The layout is fixed.** Absolute positions at the picture's size reproduce the
  picture, not a responsive site. Each word is placed on its own, so
  editing one word does not move the rest of its line. Turning the container tree into flex/grid
  layout is the next step.
- **The Rabbi seventh tile reads "My Learning".** The owner's manual says
  "Beis Midrash". The generator follows the picture, and the holdout page is
  not a role build.

## Ideas from other projects

Three web surveys on 2026-12-21 looked for the most used open projects in
these areas:

- screenshot-to-code generators and their benchmarks
- UI screen parsing and page layout
- OCR engines
- inpainting
- raster-to-vector tracing
- image-comparison metrics

No code was copied. Three ideas are in this branch:

- **Per-character boxes** from [RapidOCR](https://github.com/RapidAI/RapidOCR)
  (Apache-2.0): the `--reader ppocr` path.
- **Word scores** from the [Design2Code](https://arxiv.org/abs/2403.03163)
  benchmark, reimplemented from the paper: matched text area, text offset and
  text colour ΔE00, with difflib's similarity as the paper uses.
- **Fonts written with [fontTools](https://github.com/fonttools/fonttools)**
  (MIT) for the rebuilt lettering. The rebuilding method is this project's
  own.

Candidates for next steps, most useful first. The licences below are as the
surveys reported them; each must be checked before adoption:

1. **A photo inpainting model.** [MI-GAN](https://github.com/Picsart-AI-Research/MI-GAN)
   (MIT code and weights) offers a 28 MB ONNX pipeline; OpenCV Zoo's
   [LaMa](https://github.com/advimman/lama) export is 93 MB (Apache-2.0).
   Either would let text over the hero photo become live text without
   Telea's smear. Telea would stay for flat surfaces. Both were trained on
   Places2, whose terms were not checked. Neither has been downloaded.
2. **Flex layout from the container tree.** LayoutCoder (ISSTA 2025,
   Apache-2.0) projects element boxes onto both axes and splits at the
   widest gaps into nested rows and columns (recursive XY-cut), without an
   LLM. Figma-Context-MCP (MIT) has rules for turning such groups into flex
   rows, columns and gaps. That would address the fixed layout.
3. **Grouping boxes into lists and cards.** UIED and GUI-Perceptual-Grouping
   (both Apache-2.0) merge UI elements with Gestalt rules, which would give
   repeated cards one shared structure.
4. **Icons as SVG.** [vtracer](https://github.com/visioncortex/vtracer) 1.0
   traces bitmaps from Python (`convert_pixels`). Matching icons against open
   icon sets first would give exact shapes, and pages would shrink.
   OmniParser's icon detector (MIT) ships only as TorchScript, which this
   project does not load (ONNX or safetensors only).
5. **Hebrew.** PP-OCRv6 does not read it, but Tesseract's `heb` and
   `script/Hebrew` models do. Lines in Hebrew script could go to Tesseract.
6. **A perceptual score** next to MAE, such as
   [NVIDIA FLIP](https://github.com/NVlabs/flip).
7. **Voting across readers.** Pair words across Tesseract, PP-OCRv6 and a
   third recogniser, then vote per character.

Set aside:

- LLM generators such as [screenshot-to-code](https://github.com/abi/screenshot-to-code):
  they need a cloud model.
- Vision-language OCR models: the surveyed ones are slow without a GPU.
- Detectors built on Ultralytics YOLOv8: AGPL-3.0.
- The FcF, MAT and DeepFill inpainting models: the surveys found
  non-commercial terms on their weights.

## Next steps

1. Checks that fail on the faults listed under *Known failures*, since the
   present scores do not.
2. Fields that share an outline with their button, and marks under 20px
   (see *Known failures*). Judge box changes by boxes found, not by MAE,
   which rewards boxes that are lost to images.
3. One weight for labels that belong together (list rows, the pieces of a
   subtitle). Letting rows share their evidence was tried and made it worse
   (see *Tried and removed*).

## Files

| File | Role |
|---|---|
| `build.py` | pipeline and CLI for one or more designs |
| `run_all.py` | all references, prototype scores, summary, regression limits |
| `ocr.py` | text-reader (box snapping), Tesseract passes, PP-OCRv6 reader (separator split, glyph snapping), plausibility filter, glyph measurement, line grouping |
| `again.py` | second look with text-reader's three recognisers: numbers in badges, stray words, icons read as numbers |
| `segment.py` | plate, components, fills, shapes, snapping, growth, shadows, image regions and their growth under cards |
| `textfit.py` | canvas metrics, word verification, analytic text fit, bold and regular parts of a line, render refinement, per-word moves |
| `rules.py` | lines under and through words: found, taken off the picture, drawn again as `<u>` and `<s>` |
| `typeface.py` | the design's lettering rebuilt as fonts: character widths, glyph samples, registration, tracing, glyph checks |
| `emit.py` | nested absolutely positioned HTML with embedded fonts and images, per-word placement |
| `render.py` | headless Chrome under the capture contract |
| `evaluate.py` | MAE, raster coverage, text recall, Design2Code-style word scores (CIEDE2000) |
| `ocrbench.py` | text-reading benchmark against DOM ground truth |
| `test_generator.py` | synthetic-image unit tests and a render → rebuild round trip |
| `fonts/` | IESans WOFF2 subsets (OFL 1.1) and the script that builds them |
