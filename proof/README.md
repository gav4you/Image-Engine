# Proof: does the page look and read like the picture?

The generator's mean pixel error says little about what a person sees: a page with the
heading "C a l l" or a white stripe over a card scores as well as a clean one. This
folder counts those faults one by one, on designs that the generator was not made for.

    python proof/run.py                    # build and judge the 29 practice pages
    python proof/run.py NAME ...           # some of them (python proof/pages.py --list)
    python proof/run.py --reader ppocr     # with the other text reader
    python proof/run.py --dorshav          # the four DorShav designs
    python proof/run.py --labels FOLDER    # other designs with hand-made answers
    python proof/run.py --rescore          # judge finished builds again after a change here
    python -m unittest discover -s proof   # planted faults: the score has to find them

Results are in `visual-results/proof/` (not committed): for each page the design, the
page made from it, `faults.png` with every fault drawn on both, and `faults.json`.
`--part 1/3` splits the work over processes; `--summary` then adds it all up.

## How it knows what is right

The designs are open-source website templates (MIT, from npm, at a fixed version and
checksum: `pages.json`). Chrome opens the template and takes one picture. **The
generator gets only that picture.** The right words, boxes and pictures come from the
template's own code, and the page that the generator makes is read in the same way. No
text reader takes part in judging, so none can mark its own work.

The DorShav designs have no code. Their words and boxes were written down by hand
(`labels/`; a `"picture"` in such a file says where another design is). Pictures and icons have no right answers there, so damage to them counts as
a blemish.

## What counts

`score.py` lists every kind of fault. In short: a word has to be real text with the
same letters, in its place, in its colour and drawn properly; a box has to be one box
with every edge within 2 pixels (or 90% overlap); a picture has to look the same; and no
other patch of the page may look different. Each fault says whether it can be **seen**.
The rest look right but are built wrong, such as a word that is only part of an image.

Faults don't hide each other: where a box is lost, a blemish inside it still counts, and so
does a second damaged place in a photo. Several marks along the outline of one box, or in
one picture, are one blemish. A page whose build crashed counts as all wrong, and a
summary says which pages are missing.

## Practice pages and final pages

- **Practice pages (29)** are for finding and fixing faults. Look at them all you like.
- **Final pages (30)** come from other templates. Nobody looks at them, builds them or
  fixes anything because of them. They are for one honest test at the end:
  `python proof/run.py --final "why now"`, which notes itself in `FINAL-RUNS.md`.

Templates were dealt out by the checksum of their name, not by how they look. The final
pages were opened once by a script that printed only how many words, boxes and pictures
each has, to be sure that they load.

A final run needs committed code, and every part of it is noted, also when it is split.

`designs.json` holds a coarse outline of each practice design that the published scores were
made with. Clocks stand still, chance always falls the same way and charts are drawn again
when their font is there, so the same page gives the same design; if it doesn't, `run.py`
warns that scores can't be compared. Fonts and pictures that a template takes from another
website are not at a fixed version, so that can happen. After a wanted change:
`python proof/pages.py --write-designs`.

## Where it stands (1893a4e, 29 December 2026)

| | Tesseract | PP-OCRv6 |
|---|---|---|
| **29 practice pages:** words right, of 1945 | 1472 (75.7%) | 1671 (85.9%) |
| Boxes right, of 295 | 156 (52.9%) | 173 (58.6%) |
| Pictures right, of 256 | 234 (91.4%) | 224 (87.5%) |
| Faults, and how many can be seen | 733, 383 | 533, 364 |
| Pages without a fault | 0 | 1 |
| **Four DorShav designs:** words right, of 783 | 662 (84.5%) | 696 (88.9%) |
| Boxes right, of 120 | 62 (51.7%) | 59 (49.2%) |
| Faults, and how many can be seen | 257, 164 | 215, 138 |

No page crashed. PP-OCRv6 turns many more words into real text, but the page looks only a
little better for it: about as many words are drawn badly (127 and 139), and more icons are
read as words (14 and 5).

Two earlier counts were too high because of mistakes in this score, now mended: labels
inside charts and hints that the design hides were counted as faults of the page.

## What this doesn't show

- Templates are cleaner than pictures made by an image generator: sharp letters, exact
  colours. The DorShav designs cover some of that, with only four pages.
- The limits for "looks different" were set by eye by one judge, on practice pages. Of the
  words marked "drawn", about half look damaged at full size and half only uneven.
- A letter or digit drawn like another one is looked for by its shape (`letters.py`). In
  trials with 20 single swaps in three typefaces, 12 to 28 pixels high, it finds 95%, and 15
  of 20 in the worst case, small serif letters. It doesn't find letters that melt together ("burn" as "bum", "Team" as "Tearn"), O for 0, I
  for l, or capitals for small letters of the same shape. Where letters are crowded it now and then marks one that is fine.
- A thin line through a word (2 pixels) is missed; a thicker one is found.
- A word that is evenly bolder or thinner than in the design is not a fault yet.
- Only the first screen of each page is used, in six sizes from phone to desktop.
- Whether buttons work, and how the page behaves at another width, isn't tested.
