# Proof: does the page look and read like the picture?

The generator's mean pixel error says little about what a person sees: a page with the
heading "C a l l" or a white stripe over a card scores as well as a clean one. This
folder counts those faults one by one, on designs that the generator was not made for.

    python proof/run.py                    # build and judge the 29 practice pages
    python proof/run.py NAME ...           # some of them (python proof/pages.py --list)
    python proof/run.py --reader ppocr     # with the other text reader
    python proof/run.py --dorshav          # the four DorShav designs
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
(`labels/`). Pictures and icons have no right answers there, so damage to them counts as
a blemish.

## What counts

`score.py` lists every kind of fault. In short: a word has to be real text with the
same letters, in its place, in its colour and drawn properly; a box has to be one box
with every edge within 2 pixels (or 90% overlap); a picture has to look the same; and no
other patch of the page may look different. Each fault says whether it can be **seen**.
The rest look right but are built wrong, such as a word that is only part of an image.

## Practice pages and final pages

- **Practice pages (29)** are for finding and fixing faults. Look at them all you like.
- **Final pages (30)** come from other templates. Nobody looks at them, builds them or
  fixes anything because of them. They are for one honest test at the end:
  `python proof/run.py --final "why now"`, which notes itself in `FINAL-RUNS.md`.

Templates were dealt out by the checksum of their name, not by how they look. The final
pages were opened once by a script that printed only how many words, boxes and pictures
each has, to be sure that they load.

## Where it stood at the start (29 practice pages, 29 December 2026)

| | Tesseract | PP-OCRv6 |
|---|---|---|
| Words right, of 1958 | 1474 (75.3%) | 1673 (85.4%) |
| Boxes right, of 284 | 154 (54.2%) | 170 (59.9%) |
| Pictures right, of 262 | 240 (91.6%) | 230 (87.8%) |
| Faults | 752 | 581 |
| Faults to be seen | 413 | 420 |
| Pages without a fault | 0 | 1 |

No page crashed. PP-OCRv6 turns far more words into real text, but the page doesn't look
better for it: more words are extra (52 instead of 18) and more icons are read as words
(11 instead of 5), and about as many words are drawn badly (128 and 139).
Tesseract ran at 0b73b1e and PP-OCRv6 at 6afa918; the generator was the same in both.

The four DorShav designs with Tesseract: 661 of 783 words (84.4%), 60 of 120 boxes
(50.0%), 259 faults, 166 of them to be seen.

## What this doesn't show

- Templates are cleaner than pictures made by an image generator: sharp letters, exact
  colours. The DorShav designs cover some of that, with only four pages.
- The limits for "looks different" were set by eye by one judge, on practice pages. Near
  the limit some marked words are only a little uneven.
- A word that is evenly bolder or thinner than in the design is not a fault yet.
- Only the first screen of each page is used, in six sizes from phone to desktop.
- Whether buttons work, and how the page behaves at another width, isn't tested.
