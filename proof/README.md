# Proof: does the page look and read like the picture?

The generator's mean pixel error says little about what a person sees: a page with the
heading "C a l l" or a white stripe over a card scores as well as a clean one. This
folder counts those faults one by one, on designs that the generator was not made for.

    python proof/run.py                    # build and judge the 29 practice pages
    python proof/run.py NAME ...           # some of them (python proof/pages.py --list)
    python proof/run.py --reader ppocr     # with another text reader (tesseract, ppocr)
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
So is an image laid over a wrong line or border to hide it (`patch`): the page looks right, and
the mistake is still in it. Where a design's pictures have no right answers, that can't be told.
So when a build reports such images (`touch_up_boxes` in `report.json`), each page is judged a
second time with them taken out. **Compare engines by that number, "without touch-ups"**, with the
share of the page that is image beside it: a page that is one big image looks right as well.
A touch-up on the edge of a box can make a good box count as lost, so the boxes right without them
are the ones to compare too.

Faults don't hide each other: where a box is lost, a blemish inside it still counts, and so
does every other damaged place in a photo, however large the photo is. What is clearly one
mistake is one blemish: marks right on the outline of one box, marks within 40 pixels of each
other in one picture, or one line in pieces (cut by words, or with short gaps). An edge may be one pixel off.

A page whose build crashed counts as all wrong. A summary says which pages are missing, and
which results come from another reader or from an older version of the score.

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
made with, and a checksum of its words and their places. Clocks stand still, chance always falls the same way and charts are drawn again
when their font is there, so the same page gives the same design (all 29 came out the same in four
openings); if it doesn't, the summary says that scores can't be compared. Fonts and pictures that a template takes from another
website are not at a fixed version, so that can happen. After a wanted change:
`python proof/pages.py --write-designs`.

## Where it stands (30 December 2026)

"Now" is the generator at 08d9b2e, which lays touch-ups over places it drew wrong. **The column
without them is the one to compare**; the last column is what a person sees. The two columns before
them are the generator at 005836d, without the new text-reader, boxes and touch-ups.

| | Before, Tesseract | Before, PP-OCRv6 | Now, without touch-ups | Now |
|---|---|---|---|---|
| **29 practice pages:** words right, of 1951 | 1571 (80.5%) | 1771 (90.8%) | 1885 (96.6%) | 1886 (96.7%) |
| Boxes right, of 300 | 165 (55.0%) | 183 (61.0%) | 264 (88.0%) | 263 (87.7%) |
| Pictures right, of 255 | 230 (90.2%) | 225 (88.2%) | 236 (92.5%) | 249 (97.6%) |
| Faults that can be seen | 390 | 358 | 190 | 78 |
| Touch-ups | 0 | 0 | | 732 |
| **Four DorShav designs:** words right, of 783 | 692 (88.4%) | 723 (92.3%) | 763 (97.4%) | 763 (97.4%) |
| Boxes right, of 120 | 65 (54.2%) | 63 (52.5%) | 106 (88.3%) | 104 (86.7%) |
| Faults that can be seen | 157 | 137 | 105 | 42 |
| Touch-ups | 0 | 0 | | 425 |

No page crashed. 4 of the practice pages have no fault, and 2 of these show none without their
touch-ups either. On average 14% of a practice page is image, and 40% of a DorShav design. The text and box methods were
tuned on the practice pages, so only the final pages can show how the generator does on websites
it has never met.

Counts published before this came from earlier versions of the score and can't be compared
with these.

## What this doesn't show

- Templates are cleaner than pictures made by an image generator: sharp letters, exact
  colours. The DorShav designs cover some of that, with only four pages.
- The limits for "looks different" were set by eye by one judge, on practice pages. Of the
  words marked "drawn", about half look damaged at full size and half only uneven.
- A letter or digit drawn like another one is looked for by its shape (`letters.py`), and many
  are missed when they are small. A reviewer's 28 letter swaps, chosen to be hard, were found 20
  times at 18 pixels, 16 at 13 and 9 at 11. In an easier set of 20 swaps, 12 to 28 pixels high in three
  typefaces, it finds 95%. It doesn't find letters that melt together ("burn" as "bum"), O for 0,
  I for l, or capitals for small letters of the same shape, and now and then it marks a crowded
  letter that is fine. A page that passes can still have a wrong small letter or digit.
- Small marks along the outline of one box count once, however many there are. So do lines at one
  height with short gaps between them and no boxes around them, such as underlines below three tabs.
- `patch` misses most small images laid over a mistake: those thinner than 5 pixels, those that change
  fewer than 30, and those in a real picture. The count without touch-ups finds them, but only
  when the build lists them, so an engine that keeps them to itself looks better than it is.
- A dot of up to 4 pixels, such as "·", is checked for its place, size and colour, not for its shape.
- A CSS line laid over a border that is wrong underneath counts as mended in both counts.
- Where a box is lost, a very faint patch inside it counts as part of the lost box.
- A thin line through a word (2 pixels) is missed; a thicker one is found.
- A word that is evenly bolder or thinner than in the design is not a fault yet.
- Only the first screen of each page is used, in six sizes from phone to desktop.
- Whether buttons work, and how the page behaves at another width, isn't tested.
