"""Rebuild the embedded IESans web fonts from Lato 2.015.

The generator embeds fonts in every page because system fonts differ between
machines and made earlier scores drift by up to 1.28 MAE. Lato is the closest
measured match for the reference designs. Its licence reserves the font name
"Lato", so these subsetted derivatives are renamed IESans; the original
copyright notice and the SIL Open Font License stay in each file and in
OFL.txt.

Usage: python generator/fonts/build_fonts.py [path to Lato TTF directory]
"""
import sys
from pathlib import Path

from fontTools import subset
from fontTools.ttLib import TTFont

WEIGHTS = {400: "Regular", 500: "Medium", 600: "Semibold",
           700: "Bold", 800: "Heavy", 900: "Black"}
UNICODES = (list(range(0x20, 0x7F)) + list(range(0xA0, 0x100)) +
            [0x2013, 0x2014, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022,
             0x2026, 0x2039, 0x203A, 0x20AC, 0x2122, 0x2190, 0x2192])
HERE = Path(__file__).resolve().parent


def rename(font, weight, style):
    family = "IESans"
    full = f"{family} {style}"
    for record in font["name"].names:
        if record.nameID in (1, 16):
            record.string = family
        elif record.nameID in (4,):
            record.string = full
        elif record.nameID == 6:
            record.string = f"{family}-{style}"
        elif record.nameID == 3:
            record.string = f"{family}-{style}-subset-of-Lato-2.015"
        elif record.nameID == 7:
            record.string = ("Derived from Lato. Lato is a trademark of "
                             "tyPoland Lukasz Dziedzic.")
    font["OS/2"].usWeightClass = weight


def build(source_dir):
    for weight, style in WEIGHTS.items():
        src = Path(source_dir) / f"Lato-{style}.ttf"
        options = subset.Options()
        options.flavor = "woff2"
        options.name_IDs = ["*"]
        options.name_languages = ["*"]
        options.notdef_outline = True
        font = TTFont(src)
        sub = subset.Subsetter(options)
        sub.populate(unicodes=UNICODES)
        sub.subset(font)
        rename(font, weight, style)
        out = HERE / f"IESans-{weight}.woff2"
        font.flavor = "woff2"
        font.save(out)
        print(out.name, out.stat().st_size, "bytes")


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "/usr/share/fonts/truetype/lato")
