#!/usr/bin/env python3
"""
recolor_pdf.py - gives an existing PDF (e.g. a publisher's e-book with vector text) the same
sepia / gray / night colours as bookscan_pdf.py, without rasterising it.

Every page gets an opaque white backdrop, then its original content, then full-page rectangles
in PDF blend modes that map each colour channel linearly, paper (white) -> background and
ink (black) -> text colour:
    light modes:  Multiply by m, then Screen with the text colour
    dark modes:   Difference with white (inverts), Multiply by m, then Screen with the background
Text stays vector, selectable and searchable; bookmarks, links and page labels are untouched.
In dark modes, photos (continuous-tone images) get an inverted /Decode, so after the page is
inverted they come out positive; line art (1-bit images, vectors) is inverted with the page.

Examples:
  python recolor_pdf.py book.pdf                      # "book sepia.pdf", "book gray.pdf", "book night.pdf"
  python recolor_pdf.py book.pdf -o book-night.pdf --mode night
  python recolor_pdf.py book.pdf --mode custom --bg 2B2520 --fg E8DCC8
"""
import argparse, os, sys

import pikepdf
from pikepdf import Array, Dictionary, Name

from bookscan_pdf import ALL_MODES, MODES

def _rgb(h):
    h = h.lstrip("#")
    if len(h) != 6:
        sys.exit(f"colour must be 6 hex digits, e.g. F4ECD8: {h!r}")
    return [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]

def _nums(c):
    return " ".join(f"{max(0.0, min(1.0, v)):.4f}" for v in c).encode()

def _components(cs):
    """Number of colour components of an image colour space, or None if it can't be inverted."""
    if isinstance(cs, Name):
        return {"/DeviceGray": 1, "/DeviceRGB": 3, "/DeviceCMYK": 4, "/CalGray": 1, "/CalRGB": 3}.get(str(cs))
    if isinstance(cs, Array) and len(cs):
        kind = cs[0]
        if kind == Name.Separation:
            return 1
        if kind == Name.DeviceN:
            return len(cs[1])
        if kind == Name.ICCBased:
            return int(cs[1].get("/N", 3))
        if kind in (Name.CalGray, Name.CalRGB):
            return 1 if kind == Name.CalGray else 3
    return None

def keep_photos_positive(pdf):
    """Inverts /Decode of continuous-tone images (8+ bits per component; not masks, not indexed),
    so that the page-wide inversion of a dark mode shows them positive again.
    Returns (images changed, JPEG 2000 photos that ignore /Decode and stay negative)."""
    done, jpx = 0, 0
    for obj in pdf.objects:
        if not isinstance(obj, pikepdf.Stream) or obj.get("/Subtype") != Name.Image:
            continue
        if obj.get("/ImageMask") or int(obj.get("/BitsPerComponent", 8)) < 8:
            continue
        filt = obj.get("/Filter")
        filters = list(filt) if isinstance(filt, Array) else [filt]
        if Name.JPXDecode in filters:
            jpx += 1
            continue
        n = _components(obj.get("/ColorSpace"))
        if n is None:
            continue
        dec = obj.get("/Decode")
        dec = [float(v) for v in dec] if dec is not None else [0.0, 1.0] * n
        obj.Decode = Array([dec[i ^ 1] for i in range(len(dec))])     # swap each (min, max) pair
        done += 1
    return done, jpx

def recolor(src, dst, bg_hex, fg_hex):
    """Writes dst: src with paper -> bg and ink -> fg. Returns (pages, photos kept positive, JPX photos)."""
    bg, fg = _rgb(bg_hex), _rgb(fg_hex)
    dark = sum(bg) < sum(fg)
    if dark:     # u = 1 - v after Difference;  out = bg + u * m * (1 - bg)
        screen, mult = bg, [(f - b) / (1 - b) if b < 1 else 0.0 for f, b in zip(fg, bg)]
    else:        # out = fg + v * m * (1 - fg)
        screen, mult = fg, [(b - f) / (1 - f) if f < 1 else 0.0 for f, b in zip(fg, bg)]
    pdf = pikepdf.open(src)
    photos, jpx = keep_photos_positive(pdf) if dark else (0, 0)
    gs = {bm: pdf.make_indirect(Dictionary(Type=Name.ExtGState, BM=Name(bm)))
          for bm in ("/Difference", "/Multiply", "/Screen")}
    for page in pdf.pages:          # qpdf has already moved inherited /Resources onto each page
        x0, y0, x1, y1 = [float(v) for v in page.mediabox]
        rect = b"%.3f %.3f %.3f %.3f re f" % (x0, y0, x1 - x0, y1 - y0)
        name = {bm: str(page.add_resource(v, Name.ExtGState, prefix="Recolor")).encode()
                for bm, v in gs.items()}
        over = b""
        if dark:
            over += b"q %s gs 1 1 1 rg %s Q\n" % (name["/Difference"], rect)
        over += b"q %s gs %s rg %s Q\n" % (name["/Multiply"], _nums(mult), rect)
        over += b"q %s gs %s rg %s Q\n" % (name["/Screen"], _nums(screen), rect)
        page.contents_add(pdf.make_stream(b"q 1 1 1 rg " + rect + b" Q q\n"), prepend=True)
        page.contents_add(pdf.make_stream(b"\nQ\n" + over))
        # blend in RGB: in a CMYK blending space Multiply/Screen would act differently
        page.obj.Group = Dictionary(Type=Name.Group, S=Name.Transparency, CS=Name.DeviceRGB)
    pdf.save(dst)
    return len(pdf.pages), photos, jpx

def main():
    ap = argparse.ArgumentParser(description="Existing PDF -> sepia / gray / night colours, still vector.")
    ap.add_argument("input", help="PDF to recolour")
    ap.add_argument("-o", "--output", help="output file name (default: <input> <mode>.pdf)")
    ap.add_argument("--mode", default="all", choices=[m for m in MODES if m != "white"] + ["all", "custom"],
                    help="sepia | gray | night | all (= sepia+gray+night) | custom")
    ap.add_argument("--bg", help="background colour for --mode custom, hex e.g. F4ECD8")
    ap.add_argument("--fg", help="text colour for --mode custom, hex e.g. 3A2E22")
    a = ap.parse_args()
    if a.mode == "custom" and not (a.bg and a.fg):
        sys.exit("--mode custom needs --bg and --fg (hex, e.g. --bg 2B2520 --fg E8DCC8)")
    if a.mode == "all":
        targets = [(m, MODES[m]) for m in ALL_MODES]
    elif a.mode == "custom":
        targets = [("custom", (a.bg, a.fg))]
    else:
        targets = [(a.mode, MODES[a.mode])]
    stem, ext = os.path.splitext(a.output or a.input)
    for name, (bg, fg) in targets:
        out = a.output if a.output and len(targets) == 1 else f"{stem} {name}{ext or '.pdf'}"
        if os.path.abspath(out) == os.path.abspath(a.input):
            sys.exit(f"output would overwrite the input: {out}")
        n, photos, jpx = recolor(a.input, out, bg, fg)
        note = f", {photos} photos kept positive" if photos else ""
        print(f"-> {out}  ({n} pages{note})")
        if jpx:
            print(f"   ! {jpx} JPEG 2000 photo(s) ignore /Decode and stay negative in this mode", file=sys.stderr)

if __name__ == "__main__":
    main()
