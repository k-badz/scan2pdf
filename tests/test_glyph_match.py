#!/usr/bin/env python3
"""
Safety test of --glyph-reuse (glyph_reuse.run) on a synthetic page of known glyphs: noisy, lighter
and darker renderings of the same character must mostly share a template, easily confused different
characters must never share one.
Run:  python tests/test_glyph_match.py     (or: python -m pytest tests)
Needs potrace (templates are traced); skipped without it.
"""
import collections, os, random, shutil, sys, tempfile
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import glyph_reuse as G                      # noqa: E402
from bookscan_pdf import _find_font          # noqa: E402

CONFUSABLE = ["e/c", "o/c", "o/e", "a/o", "b/h", "n/u", "n/h", "h/k", "6/8", "3/8", "5/6", "0/8", "9/8",
              "B/8", "g/8", "E/F", "O/Q", "C/G", "P/R", "v/y", "u/v", "[/]", "(/)"]
COPIES = 6
FONTS = ["/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",      # thin hairlines (e/c)
         "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf",
         "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"]

def coverage(font, ch, px, rng):
    """Ink coverage (0-1) of one rendering of ch at px source pixels, with a random sub-pixel offset."""
    f = ImageFont.truetype(font, px * 4)
    im = Image.new("L", (px * 8, px * 8), 0)
    ImageDraw.Draw(im).text((px * 2 + rng.randint(0, 3), px * 2 + rng.randint(0, 3)), ch, font=f, fill=255)
    cov = cv2.resize(np.asarray(im, np.float32) / 255, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    return np.clip(cv2.GaussianBlur(cov, (0, 0), rng.uniform(0.5, 0.8)) * rng.uniform(0.85, 1.2), 0, 1)

def synthetic_page(font, path, rng):
    """A page of glyphs in a grid, each row printed at its own ink level (dark text to light figure
    labels). Returns [(y0, x0, y1, x1, character)] of the cells."""
    chars = sorted({c for p in CONFUSABLE for c in p.split("/")})
    cells, rows = [], []
    for px in (34, 26):
        for k in range(COPIES):
            rows.append((px, rng.uniform(0, 120), [c for c in chars]))
    cell = 2 * 34
    page = np.full((len(rows) * cell + 2 * cell, (len(chars) + 2) * cell), 245.0, np.float32)
    noise = np.random.default_rng(rng.randint(0, 999))
    for r, (px, ink, cs) in enumerate(rows):
        for c, ch in enumerate(cs):
            cov = coverage(font, ch, px, rng)
            y0, x0 = (r + 1) * cell, (c + 1) * cell
            h, w = min(cov.shape[0], cell), min(cov.shape[1], cell)
            page[y0:y0 + h, x0:x0 + w] -= (245 - ink) * cov[:h, :w]
            cells.append((y0, x0, y0 + cell, x0 + cell, ch))
    page = np.clip(page + noise.normal(0, 4, page.shape), 0, 255).astype(np.uint8)
    Image.fromarray(page).save(path)
    return cells

class Serial:
    @staticmethod
    def map(fn, *its, **kw):
        return map(fn, *its)

def test_glyph_match():
    if not shutil.which("potrace"):
        print("potrace not found: skipped"); return
    rng = random.Random(7)
    fonts = [f for f in FONTS if os.path.exists(f)] + [_find_font()]     # one page per font
    tmp = tempfile.mkdtemp(prefix="glyph_test_")
    try:
        pngs, labels = [], []
        for n, font in enumerate(fonts):
            pngs.append(os.path.join(tmp, f"page{n}.png"))
            cells = synthetic_page(font, pngs[-1], rng)
            lab = []
            for c in G.page_components((n, pngs[-1])):
                y, x = c["org"][0] + c["cen"][0], c["org"][1] + c["cen"][1]
                lab.append(next((ch for y0, x0, y1, x1, ch in cells if y0 <= y < y1 and x0 <= x < x1), None))
            labels.append(lab)
        erase, placements, templates = G.run(Serial, pngs, 220, tmp, log=lambda *a: None)
        members = collections.defaultdict(list)          # template -> [(font, character)]
        for n in range(len(pngs)):
            for idx, (t, _, _) in zip(erase[n], placements[n]):
                members[t].append((os.path.basename(fonts[n]), labels[n][idx]))
        for t, labs in members.items():
            present = {ch for _, ch in labs}
            for pair in CONFUSABLE:
                c1, c2 = pair.split("/")
                assert not {c1, c2} <= present, f"{pair} share a template: {collections.Counter(labs)}"
        used = sum(len(labs) for labs in members.values())
        share = used / max(1, sum(len(lab) for lab in labels))
        assert share >= 0.85, f"only {100 * share:.0f}% of the glyphs reused: {used} of {total}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("OK", f"{100 * share:.0f}% reused")

if __name__ == "__main__":
    test_glyph_match()
