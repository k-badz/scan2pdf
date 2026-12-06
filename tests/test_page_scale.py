#!/usr/bin/env python3
"""
Print scale across pages (synthetic, no copyrighted material). vFlat stores every page as A4, with an
image of its own size: two facing pages of one book came out 1871x2564 and 1800x2443 px, so the text of
every other page was about 5 % smaller. The same synthetic page is stored twice like that, the second
time 5 % narrower and 6 % lower; in the output, its text must be as large as on the first.
Run:  python tests/test_page_scale.py     (or: python -m pytest tests)
"""
import io, os, shutil, subprocess, sys, tempfile
import numpy as np
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_synthetic_scan import make_page, simulate_scan
from test_smoke import SCRIPT, run

def ink_box(path, page):
    """(width, height) in px of everything dark on a page rendered at 100 dpi."""
    base = path[:-4] + f"_{page}"
    subprocess.run(["pdftoppm", "-r", "100", "-f", str(page), "-l", str(page), "-gray", "-singlefile",
                    path, base], check=True)
    a = np.asarray(Image.open(base + ".pgm")) < 128
    ys, xs = np.nonzero(a)
    return xs.max() - xs.min() + 1, ys.max() - ys.min() + 1

def test_page_scale():
    tmp = tempfile.mkdtemp(prefix="bookscan_scale_")
    try:
        page = simulate_scan(make_page(10, 0, seed=0), seed=0)
        small = page.resize((round(page.width * 0.95), round(page.height * 0.94)), Image.LANCZOS)
        scan = os.path.join(tmp, "scan.pdf")
        c = canvas.Canvas(scan, pagesize=A4)
        for im in (page, small):                       # both pages A4, as the app stores them
            buf = io.BytesIO(); im.save(buf, "PNG"); buf.seek(0)
            c.drawImage(ImageReader(buf), 0, 0, *A4); c.showPage()
        c.save()
        out = os.path.join(tmp, "out.pdf")
        log = run(SCRIPT, scan, "-o", out, "--mode", "white", "--no-ocr")
        assert "resampled to one print scale" in log, log
        (w1, h1), (w2, h2) = ink_box(out, 1), ink_box(out, 2)
        assert abs(w2 / w1 - 1) < 0.01 and abs(h2 / h1 - 1) < 0.01, \
            f"text scale differs between pages: {w1}x{h1} and {w2}x{h2} px"
        print(f"OK: {w1}x{h1} and {w2}x{h2} px")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

if __name__ == "__main__":
    test_page_scale()
