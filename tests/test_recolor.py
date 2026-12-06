#!/usr/bin/env python3
"""
Test of recolor_pdf.py on a small generated vector PDF (no copyrighted material).
Run:  python tests/test_recolor.py     (or: python -m pytest tests)
Needs pdftoppm and pdftotext (poppler-utils) to check the rendered colours.
"""
import os, shutil, subprocess, sys, tempfile
import numpy as np
import pikepdf
from PIL import Image
from reportlab.pdfgen import canvas

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCRIPT = os.path.join(ROOT, "recolor_pdf.py")
sys.path.insert(0, ROOT)
from bookscan_pdf import MODES  # noqa: E402

def make_pdf(path, tmp):
    """Page 1: text, a black box, a dark->light gradient "photo" (8-bit image), a bookmark.
    Page 2: text and a black box, with /Resources inherited from the page tree (qpdf moves them
    onto the page; adding the blend-mode resources must not hide the inherited font)."""
    grad = np.tile(np.linspace(20, 235, 200).astype(np.uint8), (80, 1))
    photo = os.path.join(tmp, "photo.png"); Image.fromarray(grad).save(photo)
    c = canvas.Canvas(path, pagesize=(400, 300))
    c.bookmarkPage("p1"); c.addOutlineEntry("Recolour chapter", "p1", level=0)
    c.setFont("Helvetica", 18); c.drawString(30, 250, "Recolour test page")
    c.rect(30, 150, 60, 60, stroke=0, fill=1)
    c.drawImage(photo, 150, 150, 200, 80)
    c.showPage()
    c.setFont("Helvetica", 18); c.drawString(30, 250, "Inherited resources")
    c.rect(30, 150, 60, 60, stroke=0, fill=1)
    c.showPage(); c.save()
    with pikepdf.open(path, allow_overwriting_input=True) as pdf:
        p2 = pdf.pages[1].obj
        pdf.Root.Pages.Resources = p2.Resources
        del p2["/Resources"]
        pdf.save(path)

def render(path, page):
    out = path[:-4] + f"_p{page}"
    subprocess.run(["pdftoppm", "-r", "72", "-f", str(page), "-l", str(page), "-png", "-singlefile",
                    path, out], check=True)
    return np.asarray(Image.open(out + ".png").convert("RGB")).astype(int)

def rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)])

def close(px, colour, tol=4):
    return np.abs(px - colour).max() <= tol

def test_recolor():
    assert shutil.which("pdftoppm") and shutil.which("pdftotext"), "poppler-utils not in PATH"
    tmp = tempfile.mkdtemp(prefix="recolor_test_")
    try:
        src = os.path.join(tmp, "book.pdf")
        make_pdf(src, tmp)
        r = subprocess.run([sys.executable, SCRIPT, src, "--mode", "all"], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        for mode in ("sepia", "gray", "night"):
            bg, fg = (rgb(h) for h in MODES[mode])
            out = os.path.join(tmp, f"book {mode}.pdf")
            for page in (1, 2):
                im = render(out, page)                       # 400x300 px, y from the top
                assert close(im[5, 5], bg), f"{mode} p{page}: paper {im[5, 5]} != {bg}"
                assert close(im[300 - 180, 60], fg), f"{mode} p{page}: black box {im[120, 60]} != {fg}"
                text = subprocess.run(["pdftotext", "-f", str(page), "-l", str(page), out, "-"],
                                      capture_output=True, text=True).stdout
                assert ("Recolour test" if page == 1 else "Inherited resources") in text, f"{mode}: {text!r}"
            # the photo stays positive: its dark end is still darker than its light end
            im = render(out, 1)
            dark_end, light_end = im[300 - 190, 160].sum(), im[300 - 190, 340].sum()
            assert dark_end < light_end, f"{mode}: photo is a negative ({dark_end} vs {light_end})"
            with pikepdf.open(out) as pdf, pdf.open_outline() as ol:
                assert [it.title for it in ol.root] == ["Recolour chapter"], f"{mode}: bookmarks lost"
                assert len(pdf.pages) == 2
        print("OK")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

if __name__ == "__main__":
    test_recolor()
