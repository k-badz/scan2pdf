#!/usr/bin/env python3
"""
End-to-end smoke test on a synthetic scan (no copyrighted material).
Run:  python tests/test_smoke.py     (or: python -m pytest tests)
Needs tesseract in PATH; the --vector part also needs potrace (skipped if missing).
"""
import json, os, re, shutil, subprocess, sys, tempfile
import numpy as np
import pikepdf
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCRIPT = os.path.join(ROOT, "bookscan_pdf.py")

def run(*args):
    r = subprocess.run([sys.executable, *args], capture_output=True, text=True)
    assert r.returncode == 0, f"failed: {args}\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"
    return r.stdout

def check_pdf(path, n_pages, expect_indexed=True):
    pdf = pikepdf.open(path)
    assert len(pdf.pages) == n_pages, f"{path}: {len(pdf.pages)} pages"
    sizes = {tuple(round(float(v), 1) for v in p.mediabox) for p in pdf.pages}
    assert len(sizes) == 1, f"{path}: pages differ in size {sizes}"
    if expect_indexed:
        found = False
        for p in pdf.pages:
            for xo in p.Resources.get("/XObject", {}).values():
                objs = [xo] + list(xo.get("/Resources", {}).get("/XObject", {}).values())
                for o in objs:
                    cs = o.get("/ColorSpace")
                    if isinstance(cs, pikepdf.Array) and cs[0] == pikepdf.Name.Indexed:
                        found = True
        assert found, f"{path}: no Indexed (tinted) image found"

def mediabox(path):
    with pikepdf.open(path) as pdf:
        return tuple(round(float(v), 1) for v in pdf.pages[0].mediabox)

def page_box(canvas_w, canvas_h, dpi):
    """Page size of a canvas plus the 90/70 px margins of place_page."""
    return (0, 0, round((canvas_w + 180) * 72 / dpi, 1), round((canvas_h + 140) * 72 / dpi, 1))

def outline_of(path):
    """[(depth, title, page index)] of the PDF bookmarks."""
    out = []
    with pikepdf.open(path) as pdf, pdf.open_outline() as ol:
        pages = {pg.objgen: i for i, pg in enumerate(pdf.pages)}
        def walk(items, depth):
            for it in items:
                out.append((depth, it.title, pages[it.destination[0].objgen]))
                walk(it.children, depth + 1)
        walk(ol.root, 0)
    return out

def check_bookmarks(path):
    ol = outline_of(path)
    nums = [(re.match(r"[\d.]+", t).group(0), d, pg) for d, t, pg in ol]
    # synthetic chapter 7: title on page 0, sections 7.1-7.4 (one per page), 7.2.1 and 7.4.1;
    # the running heads on odd pages repeat the section heading and must not add bookmarks
    expect = [("7", 0, 0), ("7.1", 1, 0), ("7.2", 1, 1), ("7.2.1", 2, 1), ("7.3", 1, 2), ("7.4", 1, 3),
              ("7.4.1", 2, 3)]
    assert nums == expect, f"{path}: bookmarks {ol}"
    assert not any("Synthetic Chapter" in t or "Check the supply" in t for _, t, _ in ol), ol
    with pikepdf.open(path) as pdf:
        labels = pdf.Root.PageLabels.Nums
        assert int(labels[0]) == 0 and int(labels[1].St) == 10, f"{path}: page labels {labels}"

def render_page1(path):
    subprocess.run(["pdftoppm", "-r", "100", "-f", "1", "-l", "1", "-gray", "-singlefile", path, path[:-4]],
                   check=True)
    return np.asarray(Image.open(path[:-4] + ".pgm")).astype(int)

def text_of(path):
    if shutil.which("pdftotext"):
        return subprocess.run(["pdftotext", path, "-"], capture_output=True, text=True).stdout
    return ""

def test_all():
    assert shutil.which("tesseract"), "tesseract not in PATH"
    tmp = tempfile.mkdtemp(prefix="bookscan_test_")
    try:
        scan = os.path.join(tmp, "synthetic.pdf")
        run(os.path.join(HERE, "make_synthetic_scan.py"), scan, "--pages", "4", "--first", "10")

        out = os.path.join(tmp, "out.pdf")
        layout = os.path.join(tmp, "layout.json")
        run(SCRIPT, scan, "-o", out, "--first-page", "10", "--mode", "all", "--layout", layout)
        for m in ("sepia", "gray", "night"):
            p = os.path.join(tmp, f"out {m}.pdf")
            assert os.path.exists(p), p
            check_pdf(p, 4)
        check_bookmarks(os.path.join(tmp, "out sepia.pdf"))
        lay = json.load(open(layout))                     # canvas + margins (90/70 px per side)
        assert mediabox(os.path.join(tmp, "out sepia.pdf")) == page_box(
            lay["canvas_width"], lay["canvas_height"], lay["dpi"]), lay
        txt = text_of(os.path.join(tmp, "out sepia.pdf"))
        if txt:
            assert "resistor" in txt.lower() or "capacitors" in txt.lower(), "OCR text layer missing"

        # a separate run (other pages) reuses an existing layout file instead of its own page size
        scan2 = os.path.join(tmp, "synthetic2.pdf")
        run(os.path.join(HERE, "make_synthetic_scan.py"), scan2, "--pages", "2", "--first", "21")
        layout2 = os.path.join(tmp, "layout2.json")
        json.dump({"canvas_width": 1600, "canvas_height": 2100, "dpi": 180}, open(layout2, "w"))
        white = os.path.join(tmp, "white.pdf")
        run(SCRIPT, scan2, "-o", white, "--first-page", "21", "--mode", "white", "--no-ocr", "--layout", layout2)
        check_pdf(white, 2, expect_indexed=False)
        assert mediabox(white) == page_box(1600, 2100, 180), f"--layout not applied: {mediabox(white)}"

        if shutil.which("potrace"):
            vec = os.path.join(tmp, "vec.pdf")
            run(SCRIPT, scan, "-o", vec, "--first-page", "10", "--mode", "night", "--vector",
                "--canvas", "1500x2000@200")
            check_pdf(vec, 4)
            assert mediabox(vec) == page_box(1500, 2000, 200), f"--canvas not applied: {mediabox(vec)}"
            check_bookmarks(vec)
            pdf = pikepdf.open(vec)
            content = b"".join(
                (x.read_bytes() for x in pdf.pages[0].Resources.get("/XObject", {}).values()
                 if x.get("/Subtype") == pikepdf.Name.Form))
            assert b" c" in content or b" c\n" in content, "no vector curves found on page 1"
            assert b"0.784 0.784 0.769 rg" in content, "vector outlines are not in the night text colour"

            # experimental --glyph-reuse: repeated letters drawn from shared templates, looking the same
            gr = os.path.join(tmp, "gr.pdf")
            out = run(SCRIPT, scan, "-o", gr, "--first-page", "10", "--mode", "night", "--vector",
                      "--canvas", "1500x2000@200", "--glyph-reuse", "--glyph-debug")
            check_pdf(gr, 4)
            check_bookmarks(gr)
            assert os.path.exists(os.path.join(tmp, "gr glyphs.pdf")), "no --glyph-debug file"
            with pikepdf.open(gr) as pdf:
                layers = [o for o in pdf.objects if isinstance(o, pikepdf.Stream) and o.get("/BookscanGlyphs")]
                refs = sum(o.read_bytes().count(b" Do") for o in layers)
                assert layers and refs > 100, f"glyph reuse placed too few glyphs ({refs}): {out}"
                assert all(o.read_bytes().startswith(b"0.784 0.784 0.769 rg") for o in layers), \
                    "reused glyphs are not in the night text colour"
            a, b = (render_page1(p) for p in (vec, gr))
            assert np.abs(a - b).mean() < 3, f"--glyph-reuse page looks different: {np.abs(a - b).mean():.2f}"
        else:
            print("potrace not found: --vector test skipped")
        print("OK")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

if __name__ == "__main__":
    test_all()
