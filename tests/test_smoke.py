#!/usr/bin/env python3
"""
End-to-end smoke test on a synthetic scan (no copyrighted material).
Run:  python tests/test_smoke.py     (or: python -m pytest tests)
Needs tesseract in PATH; the --vector part also needs potrace (skipped if missing).
"""
import os, shutil, subprocess, sys, tempfile
import pikepdf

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
        run(SCRIPT, scan, "-o", out, "--first-page", "10", "--mode", "all")
        for m in ("sepia", "gray", "night"):
            p = os.path.join(tmp, f"out {m}.pdf")
            assert os.path.exists(p), p
            check_pdf(p, 4)
        txt = text_of(os.path.join(tmp, "out sepia.pdf"))
        if txt:
            assert "resistor" in txt.lower() or "capacitors" in txt.lower(), "OCR text layer missing"

        white = os.path.join(tmp, "white.pdf")
        run(SCRIPT, scan, "-o", white, "--first-page", "10", "--mode", "white", "--no-ocr")
        check_pdf(white, 4, expect_indexed=False)

        if shutil.which("potrace"):
            vec = os.path.join(tmp, "vec.pdf")
            run(SCRIPT, scan, "-o", vec, "--first-page", "10", "--mode", "night", "--vector")
            check_pdf(vec, 4)
            pdf = pikepdf.open(vec)
            content = b"".join(
                (x.read_bytes() for x in pdf.pages[0].Resources.get("/XObject", {}).values()
                 if x.get("/Subtype") == pikepdf.Name.Form))
            assert b" c" in content or b" c\n" in content, "no vector curves found on page 1"
        else:
            print("potrace not found: --vector test skipped")
        print("OK")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

if __name__ == "__main__":
    test_all()
