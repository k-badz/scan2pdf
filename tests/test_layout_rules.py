#!/usr/bin/env python3
"""
Unit tests on synthetic data (no copyrighted material): heading detection on hand-made hOCR
(tables of contents, OCR slips around section numbers, large text inside figures, roman running
heads), page labels with roman front matter, blank pages and the default number of jobs.
Run:  python -m pytest tests/test_layout_rules.py
"""
import os, sys, tempfile
import numpy as np
import pikepdf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bookscan_pdf as B  # noqa: E402

BODY = "the quick measurement of small currents needs a steady hand and patience"

def hocr_page(lines):
    """lines: [(text, top, size, width, conf)] -> hOCR document text."""
    out = ["<html><head><meta http-equiv='Content-Type' content='text/html;charset=utf-8'/></head>"
           "<body><div class='ocr_page'>"]
    for text, top, size, width, conf in lines:
        out.append(f"<span class='ocr_line' title='bbox 100 {top} {100 + width} {top + size}; "
                   f"baseline 0 0; x_size {size}'>")
        out += [f"<span class='ocrx_word' title='bbox 0 0 1 1; x_wconf {conf}'>{w}</span> " for w in text.split()]
        out.append("</span>")
    return "".join(out) + "</div></body></html>"

def body(top, n=6):
    return [(BODY, top + 40 * i, 30, 1400, 95) for i in range(n)]

def headings(pages, first_page=1, roman_pages=0):
    d = tempfile.mkdtemp()
    files = []
    for i, lines in enumerate(pages):
        f = os.path.join(d, f"p{i}.hocr")
        with open(f, "w", encoding="utf-8") as fh:
            fh.write(hocr_page(lines))
        files.append(f)
    return [(h["level"], h["title"], h["page"]) for h in B.find_headings(files, first_page, roman_pages)]

def test_headings():
    contents = [("Contents", 100, 48, 300, 96)]
    for k, t in enumerate(["Alpha methods", "Beta tests", "“Quoted” title", "Gamma rays", "Delta notes"]):
        y = 200 + 50 * k
        contents += [(f"1N.{k + 1} {t}", y, 30, 400, 95), (str(3 + 2 * k), y + 2, 30, 40, 96)]
    contents += [("1N.6 Epsilon things 14", 460, 30, 500, 95)]          # page number in the line
    preface = [("xxii Preface", 40, 30, 300, 95), ("Preface", 120, 50, 300, 96)] + body(200)
    chapter = ([("1N Measuring things", 100, 50, 600, 95),
                ("1N.1 Alpha methods 3", 200, 30, 1300, 95),            # chapter contents box
                ("1N.2 Beta tests 5", 240, 30, 1300, 95),
                ("1N.3 Gamma rays 7", 280, 30, 1300, 95),
                ("1N.1 Alpha methods", 330, 35, 400, 95)]               # the real first section
               + body(400))
    page2 = ([("1N.2 | Beta tests", 100, 34, 400, 90)] + body(160)          # gap read as |
             + [("xo Rq] The boxes lent", 500, 50, 400, 75)]                # large text in a figure
             + [("IN.2.1 Zeta values", 600, 31, 400, 88)] + body(660)       # I read for 1
             + [("+ 4 1N.2.2 Eta checks", 1000, 31, 400, 88)])             # stray tokens from a figure
    page3 = ([("1N.3 — A dash title", 100, 34, 400, 90),
              ("lations", 60, 50, 150, 90)] + body(160))                   # rest of a title OCR split off
    got = headings([contents, preface, chapter, page2, page3], first_page=-2, roman_pages=22)
    assert got == [(1, "Contents", 0), (1, "Preface", 1), (1, "1N Measuring things", 2),
                   (2, "1N.1 Alpha methods", 2), (2, "1N.2 Beta tests", 3), (3, "1N.2.1 Zeta values", 3),
                   (3, "1N.2.2 Eta checks", 3), (2, "1N.3 A dash title", 4)], got

def test_page_labels():
    assert [B.page_label(n, 22) for n in (-22, -21, -2, 0, 1, 5)] == [None, "i", "xx", "xxii", "1", "5"]
    pdf = pikepdf.new()
    for _ in range(30):
        pdf.add_blank_page()
    B.add_navigation(pdf, [], -22, 220, roman_pages=22)      # cover, i..xxii, 1..
    nums = list(pdf.Root.PageLabels.Nums)
    assert [int(nums[0]), int(nums[2]), int(nums[4])] == [0, 1, 23], nums
    assert "/S" not in nums[1]
    assert nums[3].S == pikepdf.Name.r and int(nums[3].St) == 1
    assert nums[5].S == pikepdf.Name.D and int(nums[5].St) == 1
    pdf = pikepdf.new(); pdf.add_blank_page()
    B.add_navigation(pdf, [], 10, 220)
    nums = list(pdf.Root.PageLabels.Nums)
    assert int(nums[0]) == 0 and int(nums[1].St) == 10 and len(nums) == 2

def test_blank_page_crop():
    rng = np.random.default_rng(1)
    g = np.clip(0.93 + rng.normal(0, 0.01, (1200, 900)), 0, 1).astype(np.float32)
    g[:, :60] *= np.linspace(0.6, 1, 60)[None, :]                       # a gutter shadow, no content
    c = B.clean_page(g)
    assert c.shape[0] <= 4 and c.shape[1] <= 4, c.shape                 # doesn't set the canvas size

def test_default_jobs():
    for kind in B.JOB_GB:
        jobs, _ = B.default_jobs(kind)
        assert 1 <= jobs <= max(1, (os.cpu_count() or 2) // 2)
