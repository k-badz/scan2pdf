#!/usr/bin/env python3
"""
bookscan_pdf.py - turns book-page scans (e.g. PDFs from vFlat or any phone scanning app)
into a clean, lossless, searchable PDF for reading on a phone.

Steps for each page:
  1. background flattening (removes gray paper, gutter shadow, uneven light)
  2. soft tone curve: white paper, text keeps its anti-aliased (soft) edges
  3. gentle evening-out of faded print (no thresholding or sharpening)
  4. removal of page-edge lines and blobs at the edges
  5. cropping to content + identical page size for the whole book
     (even pages aligned left, odd pages right, like in a book)
  6. OCR (Tesseract) with a text layer placed letter by letter over the glyphs
  7. lossless page storage (Flate/PNG) + colour mode applied through a palette
     (no re-encoding: sepia / gray / night / white)
  8. optionally (--vector): text and line art turned into vector outlines (potrace),
     sharp at any zoom; photos stay as images
  9. bookmarks from numbered headings found by OCR, and page labels with the book's page numbers

Pages are processed in parallel (--jobs). Use --layout FILE to give separately processed
chapters exactly the same page size.

Requirements:
  - Python 3.9+
  - pip install opencv-python-headless numpy pillow pikepdf lxml reportlab
  - tesseract (with the 'eng' language) available in PATH
      macOS:  brew install tesseract
      Ubuntu: sudo apt install tesseract-ocr
      Windows: https://github.com/UB-Mannheim/tesseract/wiki
  - for --vector only: potrace in PATH
      macOS:  brew install potrace
      Ubuntu: sudo apt install potrace
      Windows: https://potrace.sourceforge.net/#downloading (potrace.exe in PATH)

Examples:
  python bookscan_pdf.py scan.pdf --first-page 588 --mode all
  python bookscan_pdf.py scan.pdf --first-page 588 --mode all --vector
  python bookscan_pdf.py ch15.pdf --first-page 640 --layout book-layout.json
  python bookscan_pdf.py ch14_a.pdf ch14_b.pdf -o "ch14.pdf" --first-page 571 --mode sepia
  python bookscan_pdf.py photos/*.jpg --first-page 1 --mode night --dpi 300
  python bookscan_pdf.py scan.pdf --mode custom --bg 2B2520 --fg E8DCC8
"""
import argparse, glob, json, os, re, shutil, subprocess, sys, tempfile, time, warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pikepdf
from PIL import Image
Image.MAX_IMAGE_PIXELS = None     # our own page images: at 4x for tracing they pass Pillow's 89 Mpx limit
from lxml import html as lxml_html
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

# ----------------------------------------------------------------------------- modes
MODES = {
    "white": ("FFFFFF", "000000"),
    "sepia": ("F4ECD8", "3A2E22"),
    "gray":  ("E6E6E3", "1E1E1E"),
    "night": ("1C1C1E", "C8C8C4"),
}
ALL_MODES = ["sepia", "gray", "night"]

# ----------------------------------------------------------------------------- input
def list_inputs(paths):
    """One (path, page index) per PDF page, (path, None) per image file, in page order."""
    srcs = []
    for p in paths:
        if p.lower().endswith(".pdf"):
            with pikepdf.open(p) as pdf:
                srcs += [(p, i) for i in range(len(pdf.pages))]
        else:
            srcs.append((p, None))
    return srcs

_open_pdfs = {}                                 # per worker process: path -> open pikepdf.Pdf

def page_dpi(src, default_dpi):
    """(horizontal dpi, vertical dpi) of a page from the file headers only (nothing is decoded), or
    None for a PDF page without an image. The same values as load_page."""
    path, idx = src
    if idx is None:
        with Image.open(path) as pil:
            dx, dy = (tuple(pil.info.get("dpi", ())) + (0, 0))[:2]
        dx = float(dx or default_dpi)
        return dx, float(dy or dx)
    if path not in _open_pdfs:
        _open_pdfs[path] = pikepdf.open(path)
    pg = _open_pdfs[path].pages[idx]
    imgs = list(pg.images.values())
    if not imgs:
        return None
    best = max(imgs, key=lambda im: int(im.Width) * int(im.Height))
    mb = [float(v) for v in pg.mediabox]
    pw_in, ph_in = (mb[2] - mb[0]) / 72.0, (mb[3] - mb[1]) / 72.0
    dx = int(best.Width) / pw_in if pw_in > 0 else default_dpi
    return dx, (int(best.Height) / ph_in if ph_in > 0 else dx)

def load_page(src, default_dpi):
    """(path, page index) -> (grayscale np.float32 0..1 image, horizontal dpi, vertical dpi), or None
    for a page without an image. Only one page is decoded at a time (a whole book would need tens of GB).
    vFlat stores every page as A4 with an image of its own size (e.g. 1871x2564 and 1800x2443 px on
    two facing pages), so the dpi differs from page to page, and between the two axes."""
    path, idx = src
    if idx is None:
        pil = Image.open(path).convert("L")
        dx, dy = (tuple(pil.info.get("dpi", ())) + (0, 0))[:2]
        dx = float(dx or default_dpi)
        return np.asarray(pil, np.float32) / 255.0, dx, float(dy or dx)
    if path not in _open_pdfs:
        _open_pdfs[path] = pikepdf.open(path)
    pg = _open_pdfs[path].pages[idx]
    imgs = list(pg.images.values())
    if not imgs:
        return None
    best = max(imgs, key=lambda im: int(im.Width) * int(im.Height))   # largest image = the scan
    pil = pikepdf.PdfImage(best).as_pil_image().convert("L")
    mb = [float(v) for v in pg.mediabox]
    pw_in, ph_in = (mb[2] - mb[0]) / 72.0, (mb[3] - mb[1]) / 72.0
    dx = pil.width / pw_in if pw_in > 0 else default_dpi
    dy = pil.height / ph_in if ph_in > 0 else dx
    return np.asarray(pil, np.float32) / 255.0, dx, dy

# ----------------------------------------------------------------------------- cleanup
def _smoothstep(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)

def _remove_edge_lines(o):
    """Removes vertical page-edge lines and blobs near the left/right edge (in place)."""
    h, w = o.shape
    dm = (o < 240).astype(np.uint8)
    dmc = cv2.morphologyEx(dm, cv2.MORPH_CLOSE, np.ones((41, 5), np.uint8))
    k, lab, st, _ = cv2.connectedComponentsWithStats(dmc, 8)
    for i in range(1, k):
        x, y, ww, hh, a = st[i]
        if (hh > 300 and ww < 60 and (x + ww < 0.15 * w or x > 0.85 * w)) or \
           (hh > 80 and hh > 4 * ww and (x + ww < 0.06 * w or x > 0.94 * w)) or \
           (hh > 40 and ww < 40 and y < 0.06 * h and (x + ww < 0.08 * w or x > 0.92 * w)):
            m = cv2.dilate((lab == i).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            o[m] = 255

def _bbox(o):
    m = (o < 140).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    b = 8; m[:b, :] = 0; m[-b:, :] = 0; m[:, :b] = 0; m[:, -b:] = 0
    r = np.where(m.sum(1) > 3)[0]; c = np.where(m.sum(0) > 3)[0]
    if len(r) == 0 or len(c) == 0:       # blank page: a 1 px crop, so it doesn't set the canvas size
        return 0, 1, 0, 1
    return r[0], r[-1] + 1, c[0], c[-1] + 1

def clean_page(g):
    """g: float32 0..1 grayscale -> uint8 cleaned and cropped to content."""
    h, w = g.shape
    # 1. background (paper + shading): closing on a downscaled copy, median, upscale
    s = cv2.resize(g, (max(w // 8, 1), max(h // 8, 1)), interpolation=cv2.INTER_AREA)
    bg = cv2.morphologyEx(s, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    bg = cv2.medianBlur((bg * 255).astype(np.uint8), 21).astype(np.float32) / 255
    bg = cv2.GaussianBlur(bg, (0, 0), 2)
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_CUBIC)
    n = np.clip(g / np.maximum(bg, 0.05), 0, 1.2)
    # 2. soft tone curve
    ink = 0.15
    lin = np.clip((n - ink) / (0.90 - ink), 0, 1) ** 1.15
    knee = _smoothstep(n, 0.92, 0.985)
    o = lin * (1 - knee) + knee
    # 3. evening out faded print (proportional darkness gain, smooth)
    d = 1 - o
    ds = cv2.resize(d, (max(w // 8, 1), max(h // 8, 1)), interpolation=cv2.INTER_AREA)
    D = cv2.GaussianBlur(cv2.dilate(ds, np.ones((15, 15), np.uint8)), (0, 0), 10)
    D = cv2.resize(D, (w, h), interpolation=cv2.INTER_CUBIC)
    o = 1 - np.clip(d * np.clip(0.70 / np.maximum(D, 0.05), 1.0, 1.4), 0, 1)
    o = (o * 255 + 0.5).astype(np.uint8)
    # 4a. dark blobs touching the image border (only inside a 40 px strip)
    dm = (o < 120).astype(np.uint8)
    k, lab, st, _ = cv2.connectedComponentsWithStats(dm, 8)
    band = np.zeros_like(dm, bool); E = 40
    band[:E, :] = band[-E:, :] = True; band[:, :E] = True; band[:, -E:] = True
    for i in range(1, k):
        x, y, ww, hh, a = st[i]
        if x <= 2 or y <= 2 or x + ww >= w - 2 or y + hh >= h - 2:
            o[(lab == i) & band] = 255
    # small specks in that strip with no other ink within R px (dirt at the paper's edge): otherwise
    # a speck in a corner of a nearly empty page set the crop, and so the canvas of the whole run
    sm = cv2.morphologyEx((o < 140).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # as _bbox
    k, lab, st, _ = cv2.connectedComponentsWithStats(sm, 8)
    R = 200
    for i in range(1, k):
        x, y, ww, hh, a = st[i]
        if a <= 3000 and (x < E or y < E or x + ww > w - E or y + hh > h - E):
            y0, y1, x0, x1 = max(0, y - R), min(h, y + hh + R), max(0, x - R), min(w, x + ww + R)
            if not (sm[y0:y1, x0:x1].astype(bool) & (lab[y0:y1, x0:x1] != i)).any():
                o[(lab == i) & band] = 255
    # 4b. page-edge lines, then crop, then once more on the crop (edges are clear there)
    _remove_edge_lines(o)
    y0, y1, x0, x1 = _bbox(o)
    P = 90                                   # white padding so edge glyphs are never treated as border
    o = cv2.copyMakeBorder(o[y0:y1, x0:x1], P, P, P, P, cv2.BORDER_CONSTANT, value=255)
    _remove_edge_lines(o)
    y0, y1, x0, x1 = _bbox(o)
    return o[y0:y1, x0:x1]

def place_page(crop, num, W, H, mx=90, my=70):
    """Puts one cropped page on the common canvas (W x H = largest crop in the book);
    even pages aligned left, odd pages right, like in a book."""
    if crop.shape[0] > H or crop.shape[1] > W:     # only with a fixed --layout/--canvas
        f = min(H / crop.shape[0], W / crop.shape[1])
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * f)), max(1, int(crop.shape[0] * f))),
                          interpolation=cv2.INTER_AREA)
    cv = np.full((H + 2 * my, W + 2 * mx), 255, np.uint8)
    x = mx if num % 2 == 0 else mx + (W - crop.shape[1])
    cv[my:my + crop.shape[0], x:x + crop.shape[1]] = crop
    return cv

# ----------------------------------------------------------------------------- vectorisation
def photo_mask(o):
    """Areas that look like photographs (filled mid-tones): they stay as images."""
    mid = ((o > 30) & (o < 225)).astype(np.uint8)
    core = cv2.erode(mid, np.ones((9, 9), np.uint8))          # thin text strokes disappear here
    frac = cv2.boxFilter(core.astype(np.float32), -1, (81, 81))
    seed = cv2.morphologyEx((frac > 0.03).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((61, 61), np.uint8))
    k, lab, st, _ = cv2.connectedComponentsWithStats(seed, 8)
    seeds = np.zeros_like(seed)
    for i in range(1, k):
        x, y, w, h, a = st[i]
        if w > 120 and h > 120: seeds[lab == i] = 1
    out = np.zeros_like(seed)
    if seeds.any():                                             # grow to the whole figure (incl. its labels)
        ink = cv2.dilate((o < 200).astype(np.uint8), np.ones((25, 25), np.uint8))
        k2, lab2, st2, _ = cv2.connectedComponentsWithStats(ink, 8)
        for i in np.unique(lab2[(seeds > 0) & (ink > 0)]):
            if i == 0: continue
            x, y, w, h, a = st2[i]
            if w * h < 0.25 * o.size: out[y:y + h, x:x + w] = 1
        out |= seeds
    return out

def threshold_map(img):
    """Local threshold for tracing: halfway between paper and the local ink level."""
    ink = cv2.erode(img, np.ones((15, 15), np.uint8)).astype(np.float32)
    ink = np.clip(cv2.GaussianBlur(ink, (0, 0), 20), 0, 170)
    return (255 + ink) / 2

UNITS = 1        # potrace -u: coordinates in whole pixels of the 4x bitmap (1/4 source px)

def potrace_bitmap(bw, dpi, fg_hex, pdf_path):
    """Traces a 0/1 bitmap (at dpi) into a one-page PDF of filled outlines."""
    h, w = bw.shape
    pbm = pdf_path[:-4] + ".pbm"
    with open(pbm, "wb") as f:
        f.write(f"P4\n{w} {h}\n".encode()); f.write(np.packbits(bw, axis=1).tobytes())
    subprocess.run(["potrace", pbm, "-b", "pdf", "-r", str(dpi), "-t", "4", "-a", "1.0", "-O", "1.0", "-u", str(UNITS),
                    "-C", "#" + fg_hex, "-o", pdf_path], check=True)
    os.remove(pbm)
    with pikepdf.open(pdf_path, allow_overwriting_input=True) as pdf:
        page = pdf.pages[0]
        page.Contents = pdf.make_stream(compact_outlines(page.Contents.read_bytes()))
        pdf.save(pdf_path)
    return pdf_path

def compact_outlines(data):
    """potrace's paths with the same shapes in fewer bytes. potrace writes every point in page
    coordinates (5 digits each) and fills each shape (an outline and its holes) separately. Here each
    shape gets its own origin, moved from the previous one by a translation in whole units (nothing is
    rounded: the shapes stay exact), and its points are written from that origin, in 1-3 digits. 'h'
    before a fill is dropped (a fill closes every subpath)."""
    out, group, ox, oy = [], [], 0, 0
    for line in data.split(b"\n"):
        t = line.split()
        if not t:
            continue
        op = t[-1]
        if op in (b"m", b"l", b"c"):
            group.append((op, [int(v) for v in t[:-1]]))
        elif op == b"h":
            continue
        elif op == b"f" and group:
            x0 = min(min(v[0::2]) for _, v in group); y0 = min(min(v[1::2]) for _, v in group)
            out.append(b"1 0 0 1 %d %d cm" % (x0 - ox, y0 - oy)); ox, oy = x0, y0
            for o, v in group:
                out.append(b" ".join(b"%d" % (c - (x0, y0)[i % 2]) for i, c in enumerate(v)) + b" " + o)
            out.append(b"f"); group = []
        else:
            out.append(line.strip())
    return b"\n".join(out) + b"\n"

HAIR = 15        # window (4x px, ~1.75 source px) in which a stroke's own peak is looked for

def ink_mask(v8, strong):
    """Ink at 4x from v8 (ink normalised to the local ink level, 200 = ink, 100 = halfway to paper) and
    strong (v8 >= the usual halfway threshold): strong pixels, plus fainter pixels joined to them that
    reach half the peak of their own stroke (within HAIR). A hairline of light print often peaks well
    under the halfway threshold and fell apart into pieces; dark and thick strokes peak at 200 or more,
    so for them nothing changes. Noise is never added: pixels under 0.15 of ink never count, and only
    what is connected to strong ink is kept."""
    peak = cv2.dilate(v8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (HAIR, HAIR)))
    level = np.clip(peak >> 1, 30, 100)
    cand = (v8 >= level) | strong
    n, lab = cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[strong])] = True
    keep[0] = False
    return keep[lab]

def ink_levels(img):
    """At 4x: (v8, strong), the ink normalised to the local ink level (see ink_mask) and the pixels
    darker than threshold_map."""
    big = cv2.resize(img, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC).astype(np.float32)
    t = cv2.resize(threshold_map(img), (big.shape[1], big.shape[0]), interpolation=cv2.INTER_LINEAR)
    strong = big < t
    v8 = np.clip((255 - big) / (2 * (255 - t)) * 200, 0, 240).astype(np.uint8)   # 255 - ink = 2 (255 - t)
    return v8, strong

def binarize4(img):
    """The 4x ink mask that tracing uses: halfway between paper and the local ink level (threshold_map),
    with faint hairlines kept (ink_mask)."""
    return ink_mask(*ink_levels(img))

def trace_page(img, dpi, fg_hex, pdf_path, erase=(), bw=None):
    """Vector outlines (potrace) of everything dark in img; local threshold keeps light print intact.
    erase: (y, x, mask) at 4x scale, pixels left out (glyphs drawn from shared templates instead).
    bw: the page's binarize4() mask, if already computed."""
    bw = (binarize4(img) if bw is None else bw).astype(np.uint8)
    for y, x, m in erase:
        bw[y:y + m.shape[0], x:x + m.shape[1]][m] = 0
    return potrace_bitmap(bw, dpi * 4, fg_hex, pdf_path)

INK = pikepdf.Name("/BookscanInk")              # marks traced outlines, recoloured by apply_mode

def _png_idat(path):
    """(width, height, zlib data with PNG row filters) of an 8-bit grayscale PNG, or None."""
    import struct
    with open(path, "rb") as f:
        b = f.read()
    if b[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    pos, idat, head = 8, [], None
    while pos < len(b):
        n, kind = struct.unpack(">I4s", b[pos:pos + 8])
        chunk = b[pos + 8:pos + 8 + n]; pos += 12 + n
        if kind == b"IHDR":
            head = struct.unpack(">IIBBBBB", chunk)
        elif kind == b"IDAT":
            idat.append(chunk)
    if not head or head[2:5] != (8, 0, 0) or head[6] != 0:      # 8 bit, gray, not interlaced
        return None
    return head[0], head[1], b"".join(idat)

def embed_pngs(pdf, pngs):
    """Replaces each page image (reportlab re-encodes it as plain Flate) by the data of its PNG file,
    which carries PNG row filters (PDF /Predictor 15): the same pixels, smaller (a photo by about 20%)."""
    def images(xobjs):
        for xo in xobjs.values():
            if xo.get("/Subtype") == pikepdf.Name.Image:
                yield xo
            elif xo.get("/Subtype") == pikepdf.Name.Form:
                yield from images(xo.get("/Resources", {}).get("/XObject", {}))
    for page, png in zip(pdf.pages, pngs):
        r = _png_idat(png)
        if r is None:
            continue
        w, h, data = r
        for im in images(page.Resources.get("/XObject", {})):
            if int(im.Width) == w and int(im.Height) == h and im.get("/ColorSpace") == pikepdf.Name.DeviceGray \
                    and int(im.BitsPerComponent) == 8 and len(data) < len(im.read_raw_bytes()):
                im.write(data, filter=pikepdf.Name.FlateDecode,
                         decode_parms=pikepdf.Dictionary(Predictor=15, Colors=1, BitsPerComponent=8, Columns=w))

def add_vector_overlays(pdf, overlay_pdfs):
    """Puts each potrace page (traced once, in black) over its page. Returns the opened overlay
    PDFs, which must stay open until pdf is saved."""
    srcs = []
    for page, ov in zip(pdf.pages, overlay_pdfs):
        src = pikepdf.open(ov); srcs.append(src)
        name = page.add_overlay(src.pages[0], pikepdf.Rectangle(*[float(v) for v in page.mediabox]))
        page.Resources.XObject[name][INK] = True
    return srcs

# ----------------------------------------------------------------------------- OCR
def run_ocr(png, base, dpi, lang):
    # Pages are already OCR'd in parallel (--jobs); tesseract's own OpenMP threads on top of that
    # oversubscribe the CPU and can slow it down by orders of magnitude, so use one thread per process.
    env = dict(os.environ, OMP_THREAD_LIMIT="1")
    subprocess.run(["tesseract", png, base, "-l", lang, "--dpi", str(int(round(dpi))),
                    "-c", "hocr_char_boxes=1", "hocr"],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    return base + ".hocr"

# ----------------------------------------------------------------------------- PDF with a text layer
def _find_font():
    for cand in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/Library/Fonts/Arial Unicode.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf",
                 "C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/TTF/DejaVuSans.ttf"]:
        if os.path.exists(cand):
            return cand
    hits = glob.glob("/usr/share/fonts/**/DejaVuSans.ttf", recursive=True)
    if hits:
        return hits[0]
    sys.exit("No TTF font found (e.g. DejaVuSans.ttf). Install fonts-dejavu or set the path in _find_font().")

FONT = "OCRSans"; ASC = 0.76
LINES = ("//span[@class='ocr_line' or @class='ocr_caption' or "
         "@class='ocr_header' or @class='ocr_textfloat']")

def _tv(t, key):
    m = re.search(key + r" ([-\d. ]+)", t or "")
    return [float(v) for v in m.group(1).split()] if m else None

def _c(v):
    """Hundredths as a short decimal number: 1234 -> 12.34, 1200 -> 12, -5 -> -.05."""
    t = "%s%d.%02d" % ("-" if v < 0 else "", abs(v) // 100, abs(v) % 100)
    t = t.rstrip("0").rstrip(".")
    return t.replace("0.", ".", 1) if t.startswith(("0.", "-0.")) else t or "0"

def _hollow_font(path, out):
    """A copy of the TTF font without glyph outlines (widths, character map and names kept). The text
    layer is invisible (render mode 3), so only the widths matter; the embedded subset shrinks from
    about 19 kB to a few kB. Without fontTools, the font as it is."""
    try:
        from fontTools.ttLib import TTFont as FT
        from fontTools.ttLib.tables._g_l_y_f import Glyph
    except ImportError:
        return path
    f = FT(path)
    for name in f.getGlyphOrder():
        f["glyf"][name] = Glyph()
    for tag in ("fpgm", "prep", "cvt ", "hdmx", "LTSH", "VDMX", "kern", "GPOS", "GSUB", "GDEF", "gasp"):
        if tag in f:
            del f[tag]
    f.save(out)
    return out

def build_pdf(out_pdf, pngs, hocrs, dpis):
    pdfmetrics.registerFont(TTFont(FONT, _hollow_font(_find_font(), out_pdf[:-4] + "_font.ttf")))
    c = rl_canvas.Canvas(out_pdf)
    for png, hocr, dpi in zip(pngs, hocrs, dpis):
        doc = lxml_html.parse(hocr)
        pb = _tv(doc.xpath("//div[@class='ocr_page']")[0].get("title"), "bbox")
        W, H = pb[2], pb[3]; k = 72.0 / dpi
        c.setPageSize((W * k, H * k))
        c.drawImage(png, 0, 0, W * k, H * k)
        lines = doc.xpath(LINES)
        hs = sorted(_tv(l.get("title"), "bbox")[3] - _tv(l.get("title"), "bbox")[1] for l in lines) or [30]
        med_h = hs[len(hs) // 2]
        for line in lines:
            t = line.get("title"); lb = _tv(t, "bbox"); bl = _tv(t, "baseline") or [0, 0]
            chars = []
            for wd in line.xpath(".//span[@class='ocrx_word']"):
                wb = _tv(wd.get("title"), "bbox")
                boxes = [(ci.text, _tv(ci.get("title"), "x_bboxes"))
                         for ci in wd.xpath(".//span[@class='ocrx_cinfo']") if ci.text]
                txt = "".join(tx for tx, _ in boxes) or wd.text_content().strip()
                if not txt:
                    continue
                adv = [pdfmetrics.stringWidth(ch, FONT, 10) or 5 for ch in txt]
                tot = sum(adv); x = wb[0]; prop = []
                for a in adv:
                    ww = (wb[2] - wb[0]) * a / tot; prop.append([x, x + ww]); x += ww
                use = prop
                if len(boxes) == len(txt) and all(b for _, b in boxes):
                    xs = [b[0] for _, b in boxes]
                    if all(xs[i + 1] > xs[i] for i in range(len(xs) - 1)):
                        cand = [[xs[i], xs[i + 1] if i + 1 < len(xs) else wb[2]] for i in range(len(xs))]
                        if all(0.6 <= (cb[1] - cb[0]) / max(pp[1] - pp[0], 1) <= 1.6 for cb, pp in zip(cand, prop)):
                            use = cand
                chars.append([(ch, u) for ch, u in zip(txt, use)])
            if not chars:
                continue
            xsz = _tv(t, "x_size")
            size_px = min(max(xsz[0] if xsz else lb[3] - lb[1], 0.5 * med_h), 1.3 * med_h)
            base_y = lb[3] + bl[1]; size = size_px * k
            tx = c.beginText(); tx.setTextRenderMode(3); tx.setFont(FONT, size)
            # Each glyph gets its own horizontal scale (Tz, whole percent) and position: the first of a
            # line absolutely (Tm), the next ones as moves from the one before (Td), in 1/100 pt computed
            # from rounded absolute positions, so nothing accumulates. Fewer bytes than a Tm per glyph.
            y = round((H - base_y) * k * 100)
            last = [None]
            def put(ch, x0, x1):
                cw = pdfmetrics.stringWidth(ch, FONT, size)
                tx._code.append("%d Tz" % round(max(10, min(400, 100 * (x1 - x0) * k / cw)) if cw > 0 else 100))
                x = round(x0 * k * 100)
                if last[0] is None:
                    tx._code.append("1 0 0 1 %s %s Tm" % (_c(x), _c(y)))
                else:
                    tx._code.append("%s 0 Td" % _c(x - last[0]))
                last[0] = x
                tx.textOut(ch)
            for wi, cs in enumerate(chars):
                for ch, u in cs:
                    put(ch, u[0], u[1])
                if wi < len(chars) - 1:
                    g0 = cs[-1][1][1]; g1 = chars[wi + 1][0][1][0]
                    put(" ", g0, g0 + max(g1 - g0, 1))
            c.drawText(tx)
        c.showPage()
    c.save()

# ----------------------------------------------------------------------------- bookmarks
# 7 / 7.2 / 14L.1.1, then a space, or a gap OCR read as _ | or a dash ("7_Title", "7.2 | Title", "7.2.2 — Title")
HEAD_NUM = re.compile(r"^(\d{1,3}(?:[A-Z]{0,2}|[a-z]{1,2}(?=\.))(?:\.\d{1,3})*)\.?(?:\s*[_|—–~]+\s*|\s+)(.+)$")
TOC_PAGE = 8          # a page with this many numbered heading candidates is a table of contents

def _heading_text(text):
    """OCR slips at the start of a heading line: I or l for 1 ("IN.2.1"), one or two stray short
    tokens before a section number ("+ 4 7.4.1 Title", from a figure next to it)."""
    fix = lambda t: re.sub(r"^[Il](?=[A-Z]{0,2}\.\d)", "1", t)
    text = fix(text)
    m = HEAD_NUM.match(text)
    if m and _TITLE.match(m.group(2)):
        return text
    s = re.match(r"^(?:\S{1,2}\s+){1,2}(\S+\s.*)$", text)
    if s:
        rest = fix(s.group(1)); m = HEAD_NUM.match(rest)
        if m and "." in m.group(1) and _TITLE.match(m.group(2)):
            return rest
    return text

_TITLE = re.compile(r"[A-Z](?:[A-Za-z]|\s+[A-Za-z])")   # "Title", "A title" (not "2.5 volts")
_FOLIO = re.compile(r"[.·…\s]*(?:\d+|[ivxlc]+|[IVXLC]+)?[.·…\s]*")   # a page number, dot leaders
_LOOKALIKE = [set("8S"), set("5S"), set("3S"), set("0O"), set("1Il"), set("8B")]   # OCR confusions

def _clean_title(t):
    """A lone | is a capital I ("Part |", "application |:"); stray marks at the ends go
    ("Title :", "Title —", "_Title")."""
    t = re.sub(r"(?<!\S)\|(?=[\s:;,.]|$)", "I", t)
    t = re.sub(r"^[\s_|—–-]+", "", t)
    return re.sub(r"(?:\s+[^\w\s(\[\"“'’”)\]?!]+)+$", "", t).strip()

def _lookalike(a, b):
    """Whether two chapter numbers differ only by characters OCR confuses ("18" / "1S", "SL" / "3L")."""
    return (a != b and len(a) == len(b) and
            all(x == y or any({x, y} <= s for s in _LOOKALIKE) for x, y in zip(a, b)))

def _fix_numbers(cands):
    """Chapter numbers OCR misread. In a book whose chapter numbers mostly end in letters (1N, 1S, 2L),
    a chapter number of digits only that is a lookalike of one seen elsewhere is that one ("18.2" ->
    "1S.2" when "1S" occurs; chapter 18 would be "18N" there). An unnumbered line right before a
    numbered heading whose first word is a lookalike of that heading's chapter number is the chapter
    title ("SL Lab: ..." before "3L.1" -> "3L Lab: ..."). Trusting the neighbours of each heading
    instead went wrong where several in a row were misread."""
    chap = lambda c: c["num"].split(".")[0]
    toks = [chap(c) for c in cands if c["num"]]
    lettered = [t for t in toks if re.fullmatch(r"\d+[A-Z]{1,2}", t)]
    if toks and len(lettered) >= 0.5 * len(toks):
        for c in cands:
            if c["num"] and chap(c).isdigit():
                alike = [t for t in set(lettered) if _lookalike(chap(c), t)]
                if alike:
                    fix = max(alike, key=lettered.count)
                    c["num"] = fix + c["num"][len(chap(c)):]
                    c["title"] = f"{c['num']} {c['title'].split(' ', 1)[1]}"
    for i, c in enumerate(cands):                        # cands are in reading order
        if not c["num"]:
            nxt = next((x for x in cands[i + 1:] if x["num"]), None)
            first, _, title = c["title"].partition(" ")
            title = _clean_title(title)
            if nxt and title and _lookalike(first, chap(nxt)):
                c.update(num=chap(nxt), level=1, title=f"{chap(nxt)} {title}")

def roman(n):
    out = ""
    for v, s in ((1000, "m"), (900, "cm"), (500, "d"), (400, "cd"), (100, "c"), (90, "xc"), (50, "l"),
                 (40, "xl"), (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")):
        while n >= v:
            out += s; n -= v
    return out

def page_label(num, roman_pages=0):
    """The printed number of the page numbered num (page 1 = first page of the main text): arabic
    from 1, roman (i, ii, ...) for the roman_pages pages before it, None before those (a cover)."""
    if num >= 1:
        return str(num)
    if num > -roman_pages:
        return roman(num + roman_pages)
    return None

def _hocr_lines(hocr):
    out = []
    for line in lxml_html.parse(hocr).xpath(LINES):
        words, confs = [], []
        for wd in line.xpath(".//span[@class='ocrx_word']"):
            w = "".join(wd.text_content().split())
            if w:
                words.append(w); confs.append((_tv(wd.get("title"), "x_wconf") or [0])[0])
        if not words:
            continue
        t = line.get("title"); lb = _tv(t, "bbox"); xs = _tv(t, "x_size")
        out.append(dict(text=" ".join(words), n=len(words), conf=sum(confs) / len(confs), top=lb[1], bottom=lb[3],
                        width=lb[2] - lb[0], size=xs[0] if xs else lb[3] - lb[1]))
    out.sort(key=lambda l: l["top"])
    return out

def find_headings(hocrs, first_page=1, roman_pages=0):
    """Chapter/section headings from the OCR: [{page, level, title, top (px)}], in reading order.
    A heading is a numbered line (7 / 7.2 / 7.2.1, level = depth of the number) followed by a
    capitalised title, that is larger than body text (chapter numbers: clearly larger) or, for
    sections, shorter than a text line; or a very large unnumbered line above the page's body text
    (e.g. "Index"; large text further down is a figure). A numbered line between two other numbered
    lines is an entry of a table of contents, and so is every candidate of a page with many of them.
    Running heads are ignored: a candidate among the top lines of a page that carries the page's
    own number (e.g. "14L.1 Setup 589" on page 589, "xxii Preface" on page xxii, also when OCR splits
    the number off into a line at the same height), or the same title as the top line of several pages."""
    pages = [_hocr_lines(h) for h in hocrs]
    body = [l for ls in pages for l in ls if l["n"] >= 6 and l["conf"] >= 60]
    if len(body) < 5:
        return []
    size = float(np.median([l["size"] for l in body]))
    col = float(np.percentile([l["width"] for l in body], 90))
    cands = []
    for pi, ls in enumerate(pages):
        folio = (page_label(first_page + pi, roman_pages) or "").lower()
        def has_folio(line, own=None):          # own: the heading's number, not a page number
            return bool(folio) and folio in [t.lower() for t in line["text"].split() if t != own]
        page_cands = []
        texts = [_heading_text(l["text"]) for l in ls]
        numbered = [bool(HEAD_NUM.match(t) or re.fullmatch(r"\d{1,3}[A-Z]{0,2}", t)) for t in texts]
        folios = [i for i, t in enumerate(texts) if _FOLIO.fullmatch(t)]    # page numbers, dot leaders
        listed = set()                  # runs of 3+ numbered lines of about the same size: a contents list
        run = []                        # (a larger line right after one, e.g. the first section, stays)
        skip = set(folios) | {i for i, l in enumerate(ls) if has_folio(l)}   # and running heads
        depth = lambda i: (m.group(1).count(".") + 1) if (m := HEAD_NUM.match(texts[i])) else 1
        for i in [i for i in range(len(ls)) if i not in skip] + [None]:
            if i is not None and numbered[i]:
                run.append(i); continue
            if len(run) >= 3 and any(depth(b) <= depth(a) for a, b in zip(run, run[1:])):
                # (each line one level deeper: a chapter title, its first section and subsection)
                med = float(np.median([ls[j]["size"] for j in run]))
                listed |= {j for j in run if ls[j]["size"] <= 1.08 * med}
            run = []
        def in_toc(li):
            """An entry of a table of contents: in such a run, or it ends with a page number (also
            one OCR put in a line of its own at the same height)."""
            l, words = ls[li], texts[li].split()
            if li in listed or (len(words) > 2 and re.fullmatch(r"\d+|[ivxlc]+", words[-1])):
                return True
            return any(re.search(r"\d|[ivxlc]", texts[i]) and ls[i]["top"] < l["bottom"]
                       and l["top"] < ls[i]["bottom"] for i in folios)
        consumed = set()
        for li, l in enumerate(ls):
            line_text = texts[li]
            m = HEAD_NUM.match(line_text)
            # a section number is evidence of its own: short lines with odd marks ("Why?",
            # "V=IR") get low OCR confidence
            if l["conf"] < (45 if m else 60) or l["n"] > 14 or li in consumed:
                continue
            rel = l["size"] / size
            if m:
                num, title = m.group(1).upper(), m.group(2)
                if not _TITLE.match(title) or sum(ch.isalpha() for ch in title) < 3 or in_toc(li):
                    continue
                level = num.count(".") + 1
                ok = rel >= 1.2 if level == 1 else (rel >= 1.08 or l["width"] < 0.6 * col)
                text = f"{num} {_clean_title(title)}"
            else:
                num, title, level = None, line_text, 1
                text = _clean_title(title)
                letters = sum(ch.isalpha() for ch in title)
                ok = (rel >= 1.5 and l["n"] <= 8 and letters >= 3 and letters >= 0.7 * len(title.replace(" ", ""))
                      and title[:1].isupper()                               # not the rest of a split line
                      and not any(x["n"] >= 6 and x["conf"] >= 60 and x["width"] >= 0.5 * col
                                  for x in ls[:li]))                        # not below body text
            if ok and li < 3 and (has_folio(l, num) or any(
                    x is not l and has_folio(x) and x["top"] < l["bottom"] and l["top"] < x["bottom"]
                    for x in ls[:3])):
                continue                                                  # running head
            if ok and rel >= 1.2 and li + 1 < len(ls):     # a large title wrapped onto a second line
                x = ls[li + 1]
                if (not numbered[li + 1] and li + 1 not in folios and x["conf"] >= 60
                        and 0.85 <= x["size"] / l["size"] <= 1.18 and x["top"] - l["bottom"] < 0.8 * l["size"]
                        and not texts[li + 1][:1].islower()):
                    text = _clean_title(f"{text} {texts[li + 1]}"); consumed.add(li + 1)
            if ok:
                page_cands.append(dict(page=pi, level=level, title=text, top=l["top"], num=num, first=li == 0,
                                       big=rel >= 1.5, key=re.sub(r"[\W\d_]+", " ", title).lower().strip()))
        if sum(1 for c in page_cands if c["num"]) >= TOC_PAGE:                # table of contents
            page_cands = [c for c in page_cands if not c["num"]]
        cands += page_cands
    _fix_numbers(cands)
    # numbered headings share their chapter number with at least one other heading (drops stray
    # matches such as "2.5 Volts" in a table or a drawing); a chapter title in large type needn't
    # (a chapter whose sections are online only)
    chap = {}
    for c in cands:
        if c["num"]:
            chap.setdefault(c["num"].split(".")[0], []).append(c)
    tops = {}
    for c in cands:
        if c["first"]:
            tops[c["key"]] = tops.get(c["key"], 0) + 1
    out, seen = [], set()
    for c in cands:
        if c["num"] and len(chap[c["num"].split(".")[0]]) < 2 and not (c["level"] == 1 and c["big"]):
            continue
        if (c["first"] and tops[c["key"]] >= 2) or c["title"] in seen:
            continue
        seen.add(c["title"]); out.append(c)
    return out

def add_navigation(pdf, headings, first_page, dpi, roman_pages=0):
    """Bookmarks (nested by heading level, each opening at its heading) and page labels,
    so that viewers show the book's page numbers (see page_label)."""
    n = len(pdf.pages)
    ranges = []                                      # [(first PDF page index, label dictionary)]
    if first_page <= -roman_pages:                   # pages before the roman ones: no number
        ranges.append((0, pikepdf.Dictionary()))
    r0 = max(0, 1 - roman_pages - first_page)        # index of the page labelled i
    if roman_pages and first_page < 1 and r0 < n:
        ranges.append((r0, pikepdf.Dictionary(S=pikepdf.Name.r, St=first_page + r0 + roman_pages)))
    a0 = max(0, 1 - first_page)                      # index of the page labelled 1 (or first_page)
    if a0 < n:
        ranges.append((a0, pikepdf.Dictionary(S=pikepdf.Name.D, St=first_page + a0)))
    nums = []
    for i, d in ranges:
        if nums and nums[-2] == i:
            nums[-2:] = []                           # a later range starting on the same page wins
        nums += [i, d]
    if nums:
        pdf.Root.PageLabels = pdf.make_indirect(pikepdf.Dictionary(Nums=pikepdf.Array(nums)))
    if not headings:
        return
    k = 72.0 / dpi
    with pdf.open_outline() as outline:
        stack = []                                   # (level, OutlineItem)
        for h in headings:
            page_h = float(pdf.pages[h["page"]].mediabox[3])
            item = pikepdf.OutlineItem(h["title"], h["page"], pikepdf.PageLocation.XYZ,
                                       left=0, top=min(page_h, page_h - h["top"] * k + 12))
            while stack and stack[-1][0] >= h["level"]:
                stack.pop()
            (stack[-1][1].children if stack else outline.root).append(item)
            stack.append((h["level"], item))

# ----------------------------------------------------------------------------- colour mode
def apply_mode(src_pdf, dst_pdf, bg_hex, fg_hex):
    """Swaps DeviceGray for an Indexed palette: paper->bg, ink->fg. Image data are unchanged.
    Traced outlines (--vector) get the text colour."""
    if bg_hex.upper() == "FFFFFF" and fg_hex == "000000":
        shutil.copyfile(src_pdf, dst_pdf); return
    bg = [int(bg_hex[i:i + 2], 16) for i in (0, 2, 4)]; fg = [int(fg_hex[i:i + 2], 16) for i in (0, 2, 4)]
    lut = bytearray()
    for v in range(256):
        t = v / 255.0
        lut += bytes(round(fg[ch] + (bg[ch] - fg[ch]) * t) for ch in range(3))
    ink_op = ("%.3f %.3f %.3f rg" % tuple(v / 255 for v in fg)).encode()
    pdf = pikepdf.open(src_pdf)
    cs = pdf.make_indirect(pikepdf.Array([pikepdf.Name.Indexed, pikepdf.Name.DeviceRGB, 255,
                                          pikepdf.String(bytes(lut))]))       # one palette for all pages
    seen = set()
    def fix(xobjs):
        for xo in xobjs.values():
            if xo.objgen in seen: continue
            seen.add(xo.objgen)
            if xo.get("/Subtype") == pikepdf.Name.Image and xo.get("/ColorSpace") == pikepdf.Name.DeviceGray:
                xo.ColorSpace = cs
            elif xo.get("/Subtype") == pikepdf.Name.Form:
                if xo.get(INK):
                    # potrace sets its fill colour once: "0 g" for black, "r g b rg" otherwise
                    xo.write(re.sub(rb"(?m)^(?:[\d.]+ [\d.]+ [\d.]+ rg|[\d.]+ g)$", ink_op, xo.read_bytes()))
                fix(xo.get("/Resources", {}).get("/XObject", {}))
    for page in pdf.pages:
        fix(page.Resources.get("/XObject", {}))
    pdf.save(dst_pdf, object_stream_mode=pikepdf.ObjectStreamMode.generate)

# ----------------------------------------------------------------------------- parallel work
# Top-level functions: they run in worker processes (--jobs), one page per call.

def _clean_task(job):
    src, default_dpi, crop_png, (dpi, dpi_y) = job
    r = load_page(src, default_dpi)
    if r is None:
        return None
    g, dx, dy = r
    fx, fy = dpi / dx, dpi_y / dy
    if abs(fx - 1) > 1e-3 or abs(fy - 1) > 1e-3:      # to the print scale of the run, before cleaning:
        g = cv2.resize(g, (max(1, round(g.shape[1] * fx)), max(1, round(g.shape[0] * fy))),  # its tone curve
                       interpolation=cv2.INTER_AREA if fx < 1 and fy < 1 else cv2.INTER_CUBIC)  # keeps paper white
    c = clean_page(g)
    Image.fromarray(c).save(crop_png, compress_level=1)            # short-lived: fast, not small
    return c.shape, (dx, dy)

def _page_task(job):
    """Places one cropped page on the canvas, OCRs it and (--vector) splits and traces it."""
    crop_png, num, W, H, dpi, base, lang, vector, glyphs = job
    crop = np.asarray(Image.open(crop_png))
    fitted = crop.shape[0] > H or crop.shape[1] > W
    im = place_page(crop, num, W, H)
    os.remove(crop_png)
    png = base + ".png"
    Image.fromarray(im).save(png, dpi=(dpi, dpi), optimize=True)
    if lang:
        hocr = run_ocr(png, base, dpi, lang)
    else:
        hocr = base + ".hocr"
        with open(hocr, "w") as f:
            f.write(f"<html><body><div class='ocr_page' title='bbox 0 0 {im.shape[1]} {im.shape[0]}'>"
                    "</div></body></html>")
    draw, vec = png, None
    if vector:
        pm = photo_mask(im)
        ras = np.full_like(im, 255); ras[pm > 0] = im[pm > 0]      # only photos stay raster
        if (ras == 255).all():              # no photo: one paper pixel, stretched (the palette colours it)
            ras = ras[:1, :1]
        draw = base + "_raster.png"; Image.fromarray(ras).save(draw, optimize=True)
        v = im.copy(); v[pm > 0] = 255
        if glyphs:                          # traced later, after shared glyphs are taken out
            vec = base + "_vec.png"; Image.fromarray(v).save(vec, compress_level=1)
        else:
            vec = trace_page(v, dpi, "000000", base + "_vec.pdf")  # black; apply_mode recolours it
    return draw, hocr, vec, fitted

def _mode_task(job):
    apply_mode(*job)
    return job[1]

# ----------------------------------------------------------------------------- layout
def parse_canvas(text):
    m = re.fullmatch(r"\s*(\d+)\s*[xX]\s*(\d+)\s*(?:@\s*([\d.]+))?\s*", text)
    if not m:
        sys.exit(f"--canvas: expected WxH or WxH@DPI (e.g. 1500x2100@220), got {text!r}")
    return int(m.group(1)), int(m.group(2)), float(m.group(3)) if m.group(3) else None

def print_scale(a, src_dpis):
    """The horizontal and vertical DPI every page is resampled to, from --canvas, an existing --layout
    file or this run (medians), so print has the same size on every page: vFlat gives facing pages
    different resolutions (4-5 % apart on the owner's scans), which made the text of every other page
    smaller. Returns (dpi, dpi_y, fixed canvas or None, source)."""
    dpi = float(np.median([d[0] for d in src_dpis]))
    aspect = float(np.median([d[1] / d[0] for d in src_dpis]))     # vertical / horizontal dpi
    dpi_y = float(np.median([d[1] for d in src_dpis]))
    if a.canvas:
        if a.layout and os.path.exists(a.layout):
            sys.exit("Use either --canvas or an existing --layout file, not both.")
        W, H, d = parse_canvas(a.canvas)
        if d:
            dpi, dpi_y = d, d * aspect
        return dpi, dpi_y, (W, H), "--canvas"
    if a.layout and os.path.exists(a.layout):
        with open(a.layout) as f:
            lay = json.load(f)
        dpi = float(lay["dpi"])
        dpi_y = float(lay.get("dpi_y", dpi * aspect))          # files written before dpi_y existed
        return dpi, dpi_y, (int(lay["canvas_width"]), int(lay["canvas_height"])), a.layout
    return dpi, dpi_y, None, "this run"

def resolve_layout(a, shapes, dpi, dpi_y, fixed, source):
    """Canvas (content area in px): the fixed one, or this run's largest (resampled) crop. A new
    --layout file is written with the values used."""
    W, H = fixed or (max(s[1] for s in shapes), max(s[0] for s in shapes))
    if a.layout and not os.path.exists(a.layout):
        with open(a.layout, "w") as f:
            json.dump({"canvas_width": W, "canvas_height": H, "dpi": round(dpi, 3), "dpi_y": round(dpi_y, 3),
                       "note": "bookscan_pdf.py --layout: page canvas (px, without margins) and the "
                               "horizontal and vertical DPI that pages are resampled to, shared by all "
                               "runs that use this file"}, f, indent=2)
            f.write("\n")
        source += f", saved to {a.layout}"
    return W, H, source

# ----------------------------------------------------------------------------- main
# Memory per worker (GB), measured on real scans (canvas ~1700 x 2400 px) with headroom: --glyph-reuse
# 1.6-2.0, --vector ~1.1, raster less. The main process grows with the run, most with --glyph-reuse
# (2.7 GB at 58 pages, 5.1 GB at 188): base + per page.
JOB_GB = {"glyph": 2.2, "vector": 1.3, "raster": 0.8}
MAIN_GB = {"glyph": (2.0, 0.02), "vector": (2.0, 0.006), "raster": (1.5, 0.003)}

def main_gb(kind, pages):
    base, per_page = MAIN_GB[kind]
    return base + per_page * pages

def available_memory_gb():
    """Memory available to new processes (GB), or None if unknown."""
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) / 2 ** 20
        if sys.platform == "win32":
            import ctypes
            class MS(ctypes.Structure):
                _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong)] + \
                           [(n, ctypes.c_ulonglong) for n in ("tot", "avail", "tpf", "apf", "tv", "av", "ave")]
            m = MS(); m.len = ctypes.sizeof(MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return m.avail / 2 ** 30
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30 * 0.6   # macOS: 60% of RAM
    except (OSError, ValueError, AttributeError):
        return None

def default_jobs(kind, pages=0):
    """Half the CPUs, but no more workers than free memory holds. Returns (jobs, memory-limited)."""
    cpu = max(1, (os.cpu_count() or 2) // 2)
    mem = available_memory_gb()
    if mem is None:
        return cpu, False
    fit = max(1, int((mem - main_gb(kind, pages)) / JOB_GB[kind]))
    return min(cpu, fit), fit < cpu

def main():
    ap = argparse.ArgumentParser(description="Book scans -> clean, searchable PDF (sepia/gray/night modes).")
    ap.add_argument("inputs", nargs="+", help="PDFs from a scanning app and/or images (jpg/png), in page order")
    ap.add_argument("-o", "--output", help="output file name (default: <first input>_clean.pdf)")
    ap.add_argument("--first-page", type=int, default=1,
                    help="number of the first page (for even/odd alignment); 0 or negative for pages before "
                         "page 1, e.g. -32 when page 1 is the 34th page of the scan")
    ap.add_argument("--roman-pages", type=int, default=0, metavar="N",
                    help="the N pages before page 1 are numbered i, ii, ... (front matter); pages before "
                         "those get no number")
    ap.add_argument("--mode", default="all", choices=list(MODES) + ["all", "custom"],
                    help="sepia | gray | night | white | all (= sepia+gray+night) | custom")
    ap.add_argument("--bg", help="background colour for --mode custom, hex e.g. F4ECD8")
    ap.add_argument("--fg", help="text colour for --mode custom, hex e.g. 3A2E22")
    ap.add_argument("--dpi", type=float, default=220, help="DPI for images without that information (default 220)")
    ap.add_argument("--lang", default="eng", help="OCR language(s) for Tesseract, e.g. eng or eng+pol")
    ap.add_argument("--vector", action="store_true", help="text and line art as vector outlines (needs potrace)")
    ap.add_argument("--glyph-reuse", action="store_true",
                    help="EXPERIMENTAL, with --vector: trace repeated letter shapes once and reuse them")
    ap.add_argument("--glyph-debug", action="store_true",
                    help="with --glyph-reuse: also write '<output> glyphs.pdf' with reused glyphs in red")
    ap.add_argument("--no-ocr", action="store_true", help="skip OCR (no text layer, no bookmarks)")
    ap.add_argument("--no-bookmarks", action="store_true", help="don't add bookmarks for detected headings")
    ap.add_argument("--layout", metavar="FILE",
                    help="page size shared between runs: written by the first run, reused by later ones")
    ap.add_argument("--canvas", metavar="WxH[@DPI]",
                    help="fixed canvas (content area in px, without margins), e.g. 1500x2100@220")
    ap.add_argument("--jobs", type=int,
                    help="number of parallel jobs (default: half the CPUs, fewer if free memory is short)")
    ap.add_argument("--keep-temp", action="store_true", help="keep the temporary folder with the PNGs")
    a = ap.parse_args()

    if not a.no_ocr and shutil.which("tesseract") is None:
        sys.exit("tesseract not found in PATH (see the requirements at the top of the file) or use --no-ocr.")
    if a.vector and shutil.which("potrace") is None:
        sys.exit("potrace not found in PATH (needed for --vector, see the requirements at the top of the file).")
    if a.glyph_reuse and not a.vector:
        sys.exit("--glyph-reuse needs --vector")
    if a.mode == "custom" and not (a.bg and a.fg):
        sys.exit("--mode custom needs --bg and --fg (hex, e.g. --bg 2B2520 --fg E8DCC8)")
    if a.canvas:
        parse_canvas(a.canvas)
    base_out = a.output or os.path.splitext(a.inputs[0])[0] + "_clean.pdf"
    kind = "glyph" if a.glyph_reuse else "vector" if a.vector else "raster"
    srcs = list_inputs(a.inputs)
    src_dpis = [page_dpi(src, a.dpi) for src in srcs]
    for pdf in _open_pdfs.values():     # workers open their own: forked ones would share the file offset
        pdf.close()
    _open_pdfs.clear()
    if a.jobs:
        jobs, mem_limited = max(1, a.jobs), False
        mem, need = available_memory_gb(), main_gb(kind, len(srcs)) + max(1, a.jobs) * JOB_GB[kind]
        if mem is not None and need > mem:
            print(f"  ! --jobs {jobs} may need about {need:.0f} GB of memory, "
                  f"{mem:.0f} GB is free: workers may get killed", file=sys.stderr)
    else:
        jobs, mem_limited = default_jobs(kind, len(srcs))
    tmp = tempfile.mkdtemp(prefix="bookscan_")
    t0 = time.time()
    def done(t):
        print(f"\r    done in {time.time() - t:.1f} s" + " " * 20)
        return time.time()
    try:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            print(f"1/4 Loading and cleaning {len(srcs)} pages ({jobs} parallel jobs"
                  f"{', limited by free memory' if mem_limited else ''})...")
            for src, d in zip(srcs, src_dpis):
                if d is None:
                    print(f"  ! {src[0]}: page {src[1] + 1} has no image, skipping", file=sys.stderr)
            srcs = [s_ for s_, d in zip(srcs, src_dpis) if d]; src_dpis = [d for d in src_dpis if d]
            if not srcs:
                sys.exit("No pages to process.")
            # one print scale and one canvas for the whole book -> every PDF page has the same size
            dpi, dpi_y, fixed, source = print_scale(a, src_dpis)
            scales = [(dpi / dx, dpi_y / dy) for dx, dy in src_dpis]
            fs = [f for s_ in scales for f in s_]
            if max(fs) - min(fs) > 2e-3:
                print(f"    pages resampled to one print scale: x {min(s_[0] for s_ in scales):.3f}-"
                      f"{max(s_[0] for s_ in scales):.3f}, y {min(s_[1] for s_ in scales):.3f}-"
                      f"{max(s_[1] for s_ in scales):.3f}")
            odd = [a.first_page + k for k, s_ in enumerate(scales) if max(abs(s_[0] - 1), abs(s_[1] - 1)) > 0.08]
            if odd:
                print(f"  ! {len(odd)} page(s) resampled by more than 8 % (a different crop in the app?): "
                      f"{', '.join(map(str, odd[:20]))}{' ...' if len(odd) > 20 else ''}", file=sys.stderr)
            tasks = [(src, a.dpi, os.path.join(tmp, f"crop{i:05d}.png"), (dpi, dpi_y)) for i, src in enumerate(srcs)]
            crop_files, shapes = [], []
            for i, (task, r) in enumerate(zip(tasks, ex.map(_clean_task, tasks))):
                crop_files.append(task[2]); shapes.append(r[0])
                print(f"    page {i + 1}/{len(srcs)}", end="\r")
            t = done(t0)
            W, H, source = resolve_layout(a, shapes, dpi, dpi_y, fixed, source)
            n = len(crop_files)
            print(f"2/4 Page layout{'' if a.no_ocr else ', OCR'}{', tracing' if a.vector else ''}...")
            tasks = [(cf, a.first_page + k, W, H, dpi, os.path.join(tmp, f"p{a.first_page + k:05d}"),
                      None if a.no_ocr else a.lang, a.vector, a.glyph_reuse) for k, cf in enumerate(crop_files)]
            draws, hocrs, vecs, fitted = [], [], [], []
            for k, (d, h, v, f) in enumerate(ex.map(_page_task, tasks)):
                draws.append(d); hocrs.append(h); vecs.append(v)
                if f:
                    fitted.append(a.first_page + k)
                print(f"    page {k + 1}/{n}", end="\r")
            t = done(t)
            if fitted:
                print(f"  ! {len(fitted)} page(s) larger than the fixed canvas were scaled down to fit: "
                      f"{', '.join(map(str, fitted[:20]))}{' ...' if len(fitted) > 20 else ''}\n"
                      f"    (make the canvas larger in {a.layout or '--canvas'} if their text looks smaller)",
                      file=sys.stderr)
            glyph_layers = None
            if a.glyph_reuse:
                import glyph_reuse
                print("    glyph reuse (experimental)...")
                erase, placements, templates = glyph_reuse.run(ex, vecs, dpi, tmp, jobs=jobs)
                rjobs = [(v, dpi, v[:-4] + ".pdf", e) for v, e in zip(vecs, erase)]
                vecs = list(ex.map(glyph_reuse.residual_task, rjobs))
                glyph_layers = (placements, templates)
                t = done(t)

            print("3/4 Building PDF" + (" (vector)" if a.vector else "") +
                  ("" if a.no_ocr or a.no_bookmarks else ", bookmarks") + "...")
            raw = os.path.join(tmp, "raw.pdf")
            build_pdf(raw, draws, hocrs, [dpi] * n)
            headings = [] if a.no_ocr or a.no_bookmarks else find_headings(hocrs, a.first_page, a.roman_pages)
            master = os.path.join(tmp, "master.pdf")
            with pikepdf.open(raw) as pdf:
                embed_pngs(pdf, draws)
                keep = add_vector_overlays(pdf, vecs) if a.vector else []
                if glyph_layers:
                    glyph_reuse.add_glyph_layers(pdf, *glyph_layers, dpi)
                add_navigation(pdf, headings, a.first_page, dpi, a.roman_pages)
                pdf.save(master, object_stream_mode=pikepdf.ObjectStreamMode.generate)
                for src in keep:
                    src.close()
            for h in headings:
                lab = page_label(a.first_page + h["page"], a.roman_pages)
                where = f"p. {lab}" if lab else f"PDF page {h['page'] + 1}"
                print(f"    {'  ' * (h['level'] - 1)}{h['title']}  ({where})")
            if not (a.no_ocr or a.no_bookmarks) and not headings:
                print("    no headings found")
            t = done(t)

            if a.mode == "all":
                targets = [(m, MODES[m]) for m in ALL_MODES]
            elif a.mode == "custom":
                targets = [("custom", (a.bg.lstrip("#"), a.fg.lstrip("#")))]
            else:
                targets = [(a.mode, MODES[a.mode])]
            stem, ext = os.path.splitext(base_out)
            print("4/4 Writing " + ", ".join(name for name, _ in targets) + "...")
            mode_jobs = [(master, f"{stem} {name}{ext}" if len(targets) > 1 else base_out, bgc, fgc)
                         for name, (bgc, fgc) in targets]
            for out in ex.map(_mode_task, mode_jobs):
                print(f"    -> {out}")
            if a.glyph_debug and glyph_layers:
                out = f"{stem} glyphs{ext}"
                glyph_reuse.debug_copy(master, out)
                print(f"    -> {out}  (reused glyphs in red)")
            done(t)
        print(f"Layout: canvas {W}x{H} px at {dpi:.1f} dpi ({source}); "
              f"to match it in other runs: --canvas {W}x{H}@{dpi:.1f}")
        print(f"Total {time.time() - t0:.1f} s for {n} pages.")
    finally:
        if a.keep_temp:
            print("temporary files:", tmp)
        else:
            shutil.rmtree(tmp, ignore_errors=True)

if __name__ == "__main__":
    main()
