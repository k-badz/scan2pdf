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
  python bookscan_pdf.py ch14_a.pdf ch14_b.pdf -o "ch14.pdf" --first-page 571 --mode sepia
  python bookscan_pdf.py photos/*.jpg --first-page 1 --mode night --dpi 300
  python bookscan_pdf.py scan.pdf --mode custom --bg 2B2520 --fg E8DCC8
"""
import argparse, glob, os, re, shutil, subprocess, sys, tempfile, warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pikepdf
from PIL import Image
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
def iter_inputs(paths, default_dpi):
    """Yields (grayscale np.float32 0..1 image, dpi) one page at a time, in page order
    (pages are never all held in memory: a 1000+ page book would need tens of GB)."""
    for p in paths:
        if p.lower().endswith(".pdf"):
            pdf = pikepdf.open(p)
            for pg in pdf.pages:
                imgs = list(pg.images.values())
                if not imgs:
                    print(f"  ! {p}: page without an image, skipping", file=sys.stderr); continue
                best = max(imgs, key=lambda im: int(im.Width) * int(im.Height))   # largest image = the scan
                pil = pikepdf.PdfImage(best).as_pil_image().convert("L")
                mb = [float(v) for v in pg.mediabox]
                pw_in = (mb[2] - mb[0]) / 72.0
                dpi = pil.width / pw_in if pw_in > 0 else default_dpi
                yield np.asarray(pil, np.float32) / 255.0, dpi
        else:
            pil = Image.open(p).convert("L")
            dpi = pil.info.get("dpi", (default_dpi, default_dpi))[0] or default_dpi
            yield np.asarray(pil, np.float32) / 255.0, float(dpi)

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
    if len(r) == 0 or len(c) == 0:
        return 0, o.shape[0], 0, o.shape[1]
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

def trace_page(img, dpi, fg_hex, pdf_path):
    """Vector outlines (potrace) of everything dark in img; local threshold keeps light print intact."""
    ink = cv2.erode(img, np.ones((15, 15), np.uint8)).astype(np.float32)
    ink = np.clip(cv2.GaussianBlur(ink, (0, 0), 20), 0, 170)
    tmap = (255 + ink) / 2                                      # halfway between paper and local ink
    big = cv2.resize(img, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC).astype(np.float32)
    tbig = cv2.resize(tmap, (big.shape[1], big.shape[0]), interpolation=cv2.INTER_LINEAR)
    bw = (big < tbig).astype(np.uint8); h, w = bw.shape
    pbm = pdf_path[:-4] + ".pbm"
    with open(pbm, "wb") as f:
        f.write(f"P4\n{w} {h}\n".encode()); f.write(np.packbits(bw, axis=1).tobytes())
    subprocess.run(["potrace", pbm, "-b", "pdf", "-r", str(dpi * 4), "-t", "4", "-a", "1.0", "-O", "0.2",
                    "-C", "#" + fg_hex, "-o", pdf_path], check=True)
    os.remove(pbm)
    return pdf_path

def add_vector_overlays(pdf_in, pdf_out, overlay_pdfs):
    pdf = pikepdf.open(pdf_in)
    for page, ov in zip(pdf.pages, overlay_pdfs):
        src = pikepdf.open(ov)
        page.add_overlay(src.pages[0], pikepdf.Rectangle(*[float(v) for v in page.mediabox]))
    pdf.save(pdf_out)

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

def _tv(t, key):
    m = re.search(key + r" ([-\d. ]+)", t or "")
    return [float(v) for v in m.group(1).split()] if m else None

def build_pdf(out_pdf, pngs, hocrs, dpis):
    pdfmetrics.registerFont(TTFont(FONT, _find_font()))
    c = rl_canvas.Canvas(out_pdf)
    for png, hocr, dpi in zip(pngs, hocrs, dpis):
        doc = lxml_html.parse(hocr)
        pb = _tv(doc.xpath("//div[@class='ocr_page']")[0].get("title"), "bbox")
        W, H = pb[2], pb[3]; k = 72.0 / dpi
        c.setPageSize((W * k, H * k))
        c.drawImage(png, 0, 0, W * k, H * k)
        lines = doc.xpath("//span[@class='ocr_line' or @class='ocr_caption' or "
                          "@class='ocr_header' or @class='ocr_textfloat']")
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
            for wi, cs in enumerate(chars):
                for ch, u in cs:
                    cw = pdfmetrics.stringWidth(ch, FONT, size)
                    tx.setHorizScale(max(10, min(400, 100 * (u[1] - u[0]) * k / cw)) if cw > 0 else 100)
                    tx.setTextOrigin(u[0] * k, (H - base_y) * k); tx.textOut(ch)
                if wi < len(chars) - 1:
                    g0 = cs[-1][1][1]; g1 = chars[wi + 1][0][1][0]
                    sw = pdfmetrics.stringWidth(" ", FONT, size)
                    tx.setHorizScale(max(10, min(400, 100 * max(g1 - g0, 1) * k / sw)))
                    tx.setTextOrigin(g0 * k, (H - base_y) * k); tx.textOut(" ")
            c.drawText(tx)
        c.showPage()
    c.save()

# ----------------------------------------------------------------------------- colour mode
def apply_mode(src_pdf, dst_pdf, bg_hex, fg_hex):
    """Swaps DeviceGray for an Indexed palette: paper->bg, ink->fg. Image data are unchanged."""
    if bg_hex.upper() == "FFFFFF" and fg_hex == "000000":
        shutil.copyfile(src_pdf, dst_pdf); return
    bg = [int(bg_hex[i:i + 2], 16) for i in (0, 2, 4)]; fg = [int(fg_hex[i:i + 2], 16) for i in (0, 2, 4)]
    lut = bytearray()
    for v in range(256):
        t = v / 255.0
        lut += bytes(round(fg[ch] + (bg[ch] - fg[ch]) * t) for ch in range(3))
    pdf = pikepdf.open(src_pdf)
    cs = pikepdf.Array([pikepdf.Name.Indexed, pikepdf.Name.DeviceRGB, 255, pikepdf.String(bytes(lut))])
    seen = set()
    def fix(xobjs):
        for xo in xobjs.values():
            if xo.objgen in seen: continue
            seen.add(xo.objgen)
            if xo.get("/Subtype") == pikepdf.Name.Image and xo.get("/ColorSpace") == pikepdf.Name.DeviceGray:
                xo.ColorSpace = cs
            elif xo.get("/Subtype") == pikepdf.Name.Form:
                fix(xo.get("/Resources", {}).get("/XObject", {}))
    for page in pdf.pages:
        fix(page.Resources.get("/XObject", {}))
    pdf.save(dst_pdf)

# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Book scans -> clean, searchable PDF (sepia/gray/night modes).")
    ap.add_argument("inputs", nargs="+", help="PDFs from a scanning app and/or images (jpg/png), in page order")
    ap.add_argument("-o", "--output", help="output file name (default: <first input>_clean.pdf)")
    ap.add_argument("--first-page", type=int, default=1, help="number of the first page (for even/odd alignment)")
    ap.add_argument("--mode", default="all", choices=list(MODES) + ["all", "custom"],
                    help="sepia | gray | night | white | all (= sepia+gray+night) | custom")
    ap.add_argument("--bg", help="background colour for --mode custom, hex e.g. F4ECD8")
    ap.add_argument("--fg", help="text colour for --mode custom, hex e.g. 3A2E22")
    ap.add_argument("--dpi", type=float, default=220, help="DPI for images without that information (default 220)")
    ap.add_argument("--lang", default="eng", help="OCR language(s) for Tesseract, e.g. eng or eng+pol")
    ap.add_argument("--vector", action="store_true", help="text and line art as vector outlines (needs potrace)")
    ap.add_argument("--no-ocr", action="store_true", help="skip OCR (no text layer)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 2, help="number of parallel OCR jobs")
    ap.add_argument("--keep-temp", action="store_true", help="keep the temporary folder with the PNGs")
    a = ap.parse_args()

    if not a.no_ocr and shutil.which("tesseract") is None:
        sys.exit("tesseract not found in PATH (see the requirements at the top of the file) or use --no-ocr.")
    if a.vector and shutil.which("potrace") is None:
        sys.exit("potrace not found in PATH (needed for --vector, see the requirements at the top of the file).")
    if a.mode == "custom" and not (a.bg and a.fg):
        sys.exit("--mode custom needs --bg and --fg (hex, e.g. --bg 2B2520 --fg E8DCC8)")
    base_out = a.output or os.path.splitext(a.inputs[0])[0] + "_clean.pdf"
    tmp = tempfile.mkdtemp(prefix="bookscan_")
    try:
        print("1/4 + 2/4 Loading and cleaning pages (one at a time)...")
        crop_files, shapes, src_dpis = [], [], []
        for i, (g, dpi) in enumerate(iter_inputs(a.inputs, a.dpi)):
            c = clean_page(g); del g
            cf = os.path.join(tmp, f"crop{i:05d}.png"); Image.fromarray(c).save(cf)
            crop_files.append(cf); shapes.append(c.shape); src_dpis.append(dpi)
            print(f"    page {i + 1}", end="\r")
        if not crop_files:
            sys.exit("No pages to process.")
        # one DPI for the whole book -> every PDF page has the same physical size
        med_dpi = float(np.median(src_dpis))
        dpis = [med_dpi] * len(crop_files)
        W = max(s[1] for s in shapes); H = max(s[0] for s in shapes)
        pngs = []
        for k, cf in enumerate(crop_files):
            im = place_page(np.asarray(Image.open(cf)), a.first_page + k, W, H)
            p = os.path.join(tmp, f"p{a.first_page + k:05d}.png")
            Image.fromarray(im).save(p, dpi=(med_dpi, med_dpi), optimize=True); pngs.append(p)
            os.remove(cf)
        print("\n3/4 OCR..." if not a.no_ocr else "\n3/4 OCR skipped")
        if a.no_ocr:
            hocrs = []
            for p, d in zip(pngs, dpis):
                im = np.asarray(Image.open(p))
                hp = p[:-4] + ".hocr"
                with open(hp, "w") as f:
                    f.write(f"<html><body><div class='ocr_page' title='bbox 0 0 {im.shape[1]} {im.shape[0]}'></div></body></html>")
                hocrs.append(hp)
        else:
            with ThreadPoolExecutor(max_workers=a.jobs) as ex:
                hocrs = list(ex.map(lambda pd: run_ocr(pd[0], pd[0][:-4], pd[1], a.lang), zip(pngs, dpis)))
        print("4/4 Building PDF..." + (" (vector)" if a.vector else ""))
        master = os.path.join(tmp, "master.pdf")
        draw_pngs, vec_files = pngs, []
        if a.vector:
            draw_pngs = []
            for p in pngs:
                im = np.asarray(Image.open(p))
                pm = photo_mask(im)
                ras = np.full_like(im, 255); ras[pm > 0] = im[pm > 0]      # only photos stay raster
                vec = im.copy(); vec[pm > 0] = 255
                rp = p[:-4] + "_raster.png"; Image.fromarray(ras).save(rp, optimize=True)
                vp = p[:-4] + "_vec.png"; Image.fromarray(vec).save(vp)
                draw_pngs.append(rp); vec_files.append(vp)
        build_pdf(master, draw_pngs, hocrs, dpis)
        if a.mode == "all":
            targets = [(m, MODES[m]) for m in ALL_MODES]
        elif a.mode == "custom":
            targets = [("custom", (a.bg.lstrip("#"), a.fg.lstrip("#")))]
        else:
            targets = [(a.mode, MODES[a.mode])]
        stem, ext = os.path.splitext(base_out)
        for name, (bgc, fgc) in targets:
            out = f"{stem} {name}{ext}" if len(targets) > 1 else base_out
            if a.vector:
                tinted = os.path.join(tmp, f"tinted_{name}.pdf")
                apply_mode(master, tinted, bgc, fgc)
                ovs = [trace_page(np.asarray(Image.open(v)), dpis[i], fgc, os.path.join(tmp, f"vec_{name}_{i:05d}.pdf"))
                       for i, v in enumerate(vec_files)]
                add_vector_overlays(tinted, out, ovs)
            else:
                apply_mode(master, out, bgc, fgc)
            print(f"    -> {out}")
    finally:
        if a.keep_temp:
            print("temporary files:", tmp)
        else:
            shutil.rmtree(tmp, ignore_errors=True)

if __name__ == "__main__":
    main()
