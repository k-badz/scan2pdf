"""
glyph_reuse.py - EXPERIMENTAL --glyph-reuse for bookscan_pdf.py --vector.

Instead of tracing every letter on every page, repeated glyph shapes are traced once and placed
by reference (Form XObjects shared by all pages of the run), like JBIG2/DjVu symbol dictionaries:

  1. components   connected shapes of each page, binarised exactly like trace_page
  2. clustering   by SHAPE (aligned bitmap XOR), never by OCR alone: OCR only vetoes merging
                  two shapes it read as different characters; digits need a closer match
  3. templates    members aligned at 4x, grayscale averaged, thresholded, traced once
  4. verification each member is compared with its template; a member that differs too much
                  keeps its own outline (this guards against silently swapping e.g. 6 and 8)
  5. residual     the rest of each page (figures, unique shapes) is traced as before
"""
import os, re
import numpy as np, cv2, pikepdf
from PIL import Image
from lxml import html as lxml_html

from bookscan_pdf import INK, potrace_bitmap, threshold_map, _tv

UP = 4              # same 4x upscale as trace_page
PAD = 3             # source px around a component (cubic upscaling looks 2 px around)
MAX_SIDE = 64       # larger components (figures, rules) are traced as before
MIN_AREA = 6        # specks are traced as before
TOL = 0.20          # clustering: XOR / area at source resolution
TOL_DIGIT = 0.10    # ... for shapes OCR read as digits
VERIFY = 0.15       # verification: XOR / area at 4x between a member and its template
GLYPHS = pikepdf.Name("/BookscanGlyphs")

# ----------------------------------------------------------------------------- 1. components
def _ocr_chars(hocr):
    boxes, chars = [], []
    for ci in lxml_html.parse(hocr).xpath("//span[@class='ocrx_cinfo']"):
        b = _tv(ci.get("title"), "x_bboxes")
        if b and ci.text and ci.text.strip():
            boxes.append(b[:4]); chars.append(ci.text.strip())
    return np.array(boxes, np.float32).reshape(-1, 4), chars

def page_components(job):
    """Worker: the glyph-sized components of one page, with source-resolution crops."""
    page, vec_png, hocr = job
    img = np.asarray(Image.open(vec_png))
    tmap = threshold_map(img)
    bw = (img < tmap).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(bw, connectivity=8)
    boxes, chars = _ocr_chars(hocr) if hocr else (np.zeros((0, 4), np.float32), [])
    H, W = img.shape
    out = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in st[i])
        if area < MIN_AREA or w > MAX_SIDE or h > MAX_SIDE:
            continue
        if x < PAD or y < PAD or x + w + PAD > W or y + h + PAD > H:
            continue
        y0, x0 = y - PAD, x - PAD
        lab_crop = lab[y0:y + h + PAD, x0:x + w + PAD]
        cx, cy = cen[i]
        label = None
        if len(chars):
            inside = (boxes[:, 0] <= cx) & (cx < boxes[:, 2]) & (boxes[:, 1] <= cy) & (cy < boxes[:, 3])
            hits = np.nonzero(inside)[0]
            if len(hits):
                areas = (boxes[hits, 2] - boxes[hits, 0]) * (boxes[hits, 3] - boxes[hits, 1])
                label = chars[hits[np.argmin(areas)]]
        out.append(dict(page=page, id=i, h=h, w=w, area=area, org=(y0, x0), label=label,
                        gray=img[y0:y + h + PAD, x0:x + w + PAD].copy(),
                        tmap=tmap[y0:y + h + PAD, x0:x + w + PAD].copy(),
                        own=lab_crop == i, other=(lab_crop > 0) & (lab_crop != i),
                        cen=(float(cy) - y0, float(cx) - x0)))
    return out

def comp4(c):
    """(4x grayscale, 4x threshold, 4x mask of the component) - the same pixels trace_page sees;
    None if at 4x the shape merges with a neighbour."""
    up = cv2.resize(c["gray"], None, fx=UP, fy=UP, interpolation=cv2.INTER_CUBIC).astype(np.float32)
    t = cv2.resize(c["tmap"], (up.shape[1], up.shape[0]), interpolation=cv2.INTER_LINEAR)
    k, lb = cv2.connectedComponents((up < t).astype(np.uint8), connectivity=8)
    own = cv2.resize(c["own"].astype(np.uint8), (up.shape[1], up.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    other = cv2.resize(c["other"].astype(np.uint8), (up.shape[1], up.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    keep = set(np.unique(lb[own & (lb > 0)]))
    if not keep or keep & set(np.unique(lb[other & (lb > 0)])):
        return None
    return up, t, np.isin(lb, list(keep))

# ----------------------------------------------------------------------------- 2. clustering
def _canvas(mask, cen, H, W):
    out = np.zeros((H, W), bool)
    y0, x0 = int(round(H / 2 - cen[0])), int(round(W / 2 - cen[1]))
    ys, xs = max(0, y0), max(0, x0)
    m = mask[ys - y0:, xs - x0:][:H - ys, :W - xs]
    out[ys:ys + m.shape[0], xs:xs + m.shape[1]] = m
    return out

def cluster(comps):
    """Leader clustering of components by shape. Returns lists of component indices."""
    groups = {}                  # (h, w) -> dict(masks=[canvas], leaders=[cluster index], arr=None)
    clusters, leaders, labels = [], [], []        # labels: the first OCR label seen in each cluster
    for ci, c in enumerate(comps):
        h, w = c["h"], c["w"]
        H, W = h + 8, w + 8
        own = c["own"]
        best, best_k = None, None
        for dh in (-1, 0, 1):
            for dw in (-1, 0, 1):
                g = groups.get((h + dh, w + dw))
                if not g:
                    continue
                if g["arr"] is None:
                    g["arr"] = np.stack(g["masks"])
                gH, gW = g["arr"].shape[1:]
                cand = _canvas(own, c["cen"], gH, gW)
                score = None
                for sy in (-1, 0, 1):
                    for sx in (-1, 0, 1):
                        x = np.logical_xor(g["arr"], np.roll(np.roll(cand, sy, 0), sx, 1)).sum((1, 2))
                        score = x if score is None else np.minimum(score, x)
                for j in np.argsort(score)[:3]:
                    k = g["leaders"][j]; lead = comps[leaders[k]]
                    if c["label"] and labels[k] and c["label"] != labels[k]:
                        continue                                    # OCR veto
                    tol = TOL_DIGIT if (c["label"] or labels[k] or "").isdigit() else TOL
                    ratio = score[j] / max(c["area"], lead["area"])
                    if ratio <= tol and (best is None or ratio < best):
                        best, best_k = ratio, k
        if best_k is not None:
            clusters[best_k].append(ci)
            labels[best_k] = labels[best_k] or c["label"]
        else:
            g = groups.setdefault((h, w), dict(masks=[], leaders=[], arr=None))
            g["masks"].append(_canvas(own, c["cen"], H, W)); g["leaders"].append(len(clusters)); g["arr"] = None
            clusters.append([ci]); leaders.append(ci); labels.append(c["label"])
    return clusters

# ----------------------------------------------------------------------------- 3-4. templates
def _place(frame_shape, arr, oy, ox, fill):
    out = np.full(frame_shape, fill, arr.dtype)
    out[oy:oy + arr.shape[0], ox:ox + arr.shape[1]] = arr
    return out

def build_template(job):
    """Worker: averages a cluster at 4x, verifies every member, traces the template once.
    Returns (template pdf, frame (H, W), [(member index, frame origin y, x at 4x in the page)]) or None."""
    members, dpi, pdf_path = job
    data = [(m, comp4(m)) for m in members]
    data = [(m, d) for m, d in data if d is not None]
    if len(data) < 2:
        return None
    lead_up, _, lead_m = data[0][1]
    M = 4 * UP
    FH, FW = lead_m.shape[0] + 2 * M, lead_m.shape[1] + 2 * M
    lead_f = _place((FH, FW), lead_m, M, M, False)
    lead_cy, lead_cx = [v.mean() for v in np.nonzero(lead_f)]
    placed = []
    for m, (up, t, mask) in data:
        my, mx = [v.mean() for v in np.nonzero(mask)]
        oy0, ox0 = int(round(lead_cy - my)), int(round(lead_cx - mx))
        best = None
        for oy in range(oy0 - 3, oy0 + 4):
            for ox in range(ox0 - 3, ox0 + 4):
                if oy < 0 or ox < 0 or oy + mask.shape[0] > FH or ox + mask.shape[1] > FW:
                    continue
                x = np.logical_xor(lead_f, _place((FH, FW), mask, oy, ox, False)).sum()
                if best is None or x < best[0]:
                    best = (x, oy, ox)
        if best is not None:
            placed.append((m, up, t, mask, best[1], best[2]))
    if len(placed) < 2:
        return None
    acc = np.zeros((FH, FW), np.float64); thr = []
    for m, up, t, mask, oy, ox in placed:
        near = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        acc += _place((FH, FW), np.where(near, up, 255.0), oy, ox, 255.0)
        thr.append(float(t[mask].mean()))
    tpl = (acc / len(placed)) < np.mean(thr)
    k, lb, st, _ = cv2.connectedComponentsWithStats(tpl.astype(np.uint8), connectivity=8)
    tpl = np.isin(lb, [i for i in range(1, k) if st[i, 4] >= 0.02 * tpl.sum()])
    ok = []
    for m, up, t, mask, oy, ox in placed:
        x = np.logical_xor(tpl, _place((FH, FW), mask, oy, ox, False)).sum()
        if x <= VERIFY * max(mask.sum(), tpl.sum()):
            ok.append((m["idx"], m["org"][0] * UP - oy, m["org"][1] * UP - ox))
    if len(ok) < 2 or not tpl.any():
        return None
    potrace_bitmap(tpl.astype(np.uint8), dpi * UP, "000000", pdf_path)
    return pdf_path, (FH, FW), ok

# ----------------------------------------------------------------------------- driver
def run(ex, vec_pngs, hocrs, dpi, tmp, log=print):
    """Returns (erase per page for trace_page, placements per page, templates)."""
    comps = []
    for cs in ex.map(page_components, [(p, v, h) for p, (v, h) in enumerate(zip(vec_pngs, hocrs))]):
        comps += cs
    for i, c in enumerate(comps):
        c["idx"] = i
    clusters = [cl for cl in cluster(comps) if len(cl) >= 2]
    jobs = [([comps[i] for i in cl], dpi, os.path.join(tmp, f"tpl{n:06d}.pdf")) for n, cl in enumerate(clusters)]
    templates, placements, used = [], [[] for _ in vec_pngs], set()
    for res in ex.map(build_template, jobs, chunksize=16):
        if res is None:
            continue
        pdf_path, frame, ok = res
        for idx, fy, fx in ok:
            placements[comps[idx]["page"]].append((len(templates), fy, fx))
            used.add(idx)
        templates.append((pdf_path, frame))
    erase = [[] for _ in vec_pngs]
    for idx in used:
        c = comps[idx]; d = comp4(c)
        erase[c["page"]].append((c["org"][0] * UP, c["org"][1] * UP, d[2]))
    log(f"    glyph reuse: {len(comps)} glyph-sized shapes, {len(used)} drawn from "
        f"{len(templates)} shared templates ({100 * len(used) / max(1, len(comps)):.0f}%), "
        f"{len(comps) - len(used)} traced individually")
    return erase, placements, templates

def add_glyph_layers(pdf, placements, templates, dpi):
    """One Form XObject per template (no colour: it inherits the layer's fill colour), and per page
    a layer of references, marked so apply_mode recolours it."""
    forms = []
    for path, (FH, FW) in templates:
        with pikepdf.open(path) as src:
            data = src.pages[0].obj.Contents.read_bytes()
            box = [float(v) for v in src.pages[0].mediabox]
        data = re.sub(rb"(?m)^(?:[\d.]+ [\d.]+ [\d.]+ rg|[\d.]+ g)$", b"", data)
        forms.append(pdf.make_stream(data, Type=pikepdf.Name.XObject, Subtype=pikepdf.Name.Form,
                                     BBox=box, Resources=pikepdf.Dictionary()))
    k = 72.0 / (dpi * UP)
    for page, refs in zip(pdf.pages, placements):
        if not refs:
            continue
        page_h = float(page.mediabox[3])
        xobj, lines = pikepdf.Dictionary(), [b"0 g"]
        for t, fy, fx in refs:
            name = f"/T{t}"
            xobj[name] = forms[t]
            FH = templates[t][1][0]
            lines.append(b"q 1 0 0 1 %.3f %.3f cm %s Do Q" % (fx * k, page_h - (fy + FH) * k, name.encode()))
        layer = pdf.make_stream(b"\n".join(lines) + b"\n", Type=pikepdf.Name.XObject,
                                Subtype=pikepdf.Name.Form, BBox=[float(v) for v in page.mediabox],
                                Resources=pikepdf.Dictionary(XObject=xobj))
        layer[INK] = True; layer[GLYPHS] = True
        name = page.add_resource(layer, pikepdf.Name.XObject, prefix="Gly")
        page.contents_add(pdf.make_stream(b"q %s Do Q\n" % str(name).encode()))

def debug_copy(master, out):
    """White-mode copy in which every glyph drawn from a shared template is red."""
    with pikepdf.open(master) as pdf:
        for obj in pdf.objects:
            if isinstance(obj, pikepdf.Stream) and obj.get(GLYPHS):
                obj.write(obj.read_bytes().replace(b"0 g\n", b"0.85 0.1 0.1 rg\n", 1))
        pdf.save(out)

def residual_task(job):
    """Worker: traces what is left of a page once the reused glyphs are taken out."""
    png, dpi, pdf_path, erase = job
    from bookscan_pdf import trace_page
    return trace_page(np.asarray(Image.open(png)), dpi, "000000", pdf_path, erase)
