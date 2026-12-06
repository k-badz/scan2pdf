"""
glyph_reuse.py - EXPERIMENTAL --glyph-reuse for bookscan_pdf.py --vector.

Instead of tracing every letter on every page, repeated glyph shapes are traced once and placed
by reference (Form XObjects shared by all pages of the run), like JBIG2/DjVu symbol dictionaries:

  1. components   connected shapes of each page, binarised exactly like trace_page
  2. ink images   each shape as a grayscale image with its contrast normalised to the local ink
                  level (0 = paper, 1 = ink, 0.5 = the tracing threshold), upscaled 4x; lighter and
                  darker print of the same letter look the same, neighbours are blanked out
  3. clustering   by SHAPE only (OCR is not used: tesseract's per-character boxes are often shifted
                  by a character within a word). Each shape is compared with the running MEAN of the
                  most similar clusters of about its size (not with a first member, which carries its
                  own print noise); later passes re-assign every shape to the best final mean
  4. templates    the mean of the members, thresholded at 0.5 (the tracing threshold), traced once
  5. verification every member is compared with its final template; one that fails keeps its own
                  outline (this guards against silently swapping e.g. e/c, 6/8)
  6. residual     the rest of each page (figures, unique shapes) is traced as before

The shape test (_Cluster.fit): the shape is aligned with the mean at 4x (centroids, then the best
shift within +-2 px at 4x), their difference is blurred (sigma 3 px at 4x, ~0.75 source px) and
the largest absolute value must stay <= TAU. A boundary that falls a fraction of a pixel elsewhere
(the usual difference between two prints of one letter) gives a thin band that the blur flattens;
a missing stroke (the bar of e against c) is wide enough to survive it.
Calibrated on synthetic glyphs of known identity (5 fonts, 2 sizes, sub-pixel shifts, blur, weight,
light and dark print, noise): 99% of shapes reused, no different letters matched except l/I/1 and
O/0 in fonts where they are the same design. Narrow shapes (l, I, 1, f, t, brackets) use TAU_NARROW.
"""
import os, re
import numpy as np, cv2, pikepdf
from PIL import Image

from bookscan_pdf import INK, potrace_bitmap, threshold_map

UP = 4              # same 4x upscale as trace_page
PAD = 3             # source px around a component (cubic upscaling looks 2 px around)
MAX_SIDE = 64       # larger components (figures, rules) are traced as before
MIN_AREA = 6        # specks are traced as before
SIGMA = 3.0         # blur of the difference, 4x px
TAU = 0.375         # max |blurred difference| for a match (ink units)
TAU_NARROW = 0.30   # the same for narrow shapes (w < 0.45 h)
SHIFT = 2           # alignment search around the centroids, 4x px
CANDIDATES = 3      # clusters tried per shape (the most similar by a coarse signature)
SIG_MAX = 8.0       # signature distance beyond which no shape matched on real pages (max seen 5.4)
PASSES = 2          # assignment passes after the merge
GOOD = 0.6          # a candidate this far under the limit is taken without trying the others
MARGIN = 12         # cluster frame around its first member, 4x px
SIG_SIZE, SIG_DS = 160, 8
GLYPHS = pikepdf.Name("/BookscanGlyphs")

# ----------------------------------------------------------------------------- 1. components
def page_components(job):
    """Worker: the glyph-sized components of one page, with source-resolution crops."""
    page, vec_png = job
    img = np.asarray(Image.open(vec_png))
    tmap = threshold_map(img)
    bw = (img < tmap).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(bw, connectivity=8)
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
        out.append(dict(page=page, h=h, w=w, area=area, org=(y0, x0),
                        gray=img[y0:y + h + PAD, x0:x + w + PAD].copy(),
                        tmap=tmap[y0:y + h + PAD, x0:x + w + PAD].astype(np.float16),
                        own=lab_crop == i, other=(lab_crop > 0) & (lab_crop != i),
                        cen=(float(cy) - y0, float(cx) - x0)))
    return out

def comp4(c):
    """(4x grayscale, 4x threshold, 4x mask of the component) - the same pixels trace_page sees;
    None if at 4x the shape merges with a neighbour."""
    up = cv2.resize(c["gray"], None, fx=UP, fy=UP, interpolation=cv2.INTER_CUBIC).astype(np.float32)
    t = cv2.resize(c["tmap"].astype(np.float32), (up.shape[1], up.shape[0]), interpolation=cv2.INTER_LINEAR)
    k, lb = cv2.connectedComponents((up < t).astype(np.uint8), connectivity=8)
    own = cv2.resize(c["own"].astype(np.uint8), (up.shape[1], up.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    other = cv2.resize(c["other"].astype(np.uint8), (up.shape[1], up.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    keep = set(np.unique(lb[own & (lb > 0)]))
    if not keep or keep & set(np.unique(lb[other & (lb > 0)])):
        return None
    return up, t, np.isin(lb, list(keep))

# ----------------------------------------------------------------------------- 2. ink images
def ink_image(c):
    """Contrast-normalised ink of a component at 4x, cropped: (image, centroid y, x, crop offset y, x)."""
    tmap = c["tmap"].astype(np.float32)
    inkl = np.maximum(2 * tmap - 255, 0)                      # threshold_map = (255 + ink) / 2
    v = np.clip((255 - c["gray"].astype(np.float32)) / np.maximum(255 - inkl, 40), 0, 1.2)
    own, other = c["own"], c["other"]
    dn = cv2.distanceTransform((~own).astype(np.uint8), cv2.DIST_L2, 3)
    if other.any():                                          # pixels nearer to a neighbour: blank
        v[cv2.distanceTransform((~other).astype(np.uint8), cv2.DIST_L2, 3) < dn] = 0
    v[dn > 2.5] = 0
    big = np.clip(cv2.resize(v, None, fx=UP, fy=UP, interpolation=cv2.INTER_CUBIC), 0, 1.2)
    ys, xs = np.nonzero(big > 0.05)
    oy, ox = int(ys.min()), int(xs.min())
    big = np.ascontiguousarray(big[oy:ys.max() + 1, ox:xs.max() + 1])
    w = float(big.sum())
    cy = float((big.sum(1) * np.arange(big.shape[0])).sum() / w)
    cx = float((big.sum(0) * np.arange(big.shape[1])).sum() / w)
    return big, cy, cx, oy, ox

def _put(M, my, mx, H, W, cy, cx):
    """M placed in an HxW frame so that its point (my, mx) lands on (cy, cx); returns frame, top-left."""
    o = np.zeros((H, W), np.float32)
    y0, x0 = int(round(cy - my)), int(round(cx - mx))
    ys, xs = max(0, -y0), max(0, -x0)
    ye, xe = min(M.shape[0], H - y0), min(M.shape[1], W - x0)
    if ye > ys and xe > xs:
        o[y0 + ys:y0 + ye, x0 + xs:x0 + xe] = M[ys:ye, xs:xe]
    return o, y0, x0

def _signature(M, my, mx):
    o = _put(M, my, mx, SIG_SIZE, SIG_SIZE, SIG_SIZE / 2, SIG_SIZE / 2)[0]
    return cv2.resize(o, (SIG_SIZE // SIG_DS, SIG_SIZE // SIG_DS), interpolation=cv2.INTER_AREA).ravel()

# ----------------------------------------------------------------------------- 3. clustering
class _Cluster:
    def __init__(self, img, h, w):
        A, ay, ax = img[:3]
        self.H, self.W = A.shape[0] + 2 * MARGIN, A.shape[1] + 2 * MARGIN
        self.cy, self.cx = ay + MARGIN, ax + MARGIN
        self.h, self.w = h, w
        self.sum = _put(A, ay, ax, self.H, self.W, self.cy, self.cx)[0]
        self.n = 1
        self.update()

    def update(self):
        self.mean = self.sum / self.n
        self.sig = _signature(self.mean, self.cy, self.cx)

    def fit(self, img):
        """(score, the shape placed in the cluster frame, its top-left in the frame)."""
        A, ay, ax = img[:3]
        R = SHIFT
        P, y0, x0 = _put(A, ay, ax, self.H + 2 * R, self.W + 2 * R, self.cy + R, self.cx + R)
        res = cv2.matchTemplate(P, self.mean, cv2.TM_SQDIFF)
        dx, dy = cv2.minMaxLoc(res)[2]
        S = P[dy:dy + self.H, dx:dx + self.W]
        if A.sum() - S.sum() > 0.02 * A.sum():               # does not fit in the frame
            return 9.0, S, (y0 - dy, x0 - dx)
        score = float(np.abs(cv2.GaussianBlur(self.mean - S, (13, 13), SIGMA)).max())
        return score, S, (y0 - dy, x0 - dx)

def _tau(h, w):
    return TAU_NARROW if w < 0.45 * h else TAU

class _Index:
    """Clusters by (h, w) of their first member; candidates: about the same size, most similar signature."""
    def __init__(self):
        self.by = {}

    def add(self, c):
        self.by.setdefault((c.h, c.w), []).append(c)

    def best(self, img, h, w):
        cs = [c for dh in range(-2, 3) for dw in range(-2, 3) for c in self.by.get((h + dh, w + dw), ())]
        if not cs:
            return None
        sig = _signature(*img[:3])
        d = ((np.array([c.sig for c in cs]) - sig) ** 2).sum(1)
        best = None
        for k in np.argsort(d)[:CANDIDATES]:
            if d[k] > SIG_MAX:                                # too different to pass the exact test
                break
            score, S, pos = cs[k].fit(img)
            if best is None or score < best[0]:
                best = (score, cs[k], S, pos)
            if score <= GOOD * _tau(h, w):                    # clearly the same shape: stop looking
                break
        return best

def _usable(page, png):
    """Components of a page that clustering may take: [(index in page_components order, component)]."""
    return [(i, c) for i, c in enumerate(page_components((page, png))) if comp4(c) is not None]

def _state(k):
    return k.mean.astype(np.float16), k.cy, k.cx, k.h, k.w, k.n

def _from_state(st):
    mean, cy, cx, h, w, n = st
    k = _Cluster.__new__(_Cluster)
    k.H, k.W = mean.shape
    k.cy, k.cx, k.h, k.w, k.n = cy, cx, h, w, n
    k.sum = mean.astype(np.float32) * n
    k.update()
    return k

def greedy_task(pages):
    """Worker, round 0: greedy clustering of a chunk of pages against running means.
    Returns the states of all its clusters (single shapes too: they may pair up across chunks)."""
    index, clusters = _Index(), []
    for page, png in pages:
        for _, c in _usable(page, png):
            img = ink_image(c)
            b = index.best(img, c["h"], c["w"])
            if b and b[0] <= _tau(c["h"], c["w"]):
                b[1].sum += b[2]; b[1].n += 1; b[1].update()
            else:
                k = _Cluster(img, c["h"], c["w"]); clusters.append(k); index.add(k)
    return [_state(k) for k in clusters]

def _merge(states):
    """Main process: the clusters of all chunks merged greedily, the largest first (their means are the
    cleanest), by the same test applied to the means."""
    index, clusters = _Index(), []
    for st in sorted(states, key=lambda st: -st[5]):
        img = (st[0].astype(np.float32), st[1], st[2])
        b = index.best(img, st[3], st[4])
        if b and b[0] <= _tau(st[3], st[4]):
            b[1].sum += b[2] * st[5]; b[1].n += st[5]; b[1].update()
        else:
            k = _from_state(st); clusters.append(k); index.add(k)
    return clusters

_CACHE = {}
def assign_task(job):
    """Worker: every usable shape of a chunk of pages goes to the best cluster mean it matches.
    Returns per-cluster sums of the placed shapes, counts, and [(page, index, cluster, y, x)] with the
    cluster frame's top-left on the 4x page."""
    pages, path = job
    if _CACHE.get("path") != path:
        import pickle
        with open(path, "rb") as f:
            ks = [_from_state(st) for st in pickle.load(f)]
        index = _Index()
        for n, k in enumerate(ks):
            k.id = n; index.add(k)
        _CACHE.clear(); _CACHE.update(path=path, index=index)
    index = _CACHE["index"]
    sums, counts, members = {}, {}, []
    for page, png in pages:
        for i, c in _usable(page, png):
            img = ink_image(c)
            b = index.best(img, c["h"], c["w"])
            if not b or b[0] > _tau(c["h"], c["w"]):
                continue
            k, S, (fy, fx) = b[1], b[2], b[3]
            if k.id in sums:
                sums[k.id] += S
            else:
                sums[k.id] = S.copy()
            counts[k.id] = counts.get(k.id, 0) + 1
            members.append((page, i, k.id, c["org"][0] * UP + img[3] - fy, c["org"][1] * UP + img[4] - fx))
    return sums, counts, members

# ----------------------------------------------------------------------------- 4. templates
def template_task(job):
    """Worker: thresholds a cluster mean and traces it once. Returns (pdf path, frame) or None."""
    mean, dpi, pdf_path = job
    tpl = mean >= 0.5
    k, lb, st, _ = cv2.connectedComponentsWithStats(tpl.astype(np.uint8), connectivity=8)
    tpl = np.isin(lb, [i for i in range(1, k) if st[i, 4] >= 0.02 * tpl.sum()])
    if not tpl.any():
        return None
    potrace_bitmap(tpl.astype(np.uint8), dpi * UP, "000000", pdf_path)
    return pdf_path, tpl.shape

# ----------------------------------------------------------------------------- driver
def _chunks(items, n):
    n = max(1, min(n, len(items)))
    return [items[k * len(items) // n:(k + 1) * len(items) // n] for k in range(n)]

def run(ex, vec_pngs, dpi, tmp, log=print, jobs=4):
    """Returns (erase per page: indices of reused components for residual_task, placements per page,
    templates). Workers recompute each page's components when they need them, so the main process
    holds only the cluster means."""
    import pickle
    pages = list(enumerate(vec_pngs))
    states = [st for res in ex.map(greedy_task, _chunks(pages, jobs)) for st in res]
    clusters = _merge(states)
    total = sum(st[5] for st in states)
    for p in range(PASSES):              # re-assign to the merged means; the last pass also verifies
        clusters = [k for k in clusters if k.n >= 2]
        path = os.path.join(tmp, f"clusters{p}.pkl")
        with open(path, "wb") as f:
            pickle.dump([_state(k) for k in clusters], f)
        sums, counts, members = {}, {}, []
        for s, c, m in ex.map(assign_task, [(ch, path) for ch in _chunks(pages, 4 * jobs)]):
            for i, v in s.items():
                if i in sums:
                    sums[i] += v
                else:
                    sums[i] = v
            for i, v in c.items():
                counts[i] = counts.get(i, 0) + v
            members += m
        for i, k in enumerate(clusters):
            k.n = counts.get(i, 0)
            if k.n:
                k.sum = sums[i]; k.update()
    keep = [i for i, k in enumerate(clusters) if k.n >= 2]
    tjobs = [(clusters[i].mean, dpi, os.path.join(tmp, f"tpl{n:06d}.pdf")) for n, i in enumerate(keep)]
    templates, number = [], {}
    for i, r in zip(keep, ex.map(template_task, tjobs)):
        if r is not None:
            number[i] = len(templates); templates.append(r)
    placements, erase, used = [[] for _ in vec_pngs], [[] for _ in vec_pngs], 0
    for page, idx, cid, fy, fx in members:
        if cid in number:
            placements[page].append((number[cid], fy, fx)); erase[page].append(idx); used += 1
    log(f"    glyph reuse: {total} glyph-sized shapes, {used} drawn from {len(templates)} shared templates "
        f"({100 * used / max(1, total):.0f}%), {total - used} traced individually")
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
    comps = page_components((0, png))
    masks = [(comps[i]["org"][0] * UP, comps[i]["org"][1] * UP, comp4(comps[i])[2]) for i in erase]
    return trace_page(np.asarray(Image.open(png)), dpi, "000000", pdf_path, masks)
