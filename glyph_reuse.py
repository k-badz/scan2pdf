"""
glyph_reuse.py - EXPERIMENTAL --glyph-reuse for bookscan_pdf.py --vector.

Instead of tracing every letter on every page, repeated glyph shapes are traced once and placed
by reference (Form XObjects shared by all pages of the run), like JBIG2/DjVu symbol dictionaries:

  1. components   connected shapes of each page, binarised exactly like trace_page. Light print can
                  break a letter at a faint joint (the top of a, the spine of s) or detach its
                  tail; such pieces are also tried as one composite shape, joined over their faint
                  bridges (bridges()) or lying within NEAR of each other (_near_pairs()), but only
                  pieces whose boxes overlap (one letter), never letters side by side or an i dot.
                  Composites are clustered next to their pieces and taken first
  2. ink images   each shape as a grayscale image with its contrast normalised to the local ink
                  level (0 = paper, 1 = ink, 0.5 = the tracing threshold), upscaled 4x; lighter and
                  darker print of the same letter look the same, neighbours are blanked out
  3. clustering   by SHAPE only (OCR is not used: tesseract's per-character boxes are often shifted
                  by a character within a word). Each shape is compared with the running MEAN of the
                  most similar clusters of about its size (not with a first member, which carries its
                  own print noise); clusters of two or more are merged against each other
                  exhaustively; later passes re-assign every shape to the best final mean
  4. templates    the mean of the members, binarised like a page (template_bitmap: threshold 0.5,
                  hairline hysteresis, bridges), traced once
  5. verification every member is compared with its final template twice: by the shape test against
                  the mean, and by drawn_alike(), the template's bitmap against the member's own
                  bitmap (no stroke added or missing). A mean of related shapes (light o/u/n, 8/R,
                  O/D) can pass the first test for every member and still threshold to another
                  letter; the second catches that. A shape tries its candidate clusters in order
                  until one passes; one that fails all keeps its own outline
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

from bookscan_pdf import INK, UNITS, ink_levels, ink_mask, potrace_bitmap, threshold_map

UP = 4              # same 4x upscale as trace_page
PAD = 3             # source px around a component (cubic upscaling looks 2 px around)
MAX_SIDE = 64       # larger components (figures, rules) are traced as before
MIN_AREA = 6        # specks are traced as before
SIGMA = 3.0         # blur of the difference, 4x px
TAU = 0.375         # max |blurred difference| for a match (ink units)
BRIDGE = 24         # faint joins between pieces (bridges): at least 0.12 of ink (v8 units) ...
BRIDGE_GAP = 4      # ... within 4 px at 4x (1 source px) of both pieces ...
BRIDGE_OVERLAP = 0.4  # ... of two pieces whose boxes overlap (one letter, not two side by side)
NEAR = 12           # pieces this close (4x px, 3 source px) are also tried as one shape, bridged or not
STACKED = 0.3       # pieces stacked one over the other: the smaller at least this share of the larger
VERIFY_R = 2        # drawn_alike: tolerance in 4x px (half a source px) ...
VERIFY_AREA = 12    # ... for blobs of 3/4 source px² or more ...
VERIFY_TOTAL = 0.03 # ... and for all of them together, as a share of the shape's ink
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
def _overlap(a, b):
    """Whether two pieces (connectedComponentsWithStats rows) may be one letter: their boxes overlap by
    BRIDGE_OVERLAP of the smaller one across, and also down unless both are big (the bowl and the loop of
    g are stacked; the dot of i is far smaller than its stem)."""
    ov = [min(a[k] + a[k + 2], b[k] + b[k + 2]) - max(a[k], b[k]) >= BRIDGE_OVERLAP * min(a[k + 2], b[k + 2])
          for k in (0, 1)]
    return ov[0] and (ov[1] or min(a[4], b[4]) >= STACKED * max(a[4], b[4]))

def bridges(mask, v8):
    """Faint joins between pieces of one letter in a 4x ink mask: pixels of at least BRIDGE (v8 units,
    see bookscan_pdf.ink_mask) outside the mask and within BRIDGE_GAP of two pieces that overlap
    across (_overlap). In light print the thin join of a letter (the bowl of a to its stem, the halves
    of x, the bar of E, the loop of g) often stays under the tracing threshold, so the letter falls
    apart into pieces that lie over, inside or under each other. Two letters side by side on a line do
    not overlap across, and the dot of i is much smaller than its stem: never joined."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    near = cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * BRIDGE_GAP + 1,) * 2))
    cand = (v8 >= BRIDGE) & ~mask & (near > 0)
    nb, blab, bst, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    out = np.zeros_like(mask)
    if nb < 2:
        return out
    k3 = np.ones((3, 3), np.uint8)
    hi = cv2.dilate(lab.astype(np.float32), k3)                      # largest and smallest piece next to
    lo = cv2.erode(np.where(lab > 0, lab, n).astype(np.float32), k3)  # each pixel (n: none)
    sel = blab > 0
    top, bot = np.zeros(nb, np.float32), np.full(nb, n, np.float32)
    np.maximum.at(top, blab[sel], hi[sel])
    np.minimum.at(bot, blab[sel], lo[sel])
    for b in np.nonzero(top > bot)[0]:                               # touching two pieces or more
        x, y, w, h = (int(v) for v in bst[b, :4])
        x0, y0 = max(0, x - 1), max(0, y - 1)
        L, B = lab[y0:y + h + 1, x0:x + w + 1], blab[y0:y + h + 1, x0:x + w + 1] == b
        ls = [int(l) for l in np.unique(L[cv2.dilate(B.astype(np.uint8), k3) > 0]) if l]
        pairs = [(a, c) for i, a in enumerate(ls[:6]) for c in ls[i + 1:6] if _overlap(st[a], st[c])]
        if not pairs:
            continue
        dist = {l: cv2.distanceTransform((L != l).astype(np.uint8), cv2.DIST_L2, 3) for p in pairs for l in p}
        for a, c in pairs:
            out[y0:y + h + 1, x0:x + w + 1] |= B & (dist[a] <= BRIDGE_GAP) & (dist[c] <= BRIDGE_GAP)
    return out

def _near_pairs(lab, st):
    """Pairs of glyph-sized pieces that may be one letter (_overlap) and lie within NEAR of each other,
    with or without a faint join: the detached tail of a light s, the bowl of a light a."""
    cell, grid, pairs = 64 * UP, {}, set()
    for i in range(1, len(st)):
        x, y, w, h = (int(v) for v in st[i, :4])
        if w > MAX_SIDE * UP or h > MAX_SIDE * UP:
            continue
        for gy in range((y - NEAR) // cell, (y + h + NEAR) // cell + 1):
            for gx in range((x - NEAR) // cell, (x + w + NEAR) // cell + 1):
                for j in grid.setdefault((gy, gx), []):
                    pairs.add((j, i))
                grid[(gy, gx)].append(i)
    out = []
    for a, c in pairs:
        A, C = st[a], st[c]
        if not _overlap(A, C):
            continue
        x0, y0 = int(min(A[0], C[0])), int(min(A[1], C[1]))
        x1, y1 = int(max(A[0] + A[2], C[0] + C[2])), int(max(A[1] + A[3], C[1] + C[3]))
        L = lab[y0:y1, x0:x1]
        if cv2.distanceTransform((L != a).astype(np.uint8), cv2.DIST_L2, 3)[L == c].min() <= NEAR:
            out.append((a, c))
    return out

def page_bw4(png):
    """The page's 4x ink mask (bookscan_pdf.binarize4) and its candidate joins (bridges), computed once
    and kept beside the page image."""
    path, bpath = png[:-4] + "_bw4.png", png[:-4] + "_br4.png"
    if os.path.exists(path) and os.path.exists(bpath):
        return np.asarray(Image.open(path)).astype(bool), np.asarray(Image.open(bpath)).astype(bool)
    v8, strong = ink_levels(np.asarray(Image.open(png)))
    bw = ink_mask(v8, strong)
    del strong
    br = bridges(bw, v8)
    for p, a in ((bpath, br), (path, bw)):                   # the mask last: it marks both as done
        Image.fromarray(a).save(p + ".tmp.png", compress_level=1)
        os.replace(p + ".tmp.png", p)
    return bw, br

def _groups(lab, br, near=()):
    """Pieces (labels of lab) joined by bridges or near each other (pairs near):
    [sorted labels] of each group of two or more."""
    nb, blab = cv2.connectedComponents(br.astype(np.uint8), connectivity=8)
    near_b = cv2.dilate(blab.astype(np.float32), np.ones((3, 3), np.uint8)).astype(np.int32)
    sel = (lab > 0) & (near_b > 0)
    parent = {}
    def find(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for b, l in np.unique(np.stack([near_b[sel], lab[sel]], 1), axis=0):
        parent[find(("b", int(b)))] = find(int(l))
    for a, c in near:
        parent[find(int(a))] = find(int(c))
    out = {}
    for a in list(parent):
        if not isinstance(a, tuple):
            out.setdefault(find(a), []).append(a)
    return [sorted(v) for v in out.values() if len(v) >= 2], blab, near_b

def page_components(job):
    """Worker: the glyph-sized shapes of one page, found in the 4x mask that tracing uses (so a shape is
    exactly what trace_page would draw), with source-resolution crops of the page image around them.
    After the single pieces come the composites: pieces joined by faint bridges, with the bridges.
    Both enter clustering; which one is drawn is decided by the shape test on the gray image (a light a
    in two pieces matches the a clusters as a whole, two letters that nearly touch rarely match
    anything), so a wrong bridge costs reuse, never a wrong letter: what is not drawn from a template is
    traced from the mask without bridges."""
    page, png = job
    img = np.asarray(Image.open(png))
    tmap = threshold_map(img)
    bw, br = page_bw4(png)
    n, lab, st, cen = cv2.connectedComponentsWithStats(bw.astype(np.uint8), connectivity=8)
    H, W = img.shape
    out = []
    def add(labels, x4, y4, w4, h4, area4, bridge_ids=None):
        ys, xs = y4 // UP, x4 // UP
        ye, xe = (y4 + h4 + UP - 1) // UP, (x4 + w4 + UP - 1) // UP
        h, w = ye - ys, xe - xs
        if area4 < MIN_AREA * UP * UP or w > MAX_SIDE or h > MAX_SIDE:
            return
        if ys < PAD or xs < PAD or xe + PAD > W or ye + PAD > H:
            return
        y0, x0, y1, x1 = ys - PAD, xs - PAD, ye + PAD, xe + PAD
        lab_crop = lab[y0 * UP:y1 * UP, x0 * UP:x1 * UP]
        own4 = np.isin(lab_crop, labels) if len(labels) > 1 else lab_crop == labels[0]
        if bridge_ids is not None:
            own4 |= np.isin(blab[y0 * UP:y1 * UP, x0 * UP:x1 * UP], bridge_ids)
        oy, ox = np.nonzero(own4)
        out.append(dict(page=page, h=h, w=w, area=area4 / (UP * UP), org=(y0, x0), labels=tuple(labels),
                        gray=img[y0:y1, x0:x1].copy(), tmap=tmap[y0:y1, x0:x1].astype(np.float16),
                        own4=own4, other4=(lab_crop > 0) & ~own4,
                        cen=(oy.mean() / UP, ox.mean() / UP)))
    for i in range(1, n):
        add([i], *(int(v) for v in st[i]))
    near = _near_pairs(lab, st)
    if br.any() or near:
        groups, blab, near_b = _groups(lab, br, near)
        for g in groups:
            x4, y4 = min(st[i, 0] for i in g), min(st[i, 1] for i in g)
            w4 = max(st[i, 0] + st[i, 2] for i in g) - x4
            h4 = max(st[i, 1] + st[i, 3] for i in g) - y4
            if max(w4, h4) > MAX_SIDE * UP:
                continue
            sl = np.s_[y4:y4 + h4, x4:x4 + w4]
            ids = np.unique(near_b[sl][np.isin(lab[sl], g)])   # the bridges of this group
            add(g, int(x4), int(y4), int(w4), int(h4), int(sum(st[i, 4] for i in g)), ids[ids > 0])
    return out

# ----------------------------------------------------------------------------- 2. ink images
def ink_image(c):
    """Contrast-normalised ink of a component at 4x, cropped: (image, centroid y, x, crop offset y, x).
    Pixels nearer to a neighbouring shape, or farther than 2.5 source px from this one, are blanked."""
    big = cv2.resize(c["gray"], None, fx=UP, fy=UP, interpolation=cv2.INTER_CUBIC).astype(np.float32)
    t = cv2.resize(c["tmap"].astype(np.float32), (big.shape[1], big.shape[0]), interpolation=cv2.INTER_LINEAR)
    v = np.clip((255 - big) / (2 * (255 - t)), 0, 1.2)        # 255 - ink = 2 (255 - t), as binarize4
    own, other = c["own4"], c["other4"]
    dn = cv2.distanceTransform((~own).astype(np.uint8), cv2.DIST_L2, 3)
    if other.any():
        v[cv2.distanceTransform((~other).astype(np.uint8), cv2.DIST_L2, 3) < dn] = 0
    v[dn > 2.5 * UP] = 0
    ys, xs = np.nonzero(v > 0.05)
    oy, ox = int(ys.min()), int(xs.min())
    big = np.ascontiguousarray(v[oy:ys.max() + 1, ox:xs.max() + 1])
    wt = float(big.sum())
    cy = float((big.sum(1) * np.arange(big.shape[0])).sum() / wt)
    cx = float((big.sum(0) * np.arange(big.shape[1])).sum() / wt)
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
        self.tb = None       # the template bitmap, in the last pass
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

    def matches(self, img, h, w, limit=CANDIDATES, size=2):
        """[(score, cluster, shape in its frame, top-left)] of the clusters the shape passes, the most
        alike first."""
        cs = [c for dh in range(-size, size + 1) for dw in range(-size, size + 1)
              for c in self.by.get((h + dh, w + dw), ())]
        if not cs:
            return []
        sig = _signature(*img[:3])
        d = ((np.array([c.sig for c in cs]) - sig) ** 2).sum(1)
        out, tau = [], _tau(h, w)
        for k in np.argsort(d)[:limit]:
            if d[k] > SIG_MAX:                                # too different to pass the exact test
                break
            score, S, pos = cs[k].fit(img)
            if score <= tau:
                out.append((score, cs[k], S, pos))
            if score <= GOOD * tau:                           # clearly the same shape: stop looking
                break
        return sorted(out, key=lambda m: m[0])

    def best(self, img, h, w, limit=CANDIDATES, size=2):
        m = self.matches(img, h, w, limit, size)
        return m[0] if m else None

def _usable(page, png):
    """Components of a page that clustering takes: [(index in page_components order, component)]."""
    return list(enumerate(page_components((page, png))))

def _state(k):
    return k.mean.astype(np.float16), k.cy, k.cx, k.h, k.w, k.n

def _from_state(st):
    mean, cy, cx, h, w, n = st
    k = _Cluster.__new__(_Cluster)
    k.H, k.W = mean.shape
    k.cy, k.cx, k.h, k.w, k.n, k.tb = cy, cx, h, w, n, None
    k.sum = mean.astype(np.float32) * n
    k.update()
    return k

def greedy_task(pages):
    """Worker, round 0: greedy clustering of a chunk of pages against running means.
    Returns the states of all its clusters (single shapes too: they may pair up across chunks)."""
    index, clusters, singles = _Index(), [], 0
    for page, png in pages:
        for _, c in _usable(page, png):
            singles += len(c["labels"]) == 1
            img = ink_image(c)
            b = index.best(img, c["h"], c["w"])
            if b and b[0] <= _tau(c["h"], c["w"]):
                k = b[1]; k.sum += b[2]; k.n += 1; k.update()
            else:
                k = _Cluster(img, c["h"], c["w"]); clusters.append(k); index.add(k)
    return [_state(k) for k in clusters], singles

def _merge(states):
    """Main process: the clusters of all chunks merged greedily, the largest first (their means are the
    cleanest), by the same test applied to the means. A cluster of several shapes is compared with every
    cluster of about its size, not only the most similar few by signature: two means of the same letter
    left apart here split that letter's shapes for good."""
    index, clusters = _Index(), []
    for st in sorted(states, key=lambda st: -st[5]):
        img = (st[0].astype(np.float32), st[1], st[2])
        b = index.best(img, st[3], st[4], *((None, 3) if st[5] >= 2 else ()))
        if b and b[0] <= _tau(st[3], st[4]):
            b[1].sum += b[2] * st[5]; b[1].n += st[5]; b[1].update()
        else:
            k = _from_state(st); clusters.append(k); index.add(k)
    return clusters

_CACHE = {}
def assign_task(job):
    """Worker: every usable shape of a chunk of pages goes to the best cluster mean it matches.
    In the last pass the clusters carry their template bitmaps and every shape is also checked against
    what its template would draw (drawn_alike). Returns per-cluster sums of the placed shapes, counts,
    and [(page, index, cluster, y, x, pieces)] with the cluster frame's
    top-left on the 4x page."""
    pages, path = job
    if _CACHE.get("path") != path:
        import pickle
        with open(path, "rb") as f:
            states, bitmaps = pickle.load(f)
        index = _Index()
        for n, st in enumerate(states):
            k = _from_state(st)
            k.id, k.tb = n, bitmaps[n] if bitmaps else None
            index.add(k)
        _CACHE.clear(); _CACHE.update(path=path, index=index)
    index = _CACHE["index"]
    sums, counts, members = {}, {}, []
    for page, png in pages:
        taken = set()                    # pieces already drawn as part of a composite
        for i, c in sorted(_usable(page, png), key=lambda ic: -len(ic[1]["labels"])):
            if taken.intersection(c["labels"]):
                continue
            img = ink_image(c)
            b = next((m for m in index.matches(img, c["h"], c["w"])
                      if m[1].tb is None or drawn_alike(m[2], m[1].tb)), None)
            if b is None:
                continue
            k, S, (fy, fx) = b[1], b[2], b[3]
            taken.update(c["labels"])
            if k.id in sums:
                sums[k.id] += S
            else:
                sums[k.id] = S.copy()
            counts[k.id] = counts.get(k.id, 0) + 1
            members.append((page, i, k.id, c["org"][0] * UP + img[3] - fy, c["org"][1] * UP + img[4] - fx,
                            len(c["labels"])))
    return sums, counts, members

# ----------------------------------------------------------------------------- 4. templates
def template_bitmap(mean):
    """Worker: the 4x bitmap of a cluster mean, thresholded as binarize4 does, with the faint joins of
    its pieces (bridges) drawn: a light a whose bowl and stem are joined only faintly is drawn whole."""
    v8 = np.clip(mean * 200, 0, 240).astype(np.uint8)
    tpl = ink_mask(v8, mean >= 0.5)
    tpl |= bridges(tpl, v8)
    k, lb, st, _ = cv2.connectedComponentsWithStats(tpl.astype(np.uint8), connectivity=8)
    return np.isin(lb, [i for i in range(1, k) if st[i, 4] >= 0.02 * tpl.sum()])

def drawn_alike(S, tb):
    """Whether template bitmap tb draws shape S (its ink image in the cluster frame) as tracing draws S:
    no blob of ink of 1 source px or more added where S is paper, or left out where S is ink, beyond
    VERIFY_R. The shape test compares a shape with the cluster's mean, and a mean of related shapes can
    pass for each of them while thresholding to something none of them is (light o, u and n at a
    small size gave a closed n); this compares what is actually drawn. Faint ink (bridges) may be added."""
    v8 = np.clip(S * 200, 0, 240).astype(np.uint8)
    A = ink_mask(v8, S >= 0.5)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * VERIFY_R + 1,) * 2)
    add = tb & ~cv2.dilate(A.astype(np.uint8), k).astype(bool) & (v8 < BRIDGE)
    miss = A & ~cv2.dilate(tb.astype(np.uint8), k).astype(bool)
    if add.sum() + miss.sum() > VERIFY_TOTAL * A.sum():      # many small differences: a short bar, a lost tip
        return False
    for m in (add, miss):
        if m.sum() >= VERIFY_AREA:
            st = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)[2]
            if st[1:, 4].max() >= VERIFY_AREA:
                return False
    return True

def template_task(job):
    """Worker: traces a template bitmap once. Returns (pdf path, frame) or None."""
    tpl, dpi, pdf_path = job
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
    states, total = [], 0
    n = max(1, min(jobs, len(pages)))     # every n-th page per chunk: dense pages (a table of contents)
    for res, singles in ex.map(greedy_task, [pages[k::n] for k in range(n)]):   # spread over the workers
        states += res; total += singles
    clusters = _merge(states)
    for p in range(PASSES):              # re-assign to the merged means; the last pass also verifies
        clusters = [k for k in clusters if k.n >= 2]
        if p:                            # means that drew together in the previous pass
            clusters = _merge([_state(k) for k in clusters])
        bitmaps = None
        if p == PASSES - 1:              # the last pass checks what the templates will draw
            bitmaps = list(ex.map(template_bitmap, [k.mean for k in clusters]))
        path = os.path.join(tmp, f"clusters{p}.pkl")
        with open(path, "wb") as f:
            pickle.dump(([_state(k) for k in clusters], bitmaps), f)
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
    tjobs = [(bitmaps[i], dpi, os.path.join(tmp, f"tpl{n:06d}.pdf")) for n, i in enumerate(keep)]
    templates, number = [], {}
    for i, r in zip(keep, ex.map(template_task, tjobs)):
        if r is not None:
            number[i] = len(templates); templates.append(r)
    placements, erase, used = [[] for _ in vec_pngs], [[] for _ in vec_pngs], 0
    for page, idx, cid, fy, fx, pieces in members:
        if cid in number:
            placements[page].append((number[cid], fy, fx)); erase[page].append(idx); used += pieces
    log(f"    glyph reuse: {total} glyph-sized shapes, {used} drawn from {len(templates)} shared templates "
        f"({100 * used / max(1, total):.0f}%), {total - used} traced individually")
    return erase, placements, templates

def add_glyph_layers(pdf, placements, templates, dpi):
    """One Form XObject per template (no colour: it inherits the layer's fill colour), and per page
    a layer of references, marked so apply_mode recolours it. Everything is in potrace's units (UNITS per
    px at 4x): the layer sets that scale once, and each glyph is placed by a whole-unit move from the one
    before, in reading order (a few digits per glyph instead of a full matrix; nothing is rounded)."""
    forms, u = [], 72.0 / (dpi * UP * UNITS)                        # one unit in points
    for path, (FH, FW) in templates:
        with pikepdf.open(path) as src:
            data = src.pages[0].obj.Contents.read_bytes()
        data = data.partition(b" cm\n")[2]                     # potrace's scale to points (rounded)
        data = re.sub(rb"(?m)^(?:[\d.]+ [\d.]+ [\d.]+ rg|[\d.]+ g)$\n?", b"", data)
        forms.append(pdf.make_stream(data, Subtype=pikepdf.Name.Form, BBox=[0, 0, UNITS * UP * FW, UNITS * UP * FH]))
    for page, refs in zip(pdf.pages, placements):
        if not refs:
            continue
        page_h = round(float(page.mediabox[3]) * dpi * UP / 72.0)      # page height, 4x px
        xobj, lines, px, py = pikepdf.Dictionary(), [b"0 g", b"%.9f 0 0 %.9f 0 0 cm" % (u, u)], 0, 0
        pos = sorted((UNITS * (page_h - fy - templates[t][1][0]), UNITS * fx, t) for t, fy, fx in refs)
        for y, x, t in sorted(pos, key=lambda p: (-p[0] // (5 * UP * UNITS), p[1])):   # by line (5 source px), then x
            name = f"/T{t}"
            xobj[name] = forms[t]
            lines.append(b"1 0 0 1 %d %d cm %s Do" % (x - px, y - py, name.encode()))
            px, py = x, y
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
    masks = [(comps[i]["org"][0] * UP, comps[i]["org"][1] * UP, comps[i]["own4"]) for i in erase]
    return trace_page(np.asarray(Image.open(png)), dpi, "000000", pdf_path, masks, bw=page_bw4(png)[0])
