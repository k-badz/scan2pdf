#!/usr/bin/env python3
"""
Every letter and digit, drawn the way --vector --glyph-reuse draws it, compared with the truth.

Synthetic pages hold a-z, A-Z and 0-9 in a serif, an italic and a sans font, at two sizes, in rows from
dark to very light print. Light rows sit between dark ones, as light figure labels do on a real page
(the local ink level then comes from the dark text). The ground truth is the same text rendered at 8x.

What is checked, for every character on every row:
  * the final drawing (shared templates placed where they are used, plus the shapes traced on their
    own: the "unclassified" ones, which no template took) has no more pieces than the true glyph:
    no hairline of light print may fall apart (the bowl of a, the ends of s, the middle of g);
  * no ink missing or added beyond a fraction of a source pixel (wrong letter, lost stroke, bold);
  * no template is shared by two different characters (except designs that are the same: l/I/1, O/0);
  * repeated characters really share templates: few templates per character, font and size.
Run:  python tests/test_glyph_shapes.py      (or: python -m pytest tests)
Needs potrace; skipped without it.
"""
import collections, os, random, shutil, sys, tempfile
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import glyph_reuse as G                      # noqa: E402
import bookscan_pdf as B                     # noqa: E402

CHARS = "abcdefghijklmnopqrstuvwxyz" "ABCDEFGHIJKLMNOPQRSTUVWXYZ" "0123456789"
SAME = [set("lI1|"), set("O0o"), set("pP")]  # the same design in some fonts (p/P at 24 px: within 1/2 px)
FONTS = ["/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
         "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf",
         "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"]
INKS = [30, 150, 60, 170, 90, 130, 40, 165]  # light rows (figure labels) between dark ones
SIZES = (30, 24)
PAPER = 252
WORN = 2           # 8x px (1/4 source px) thinner per side
UP = G.UP
LOST = 32           # ink (4x px) glyph reuse may lose against tracing: 2 source px², e.g. the tips of a bar

def synthetic_page(font, path, rng):
    """All characters at both sizes as dense lines of text, one ink level per line. Returns (4x ground
    truth, cells: (y0, x0, y1, x1, character, size, ink))."""
    rows = [(px, ink) for px in SIZES for ink in INKS]
    cw, ch_ = [int(px * 1.2) for px, _ in rows], [int(px * 1.4) for px, _ in rows]
    H, W = sum(ch_) + 2 * max(ch_), max(cw) * (len(CHARS) + 2)
    hi = Image.new("L", (W * 8, H * 8), 0)
    d = ImageDraw.Draw(hi)
    ink = np.full((H, W), PAPER, np.float32)
    cells, y = [], max(ch_)
    for (px, level), w, h in zip(rows, cw, ch_):
        f = ImageFont.truetype(font, px * 8)
        for c, ch in enumerate(CHARS):
            x = (c + 1) * w
            d.text((x * 8 + rng.randint(0, 7), y * 8 + rng.randint(0, 7) - px * 2), ch, font=f, fill=255)
            ink[y:y + h, x:x + w] = level
            cells.append((y, x, y + h, x + w, ch, px, level))
        y += h
    cov_hi = np.asarray(hi, np.float32) / 255
    y = max(ch_)
    for (px, level), h in zip(rows, ch_):          # light print is also worn: thinner strokes, so its
        if level >= 130:                            # hairlines fade far more than its stems
            band = cov_hi[y * 8:(y + h) * 8]
            band[:] = cv2.erode(band, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * WORN + 1,) * 2))
        y += h
    truth = cv2.resize(cov_hi, (W * UP, H * UP), interpolation=cv2.INTER_AREA) >= 0.5
    cov = cv2.GaussianBlur(cv2.resize(cov_hi, (W, H), interpolation=cv2.INTER_AREA), (0, 0), rng.uniform(0.7, 0.9))
    page = PAPER - (PAPER - ink) * np.clip(cov * rng.uniform(0.95, 1.1), 0, 1)
    page += np.random.default_rng(rng.randint(0, 999)).normal(0, 3, page.shape)
    Image.fromarray(np.clip(page, 0, 255).astype(np.uint8)).save(path)
    return truth, cells

class Serial:
    @staticmethod
    def map(fn, *its, **kw):
        return map(fn, *its)

def drawing(png, erase, placements, bitmaps):
    """What the PDF shows at 4x: the templates where they are placed, plus the rest of the page traced."""
    bw = G.page_bw4(png)[0].copy()
    comps = G.page_components((0, png))
    for i in erase:
        y, x = comps[i]["org"][0] * UP, comps[i]["org"][1] * UP
        m = comps[i]["own4"]
        bw[y:y + m.shape[0], x:x + m.shape[1]][m] = False
    out = bw
    for t, fy, fx in placements:
        tb = bitmaps[t]
        y0, x0 = max(0, -fy), max(0, -fx)
        y1, x1 = min(tb.shape[0], out.shape[0] - fy), min(tb.shape[1], out.shape[1] - fx)
        out[fy + y0:fy + y1, fx + x0:fx + x1] |= tb[y0:y1, x0:x1]
    return out

def pieces(m, least=16):
    """Pieces of 1 source px or more (16 px at 4x): a speck at a serif tip is not a broken letter."""
    st = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)[2]
    return int((st[1:, 4] >= least).sum())

def glyphs(truth, cells):
    """Each character's own ground truth: [(cell, bounding box at 4x, its truth, region around it)]."""
    n, lab, st, cen = cv2.connectedComponentsWithStats(truth.astype(np.uint8), connectivity=8)
    owner = {}
    for i in range(1, n):
        x, y = cen[i] / UP
        owner[i] = next((k for k, (y0, x0, y1, x1, *_) in enumerate(cells) if y0 <= y < y1 and x0 <= x < x1), None)
    by = collections.defaultdict(list)
    for i, k in owner.items():
        if k is not None:
            by[k].append(i)
    out, R = [], 5
    for k, ids in by.items():
        x0 = max(0, min(st[i, 0] for i in ids) - R); y0 = max(0, min(st[i, 1] for i in ids) - R)
        x1 = max(st[i, 0] + st[i, 2] for i in ids) + R; y1 = max(st[i, 1] + st[i, 3] for i in ids) + R
        T = np.isin(lab[y0:y1, x0:x1], ids)
        region = cv2.dilate(T.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * R + 1,) * 2)) > 0
        out.append((cells[k], (y0, x0, y1, x1), T, region))
    return out

def far(a, b, d=2.5):
    """Pixels of a farther than d (4x px) from b."""
    return a & (cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, 3) > d)

def evaluate(tmp, fonts, rng):
    """Runs glyph reuse on one page per font. Per character instance returns a dict: font, ch, px, ink,
    pieces of the truth, of plain tracing (binarize4) and of the drawing with glyph reuse, ink missing
    against the truth, difference against plain tracing, and the templates placed on it (whole: one
    template draws all of it)."""
    pngs, truths, cellss = [], [], []
    for n, font in enumerate(fonts):
        pngs.append(os.path.join(tmp, f"page{n}.png"))
        t, c = synthetic_page(font, pngs[-1], rng)
        truths.append(t); cellss.append(c)
    orig = G.template_task
    made = []
    def keep(job):
        r = orig(job)
        if r is not None:
            made.append(job[0])
        return r
    G.template_task = keep
    try:
        erase, placements, templates = G.run(Serial, pngs, 220, tmp, log=lambda *a: None)
    finally:
        G.template_task = orig
    bitmaps = made                                   # numbered like the templates
    assert len(bitmaps) == len(templates)
    res = []
    for n, png in enumerate(pngs):
        plain = G.page_bw4(png)[0]
        out = drawing(png, erase[n], placements[n], bitmaps)
        gl = glyphs(truths[n], cellss[n])
        gid = np.full(plain.shape, -1, np.int32)
        for k, (_, (y0, x0, y1, x1), _, _) in enumerate(gl):
            gid[y0:y1, x0:x1] = k                  # the whole box: the centre of an o is not ink
        layer = np.zeros_like(plain)                 # what the templates draw
        for t, fy, fx in placements[n]:
            tb = bitmaps[t]
            layer[fy:fy + tb.shape[0], fx:fx + tb.shape[1]] |= tb[:layer.shape[0] - fy, :layer.shape[1] - fx]
        placed = collections.defaultdict(list)
        for t, fy, fx in placements[n]:
            ys, xs = np.nonzero(bitmaps[t])
            y, x = int(fy + ys.mean()), int(fx + xs.mean())
            if 0 <= y < gid.shape[0] and 0 <= x < gid.shape[1] and gid[y, x] >= 0:
                placed[gid[y, x]].append(t)
        for k, ((*_, ch, px, ink), (y0, x0, y1, x1), T, region) in enumerate(gl):
            P, D = plain[y0:y1, x0:x1] & region, out[y0:y1, x0:x1] & region
            cover = (layer[y0:y1, x0:x1] & D).sum() / max(1, D.sum())
            res.append(dict(font=os.path.basename(fonts[n])[:-4], ch=ch, px=px, ink=ink,
                            truth=pieces(T), plain=pieces(P), drawn=pieces(D),
                            missing=far(T, D).sum() / T.sum(), plain_missing=far(T, P).sum() / T.sum(), area=T.sum(),
                            changed=(far(D, P).sum() + far(P, D).sum()) / max(1, P.sum()),
                            templates=placed[k], whole=len(placed[k]) == 1 and cover >= 0.9))
    return res

def check(res):
    def where(r):
        return f"{r['font']} {r['ch']} {r['px']}px ink {r['ink']}"
    def listed(rs, extra=lambda r: ""):
        return ", ".join(where(r) + extra(r) for r in rs[:30])
    fails = []
    dark = [r for r in res if r["ink"] < 130]
    light = [r for r in res if r["ink"] >= 130]
    # tracing itself (what is drawn of shapes no template takes)
    for rows, limit, name in ((dark, 0.01, "dark"), (light, 0.20, "light, worn")):
        broken = [r for r in rows if r["plain"] > r["truth"]]
        if len(broken) > limit * len(rows):
            fails.append(f"{len(broken)} of {len(rows)} {name} glyphs traced in more pieces than printed: "
                         + listed(broken))
        lost = [r for r in rows if r["plain_missing"] > 0.06]
        if len(lost) > limit / 2 * len(rows):
            fails.append(f"{len(lost)} of {len(rows)} {name} glyphs traced without part of their ink: "
                         + listed(lost, lambda r: f" (-{100 * r['plain_missing']:.0f}%)"))
    # glyph reuse must never draw a glyph worse than tracing it
    worse = [r for r in res if r["drawn"] > max(r["plain"], r["truth"])]
    if worse:
        fails.append(f"{len(worse)} glyphs drawn in more pieces with glyph reuse than without: " + listed(worse))
    broken = sum(r["plain"] > r["truth"] for r in light)        # templates join what tracing leaves in
    repaired = broken - sum(r["drawn"] > r["truth"] for r in light)   # pieces (bridges)
    if repaired < 0.1 * broken:
        fails.append(f"glyph reuse draws only {repaired} of the {broken} light glyphs that tracing breaks whole")
    glued = [r for r in res if r["drawn"] < min(r["plain"], r["truth"])]
    if glued:
        fails.append(f"{len(glued)} glyphs whose pieces glyph reuse glued together: " + listed(glued))
    lost = [r for r in res if (r["missing"] - r["plain_missing"]) * r["area"] > LOST]
    if lost:
        fails.append(f"{len(lost)} glyphs lose ink with glyph reuse: " + listed(
            lost, lambda r: f" (-{100 * r['missing']:.0f}% against -{100 * r['plain_missing']:.0f}%)"))
    changed = [r for r in res if r["changed"] > 0.10]
    if changed:
        fails.append(f"{len(changed)} glyphs drawn differently than tracing draws them: " + listed(
            changed, lambda r: f" ({100 * r['changed']:.0f}%)"))
    # templates: one character each (within one size: s at one size is S at another), few per character.
    # Only glyphs that tracing draws faithfully: worn E that lost its bottom bar is F for any method.
    members = collections.defaultdict(list)
    for r in res:
        if r["whole"] and r["plain"] <= r["truth"] and r["plain_missing"] < 0.03:
            members[(r["templates"][0], r["px"])].append(r["ch"])
    for (t, px), chars in members.items():
        if len(set(chars)) > 1 and not any(set(chars) <= s for s in SAME):
            fails.append(f"template {t} draws different characters at {px}px: {collections.Counter(chars)}")
    per = collections.defaultdict(set)
    for r in res:
        if r["whole"]:
            per[(r["font"], r["ch"], r["px"])].add(r["templates"][0])
    many = {k: len(v) for k, v in per.items() if len(v) > 3}
    if many:
        fails.append(f"characters split over more than 3 templates across {len(INKS)} ink levels: {many}")
    for rows, limit, name in ((dark, 0.9, "dark"), (light, 0.5, "light, worn")):
        whole = sum(r["whole"] for r in rows) / len(rows)
        if whole < limit:
            fails.append(f"only {100 * whole:.0f}% of the {name} glyphs drawn whole from one template")
    return fails, sum(r["whole"] for r in res) / len(res)

def test_glyph_shapes():
    if not shutil.which("potrace"):
        print("potrace not found: skipped"); return
    fonts = [f for f in FONTS if os.path.exists(f)] or [B._find_font()]
    tmp = tempfile.mkdtemp(prefix="glyph_shapes_")
    try:
        res = evaluate(tmp, fonts, random.Random(3))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    fails, whole = check(res)
    assert not fails, "\n".join(fails)
    print("OK", f"{len(res)} glyphs, {100 * whole:.0f}% drawn whole from one template")

if __name__ == "__main__":
    test_glyph_shapes()
