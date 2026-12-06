#!/usr/bin/env python3
"""
Generates a SYNTHETIC "phone scan" PDF for testing (no copyrighted material):
original text set in Liberation/DejaVu fonts, numbered chapter/section headings,
a line-art figure and a "photo" (noise texture), then scan defects are simulated: gray paper, gutter shadow,
uneven light, blur, noise, a dark page-edge line, JPEG compression.

usage: python tests/make_synthetic_scan.py out.pdf [--pages 4]
"""
import argparse, glob, io, random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

TEXT = (
    "The quick inspection of a circuit begins with power and ground. Measure the supply "
    "rails first, then follow the signal from input to output. A resistor of 4.7 kOhm "
    "limits the current to about 1 mA, which is comfortable for a small LED. When the "
    "output looks wrong, compare it with the expected waveform at 1 kHz and 10 kHz. "
    "Keep notes of every measurement, because a careful log saves an afternoon of "
    "guessing later. Capacitors of 100 nF placed close to each chip keep the supply "
    "quiet; without them, fast edges ring and logic levels become ambiguous."
)

def find_font(names):
    for n in names:
        hits = glob.glob(f"/usr/share/fonts/**/{n}", recursive=True) + \
               glob.glob(f"/Library/Fonts/{n}") + glob.glob(f"/System/Library/Fonts/**/{n}", recursive=True) + \
               glob.glob(f"C:/Windows/Fonts/{n}")
        if hits:
            return hits[0]
    return None

SERIF = find_font(["LiberationSerif-Regular.ttf", "DejaVuSerif.ttf", "Times New Roman.ttf", "times.ttf"])
SANS = find_font(["LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf"])

def font(path, size):
    return ImageFont.truetype(path, size) if path else ImageFont.load_default()

def wrap(draw, text, f, width):
    lines, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if draw.textlength(t, font=f) <= width:
            cur = t
        else:
            lines.append(cur); cur = w
    if cur:
        lines.append(cur)
    return lines

CHAPTER = 7
SECTIONS = ["Measuring things", "Power supplies", "Signal paths", "Noise and grounding",
            "Logic levels", "Test equipment"]

def make_page(num, idx, W=1700, H=2500, seed=0):
    """One page of a synthetic chapter: running head, chapter title (first page only),
    a numbered section heading, a numbered subsection on every other page, body text,
    a short numbered list item, a line drawing and a "photo"."""
    rnd = random.Random(seed)
    im = Image.new("L", (W, H), 255); d = ImageDraw.Draw(im)
    body, small = font(SERIF, 34), font(SERIF, 26)
    mx, y = 150, 120
    left = num % 2 == 0
    # running heads must NOT become bookmarks: page number + chapter name on even pages,
    # current section (same text as its heading below) + page number on odd pages
    d.text((mx if left else W - mx - 60, y), str(num), font=font(SANS, 30), fill=0)
    if left:
        d.text((mx + 140, y), "Synthetic Chapter", font=font(SANS, 30), fill=0)
    else:
        d.text((W - mx - 560, y), f"{CHAPTER}.{idx + 1}  {SECTIONS[idx % len(SECTIONS)]}",
               font=font(SANS, 30), fill=0)
    y += 90
    if idx == 0:
        d.text((mx, y), f"{CHAPTER}  Synthetic Measurements", font=font(SANS, 64), fill=0); y += 130
    d.text((mx, y), f"{CHAPTER}.{idx + 1}  {SECTIONS[idx % len(SECTIONS)]}", font=font(SANS, 44), fill=0)
    y += 80
    for p in range(3):
        if p == 1 and idx % 2 == 1:
            y += 10
            d.text((mx, y), f"{CHAPTER}.{idx + 1}.1  Practical notes", font=font(SANS, 36), fill=0); y += 66
        for line in wrap(d, TEXT, body, W - 2 * mx):
            d.text((mx, y), line, font=body, fill=rnd.choice([0, 20, 60]))  # uneven ink
            y += 46
        y += 30
        if p == 0:  # numbered list item at body size: must NOT become a bookmark
            d.text((mx + 40, y), "1. Check the supply first.", font=body, fill=0); y += 76
            x0, y0 = mx + 300, y + 20                                       # line-art figure
            d.rectangle([x0, y0, x0 + 600, y0 + 260], outline=0, width=4)
            for k in range(6):
                d.line([x0 + 50 + 90 * k, y0 + 40, x0 + 50 + 90 * k, y0 + 220], fill=0, width=3)
            d.text((mx, y0 + 280), "Figure 1  A simple line drawing.", font=small, fill=0)
            y = y0 + 340
        if p == 1:  # "photo": smooth noise texture with mid tones
            ph = (np.random.default_rng(seed).random((240, 420)) * 255).astype(np.uint8)
            ph = Image.fromarray(ph).resize((420, 240)).filter(ImageFilter.GaussianBlur(4))
            im.paste(ph, (W - mx - 420, y)); y += 280
    assert y < H - 60, f"synthetic page overflows ({y} px)"
    return im

def simulate_scan(page, seed=0, gutter_left=True):
    rng = np.random.default_rng(seed)
    a = np.asarray(page, np.float32) / 255
    H, W = a.shape
    xx = np.linspace(0, 1, W)[None, :]; yy = np.linspace(0, 1, H)[:, None]
    paper = 0.80 + 0.08 * (1 - (yy - 0.5) ** 2)                           # gray, uneven light
    g = xx if gutter_left else 1 - xx
    shadow = 1 - 0.45 * np.exp(-g / 0.05)                                  # gutter shadow
    img = a * paper * shadow + (1 - a) * 0.12
    img = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2))
    arr = np.asarray(img, np.float32) + rng.normal(0, 4, (H, W))
    edge = W - 25 if gutter_left else 25                                   # page-edge line on the outer side
    arr[:, edge - 2:edge + 2] = 60
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--pages", type=int, default=4); ap.add_argument("--first", type=int, default=10)
    a = ap.parse_args()
    pages = []
    for i in range(a.pages):
        num = a.first + i
        sc = simulate_scan(make_page(num, i, seed=i), seed=i, gutter_left=(num % 2 == 1))
        buf = io.BytesIO(); sc.save(buf, "JPEG", quality=85); buf.seek(0)
        pages.append(Image.open(buf).convert("L"))
    pages[0].save(a.out, "PDF", save_all=True, append_images=pages[1:], resolution=200)
    print("wrote", a.out)

if __name__ == "__main__":
    main()
