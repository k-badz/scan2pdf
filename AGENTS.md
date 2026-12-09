# AGENTS.md

Notes for coding agents and contributors. User documentation is in [README.md](README.md).

The owner scans their **own** paper copy of a thick textbook (~1150 pages, no legal e-book exists) with the vFlat app (flattens curved pages, exports grayscale PDF at ~215–226 dpi) and turns it into PDFs to read on a phone. The scan pipeline is one script, `bookscan_pdf.py`. A second script, `recolor_pdf.py`, gives existing vector PDFs (e.g. a companion book the owner has as an e-book) the same colour modes; it imports `MODES` and `ALL_MODES` from `bookscan_pdf.py`.

## Copyright: hard rules

- **Never** add scans, PDFs, screenshots or text from the real book to the repo: not in tests, README, issues or examples. Don't name the book either. The same applies to the owner's e-books.
- Test data is **synthetic only** (`tests/make_synthetic_scan.py` generates its own text and drawings).
- `.gitignore` excludes `*.pdf`, `*.png`, `*.jpg` etc. on purpose. Don't change that unless the owner asks. If the README ever needs an image, generate it synthetically and add an exception (`!docs/example.png`).
- Before committing, check `git status` and `git ls-files` for unexpected binary files.

## What the owner wants (don't regress)

- **Soft text:** letter edges stay anti-aliased. No hard thresholding or sharpening in raster mode.
- **No JPEG:** pages are stored lossless (Flate). JPEG left visible artifacts around letters.
- **No harsh white:** sepia, gray and night modes; the owner reads in night and sepia.
- **Consistency:** same page size and text scale on every page, headers at the same height.
- **OCR selection hits the letters.**
- Optional **vector text** (`--vector`) that is sharp at any zoom.

## Pipeline

```
inputs (app PDFs / images)
  │  list_inputs() + load_page(): one page at a time; from a PDF the LARGEST image
  │  of the page, DPI = image size / MediaBox size, per axis
  ▼
[process pool, --jobs] _clean_task: resample to the print scale, clean_page() → cropped PNG
  ▼
print_scale()      one horizontal and one vertical DPI (medians of page_dpi(), headers only)
  ▼
  │                or the values from --canvas / an existing --layout file
  ▼
[process pool] _page_task, per page:
  │  place_page()  even pages left, odd right, margins 90/70 px
  │                (crop larger than a fixed canvas: scaled down, with a warning)
  │  OCR           tesseract hocr, hocr_char_boxes=1, OMP_THREAD_LIMIT=1
  │  [--vector]    photo_mask(): photos → raster, rest → trace_page() (potrace, black)
  ▼
build_pdf()        reportlab: page image (Flate) + invisible text (render mode 3) per glyph
  ▼
master (pikepdf)   add_vector_overlays() (forms marked /BookscanInk),
  │                find_headings() + add_navigation() → bookmarks and /PageLabels
  ▼
[process pool] apply_mode() per mode: /DeviceGray → /Indexed palette (paper↔ink),
               image data unchanged; traced outlines get the text colour
```

Worker functions (`_clean_task`, `_page_task`, `_mode_task`) must stay top-level: Windows and macOS start workers with `spawn`.

## Design decisions and rejected approaches

Rejected approaches were tried and compared with the owner. Don't go back to them without an explicit request.

### Cleaning (`clean_page`)

- **Background:** downscale ×1/8, morphological close 9×9 (removes text), median 21, light blur, upscale, then `image / background`. This follows the gutter shadow.
  - *Rejected:* large max filter + strong blur. Left the gutter shadow, because it took paper brightness from outside the shadow.
  - *Rejected:* off-page mask (paint out where background < 0.6 × median). It erased text deep in the gutter shadow.
- **Tone curve:** fixed ink level `ink = 0.15` (the same on every page, for consistency), linear stretch to 0.90 with gamma 1.15 and a smoothstep knee 0.92–0.985 that only fades values close to paper.
  - *Rejected:* gamma 1.3–1.8 and aggressive levels: jagged letters, amplified print unevenness.
  - *Rejected:* per-page percentile ink level: pages looked inconsistent.
- **Even-out of faded print:** darkness map `D` (dilate 15×15 at 1/8 scale, blur σ = 10), then a proportional gain `clip(0.70 / D, 1.0, 1.4)` times darkness. It is smooth, so anti-aliasing survives.
  - *Rejected:* `erode` and subtracting the local ink level: hard edges (the owner's main complaint).
  - A stronger gain (0.8 / 1.6) made letters look bold.
- **Specks at the paper's edge:** a small component (≤ 3000 px) inside the 40 px strip with no other ink within 200 px (~1 in) is erased too. Dirt 3 px from the image border, not touching it, survived (a), and on a nearly empty page of a 188-page real scan it set the crop: canvas height 2425 instead of 2300 px for every page. Page numbers sit further in from the paper's edge.
- **Blank pages** crop to 1 px (`_bbox`). Before, a page with nothing to crop returned the whole image: two blank pages of a real scan (cover verso, before a chapter) set the canvas to 1981×2617 px where every page with content fits 1708×2319, so every page was ~15% too large and its text that much smaller on a phone.
- **Edges:** (a) dark blobs touching the image border are erased **only inside a 40 px strip** (otherwise text near the edge disappeared); (b) `_remove_edge_lines` removes long thin components near the left/right edge after a vertical close (41×5); (c) a second pass on the crop **with 90 px white padding**. Without the padding, `_bbox`'s border mask cut off edge letters, and the near-edge rules caught page numbers.
- **One print scale per run:** vFlat stores every page as A4 with an image of its own size (two facing pages of the owner's scan: 1871×2564 and 1800×2443 px), so the dpi differs from page to page (215–226) and between the axes. Every page is resampled to the run's median horizontal and vertical DPI (`print_scale`, applied in `_clean_task` before cleaning: resampling a cleaned page put near-white values around letters and made raster pages 14% larger); before, the text of every other page was 4–5% smaller, and `--glyph-reuse` needed separate templates for left and right pages. The layout file stores both (`dpi`, `dpi_y`). A page resampled by more than 8% gets a warning (a different crop in the app?).

### PDF and OCR

- **Lossless:** PNG/Flate. With a white background, files were even smaller than JPEG q85. `embed_pngs` puts the PNG data of each page image into the PDF as it is (PNG row filters = `/Predictor 15`); reportlab re-encodes images as plain Flate, about 20% larger for photos. With `--vector`, a page without photos gets a 1×1 paper image stretched over the page (the palette still paints the background).
- **Small PDF structure:** the final files are written with object streams; `apply_mode` shares one palette object between all pages.
- **Per-glyph text layer:** tesseract's own PDF selected crookedly (equal letter widths per word, jumping sizes). Here each glyph gets `Tz` (horizontal scale) and `Tm` fitted to its box. Glyph boxes are used only when monotonic and of reasonable width (0.6–1.6× proportional); otherwise glyphs are spread by font advance within the word. Size comes from the line's `x_size` (clamped to 0.5–1.3× the median line height), the baseline from hOCR `baseline`. Gaps are filled with spaces so copying gives normal text.
- **Font of the invisible layer:** DejaVu Sans, Arial or another TTF. reportlab can't embed OTF/CFF fonts (e.g. TeX Gyre). `_hollow_font` (fontTools) removes its glyph outlines: the layer is invisible, only widths and the character map matter (19 → 5 kB).
- **Compact text operators:** per glyph `Tz` in whole percent and a `Td` move from the glyph before, in 1/100 pt computed from rounded absolute positions (no drift), instead of a `Tm` per glyph: 113 → 53 kB on the 4-page real scan, word boxes within 0.05 pt.
- **Colour modes through a palette:** `/Indexed /DeviceRGB 255 <LUT>` instead of `/DeviceGray`: no re-encoding, no loss, no cost. reportlab puts images inside Form XObjects, so `apply_mode` recurses.

### Speed

- **`OMP_THREAD_LIMIT=1` for tesseract.** Pages are OCR'd in parallel, and tesseract's own OpenMP threads on top of that oversubscribed the CPU: one synthetic page took over 7 minutes instead of ~1 s.
- **Process pool** for cleaning, layout, PNG compression, OCR and tracing. Each worker loads its own page, so memory holds at most one page per worker.
- **Default `--jobs` = half the CPUs, capped by free memory** (`default_jobs`: `main_gb(kind, pages)` + `JOB_GB` per worker). A `--glyph-reuse` worker holds a page at ×4: measured 1.6–2.0 GB per worker; the main process grows with the run (2.7 GB at 58 pages, 5.1 GB at 188), so its estimate is a base plus a per-page term; plain `--vector` ~1.1 GB per worker. With one job per CPU (24) in WSL (15 GB) the kernel killed workers (`BrokenProcessPool`); 12 jobs peaked at 23.9 GB of 23, and 9 jobs on 188 pages (estimate without the per-page term) at 22.9 GB. An explicit `--jobs` above the estimate only warns. Inputs are listed (and their DPI read) before the pool starts, so the page count is known.
- **No open PDF in the main process when workers start:** `page_dpi` caches open `pikepdf.Pdf`s in `_open_pdfs`; they are closed before the pool starts. Forked workers (Linux) would inherit them and read through one shared file offset; on Python 3.10 this gave `PdfError: error getting raw stream data`.
- **Glyph reuse, round 0 takes every n-th page per chunk** instead of runs of pages: dense pages (a table of contents) sit next to each other and made one chunk the straggler.
- `Image.MAX_IMAGE_PIXELS = None`: ×4 page images pass Pillow's 89 Mpx decompression-bomb limit (dozens of warnings per run).
- **Trace once per page, not per mode:** potrace draws in black, and `apply_mode` replaces the colour operator (`0 g` or `r g b rg`) in forms marked `/BookscanInk`.
- Measured (16 pages, `--mode all --vector`, 4 cores): 47.8 s → 15.1 s.
- Where the time goes now (64 pages, same settings, 59.6 s): OCR + tracing 59% (already parallel, CPU-bound), PDF build incl. overlays and save 19%, writing the modes 12%, cleaning 9%.
- *Dropped:* building the PDF in parallel chunks merged with pikepdf. At most ~10% faster, for more code and a font subset per chunk; not worth it. Real gains would need faster OCR models or less tracing upscale, both at a quality cost the owner hasn't asked for.

### Bookmarks (`find_headings`)

- Detection uses hOCR only (`x_size`, line width, `x_wconf`). Tesseract's LSTM engine reports no font face or weight.
- Subsection headings are often body-sized (e.g. bold), so for dotted numbers a short line (< 0.6 of the column width) or ≥ 1.08× body size is enough (a real heading measured 1.097×, so not 1.1). A bare chapter number (`7 Title`) must be clearly larger (≥ 1.2×) so numbered list items don't match.
- A number must share its chapter number with another heading (drops e.g. "2.5 Volts" in a table), and the title must start with a capital letter ("A title" counts) and have ≥ 3 letters.
- **OCR slips around the number** (`_heading_text`, `HEAD_NUM`), all seen on a real scan: the gap after the number read as `_`, `|`, a dash or `~~` ("7N_Title", "7N.1.4 | Title", "7N.2.2 — Title"), `I`/`l` for a leading 1 ("IN.2.1"), a lowercase chapter letter before a dot ("7w.1"), one or two short stray tokens from a figure before a section number ("+ 4 7N.4.1 Title"). `_clean_title`: a lone `|` becomes `I` ("Part |", "application |:"), stray marks at the ends go ("Title :", "Title —").
- **Misread chapter numbers** (`_fix_numbers`): where most chapter numbers end in letters (7N, 7S, 7L), a digits-only one that is an OCR lookalike (8/S, 5/S, 3/S, 0/O, 1/I, 8/B) of one seen elsewhere is replaced ("78.2" → "7S.2"); an unnumbered line whose first word is a lookalike of the next heading's chapter number becomes that chapter's title ("SL Lab: …" before "3L.1"). *Rejected:* correcting each heading from its neighbours: with several misreads in a row it turned a correct "7S.1" into "78.1".
- **Low confidence:** numbered lines need OCR confidence ≥ 45 (others 60): short headings with odd marks ("Why?", "V=IR") came out at 46–53.
- **Titles over two lines:** a line right below a large heading (≥ 1.2×), of about its size and not numbered, is joined to it ("7S Notes: Resistors," + "Voltage, Current").
- A chapter title in large type (≥ 1.5×) needn't share its number with another heading: a chapter whose sections are online only has none in print.
- **Tables of contents** (`in_toc`): a numbered line is skipped when it ends with a page number (arabic or lowercase roman), when a page-number line sits at its height (OCR often splits them off), or when it is in a run of ≥ 3 numbered lines (page numbers, dot leaders and running heads skipped) of about the same size (≤ 1.08× the run's median), unless each line of the run is one level deeper than the one before (a chapter title, its first section and first subsection, stacked). The size condition keeps a chapter's first section right below the chapter's own contents box; skipping running heads keeps "7.1" on a chapter's first page, below "10 Chapter title" and "7 Title". Plus a backstop: a page with ≥ 8 numbered candidates gives none. Without this, a book's contents pages gave ~220 bookmarks, and since bookmarks are deduplicated by title, the entries would also hide the real headings later in a whole-book run.
- **Unnumbered headings** (≥ 1.5× body size) must start with a capital letter (OCR split a large chapter title into two lines, and its lowercase tail became a bookmark) and lie above the page's first body line (≥ 6 words, ≥ 0.5 column): large handwritten-style figure labels lower on the page gave junk bookmarks (OCR garbage such as "xo Rq] The"…).
- Running heads: a candidate among the top 3 lines that carries the page's own number (`14L.1 Setup 589` on page 589, `xxii Preface` on page xxii with `--roman-pages`), or sits at the same height as a line that does (OCR sometimes splits the number off), is skipped. So is the same title (digits ignored) as the first line on ≥ 2 pages. The page-number rule is needed because OCR reads the same running head differently on different pages ("Set up" / "Setup"). The real heading right below a running head must survive; the synthetic odd pages test exactly that.
- **Page labels** (`page_label`, `add_navigation`): arabic from page 1, `--roman-pages N` numbers the N pages before it i, ii, ...; pages before those (a cover) get an empty label. `--first-page` may be ≤ 0 for that; parity still follows the number.
- Checked on a 4-page real scan from the owner: all section headings found, no running heads. On the owner's 58-page scan (cover, front matter, contents, prefaces, a 22-page chapter): after the rules above, 18 of 19 section headings, no contents entries, no junk; the missing one was OCR'd with a wrong number at confidence 48. Titles keep OCR typos (a dropped letter, `:` in the wrong place, "A rule" run together). On the 188-page scan (the first part of the book, 13 chapters): 174 bookmarks, 55 of the 56 entries of the chapters' own contents boxes that OCR read, no junk; the rules above (misread numbers, stacked headings, low confidence, two-line titles) took it from 161. Checked with the book's contents boxes as reference: their entries end with page numbers, so they are easy to collect from the hOCR.

### Vectorisation (`--vector`)

- **Chosen: outline tracing (potrace).** Upscale ×4 (bicubic), **local threshold** = halfway between paper and the local ink level (erode 15×15, blur σ = 20, clamped to 170), potrace `-t 4 -a 1.0 -O 1.0 -u 1`.
  - **Hairlines of light print (`ink_mask`):** besides pixels under the threshold, fainter pixels count as ink when they reach half the peak of their own stroke (within 15 px at ×4) and are connected to ink under the threshold; never below 0.15 of the ink level. The threshold map is clamped (ink ≤ 170), so light print is thresholded far below its own halfway level, and its thin strokes fell apart into pieces. Dark and thick strokes don't change.
  - `-O 0.5 -u 2` (coarser curve optimisation, coordinates rounded to ½ px at ×4 = ⅛ source px) instead of `-O 0.2` and the default `-u 10`: outlines −34% (2.77 → 1.83 MB on the 4-page real scan), no difference visible at 600 dpi. Then `-O 1.0 -u 1` (whole px at ×4 = ¼ source px): another −22%, no difference visible at 1200 dpi.
  - **`compact_outlines`:** potrace writes every point in page coordinates (5 digits). Each filled shape now gets its own origin, moved from the previous one by a whole-unit `cm` (exact), with its points in 1–3 digits; `h` before `f` is dropped. −35%, renders identical.
  - *Rejected:* tracing at ×2 instead of ×4: −33%, but slightly blunter shapes.
  - *Rejected:* fixed threshold (150–175): broke lighter print.
- **Photos stay raster:** `photo_mask` looks for filled mid-tones. A 9×9 erosion removes thin text strokes (otherwise light print counted as photo). Seeds grow to the whole connected figure including its labels, capped at 25% of the page.
- *Rejected (compared with the owner): re-setting text in a font* (ClearScan-like). Recognised words set in Liberation Serif/Sans/Mono, face chosen by correlating the rendered word with the scan, per-line voting, fallback to tracing. Problems:
  - OCR errors become visible errors (e.g. "5." → "5S.", superscript "²" → "””"),
  - fake italics and bold, because the book's print is heavier than Liberation Serif and correlation preferred Bold,
  - a mix of two looks where some words fall back to tracing.

  The owner judged tracing "clearly better".
- **Experimental `--glyph-reuse` (`glyph_reuse.py`), still being evaluated by the owner.** Like JBIG2/DjVu symbol dictionaries. Connected components of glyph size (≤ 64 px, ≥ 6 px area), found exactly like `trace_page` binarises them, are grouped by **shape only**:
  - **Composites of broken letters (`bridges`, `_near_pairs`):** light print can still break a letter at a faint joint (the top of a, the spine of s, the loop of g) or lose a thin stroke to a detached tail (the ends of a light s). Pieces are also tried as one shape when their boxes overlap by ≥ 0.4 of the narrower one across **and** down (one letter, not two side by side, not an i dot), or across with comparable sizes (≥ 0.3 of the area, the two loops of g), and they are joined by faint pixels (at least 0.12 of the ink level within 1 source px of both: bridges) or lie within 3 source px of each other. Such composites are clustered next to their pieces and assigned first; once a composite takes its pieces, they are not assigned again. A composite is only drawn from a template it matches and passes verification against, so a wrong composite costs reuse, not a wrong letter. Templates are binarised like a page, so they draw the bridge.
  - **Ink images:** each shape as grayscale with its contrast normalised to the local ink level (0 = paper, 1 = ink, 0.5 = the tracing threshold of `threshold_map`), neighbours blanked, upscaled ×4. Lighter and darker print of the same letter then look the same (light figure labels were a large share of the misses of the binary tests).
  - **Match test (`_Cluster.fit`):** the shape is aligned with a cluster **mean** at ×4 (centroids, then the best shift within ±2 px), the difference is blurred (σ = 3 px at ×4 ≈ 0.75 source px), and the largest absolute value must be ≤ 0.375 (0.30 for narrow shapes, w < 0.45 h). A boundary that moves by a fraction of a pixel (the usual difference between two prints of a letter) gives a thin band the blur flattens; a missing stroke (the bar of e against c) survives it.
  - **Clustering:** round 0 is greedy against running means, per chunk of pages in workers; the chunks' clusters are merged in the main process (largest first, the same test on the means); then two passes in workers re-assign every shape to the best mean (candidates: same size ±2 px, the 3 most similar by a 20×20 signature). Means, not first members, are compared: a first member carries its own print noise.
  - **Merge:** clusters of two or more members are compared with each other exhaustively, not only with the 3 most similar by signature; otherwise the same letter kept several duplicate templates.
  - **Templates:** the mean of the members of the last pass, binarised like a page (`template_bitmap`: threshold 0.5, hairlines, bridges) and traced once. **Every member is verified** in that last pass, twice: by the match test against the mean and by `drawn_alike`, the template's bitmap against the member's own bitmap (no blob of ¾ source px² or more added or missing, within ½ source px, and at most 3% of the member's ink in all). The second check is needed because the mean of related light shapes (o/u/n, 8/R, O/D, C/U, E/F) can pass the match test for every member and still threshold to a different letter (e.g. a closed n). A shape is tried against its candidate clusters in order of the match score until one passes verification. A member that fails all keeps its own outline. Templates are Form XObjects without a colour. Per page, one layer marked `/BookscanInk` + `/BookscanGlyphs` sets the fill colour and places the templates, in potrace's units with one exact scale, each by a whole-unit `cm` move from the glyph before in reading order (the scale potrace prints is rounded to 6 decimals, which shifted glyphs at the bottom of the page by 0.1 pt when used for page coordinates). The rest of the page is traced as before, with the reused glyphs erased from the bitmap (`residual_task` recomputes the page's components, so the main process holds only the cluster means).
  - **Calibration on synthetic ground truth:** about 70 characters plus touching pairs, in 5 fonts and 2 sizes, with sub-pixel shifts, blur, weight changes, light to dark print and noise. Clustering reuses 99% of the shapes and puts no different characters together except l/I/1 and O/0 (same design in some fonts). Pairwise, two single noisy copies of one character pass at 95%; touching rn/m and [/] are the closest different pairs. `tests/test_glyph_match.py` first fails at a limit of 0.7 (a/o in italics).
  - *Rejected:* **OCR labels as a veto.** Tesseract's LSTM per-character boxes are often shifted by a character within a word (e.g. "form)": "m" gets 7 px, ")" 20 px), so labels vetoed many correct matches (many "t" shapes labelled "a", "o" or "e") without adding safety.
  - **Results on the 4-page real scan:** 78% of 10.0k shapes drawn from 453 templates; 0.61 MB (plain `--vector`: 1.11 MB, raster: 2.15 MB, night mode). Where it goes: individually traced shapes 0.27 MB, the photo 0.11 MB, templates 0.1 MB with their object overhead, text layer 0.05 MB, placements 0.03 MB. Renders at 300 dpi differ by a mean of 0.4–1.3 grey levels; OCR of renders before and after differs only by OCR noise (suspicious words such as commas checked visually).
  - **Templates per letter** (clusters whose members carry one OCR label): 10.9 per lowercase letter on average, at most 21 (e, o); before resampling pages to one scale, 13.0 and 27. Body text has 2–3 per letter (normal print, darker print, a smaller size); the rest are figure labels in sans-serif at several sizes and weights, italics, bold, touching pairs and broken light letters.
  - **What stays individual:** shapes that are rare on 4 pages (capitals, digits, bold, italics, touching pairs), handwritten-style figure labels and arrows, and blotchy or broken print.
  - **Speed:** about 5 s per page of CPU time (4-page run: 27 s on 4 cores, against 6 s for the whole plain `--vector` run). The bridges and the page mask cost about 1 s per page each and are recomputed in every pass; the rest is mostly the alignment (`cv2.matchTemplate`) of shapes that match no cluster. The merge in the main process grows with the run; runs longer than a few pages haven't been timed.
- *Rejected: dewarping camera photos* (`page-dewarp`). It badly distorted raw spread photos. Flattening is left to the app (vFlat does it well); the script assumes flat pages.

### Recolouring existing PDFs (`recolor_pdf.py`)

- **Blend modes, not colour rewriting.** Each page is wrapped: `q`, an opaque white rectangle, `Q q`, the original content, `Q`, then full-page rectangles with ExtGState blend modes. Light modes: Multiply by `m = (bg − fg) / (1 − fg)`, then Screen with `fg`. Dark modes: Difference with white first (inverts), then Multiply by `m = (fg − bg) / (1 − bg)` and Screen with `bg`. Per channel this is exactly `out = fg + (bg − fg) · v`, the same mapping as the palette in `apply_mode`.
- Rewriting colour operators in content streams was not used: e-books mix DeviceGray/RGB/CMYK, Separation (spot) colours, shadings and images, and each would need its own mapping.
- **The white backdrop is required.** The page group's initial backdrop is transparent, so without it, blending over unpainted paper would just paint the blend colour.
- **Page `/Group` with `/CS /DeviceRGB`:** in a CMYK blending space, Multiply and Screen act differently.
- **Photos positive in night mode (owner's choice):** continuous-tone images (8+ bits, not masks, not Indexed) get an inverted `/Decode`, so the page-wide inversion turns them back. 1-bit images and vectors (line art) are inverted with the page. Negative photos were also shown to the owner; positive was preferred despite light rectangles from white photo backgrounds.
- qpdf moves inherited `/Resources` onto each page when the PDF is opened, so adding the blend-mode resources never hides inherited fonts (`tests/test_recolor.py` page 2 guards this).
- Checked on a 1225-page e-book: about 1 s per mode, +4% size (~600 bytes per page); background colours exact (±1) in poppler, PDFium and MuPDF.

## Known limitations

- Quality is limited by the source (~220 dpi). Very thin serifs can round off slightly with `--vector`.
- OCR of handwritten-style figure labels puts junk characters in the text layer (invisible, but found by search and copy).
- If the app's PDF has its own OCR layer (vFlat sometimes adds one on the first pages), the script ignores it and takes only the page image.
- In `night` mode photos show as negatives (the palette inverts brightness).
- Photos with large areas of smooth, even tone come out washed out (pale, with a darker rim): the background flattening in `clean_page` takes such areas for paper. Seen on the synthetic test photo; the photos in the owner's real scan, which have more contrast and fine detail, were fine. *Not fixed on purpose:* skipping flattening inside `photo_mask` areas would leave pixels elsewhere unchanged, but `photo_mask` also catches some dense diagrams and gray tables, which would then keep the gutter shadow behind them.
- Without `--layout`/`--canvas`, the canvas is per run. With a fixed canvas, larger pages are scaled down (with a warning).
- `photo_mask` is a heuristic: dark, dense diagrams or tables with a gray background can be taken for photos (they stay raster, which is safe).
- Size (4-page real scan, one page with photos): ~0.5 MB per page lossless, ~0.28 MB with `--vector`, ~0.15 MB with `--vector --glyph-reuse`. On a 58-page real scan (night mode, before the blank-page fix): 9.9 MB with `--vector` (0.17 MB per page), 4.0 MB with `--glyph-reuse` (69 kB per page; 86% of 94k shapes from 1.5k templates). `--glyph-reuse` took ~130 of the run's 160 s there. On a 188-page real scan (24 CPUs, 7 jobs by the memory cap, peak 19.5 GB of 23): 17.4 MB in night mode (92 kB per page), 85% of 345k shapes from 3.8k templates, 573 s, of which glyph reuse 462 s (round 0 166 s, the merges in the main process 59 s, the two assignment passes 232 s); it grows a little faster than the page count (58 → 188 pages: ×3.2 pages, ×4.4 time), so a whole book in one run would take hours and the main process ~25 GB: run it chapter by chapter with `--layout`.
- vFlat's per-page resolutions can differ a lot: on the 58-page scan the pages were resampled by 0.885–1.254 (the "more than 8 %" warning listed 20 pages), yet body text came out 10.25–10.58 pt on every page, so the warning can be a false alarm.
- Headings keep OCR typos; a heading OCR'd with low confidence or a wrong number is missing or misnumbered.
- `recolor_pdf.py`: annotations (highlights, form fields, link borders) are drawn after the page content and keep their colours. JPEG 2000 photos ignore `/Decode`, so they stay negative in night mode (the script warns). Inline images are not touched. Rendering speed of blend modes on phones is untested.

## Verifying changes

- Needs `tesseract` (with `eng`) and `potrace` in `PATH`, plus `pip install -r requirements.txt pytest`.
- `python -m pytest -q tests` (~1 min): `test_recolor.py` checks the rendered paper, ink and photo colours of `recolor_pdf.py` in every mode, text extraction and bookmarks; `test_smoke.py` runs end-to-end on a synthetic scan. `test_page_scale.py` stores one synthetic page twice on A4, the second image 5–6% smaller (as vFlat does), and checks that the text has the same size on both output pages. `test_glyph_shapes.py` prints every letter and digit (a–z, A–Z, 0–9) in serif, italic and sans at two sizes, dark, light and worn, and compares each glyph with its known shape: plain `--vector` must not break or lose dark glyphs; with `--glyph-reuse` no glyph may be drawn worse than plain tracing (no extra breaks, glued neighbours or lost ink), no template may draw a different letter, and each letter may have only a few templates. Without `drawn_alike`, the bridges or the hairline rule it fails. `test_layout_rules.py` runs `find_headings` on hand-made hOCR (contents pages and a chapter's contents box, the OCR slips above, misread chapter numbers, a two-line title, stacked chapter/section/subsection headings, large text in a figure, a roman running head), checks roman/arabic page labels, the 1 px crop of a blank page and `default_jobs`. `test_glyph_match.py` runs `glyph_reuse.run` on synthetic pages (serif, italic and sans) of known glyphs, printed light to dark: most must be reused, and no template may hold easily confused pairs (e/c, 6/8, 3/8, b/h, n/u, B/8, [/], ...). Covers every mode, `--vector` and `--glyph-reuse` (looks the same as plain `--vector`), and checks page count, equal page sizes, the Indexed palette, the OCR layer, vector curves in the mode's text colour, nested bookmarks, page labels, `--layout` and `--canvas`. CI runs the same tests (`.github/workflows/test.yml`).
- The repo uses the SHA-256 git object format, which `actions/checkout` can't fetch, so CI checks out with plain git.
- Visually: `pdftoppm -r 300 -f 1 -l 1 -png result.pdf preview`, then zoom in on letter edges (soft in raster mode, smooth with `--vector`), the gutter shadow (gone) and headers (same height on every page).
- Text selection: temporarily change `setTextRenderMode(3)` to `0` in `build_pdf` to see the OCR layer drawn over the scan.
- **Test only with synthetic data, or with scans the owner provides locally that never go into the repo.**
