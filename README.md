# scan2pdf

`bookscan_pdf.py`: turn phone scans of a book you own into a clean, lossless, searchable PDF that is comfortable to read on a phone, in **sepia**, **gray** or **night** colours, optionally with **vector text** that stays sharp at any zoom.

The input is typically the PDF exported by a book-scanning app (e.g. vFlat, which flattens curved pages) or plain page photos. The output is meant for personal reading of your own copy.

## What it does to every page

1. **Background flattening.** Removes gray paper, the gutter shadow and uneven lighting.
2. **Soft tone curve.** Paper becomes clean, and letters keep their anti-aliased (soft) edges: no thresholding, no sharpening.
3. **Even-out of faded print.** A smooth, proportional darkness gain, so lightly printed passages match the rest.
4. **Edge cleanup.** Removes page-edge lines and dark blobs at the borders.
5. **Uniform layout.** Pages are resampled to one print scale (scanning apps store pages at slightly different resolutions, so the text of some pages would otherwise be smaller), cropped to content and placed on one common page size for the whole run. Even pages are aligned left and odd pages right, as in a book. Blank pages and specks of dirt at the paper's edge don't count toward the page size.
6. **OCR text layer** (Tesseract). Invisible text is placed *letter by letter* over the glyphs, so selection and search hit the right characters.
7. **Lossless storage and colour.** Pages are stored lossless (Flate). The colour mode is applied through an indexed palette, so the image is never re-encoded.
8. **Optional `--vector`.** Text and line art become vector outlines traced from the scan (potrace). Photos stay as images.
9. **Bookmarks and page numbers.** Numbered headings found by OCR (`7`, `7.2`, `7.2.1`, `14L.1.1`) become nested bookmarks that open at the heading. Page labels make viewers show the book's page numbers, roman ones for front matter too.

Pages are processed in parallel: by default on half the CPU cores, fewer if free memory is short.

## Install

Python 3.9+ and:

```bash
pip install -r requirements.txt
```

System tools:

| Tool | Needed for | macOS | Ubuntu/Debian | Windows |
|---|---|---|---|---|
| tesseract ≥ 4.1 (`eng`) | OCR | `brew install tesseract` | `sudo apt install tesseract-ocr` | [UB-Mannheim installer](https://github.com/UB-Mannheim/tesseract/wiki) |
| potrace | `--vector` only | `brew install potrace` | `sudo apt install potrace` | [potrace.exe](https://potrace.sourceforge.net/#downloading) in `PATH` |

A TrueType font is used for the invisible OCR layer. The script finds DejaVu Sans or Arial automatically.

## Usage

```bash
# three files at once: "<name> sepia.pdf", "<name> gray.pdf", "<name> night.pdf"
python bookscan_pdf.py scan.pdf --first-page 588 --mode all

# the same with vector text
python bookscan_pdf.py scan.pdf --first-page 588 --mode all --vector

# a book chapter by chapter, all with exactly the same page size:
# the first run writes book-layout.json, later runs reuse it
python bookscan_pdf.py ch14.pdf --first-page 571 --layout book-layout.json
python bookscan_pdf.py ch15.pdf --first-page 640 --layout book-layout.json

# several app exports in page order, one mode
python bookscan_pdf.py ch14_a.pdf ch14_b.pdf -o "ch14.pdf" --first-page 571 --mode sepia

# photos instead of a PDF
python bookscan_pdf.py photos/*.jpg --first-page 1 --mode night --dpi 300

# custom colours
python bookscan_pdf.py scan.pdf --mode custom --bg 2B2520 --fg E8DCC8

# from the cover: page 1 of the main text is the 34th page of the scan,
# the 32 pages before it are numbered i-xxxii, the cover has no number
python bookscan_pdf.py scan.pdf --first-page -32 --roman-pages 32 --mode night
```

| Option | Meaning |
|---|---|
| `--mode` | `sepia`, `gray`, `night`, `white`, `all` (= sepia + gray + night, default) or `custom` |
| `--vector` | Vector outlines for text and line art (needs potrace). Files about the same size as without it. |
| `--glyph-reuse` | **Experimental**, with `--vector`: repeated letter shapes are traced once and reused on every page (like a font built from the scan). About half the size of plain `--vector`; slower (about 5 s of CPU time per page). |
| `--glyph-debug` | With `--glyph-reuse`: also writes `<output> glyphs.pdf`, with the reused letters in red. |
| `--first-page N` | Number of the first page. It decides even/odd alignment. For a scan that starts before page 1 (cover, front matter), count back: 0, -1, -2, ... |
| `--roman-pages N` | The N pages before page 1 are front matter numbered i, ii, ...; pages before those (a cover) get no number. |
| `-o FILE` | Output name. With `--mode all`, the mode name is appended. |
| `--bg`, `--fg` | Hex colours for `--mode custom` |
| `--lang` | Tesseract language(s), e.g. `eng` or `eng+pol` |
| `--dpi` | DPI for images without that information (default 220). It is read automatically from PDFs. |
| `--layout FILE` | Page size and print scale shared between runs. If FILE doesn't exist, it is written with this run's canvas and DPI; if it exists, its values are used. |
| `--canvas WxH[@DPI]` | Fixed canvas: the content area in pixels, without margins, e.g. `1500x2100@220`. Each run prints the value it used. |
| `--no-bookmarks` | Don't add bookmarks for detected headings |
| `--no-ocr` | Skip OCR (no text layer, no bookmarks) |
| `--jobs` | Parallel jobs. Default: half the CPU count, but only as many as free memory holds (about 2.2 GB per job with `--glyph-reuse`, 1.3 GB with `--vector`, plus the main process: with `--glyph-reuse` about 2 GB + 20 MB per page). A larger value prints a warning: workers killed for lack of memory stop the run. |
| `--keep-temp` | Keep the temporary folder with the processed PNG pages |

Colour presets:

| mode | background | text |
|---|---|---|
| sepia | `#F4ECD8` | `#3A2E22` |
| gray | `#E6E6E3` | `#1E1E1E` |
| night | `#1C1C1E` | `#C8C8C4` |

### Bookmarks

A line becomes a bookmark when it starts with a section number followed by a capitalised title, and it is either larger than the body text or (for `7.2`-style numbers) much shorter than a full text line. A chapter number alone (`7 Title`) must be clearly larger than body text, so numbered list items don't match. Very large unnumbered lines above the page's text (e.g. `Index`) become top-level bookmarks; large text inside figures doesn't. Running heads (lines with the page's own number, or the same title at the top of several pages) and tables of contents (numbered lines with page numbers, or in runs of three or more) are skipped. Common OCR slips are corrected: a chapter number misread as a lookalike (`18.2` for `1S.2` in a book whose chapters are numbered `1N`, `1S`, …), a title wrapped onto two lines, stray marks around the number. The detected headings are printed during the run, so you can check them.

### Page size across runs

Every page of one run has the same size: the canvas is the largest cropped page of the run. Separate runs can differ slightly, so give all chapters of a book the same `--layout` file. If a later chapter has a page larger than the saved canvas, that page is scaled down to fit and a warning lists it. You can then edit the canvas size in the JSON file and rerun the chapters.

### Tips

- Process a whole book chapter by chapter, with one `--layout` file. Lossless pages are about 0.5 MB each, about 0.3 MB with `--vector`, or about 0.15 MB with `--vector --glyph-reuse` (measured on 4 pages, one of them with photos).
- Don't combine `night` with a reader app's own night/invert mode, because inverting brings the light background back.
- In `night`, photos show as negatives, while line drawings look fine.
- Scan quality matters most. Even lighting, a flat page and the app's highest resolution give the best result.

## Recolouring an existing PDF (e-books)

`recolor_pdf.py` gives a PDF that already has real text, such as a publisher's e-book, the same sepia, gray and night colours. Nothing is rasterised: text stays vector, selectable and searchable, and bookmarks, links and page labels are kept. The file grows by under 1 KB per page.

```bash
# three files at once: "book sepia.pdf", "book gray.pdf", "book night.pdf"
python recolor_pdf.py book.pdf

python recolor_pdf.py book.pdf -o book-night.pdf --mode night
python recolor_pdf.py book.pdf --mode custom --bg 2B2520 --fg E8DCC8
```

Each page gets a few full-page rectangles in PDF blend modes that turn white paper into the background colour and black ink into the text colour. In `night`, photos are kept positive, while line drawings and vector figures are inverted with the page. A photo with a white background therefore shows as a light rectangle on the dark page. The only requirement is `pikepdf`, already in `requirements.txt`.

## Tests

```bash
python -m pytest -q tests      # or: python tests/test_smoke.py; python tests/test_recolor.py
```

`tests/test_recolor.py` generates a small vector PDF and checks the rendered colours of `recolor_pdf.py`.

The smoke test builds a **synthetic** scan (`tests/make_synthetic_scan.py`: original text, simulated gray paper, gutter shadow, blur, noise, page-edge line). It has a numbered chapter, sections and subsections, plus a running head and a numbered list item that must not become bookmarks. The test then runs every mode, with and without `--vector`, and checks page sizes, colours, the OCR layer, bookmarks, page labels, `--layout` and `--canvas`. Another test stores one synthetic page twice at different resolutions, as scanning apps do, and checks that the text comes out the same size on both pages. `tests/test_layout_rules.py` checks heading detection on hand-made OCR output (tables of contents, OCR slips, text in figures), roman page labels and blank pages. No copyrighted material is used or stored.

Design decisions and rejected approaches are in [AGENTS.md](AGENTS.md).

## Copyright

This tool is meant for making a reading copy of a book **you own**, for your personal use. Do not commit or distribute scans or outputs: `.gitignore` excludes PDFs and images on purpose.

## License

MIT, see [LICENSE](LICENSE).
