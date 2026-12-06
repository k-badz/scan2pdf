# scan2pdf

`bookscan_pdf.py`: turn phone scans of a book you own into a clean, lossless, searchable PDF that is comfortable to read on a phone, in **sepia**, **gray** or **night** colours, optionally with **vector text** that stays sharp at any zoom.

The input is typically the PDF exported by a book-scanning app (e.g. vFlat, which flattens curved pages) or plain page photos. The output is meant for personal reading of your own copy.

## What it does to every page

1. **Background flattening.** Removes gray paper, the gutter shadow and uneven lighting.
2. **Soft tone curve.** Paper becomes clean, and letters keep their anti-aliased (soft) edges: no thresholding, no sharpening.
3. **Even-out of faded print.** A smooth, proportional darkness gain, so lightly printed passages match the rest.
4. **Edge cleanup.** Removes page-edge lines and dark blobs at the borders.
5. **Uniform layout.** Pages are cropped to content and placed on one common page size for the whole run. Even pages are aligned left and odd pages right, as in a book.
6. **OCR text layer** (Tesseract). Invisible text is placed *letter by letter* over the glyphs, so selection and search hit the right characters.
7. **Lossless storage and colour.** Pages are stored lossless (Flate). The colour mode is applied through an indexed palette, so the image is never re-encoded.
8. **Optional `--vector`.** Text and line art become vector outlines traced from the scan (potrace). Photos stay as images.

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

# several app exports in page order, one mode
python bookscan_pdf.py ch14_a.pdf ch14_b.pdf -o "ch14.pdf" --first-page 571 --mode sepia

# photos instead of a PDF
python bookscan_pdf.py photos/*.jpg --first-page 1 --mode night --dpi 300

# custom colours
python bookscan_pdf.py scan.pdf --mode custom --bg 2B2520 --fg E8DCC8
```

| Option | Meaning |
|---|---|
| `--mode` | `sepia`, `gray`, `night`, `white`, `all` (= sepia + gray + night, default) or `custom` |
| `--vector` | Vector outlines for text and line art (needs potrace). About 1.5× larger files. |
| `--first-page N` | Number of the first page. It decides even/odd alignment. |
| `-o FILE` | Output name. With `--mode all`, the mode name is appended. |
| `--bg`, `--fg` | Hex colours for `--mode custom` |
| `--lang` | Tesseract language(s), e.g. `eng` or `eng+pol` |
| `--dpi` | DPI for images without that information (default 220). It is read automatically from PDFs. |
| `--no-ocr` | Skip OCR (no text layer) |
| `--jobs` | Parallel OCR processes (default: CPU count) |
| `--keep-temp` | Keep the temporary folder with the processed PNG pages |

Colour presets:

| mode | background | text |
|---|---|---|
| sepia | `#F4ECD8` | `#3A2E22` |
| gray | `#E6E6E3` | `#1E1E1E` |
| night | `#1C1C1E` | `#C8C8C4` |

### Tips

- Process a whole book chapter by chapter. Lossless pages are about 0.5 MB each, or about 0.75 MB with `--vector`.
- Don't combine `night` with a reader app's own night/invert mode, because inverting brings the light background back.
- In `night`, photos show as negatives, while line drawings look fine.
- Scan quality matters most. Even lighting, a flat page and the app's highest resolution give the best result.

## Tests

```bash
python -m pytest -q tests      # or: python tests/test_smoke.py
```

The smoke test builds a **synthetic** scan (`tests/make_synthetic_scan.py`: original text, simulated gray paper, gutter shadow, blur, noise, page-edge line). It then runs every mode, with and without `--vector`. No copyrighted material is used or stored.

## Copyright

This tool is meant for making a reading copy of a book **you own**, for your personal use. Do not commit or distribute scans or outputs: `.gitignore` excludes PDFs and images on purpose.

## License

MIT, see [LICENSE](LICENSE).
