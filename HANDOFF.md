# HANDOFF: bookscan-pdf

Dokument dla agenta Claude Code, który ma umieścić ten projekt w repozytorium na GitHubie właściciela, oraz dla każdego, kto będzie go dalej rozwijał. Zawiera kontekst, zadanie, architekturę, decyzje projektowe (wraz z odrzuconymi podejściami) i backlog.

---

## 1. Kontekst

Właściciel ma papierową kopię grubego podręcznika (~1150 stron) i chce czytać go na telefonie. Wersji elektronicznej nie da się legalnie kupić. Skanuje więc **własny egzemplarz** aplikacją vFlat (prostuje wygięte strony i eksportuje PDF w skali szarości, ok. 215–226 dpi) i przetwarza wynik tym skryptem.

Wymagania, które wyszły w trakcie pracy:

- **Miękki tekst.** Krawędzie liter mają zostać wygładzone, a nie „poszarpane”, więc żadnego twardego progowania ani wyostrzania w trybie rastrowym.
- **Bez JPEG.** Strony zapisujemy bezstratnie, bo JPEG dawał widoczne artefakty wokół liter.
- **Bez ostrej bieli.** Tryby sepia, gray i night; właściciel czyta w trybach nocnych i sepii.
- **Spójność.** Ten sam rozmiar strony i ta sama skala tekstu na wszystkich stronach, a nagłówki na tej samej wysokości.
- **OCR, który trafia w litery** przy zaznaczaniu.
- **Opcjonalnie wektorowy tekst** (`--vector`), ostry przy każdym powiększeniu.

## 2. ⚠️ Prawa autorskie: twarde ograniczenia

- **Nigdy** nie dodawaj do repo skanów, PDF-ów, zrzutów ekranu ani fragmentów tekstu z prawdziwej książki: ani w testach, ani w README, ani w issues czy przykładach.
- Dane testowe są wyłącznie **syntetyczne** (`tests/make_synthetic_scan.py` generuje własny tekst i własne rysunki).
- `.gitignore` celowo wyklucza `*.pdf`, `*.png`, `*.jpg` itd. Nie zmieniaj tego bez wyraźnej prośby właściciela. Jeśli kiedyś potrzebny będzie obrazek do README, wygeneruj go syntetycznie i dodaj wyjątkiem (`!docs/example.png`).
- Przed commitem sprawdź `git status` i `git ls-files`, czy w repo nie ma żadnych plików binarnych poza oczekiwanymi.

## 3. Zadanie dla agenta (krok po kroku)

1. **Zapytaj właściciela przed utworzeniem repo** o:
   - nazwę repo (proponowana: `bookscan-pdf`),
   - widoczność: public czy private,
   - licencję (np. MIT lub GPL-3.0). **Nie wybieraj sam**, bo w paczce celowo nie ma pliku LICENSE,
   - język README: jest po angielsku, właściciel pisze po polsku; zapytaj, czy dodać `README.pl.md`.
2. Sprawdź `gh auth status`. Jeśli brak autoryzacji, poproś właściciela o `gh auth login`.
3. `git init`, dodaj pliki z paczki (bez `__pycache__`), pierwszy commit, `gh repo create ... --source . --push` z wybraną widocznością.
4. Jeśli właściciel wybrał licencję, dodaj `LICENSE` i wzmiankę w README.
5. Lokalnie (jeśli są `tesseract` i `potrace`): `pip install -r requirements.txt pytest && python -m pytest -q tests`. Test trwa ~15 s.
6. Po pushu sprawdź, czy przechodzi workflow `.github/workflows/test.yml` (Ubuntu; instaluje tesseract, potrace, poppler i fonty). Napraw, jeśli coś się wysypie, np. różnice wersji opencv albo pikepdf na runnerze.
7. Zgłoś właścicielowi link do repo i wynik CI.

Opcjonalnie, tylko jeśli właściciel chce: `pyproject.toml` z entry pointem `bookscan-pdf = bookscan_pdf:main` i zadania z backlogu (sekcja 8).

## 4. Zawartość paczki

```
bookscan-pdf/
├── bookscan_pdf.py              # cały program (CLI), jeden plik
├── requirements.txt             # pakiety pip (+ komentarz o narzędziach systemowych)
├── README.md                    # dokumentacja użytkownika (EN)
├── HANDOFF.md                   # ten plik
├── .gitignore                   # m.in. blokuje PDF-y i obrazy (prawa autorskie)
├── .github/workflows/test.yml   # CI: smoke test na Ubuntu
└── tests/
    ├── make_synthetic_scan.py   # generator syntetycznego „skanu” (własny tekst, cień grzbietu, szum, ...)
    └── test_smoke.py            # test end-to-end wszystkich trybów + --vector
```

Środowisko, w którym kod był rozwijany i testowany: Python 3.13, opencv 5.0.0, numpy 2.5, Pillow 13, pikepdf 10.16, reportlab 5.0, tesseract 5.3.4, potrace 1.16. Kod powinien działać też na opencv 4.x i Pythonie 3.9+, ale nie było to testowane.

## 5. Architektura i przepływ danych

```
wejście (PDF z aplikacji / obrazy)
  │  iter_inputs(): strona po stronie; z PDF bierze NAJWIĘKSZY obraz strony,
  │                 DPI = szer. obrazu / szer. MediaBox
  ▼
clean_page()          → crop PNG w katalogu tymczasowym (pamięć: 1 strona naraz)
  ▼
place_page()          → wspólne płótno W×H = największy crop w całym przebiegu,
  │                     parzyste do lewej, nieparzyste do prawej, marginesy 90/70 px
  ▼                     jedno DPI (mediana) → identyczny rozmiar fizyczny stron
OCR: tesseract hocr z hocr_char_boxes=1 (równolegle, --jobs)
  ▼
build_pdf()           → reportlab: obraz strony (Flate, bezstratnie) + niewidoczna
  │                     warstwa tekstu (render mode 3) układana per znak
  ▼
[--vector] photo_mask() dzieli stronę: zdjęcia → raster, reszta → trace_page()
  │        (potrace, kolor = kolor tekstu trybu) → add_vector_overlays() (pikepdf)
  ▼
apply_mode()          → podmiana /DeviceGray na /Indexed palette (tło↔tekst),
                        bez ponownego kodowania obrazu; osobny plik na tryb
```

### Najważniejsze funkcje

| Funkcja | Rola |
|---|---|
| `iter_inputs` | generator stron (float32 0..1, dpi); nie trzyma wszystkich stron w RAM |
| `clean_page` | całe czyszczenie strony (kroki 1–4 z README) + crop do treści |
| `_remove_edge_lines` | usuwa pionowe linie krawędzi kartki i małe plamy przy brzegu |
| `_bbox` | prostokąt treści (ink < 140, bez 8 px ramki) |
| `place_page` | umieszczenie cropu na wspólnym płótnie |
| `run_ocr` | tesseract → `.hocr` z ramkami znaków |
| `build_pdf` | PDF: obraz + niewidoczny tekst dopasowany do liter |
| `photo_mask` | wykrywa zdjęcia (wypełnione półtony), które mają zostać rastrem |
| `trace_page` | lokalny próg + potrace → PDF z konturami |
| `add_vector_overlays` | nakłada strony potrace na strony bazowe (pikepdf `add_overlay`) |
| `apply_mode` | koloryzacja przez paletę Indexed (także obrazy zagnieżdżone w Form XObject) |

## 6. Decyzje projektowe (i dlaczego)

### Czyszczenie (`clean_page`)

- **Tło:** pomniejszenie ×1/8, zamknięcie morfologiczne 9×9 (usuwa tekst), mediana 21, lekki blur, powiększenie, a potem `obraz / tło`. Ten model nadąża za cieniem grzbietu.
  - *Odrzucone:* max-filtr z dużym oknem i mocnym blurem. Zostawiał cień przy grzbiecie, bo brał jasność papieru spoza cienia.
  - *Odrzucone:* „off-page mask” (zamalowanie miejsc, gdzie tło < 0,6 mediany). Wycinało tekst w głębokim cieniu grzbietu.
- **Krzywa tonalna:** stały poziom farby `ink = 0,15` (ten sam dla wszystkich stron, dla spójności), liniowe rozciągnięcie do 0,90 z gammą 1,15 i *smoothstep knee* 0,92–0,985, które wygasza tylko wartości bliskie papierowi.
  - *Odrzucone:* gamma 1,3–1,8 i agresywne poziomy. Dawały „poszarpane” litery i wzmacniały nierówności druku.
  - *Odrzucone:* percentylowy poziom farby per strona. Strony wyglądały wtedy niespójnie.
- **Wyrównanie bladego druku:** mapa ciemności `D` (dilate 15×15 na 1/8 skali, blur σ = 10), a potem proporcjonalny gain `clip(0,70 / D, 1,0, 1,4)` mnożony przez ciemność. Jest gładki, więc zachowuje antyaliasing.
  - *Odrzucone:* wersja z `erode` i odejmowaniem lokalnego poziomu farby. Robiła twarde krawędzie (główna skarga właściciela).
  - Za mocny gain (0,8 / 1,6) dawał „pogrubione” litery.
- **Krawędzie:** (a) ciemne bloby dotykające ramki obrazu są wymazywane **tylko w pasie 40 px** (inaczej znikał tekst przy krawędzi); (b) `_remove_edge_lines` po domknięciu pionowym (41×5) usuwa długie, cienkie komponenty przy lewym/prawym brzegu; (c) drugi przebieg na cropie **z białym paddingiem 90 px**. Bez paddingu maska ramki w `_bbox` obcinała skrajne litery, a reguły „blisko krawędzi” łapały numery stron.
- **Jedno DPI na cały przebieg:** vFlat zapisuje strony z różnym ppi (215–226). Przy DPI per strona PDF miał strony różnej wielkości.

### PDF i OCR

- **Bezstratnie:** PNG/Flate. Przy białym tle pliki wyszły nawet mniejsze niż JPEG q85.
- **Warstwa tekstu per znak:** domyślny PDF z tesseracta zaznaczał krzywo (równa szerokość liter w słowie, skaczące rozmiary). Tutaj każdy znak ma `Tz` (skalowanie poziome) i `Tm` dobrane do swojej ramki. Ramki znaków są używane tylko, gdy są monotoniczne i rozsądnej szerokości (0,6–1,6× proporcjonalnej); w przeciwnym razie znaki są rozkładane proporcjonalnie do szerokości fontu w obrębie słowa. Rozmiar bierzemy z `x_size` linii (ograniczony do 0,5–1,3× mediany wysokości linii), a linię bazową z hOCR `baseline`. Odstępy są wypełnione spacjami, żeby kopiowanie dawało normalny tekst.
- **Font niewidocznej warstwy:** DejaVu Sans, Arial lub inny TTF. reportlab nie osadza fontów OTF/CFF (np. TeX Gyre).
- **Tryby kolorów przez paletę:** `/Indexed /DeviceRGB 255 <LUT>` zamiast `/DeviceGray`. Dane obrazu bez zmian, więc nie ma strat ani ponownej kompresji, a koszt jest zerowy. Obrazy wstawione przez reportlab siedzą w Form XObject, dlatego `apply_mode` schodzi rekurencyjnie.

### Wektoryzacja (`--vector`)

- **Wybrane podejście: obrys (potrace).** Powiększenie ×4 (bicubic), **lokalny próg** = połowa między papierem a lokalnym poziomem farby (erode 15×15, blur σ = 20, clamp do 170), parametry potrace `-t 4 -a 1.0 -O 0.2`, a kolor konturów to kolor tekstu trybu.
  - *Stały próg* (150–175) rwał jaśniej wydrukowane fragmenty.
- **Zdjęcia zostają rastrem:** `photo_mask` szuka wypełnionych półtonów. Erozja 9×9 usuwa cienkie kreski tekstu (inaczej jasny druk był brany za zdjęcie). Ziarna rosną do całej spójnej figury razem z podpisami, z limitem 25% strony.
- *Odrzucone (porównane z właścicielem): przepisywanie tekstu fontem* (á la ClearScan). Rozpoznane słowa składane fontem Liberation Serif/Sans/Mono, krój dobierany korelacją wyrenderowanego słowa ze skanem, głosowanie per wiersz, fallback do obrysu. Problemy:
  - błędy OCR stają się widocznymi błędami (np. „5.” → „5S.”, indeks „²” → „””),
  - fałszywe kursywy i pogrubienia, bo druk książki jest cięższy niż Liberation Serif i korelacja preferowała Bold,
  - mieszanka dwóch krojów tam, gdzie część słów zostaje obrysem.

  Właściciel uznał obrys za „ewidentnie lepszy”. Nie wracać do tego bez wyraźnej prośby.
- *Odrzucone: prostowanie zdjęć z aparatu* (`page-dewarp`). Na surowych zdjęciach rozkładówek mocno zniekształcało strony. Prostowanie zostawiamy aplikacji (vFlat robi to dobrze); skrypt zakłada już wyprostowane strony.

## 7. Znane ograniczenia

- Jakość jest ograniczona źródłem: ~220 dpi z aplikacji. Bardzo cienkie szeryfy mogą się przy `--vector` lekko zaokrąglić.
- OCR na odręcznych podpisach rysunków daje śmieciowe znaki w warstwie tekstu (niewidoczne, ale wychodzą przy wyszukiwaniu i kopiowaniu).
- Jeśli PDF z aplikacji ma własną warstwę OCR (vFlat dodaje ją czasem na pierwszych stronach), skrypt ją pomija: bierze tylko obraz strony.
- W trybie `night` zdjęcia wychodzą jako negatyw (paleta odwraca jasność).
- Wspólne płótno liczone jest w obrębie jednego przebiegu. Rozdziały przetwarzane osobno mogą mieć minimalnie różne rozmiary stron.
- `photo_mask` jest heurystyką: ciemne, gęste schematy lub tabele z szarym tłem mogą zostać uznane za zdjęcie (zostaną rastrem, co jest bezpieczne).
- Rozmiar: ~0,5 MB/stronę bezstratnie, ~0,75 MB z `--vector`.

## 8. Backlog (propozycje, wg priorytetu)

1. **Zakładki i spis treści:** wykrywanie nagłówków rozdziałów/sekcji z hOCR (np. linie bezszeryfowe, większe, z numeracją `14L.1.1`) → zakładki PDF (pikepdf `OutlineItem`).
2. **`--split-every N` / `--split-by-chapter`:** dzielenie dużych przebiegów na mniejsze pliki.
3. **Stałe płótno między przebiegami:** opcja `--canvas WxH` albo plik stanu, żeby osobne rozdziały miały identyczny rozmiar stron.
4. **Zdjęcia w trybie night bez negatywu:** dla obszarów `photo_mask` osobny obraz w normalnej palecie.
5. **Wydajność:** równoległe `clean_page` (ProcessPool); dziś równoległy jest tylko OCR.
6. **`pyproject.toml`** z entry pointem i publikacja jako pakiet (opcjonalnie).
7. Lepsze ignorowanie śmieciowego OCR w rysunkach (np. pomijanie słów z niską pewnością wewnątrz `photo_mask` lub obszarów rysunków).

## 9. Jak weryfikować zmiany

- `python -m pytest -q tests`: test end-to-end na syntetycznym skanie (wszystkie tryby i `--vector`; sprawdza liczbę stron, równy rozmiar stron, paletę Indexed, obecność warstwy OCR i krzywych wektorowych).
- Wizualnie: `pdftoppm -r 300 -f 1 -l 1 -png wynik.pdf podglad` i oglądanie przy powiększeniu krawędzi liter (mają być miękkie w trybie rastrowym, gładkie w `--vector`), cienia grzbietu (ma zniknąć) i nagłówków (ta sama wysokość na wszystkich stronach).
- Zaznaczanie tekstu: pomocne jest tymczasowe przełączenie `setTextRenderMode(3)` na `0` w `build_pdf`, żeby zobaczyć warstwę OCR na czerwono nad skanem.
- **Do testów używaj wyłącznie danych syntetycznych lub skanów, które właściciel dostarczy lokalnie i które nie trafią do repo.**
