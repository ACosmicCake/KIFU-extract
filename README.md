# KIFU

Turns the PDF of a go book, scanned or digital, into something you can study on
a board: try each problem, step through the book's answers and diagrams, and
ask KataGo about any position. It runs on your own computer, in
your browser, without an account or an internet connection.

## Start

Double-click **`Start KIFU.bat`** (or run `python app.py`). The browser opens at
<http://127.0.0.1:8371/>. Keep the black window open while you use the app.

You need:

- Python 3.9+; the start file installs the packages in `requirements.txt`
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract), for reading books
  (found in its default Windows folder or on the `PATH`; else set `TESSERACT_CMD`)
- KataGo, for live feedback. If you have [KaTrain](https://github.com/sanderland/katrain),
  its files in `~/.katrain` are found automatically. Otherwise set the paths under
  the **KataGo** button. Everything else works without it.

## The three screens

**Library** – drop in a PDF. Reading takes a few minutes, once per book, and can
be stopped and resumed. *Export SGF files* saves the whole book for other programs.

**Study** – click the board to answer the problem; the app says whether that is
in the book and plays the opponent's reply. Then open the book's answers and step
through them. Mentions such as "Problem 130" are links.

- *KataGo's moves* and *Territory* draw KataGo's view on the board. Below it you
  see who leads, and how many points the move on the board costs.
- *KataGo plays it out* continues from the position on the board in a style of
  your choice, then explains what the line achieves: best, simple, territory,
  influence, or as a 9-dan, 1-dan, 5-kyu or 1990s professional would play.
- *Play 8 more moves* extends KataGo's line as often as you like.
- Click the board during any line to try your own move.
- Lessons ("Dia. 3", "Figure 2") appear under *Diagrams* next to the problems.

| Key | | Key | |
|---|---|---|---|
| ← → | step through the line | N, P | next, previous problem |
| Home, End | first, last move | R | revisit later |
| H | KataGo's moves | T | territory |

**Review** – the page scan next to what the app read, uncertain diagrams first.
Correct a stone, number, letter or text, and Study and the exports follow.

Books, progress and corrections are kept in the `data` folder.

## About KataGo's judgements

The book gives no komi, so 6.5 points and Japanese rules are assumed; compare
moves rather than trusting the exact lead. Styles follow the idea of KaTrain's
AI strategies, except that a move costing more than about three points is never
chosen for its style alone. The player styles use KataGo's human-style network
and show likely moves, mistakes included. The explanations are put together from
KataGo's numbers before and after the line, not written by a teacher.

The first start on a new graphics card takes a few minutes of tuning.

## SGF files without the app

```bash
python pdf_to_sgf.py Get_Strong_at_Attacking.pdf [output_dir] [first_page-last_page]
```

## How a page is read

1. Diagrams are found by their grid lines, straightened and brought to one
   scale. Partial diagrams are placed by checking which sides are real board
   edges, with the star points as a second opinion. 9x9 and 13x13 boards work.
2. Each intersection is classified as empty, black or white. Numbers, letters
   and marks are read by a small network (`glyphs.npz`, see `tools/`).
3. Captions and explanations come from the PDF's text layer, or from Tesseract
   (English) where there is none. Two-page spreads are split.
4. Answers are compared with their problem: numbered stones become moves, other
   new stones become setup, and notes such as "8: connects at 1" are applied.
   Whatever was unclear is listed in Review.

## Code

| File | |
|---|---|
| `boards.py` | finds and reads the diagrams on a page |
| `pdf_to_sgf.py` | captions and texts, assembles problems, writes SGF |
| `library.py` | stored books, corrections, progress |
| `engine.py` | KataGo: analysis, styles, explanations |
| `app.py` | the local web server |
| `web/` | the interface |
| `tests/` | `python -m unittest discover tests` |
