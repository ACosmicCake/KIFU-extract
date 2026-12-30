"""Read the go diagrams of a book (PDF) into problems, answers and examples,
and write them as SGF files.

  1. boards.py finds the diagrams on each page and reads their stones,
  2. captions and explanations come from the PDF's text layer, or from
     Tesseract where there is none,
  3. assemble() puts the diagrams of all pages together: problems with their
     answers ("Problem 12", "Answer 12: atari", "12. Failure") and, in books
     that teach with "Dia. 3" or "Figure 2", examples to step through.

An answer is compared with its problem: numbered stones become the moves,
other new stones become setup stones.
"""
import difflib
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import fitz
import numpy as np
import pytesseract

from boards import DPI, read_boards, render

SCALE = DPI / 72.0

# One thread per Tesseract call: pages already run in parallel.
os.environ.setdefault("OMP_THREAD_LIMIT", "1")

if os.name == "nt" and not os.environ.get("TESSERACT_CMD"):
    default_tesseract = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.path.exists(default_tesseract):
        pytesseract.pytesseract.tesseract_cmd = default_tesseract
if os.environ.get("TESSERACT_CMD"):
    pytesseract.pytesseract.tesseract_cmd = os.environ["TESSERACT_CMD"]


# ---------------------------------------------------------------------------
# Captions
# ---------------------------------------------------------------------------

PROBLEM = r"(?:Problem|Prob|Question|Exercise|Puzzle|Quiz|Test)s?\.?"
ANSWER = r"(?:Answer|Solution)s?(?:\s+to)?(?:\s+Problem)?"
DIAGRAM = r"(?:(?:Reference|Ref\.?)\s+)?(?P<word>Diagram|Diag|Dia|Figure|Fig|Variation|Var|Example|Chart)\s*[.,]?"
SIDE = r"(?P<side>Black|White)\s+to\s+(?:play|move|live|kill|win)"
TITLES = r"(?:Correct|Failure|Variation|Continuation|Wrong|Right|Success|Mistake|Refutation)"

CAPTIONS = [(kind, re.compile(pattern, re.IGNORECASE)) for kind, pattern in (
    ("problem", rf"^{PROBLEM}\s*(?P<num>\d+)\s*[.,:]?\s*{SIDE}"),
    ("problem", rf"^(?P<num>\d+)\s*[.,:)]?\s*{SIDE}"),
    ("answer", rf"^{PROBLEM}\s*(?P<num>\d+)\s*(?:[:;]\s*|\.\s*(?={TITLES}))(?P<title>[A-Z].*)$"),
    ("answer", rf"^{ANSWER}\s*(?P<num>\d+)\s*(?:[:;.]\s*(?P<title>\S.*))?$"),
    ("answer", rf"^(?P<num>\d+)\s*[.,:)]?\s*(?P<title>{TITLES}\b.*)$"),
    ("side", rf"^{SIDE}\W*$"),
    ("bare", rf"^(?P<title>(?:Correct Answer|Failure|Variation|Continuation|Wrong Answer)(?:\s+\d+)?)\W*$"),
    ("diagram", rf"^{DIAGRAM}\s*(?P<num>\d+\b|[IlL|\]!](?=[\s.,:]|$))\s*(?P<title>.*)$"),
    ("heading", rf"^{PROBLEM}\s*(?P<num>\d+)\W*$"),
)]
HEADING = CAPTIONS[-1][1]
ANSWER_HEADING = re.compile(rf"^{ANSWER}\s*(?P<num>\d+)\W*$", re.IGNORECASE)
PASSAGE = re.compile(rf"^{DIAGRAM}\s*(?P<num>\d+)\b(?P<rest>.*)$", re.IGNORECASE)
WORDS = {"diagram": "Dia.", "diag": "Dia.", "dia": "Dia.", "figure": "Fig.", "fig": "Fig.", "var": "Variation"}


def read_caption(text):
    """What a line says about a diagram: a dict with its kind, or None."""
    text = re.sub(r"^[\W_]+", "", text)  # specks in front
    for kind, pattern in CAPTIONS:
        m = pattern.match(text)
        if not m:
            continue
        g = m.groupdict()
        num = g.get("num")
        out = {"kind": kind, "bare_number": text[:1].isdigit(), "num": (int(num) if num.isdigit() else 1) if num else None, "title": spell_title(g.get("title") or ""),
               "turn": g["side"][0].upper() if g.get("side") else None}
        if kind == "diagram":
            out["label"] = diagram_label(g["word"], out["num"])
            out["title"] = spell_title(re.sub(r"^[\s.,:;(]+|[\s).|]+$", "", out["title"]))
            if len(out["title"]) > 60 or len(out["title"].split()) > 6:  # a sentence that mentions a diagram
                return None
            if re.match(r"for\b|\W|\d+\s*[-\u2013]\s*\d+\W*$", out["title"]) or len(re.findall(r"[a-z]{3}", out["title"])) == 0:
                out["title"] = ""
        return out
    return None


def spell_title(title):
    """Titles are printed small and in italics: "Fatlure" is "Failure"."""
    m = re.match(r"([A-Za-z]{5,12})(.*)$", title.strip())
    if not m:
        return title.strip()
    known = {w.lower(): w for w in ("Correct", "Failure", "Variation", "Continuation", "Wrong", "Reference", "Solution")}
    close = difflib.get_close_matches(m.group(1).lower(), known, 1, 0.7)
    word = m.group(1) if not close or m.group(1).lower() == close[0] else known[close[0]]
    return (word + m.group(2)).strip()


def diagram_label(word, num):
    word = word.lower().rstrip(".")
    return f"{WORDS.get(word, word.capitalize())} {num}"


def turn_in(text):
    """Whose move a question is about: "How should White respond?" -> "W"."""
    m = (re.search(r"\b(Black|White)\b\s+to\b", text)
         or re.search(r"(?i:How|What|Where|Which|Can|Does)\b[^.?!]*?\b(Black|White)\b(?!['’])", text))
    return m.group(1)[0] if m else None


# ---------------------------------------------------------------------------
# Text of a page. A word is (x0, y0, x1, y1, text, line id), in points.
# ---------------------------------------------------------------------------

def clean_text(s):
    s = re.sub(r"\s+", " ", s).strip()
    s = s.replace("\ufb00", "ff").replace("\ufb01", "fi").replace("\ufb02", "fl").replace("\ufb03", "ffi").replace("\ufb04", "ffl")
    s = s.replace(" \ufffd ", " \u2014 ").replace("\ufffd", "'")
    return s


def page_words(page):
    words = [(x0, y0, x1, y1, clean_text(w), (block, line)) for x0, y0, x1, y1, w, block, line, *_ in page.get_text("words")]
    # The foot of the page holds only its number, which text layers garble ("ee").
    footer = page.rect.height * 0.947
    foot = [w for w in words if w[1] >= footer]
    if sum(len(w[4]) for w in foot) <= 14 * (2 if page.rect.width > page.rect.height else 1):
        words = [w for w in words if w[1] < footer]
    return words


def tesseract(call, image, config, **more):
    """Run Tesseract, but do not let one odd picture stop the whole book."""
    try:
        return call(image, config=config, timeout=90, **more)
    except RuntimeError as e:
        if isinstance(e, pytesseract.TesseractError) or "timeout" in str(e).lower():
            return None
        raise


def ocr_words(page, x0, x1, boxes):
    """Words of a page part that has no text layer, read with Tesseract. The
    diagrams are blanked out first; they only confuse it."""
    zoom = 240 / 72  # finer only makes it slower
    gray = render(page, zoom, fitz.Rect(x0, 0, x1, page.rect.height))
    for b in boxes:
        a = [int(v * zoom) for v in (b[0] - x0 - 3, b[1] - 3, b[2] - x0 + 3, b[3] + 3)]
        gray[max(0, a[1]):max(0, a[3]), max(0, a[0]):max(0, a[2])] = 255
    data = tesseract(pytesseract.image_to_data, gray, "--psm 3", output_type=pytesseract.Output.DICT) or {"text": []}
    words = []
    for i, text in enumerate(data["text"]):
        text = clean_text(text)
        if text and float(data["conf"][i]) > 25:
            x, y = x0 + data["left"][i] / zoom, data["top"][i] / zoom
            words.append((x, y, x + data["width"][i] / zoom, y + data["height"][i] / zoom, text,
                          (data["block_num"][i], data["par_num"][i] * 1000 + data["line_num"][i])))
    footer = page.rect.height * 0.947
    if sum(len(w[4]) for w in words if w[1] >= footer) <= 14:
        words = [w for w in words if w[1] < footer]
    return words


def make_line(words):
    words = sorted(words)
    return {"text": clean_text(" ".join(w[4] for w in words)),
            "bbox": (min(w[0] for w in words), min(w[1] for w in words), max(w[2] for w in words), max(w[3] for w in words)),
            "words": words}


def lines_in(words, x0, x1, y0, y1):
    """Rebuild text lines from the words whose centre lies in a rectangle.
    (The OCR layer often joins lines of neighbouring columns into one.)"""
    sel = sorted((w for w in words if x0 <= (w[0] + w[2]) / 2 <= x1 and y0 <= (w[1] + w[3]) / 2 <= y1),
                 key=lambda w: (w[1] + w[3]) / 2)
    rows = []
    for w in sel:
        yc = (w[1] + w[3]) / 2
        if rows and yc - rows[-1][0] < 4:
            rows[-1][1].append(w)
        else:
            rows.append((yc, [w]))
    return [make_line(ws) for _, ws in rows]


def segments(line, gap=14):
    """Split a line where a wide gap shows that two texts share it."""
    parts = [[line["words"][0]]]
    for w in line["words"][1:]:
        if w[0] - parts[-1][-1][2] > gap:
            parts.append([])
        parts[-1].append(w)
    return [make_line(p) for p in parts] if len(parts) > 1 else [line]


def paragraph(words, x0, x1, top, max_gap=8):
    """The paragraph of text starting just below `top` in the column x0..x1."""
    out, bottom = [], top
    for l in lines_in(words, x0, x1, top, float("inf")):
        c = read_caption(l["text"])
        if l["bbox"][1] - bottom > max_gap or (c and c["kind"] != "side") or PASSAGE.match(l["text"]):
            break
        out.append(l["text"])
        bottom = l["bbox"][3]
    return join(out)


def join(lines):
    text = re.sub(r"(\w)- (\w)", r"\1\2", " ".join(lines))
    text = re.sub(r"\s+[|_~]+(?=\s|$)", "", text).strip()
    # Specks after the last sentence are read as a stray letter or two.
    return re.sub(r"(?<=[.?!])\s+[^A-Z\s.?!]{1,3}$", "", text)


def norm(text):
    return re.sub(r"\W", "", text).lower()


def passages(words):
    """The parts of the running text that explain a diagram by its number:
    [("Dia. 3", "In the first one, White plays atari at 7 ..."), ...]."""
    lines, order = {}, []
    for w in words:
        if w[5] not in lines:
            order.append(w[5])
        lines.setdefault(w[5], []).append(w)
    out, last = [], None
    for key in order:
        l = make_line(lines[key])
        height = l["bbox"][3] - l["bbox"][1]
        m = PASSAGE.match(l["text"])
        c = read_caption(l["text"])
        if m and (len(m.group("rest").strip(" .:,")) > 3 or not c):
            out.append([diagram_label(m.group("word"), int(m.group("num"))), [re.sub(r"^[\s.,:;]+", "", m.group("rest"))]])
        elif c and c["kind"] != "side":
            last = None
            out.append(None)
            continue
        elif out and out[-1] and last:
            jump = l["bbox"][1] - last[3]
            if -2 * height < jump < 1.6 * height or jump < -100:  # next line, or the next column
                out[-1][1].append(l["text"])
            else:
                out.append(None)
        last = l["bbox"]
    told = [(p[0], join(p[1]), True) for p in out if p and len(join(p[1])) > 12]
    return told + mentions([join([make_line(lines[k])["text"] for k in order])], {label for label, *_ in told})


def mentions(texts, known):
    """Where the text speaks of "Dia. 3" in the middle of a paragraph: from
    that sentence up to the one about another diagram."""
    out = []
    for text in texts:
        spots = [(m.start(), diagram_label(m.group("word"), int(m.group("num")))) for m in re.finditer(DIAGRAM + r"\s*(?P<num>\d+)\b", text, re.IGNORECASE)]
        for i, (at, label) in enumerate(spots):
            if label in known:
                continue
            known.add(label)
            start = max((m.end() for m in re.finditer(r"[.?!]['\u201d\u2019)]?\s+(?=[A-Z])", text[:at])), default=0)
            end = next((a for a, other_label in spots[i + 1:] if other_label != label), len(text))
            ends = [m.end() for m in re.finditer(r"[.?!](?=\s|$)", text[start:end])]
            part = text[start:start + ends[-1]] if ends else text[start:end]
            if len(part) > 25:
                out.append((label, part[:900].strip(), False))
    return out


def text_columns(boxes, x0, x1):
    """Horizontal extent of the text column belonging to each board: the half
    of the page it is in, or, when three diagrams share a row, the space up to
    the midpoints between it and its neighbours."""
    cols = []
    for b in boxes:
        row = sorted((o for o in boxes if abs(o[1] - b[1]) < 60 or abs(o[3] - b[3]) < 20), key=lambda o: o[0])
        if len(row) >= 3:
            k = row.index(b)
            left = (row[k - 1][2] + b[0]) / 2 if k > 0 else x0
            right = (b[2] + row[k + 1][0]) / 2 if k + 1 < len(row) else x1
        else:
            mid, quarter = (x0 + x1) / 2, (b[2] - b[0]) / 4
            if b[0] < mid - quarter and b[2] > mid + quarter:  # centred on the page
                left, right = x0, x1
            else:
                left, right = (x0, mid) if (b[0] + b[2]) / 2 < mid else (mid, x1)
        cols.append((left, right))
    return cols


def ocr_captions(page, x0, y0, x1, y1):
    """Captions printed in a part of the page that the text layer misses."""
    clip = fitz.Rect(x0, y0, x1, y1) & page.rect
    if clip.is_empty or clip.height < 6:
        return []
    text = tesseract(pytesseract.image_to_string, render(page, 330 / 72, clip), "--psm 6") or ""
    lines = [clean_text(raw) for raw in text.splitlines()]
    return [(read_caption(t), t) for t in lines if t and read_caption(t)]


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

def analyse_page(args):
    try:
        return _analyse_page(*args)
    except Exception as e:  # keep going; report which page failed
        print(f"  page {args[1] + 1}: failed: {e!r}")
        return args[1], None


def _analyse_page(pdf_path, page_num):
    """Everything on a page: (page number, {"diagrams": [...], "passages": [...]})."""
    with fitz.open(pdf_path) as doc:
        page = doc[page_num]
        boards = [b for b in read_boards(page) if b["stones"]]
        width, height = page.rect.width, page.rect.height
        text = page_words(page)
        halves = [(0, width / 2), (width / 2, width)] if width > 1.15 * height else [(0, width)]  # a two-page spread
        out = {"diagrams": [], "passages": []}
        for side, (x0, x1) in enumerate(halves):
            mine = [b for b in boards if x0 <= (b["box"][0] + b["box"][2]) / 2 < x1]
            words = [w for w in text if x0 <= (w[0] + w[2]) / 2 < x1]
            if sum(len(w[4]) for w in text) < 25:
                words = ocr_words(page, x0, x1, [b["box"] for b in mine]) if mine or page.get_images() or page.get_drawings() else []
            # Numbers printed on the stones are not text.
            words = [w for w in words if not any(b["box"][0] - 6 < (w[0] + w[2]) / 2 < b["box"][2] + 6
                                                 and b["box"][1] - 6 < (w[1] + w[3]) / 2 < b["box"][3] + 3 for b in mine)]
            found = analyse_leaf(page, words, mine, x0, x1)
            for d in found["diagrams"]:
                d.update(page=page_num, pos=(d["box"][1] + side * 10000, d["box"][0]))
            out["diagrams"] += found["diagrams"]
            out["passages"] += found["passages"]
        return page_num, out


def analyse_leaf(page, words, boards, x0, x1):
    """Pair the diagrams of one printed page with their captions and texts."""
    boxes = [b["box"] for b in boards]
    everything = [s for l in lines_in(words, x0, x1, 0, float("inf")) for s in segments(l)]
    headings = [(l["bbox"], int(m.group("num")), bool(ANSWER_HEADING.match(l["text"])))
                for l in everything for m in [HEADING.match(l["text"]) or ANSWER_HEADING.match(l["text"])] if m]
    answers_page = any(re.match(r"\W*(?:Answers?|Solutions?)\b(?!\s*\d)", l["text"], re.IGNORECASE) for l in everything[:3])
    told = passages(words)
    columns = text_columns(boxes, x0, x1)

    def captions(box, column, top, bottom):
        """The captions between two heights that stand by a board."""
        bx0, _, bx1, _ = box
        zone = (max(column[0], bx0 - 60), min(column[1], bx1 + 60))
        found = []
        for line in lines_in(words, *column, top, bottom):
            for s in segments(line):
                middle = (s["bbox"][0] + s["bbox"][2]) / 2
                if zone[0] <= middle <= zone[1] or min(s["bbox"][2], bx1) - max(s["bbox"][0], bx0) > 0.5 * (bx1 - bx0):
                    c = read_caption(s["text"])
                    if c:
                        found.append((c, s))
        return found

    # Some captions could belong to the diagram above or below them. A page
    # does it one way for all: see which way gives more diagrams a caption.
    def plain(c):
        return c["kind"] in ("diagram", "heading") or (c["kind"] == "answer" and not c["title"]) or (c["kind"] == "problem" and c["bare_number"])

    over, under = [], []
    for box, column in zip(boxes, columns):
        over += [(box[1] - s["bbox"][3], c["kind"]) for c, s in captions(box, column, box[1] - 32, box[1] + 4) if plain(c)][-1:]
        under += [s["bbox"][1] - box[3] for c, s in captions(box, column, box[3] - 4, box[3] + 32) if plain(c)][:1]
    if under:  # a heading over a diagram that has its own caption below is just a heading
        over = [x for x in over if x[1] != "heading"]
    over = [x[0] for x in over]
    captions_above = len(over) > len(under) or (len(over) == len(under) and sum(over) < sum(under))

    diagrams = []
    for board, box, column in zip(boards, boxes, columns):
        cx0, cx1 = column
        bx0, by0, bx1, by1 = box
        below = captions(box, column, by1 - 5, by1 + 35)
        side = next((c for c, _ in below if c["kind"] == "side"), None)
        below = [x for x in below if x[0]["kind"] not in ("side", "heading") and not (captions_above and plain(x[0]))
                 and not (x[0]["kind"] == "problem" and not x[0]["bare_number"])]
        above = [x for x in captions(box, column, by0 - 75, by0 + 5) if x[0]["kind"] in ("problem", "heading", "answer", "diagram")][-1:]
        if above:
            c, s = above[0]
            if (c["kind"] == "answer" and c["title"]) or (plain(c) and c["kind"] != "heading" and not captions_above):
                above = []  # that belongs to the diagram above this one
        if not below and not above and not side:
            read = ocr_captions(page, max(x0, bx0 - 25), by1 + 1, min(x1, bx1 + 25), by1 + 30)
            side = next((c for c, _ in read if c["kind"] == "side"), None)
            read = [c for c, _ in read if c["kind"] not in ("side", "heading") and not (captions_above and plain(c))]
            if not read and not side and not (over or under) or captions_above:
                read = [c for c, _ in ocr_captions(page, max(x0, bx0 - 25), by0 - 30, min(x1, bx1 + 25), by0 - 1) if c["kind"] != "side"][-1:]
                if read:
                    above = [(read[0], None)]
            elif read:
                below = [(read[0], None)]

        text = notes = ""
        caption, line = below[0] if below else above[0] if above else (None, None)
        if line and below:
            text = paragraph(words, cx0, cx1, line["bbox"][3])
            under = lines_in(words, bx0 - 5, bx1 + 5, by1 - 5, line["bbox"][1] - 1) + lines_in(words, bx0 - 5, bx1 + 5, line["bbox"][3] - 1, line["bbox"][3] + 14)[:1]
            notes = join([l["text"] for l in under if NOTE_LINE.search(l["text"]) or l["bbox"][3] <= line["bbox"][1] + 2])
            if notes and text.startswith(notes):
                text = text[len(notes):].strip()
        elif caption:
            text = paragraph(words, cx0, cx1, by1 - 5, max_gap=25)
        if side:
            text = re.sub(rf"^{SIDE}\W*", "", text or paragraph(words, cx0, cx1, by1 - 5, max_gap=25), flags=re.IGNORECASE)
        if caption and caption["kind"] == "answer" and not text:
            # The caption is repeated as a header beside the board, or garbled
            # below it, and the explanation follows there.
            for a, b in ((x0, (x0 + x1) / 2), ((x0 + x1) / 2, x1)):
                for l in lines_in(words, a, b, 0, float("inf")):
                    c = read_caption(l["text"])
                    if c and c["kind"] == "answer" and (c["num"], norm(c["title"])) == (caption["num"], norm(caption["title"])) and l is not line:
                        text = text or paragraph(words, a, b, l["bbox"][3])
            if not text and not line:
                first = lines_in(words, cx0, cx1, by1 - 5, by1 + 35)[:1]
                text = paragraph(words, cx0, cx1, first[0]["bbox"][3]) if first else ""

        # The heading the diagram stands under ("Problem 73" between diagrams).
        over = [h for h in headings if h[0][1] <= by0 + 0.4 * (by1 - by0)]
        heading = max(over, key=lambda h: h[0][1], default=None)
        beside = ""
        if not text:
            other = [(x0, bx0 - 4), (bx1 + 4, x1)]
            beside = max((join([l["text"] for l in lines_in(words, a, b, by0, by1)]) for a, b in other if b - a > 60), key=len, default="")
        d = {"box": box, "size": board["size"], "fold": board["fold"], "region": board["region"], "sure": board["sure"], "stones": board["stones"],
             "letters": board["letters"], "shapes": board["shapes"], "description": text, "notes": notes, "beside": beside if len(beside) > 30 else "",
             "caption": caption_text(caption, side, heading), "info": dict(caption or {"kind": "none", "num": None, "title": "", "turn": None})}
        if side:
            d["info"]["turn"] = side["turn"]
            if d["info"]["kind"] in ("none", "heading"):
                d["info"]["kind"] = "problem"
        d["info"]["heading"] = heading[1] if heading else None
        d["info"]["answers"] = answers_page or bool(heading and heading[2])
        # "Next" in the explanation often comes with a lower-case letter: 'a'.
        if re.search(r"['‘’`]\s?[a-h]\s?['’`]|\b(?:at|to|or|and|of) [b-h]\b", text + " " + " ".join(t for _, t, _ in told)):
            d["letters"] = {p: t.lower() for p, t in d["letters"].items()}
        else:
            d["letters"] = {p: t.upper() for p, t in d["letters"].items()}
        diagrams.append(d)

    diagrams = mend_numbers(diagrams, told)

    # An explanation whose heading matches no diagram belongs to the one diagram
    # left without text ("Get Strong at Attacking" captions a variation wrongly).
    bare = [d for d in diagrams if d["info"]["kind"] == "answer" and not d["description"]]
    known = {(d["info"]["num"], norm(d["info"]["title"])) for d in diagrams}
    loose = []
    for a, b in ((x0, (x0 + x1) / 2), ((x0 + x1) / 2, x1)):
        for l in lines_in(words, a, b, 0, float("inf")):
            c = read_caption(l["text"])
            if c and c["kind"] == "answer" and c["title"] and (c["num"], norm(c["title"])) not in known:
                text = paragraph(words, a, b, l["bbox"][3])
                if text:
                    loose.append((c["title"], text))
    if len(bare) == 1 and len(loose) == 1:
        bare[0]["description"] = f"[{loose[0][0]}] {loose[0][1]}"
    return {"diagrams": diagrams, "passages": told}


def mend_numbers(diagrams, told):
    """Use the order of the captions on a page to repair misread or missing
    numbers: between 6 and 8 comes 7."""
    diagrams = reading_order([dict(d, page=0, pos=(d["box"][1], d["box"][0])) for d in diagrams])
    infos = [d["info"] for d in diagrams]
    for before, info, after in zip(infos, infos[1:], infos[2:]):
        same = before["kind"] == info["kind"] == after["kind"] and info["kind"] in ("problem", "heading", "diagram", "answer")
        if before["kind"] == after["kind"] != "none" and info["kind"] == "none" and before["num"] is not None and after["num"] == before["num"] + 2:
            info.update(kind=before["kind"], num=before["num"] + 1, **({"label": before["label"]} if "label" in before else {}))
        elif same and before["num"] is not None and after["num"] == before["num"] + 2 and info["num"] != before["num"] + 1:
            info["num"] = before["num"] + 1
    # Diagrams without a readable caption, in a text that explains "Dia. 1",
    # "Dia. 2" ...: the ones left over belong together, in order.
    used = {i["label"] for i in infos if i["kind"] == "diagram"}
    labels = [label for label in dict.fromkeys(label for label, _, named in told if named) if label not in used]
    blank = [i for i in infos if i["kind"] == "none"]
    if blank and len(labels) == len(blank):
        for info, label in zip(blank, labels):
            info.update(kind="diagram", num=int(label.split()[-1]), label=label)
    for d in diagrams:
        info = d["info"]
        if info["kind"] == "diagram":
            info["label"] = f"{info['label'].rsplit(' ', 1)[0]} {info['num']}"
        if info["kind"] != "none":
            d["caption"] = caption_text(info, info if info.get("turn") else None, (None, info["heading"]) if info["heading"] is not None else None)
    return diagrams


NOTE_LINE = re.compile(r"\d.{0,25}\b(?:at|below|above|under|connects?|ko|takes?|elsewhere|tenuki)\b|\b(?:at|connects?|ko)\b.{0,12}\d", re.IGNORECASE)


def caption_text(info, side, heading):
    """A caption in one standard form, which the user can also edit."""
    turn = {"B": "Black", "W": "White"}.get((side or info or {}).get("turn"))
    num = (info or {}).get("num") or (heading[1] if heading and side else None)
    if info and info["kind"] == "answer":
        return f"Problem {num}: {info['title'] or 'Answer'}"
    if info and info["kind"] == "bare":
        return info["title"]
    if info and info["kind"] == "diagram":
        return info["label"] + (f": {info['title']}" if info["title"] else "")
    if num is not None:
        return f"Problem {num}" + (f". {turn} to play" if turn else "")
    return f"{turn} to play" if turn else ""


# ---------------------------------------------------------------------------
# Go rules (only what is needed to replay a sequence)
# ---------------------------------------------------------------------------

def neighbours(p, size=19):
    x, y = p
    for q in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
        if 0 <= q[0] < size and 0 <= q[1] < size:
            yield q


def group_and_liberties(board, p, size=19):
    color = board[p]
    group, libs, todo = {p}, set(), [p]
    while todo:
        for q in neighbours(todo.pop(), size):
            if q not in board:
                libs.add(q)
            elif board[q] == color and q not in group:
                group.add(q)
                todo.append(q)
    return group, libs


def play(board, color, p, size=19):
    board[p] = color
    for q in neighbours(p, size):
        if board.get(q) == other(color):
            group, libs = group_and_liberties(board, q, size)
            if not libs:
                for s in group:
                    del board[s]


def sgf_point(p):
    return "abcdefghijklmnopqrs"[p[0]] + "abcdefghijklmnopqrs"[p[1]]


def board_point(p, size=19):
    """Board coordinates as players write them: (16, 3) -> "R16"."""
    return "ABCDEFGHJKLMNOPQRST"[p[0]] + str(size - p[1])


def other(color):
    return "W" if color == "B" else "B"


# ---------------------------------------------------------------------------
# From diagrams to problems
# ---------------------------------------------------------------------------

# Diagram notes for moves that cannot be shown on the board, e.g. "8: connects
# at 1" or "Black 5: connects below 3" (played where an earlier stone was).
NOTE_RE = re.compile(r"(\d{1,3})\s*[:;,]?\s*(?:[A-Za-z]+\s+){0,3}?(at|below|under|above|left of|right of)\s+(\d{1,3})\b")
NOTE_OFFSETS = {"at": (0, 0), "below": (0, 1), "under": (0, 1), "above": (0, -1), "left of": (-1, 0), "right of": (1, 0)}


def build_sequence(initial, diagram, region, notes, issues, edited=False, size=19):
    """Turn an answer diagram into (setup_black, setup_white, removed, moves);
    moves are (number, colour, point), point None for a move not on the diagram.
    Anything uncertain is described in `issues`. A diagram the user `edited` is
    taken at its word: its numbers are not second-guessed."""
    numbered = {}
    unread = []
    for p, s in diagram.items():
        if s["num"] is not None:
            numbered.setdefault(s["num"], []).append((p, s["color"]))
        elif s["labelled"]:
            unread.append((p, s["color"], None))
            issues.append(f"The number on the stone at {board_point(p, size)} could not be read")

    # Colour of the stones with odd numbers, by majority vote.
    votes = {"B": 0, "W": 0}
    for n, entries in numbered.items():
        for _, c in entries:
            votes[c if n % 2 else other(c)] += 1
    odd_color = "B" if votes["B"] >= votes["W"] else "W"

    def color_of(n):
        return odd_color if n % 2 else other(odd_color)

    moves = {}
    for n, entries in sorted(numbered.items()):
        good = [e for e in entries if e[1] == color_of(n)]
        if len(good) == 1 and len(entries) == 1:
            moves[n] = good[0][0]
        else:
            # A misread, or a number repeated from an earlier diagram for
            # context: decide below which stone (if any) is this move.
            unread.extend((p, c, n) for p, c in entries)
            if len(entries) > 1:
                issues.append(f"The number {n} appears on {len(entries)} stones")
            else:
                issues.append(f"Move {n} at {board_point(entries[0][0], size)} has the wrong colour for its number")

    for n, where, m in NOTE_RE.findall(notes):
        n, m = int(n), int(m)
        if n not in moves and m in moves:
            dx, dy = NOTE_OFFSETS[where]
            moves[n] = (moves[m][0] + dx, moves[m][1] + dy)

    if moves or unread:
        # Unread labels fill the holes in the numbering, then extend it.
        n = min(moves) if moves and min(moves) > len(unread) + 1 else 1
        while unread and (n <= max(moves, default=0) or any(u[1] == color_of(n) for u in unread)):
            cands = [u for u in unread if u[1] == color_of(n)]
            if n not in moves and cands:
                # Prefer a stone read as this number, then the one closest
                # to the neighbouring moves.
                near = [moves[k] for k in (n - 1, n + 1) if k in moves]
                best = min(cands, key=lambda u: (u[2] != n, sum(abs(u[0][0] - q[0]) + abs(u[0][1] - q[1]) for q in near)))
                moves[n] = best[0]
                unread.remove(best)
            n += 1
        if unread:
            issues.append("Shown without a number: " + ", ".join(board_point(u[0], size) for u in unread))

    # A last move standing apart from the rest, with a hole of its parity
    # earlier on, is a misread number (e.g. 16 read as 18).
    while len(moves) > 1 and not edited:
        top = max(moves)
        holes = [n for n in range(min(moves), top) if n not in moves and n % 2 == top % 2]
        if top - 1 in moves or not holes:
            break
        issues.append(f"Read as {top} but taken as move {holes[0]}, at {board_point(moves[top], size)}")
        moves[holes[0]] = moves.pop(top)

    move_points = set(moves.values())
    setup_b = {p for p, s in diagram.items() if s["color"] == "B" and p not in move_points and initial.get(p) != "B"}
    setup_w = {p for p, s in diagram.items() if s["color"] == "W" and p not in move_points and initial.get(p) != "W"}
    for p, c, _ in unread:  # still unexplained: show them as setup stones
        (setup_b if c == "B" else setup_w).add(p)

    # Replay to find which initial stones vanish without being captured.
    position = {p: c for p, c in initial.items() if p not in setup_b and p not in setup_w}
    position.update({p: "B" for p in setup_b})
    position.update({p: "W" for p in setup_w})
    start = dict(position)
    seq = []
    cleared = set()  # starting stones that the diagram replays as numbered moves
    if moves:
        for n in range(min(moves), max(moves) + 1):
            seq.append((n, color_of(n), moves.get(n)))
            if n not in moves:
                issues.append(f"Move {n} is not on the diagram; written as a pass")
                continue
            p = moves[n]
            if p in position and position[p] == start.get(p):
                # e.g. the problem diagram already shows "Black has invaded at 1"
                # and the answer numbers that stone again
                cleared.add(p)
                del position[p]
            play(position, color_of(n), p, size)
    c0, r0, ncols, nrows = region
    removed = cleared | {p for p in start if p not in diagram and p in position
                         and c0 <= p[0] < c0 + ncols and r0 <= p[1] < r0 + nrows}
    return setup_b, setup_w, removed, seq


def shift(d, col, row):
    """The same diagram, lying elsewhere on the board."""
    dx, dy = col - d["region"][0], row - d["region"][1]
    move = lambda items: {(x + dx, y + dy): v for (x, y), v in items.items()}
    return dict(d, stones=move(d["stones"]), letters=move(d["letters"]), shapes=move(d.get("shapes", {})), region=(col, row) + tuple(d["region"][2:]))


def align(problem, d):
    """Lay an answer whose place on the board was a guess where it fits its
    problem best."""
    if d.get("sure", True) or d.get("edited") or d.get("size", 19) != problem.get("size", 19):
        return d
    size = d.get("size", 19)
    spots = [shift(d, c, r) for c in range(size - d["region"][2] + 1) for r in range(size - d["region"][3] + 1)]
    best = max(spots, key=lambda s: (position_match(problem, s) or 0) * min(1, overlap(problem, s) / 4))
    return dict(best, sure=True) if (position_match(problem, best) or 0) >= 0.7 else d


def overlap(problem, d):
    return sum(d["stones"].get(p, {}).get("color") == s["color"] for p, s in problem["stones"].items())


def position_match(problem, diagram):
    """Fraction of the problem's stones (within the diagram's visible part)
    that the answer diagram shows too."""
    if problem is None or problem.get("size", 19) != diagram.get("size", 19):
        return None
    c0, r0, ncols, nrows = diagram["region"]
    stones = [(p, s["color"]) for p, s in problem["stones"].items()
              if c0 <= p[0] < c0 + ncols and r0 <= p[1] < r0 + nrows]
    if not stones:
        return None
    return sum(diagram["stones"].get(p, {}).get("color") == c for p, c in stones) / len(stones)


def reading_order(diagrams):
    """Sort diagrams page by page, row by row, left to right."""
    out = []
    for page in sorted({d["page"] for d in diagrams}):
        rest = sorted((d for d in diagrams if d["page"] == page), key=lambda d: d["pos"])
        while rest:
            top = rest[0]["pos"][0]
            row = [d for d in rest if d["pos"][0] - top < 60]
            rest = [d for d in rest if d["pos"][0] - top >= 60]
            out.extend(sorted(row, key=lambda d: d["pos"][1]))
    return out


def understand(d):
    """The caption's meaning. A caption the user corrected counts as it reads."""
    if d.get("edited") or "info" not in d:
        info = read_caption(d["caption"]) or {"kind": "none", "num": None, "title": "", "turn": None}
        return dict(d.get("info") or {}, **info)
    return d["info"]


def assemble(diagrams, passages=()):
    """Group the diagrams of a book into problems with their answers, and
    examples. `passages` are (page, label, text). Returns (items, messages);
    points are SGF coordinates ("qd")."""
    messages, items = [], []   # items: raw diagrams with an "answers" list
    by_num = {}

    def add(d, kind, **more):
        item = dict(d, item=kind, answers=[], **more)
        items.append(item)
        return item

    def find(num, d):
        """The problem an answer belongs to. Numbers may start again in every
        chapter, so among several, the position decides."""
        options = by_num.get(num, [])
        if len(options) < 2:
            return options[-1] if options else None
        return max(reversed(options), key=lambda p: round(position_match(p, align(p, d)) or 0, 1))

    last = None   # the problem answered last
    waiting = []
    for d in reading_order(diagrams):
        d = dict(d, issues=list(d.get("issues", [])))
        info = understand(d)
        kind, num, title = info["kind"], info["num"], info["title"]
        under = info.get("heading")
        if kind == "heading":
            kind = "problem"
        if kind == "problem":
            num = num if num is not None else under
            if info.get("answers") and not d.get("edited"):
                kind, title = "answer", title or "Answer"
        if kind == "problem":
            d["turn"], d["num"] = info.get("turn"), num
            item = add(d, "problem")
            if num is not None:
                by_num.setdefault(num, []).append(item)
            continue
        if kind == "bare" and last is not None and d["page"] - last[1] <= 1:
            kind, num = "answer", last[0]
        if kind in ("diagram", "none") and under is not None and not d.get("edited"):
            # "Dia. 2: Failure" under the heading "Problem 73" on an answer page
            p = find(under, d)
            if p is not None and (info.get("answers") or (position_match(p, align(p, d)) or 0) >= 0.8) and p["page"] != d["page"]:
                kind, num, title = "answer", under, title or d["caption"] or "Answer"
        if kind == "none" and last is not None and last[1] == d["page"] and not d.get("edited"):
            # No readable caption, beside an answer and showing its problem.
            p = find(last[0], d)
            if p is not None and len(p["stones"]) >= 4 and (position_match(p, align(p, d)) or 0) >= 0.85:
                kind, num, title = "answer", last[0], "Another diagram"
        if kind == "answer":
            d["title"], d["num"] = title or "Answer", num
            last = (num, d["page"])
            waiting.append(d)
            continue
        add(d, "example")

    for d in waiting:
        p = find(d["num"], d)
        if p is None:
            add(d, "example")
            continue
        d = align(p, d)
        fit = position_match(p, d)
        if not d.get("edited") and (fit is None or fit < 0.6):
            # Books mislabel an answer now and then. It contains nearly all of
            # its problem's stones, so one that clearly fits the problem before
            # or after belongs there.
            for n in (d["num"] - 1, d["num"] + 1):
                q = find(n, d)
                if q is not None and (position_match(q, d) or 0) >= 0.85 and len(q["stones"]) >= 2:
                    d["issues"].append(f"The book captions this as Problem {d['num']}, but the stones are Problem {n}'s")
                    messages.append(f"page {d['page'] + 1}: '{d['caption']}' matches the position of Problem {n}, not {d['num']}; moved there")
                    p = q
                    break
        p["answers"].append(d)

    order = {id(d): i for i, d in enumerate(reading_order(items))}
    items.sort(key=lambda d: order[id(d)])
    texts = {}
    for page, label, text, *named in passages:
        texts.setdefault(label, []).append((page, text, not named or named[0]))
    used = set()
    out = []
    for d in items:
        out.append(finish(d, texts, used))
    return out, messages


def explain_example(d, texts, used):
    """The text about "Dia. 3": where the book discusses it by name, else what
    is printed under or beside the diagram."""
    label = understand(d).get("label") or re.sub(r":.*", "", d["caption"])
    # The paragraph about it, else a sentence that mentions it on the same page.
    near = [(abs(page - d["page"]) + (0.5 if page < d["page"] else 0) + (0 if named else 5), page, text)
            for page, text, named in texts.get(label, []) if -1 <= page - d["page"] <= 2]
    if d["description"]:
        near = [n for n in near if n[0] < 5]
    fresh = [n for n in near if (label, n[1], n[2]) not in used]
    if fresh or near:
        _, page, text = min(fresh or near)
        used.add((label, page, text))
        return text
    return d["description"] or d.get("beside", "")


def points(ps):
    return [sgf_point(p) for p in sorted(ps)]


def labels_of(diagram, numbers=False):
    labels = {sgf_point(p): c for p, c in diagram.get("letters", {}).items()}
    if numbers:
        labels.update({sgf_point(p): str(s["num"]) for p, s in diagram["stones"].items() if s["num"] is not None})
    return labels


def marks_of(diagram):
    marks = {sgf_point(p): "triangle" if s["marked"] is True else s["marked"] for p, s in diagram["stones"].items() if s["marked"]}
    marks.update({sgf_point(p): shape for p, shape in diagram.get("shapes", {}).items()})
    return marks


def answer_of(d, initial, title):
    setup_b, setup_w, removed, seq = build_sequence(initial, d["stones"], d["region"], d["notes"], d["issues"],
                                                    d.get("edited", False), d.get("size", 19))
    return {"title": title, "notes": d["notes"], "text": d["description"], "id": d.get("id"), "page": d["page"], "issues": d["issues"],
            "black": points(setup_b), "white": points(setup_w), "removed": points(removed),
            "moves": [[n, c, sgf_point(p) if p else ""] for n, c, p in seq], "marks": marks_of(d), "labels": labels_of(d)}


def finish(d, texts, used):
    """One item as the app and the SGF writer use it."""
    size = d.get("size", 19)
    example = d["item"] == "example"
    for part in [d] + d["answers"]:
        if part.get("fold") and not part.get("edited"):
            part["issues"].append("The diagram runs into the fold of the book; its outer lines may be missing")
    if not d.get("sure", True) and not d.get("edited"):
        d["issues"].append("Which part of the board this shows is a guess")
    initial = {p: s["color"] for p, s in d["stones"].items() if not (example and (s["num"] is not None or s["labelled"]))}
    item = {"kind": d["item"], "num": d.get("num"), "size": size, "id": d.get("id"), "page": d["page"], "issues": d["issues"],
            "black": points(p for p, c in initial.items() if c == "B"), "white": points(p for p, c in initial.items() if c == "W"),
            "partial": d["region"][2] * d["region"][3] < size * size, "marks": marks_of(d), "answers": []}
    if example:
        d["description"] = explain_example(d, texts, used)
        line = answer_of(d, initial, "")
        # Stones whose numbers did not fit in belong to the position.
        item["black"], item["white"] = sorted(item["black"] + line["black"]), sorted(item["white"] + line["white"])
        line.update(black=[], white=[], title=f"Moves {line['moves'][0][0]}\u2013{line['moves'][-1][0]}" if line["moves"] else "")
        item.update(name=d["caption"] or "Diagram", caption=d["caption"] or f"Diagram on page {d['page'] + 1}", text=" ".join(t for t in (d["notes"], d["description"]) if t),
                    labels=labels_of(d), turn=line["moves"][0][1] if line["moves"] else turn_in(d["description"]) or "B")
        if line["moves"]:
            item["answers"] = [dict(line, caption=line["title"], text="", notes="", issues=[])]
        return item

    for p, s in d["stones"].items():
        if s["num"] is None and s["labelled"]:
            d["issues"].append(f"The label on the stone at {board_point(p, size)} could not be read")
    for a in d["answers"]:
        answer = answer_of(a, initial, a["title"])
        answer["caption"] = f"Problem {d['num']}: {a['title']}"
        if not a["description"]:
            answer["text"] = explain_example(a, texts, used) if a.get("info", {}).get("kind") == "diagram" else a.get("beside", "")
        item["answers"].append(answer)
    turn = d.get("turn") or turn_in(d["description"])
    # A few headings name the wrong side, and many name none; the answer shows
    # whose move it is.
    for a in item["answers"]:
        same_start = not (a["black"] or a["white"] or a["removed"])
        if re.match(r"correct|answer", a["title"], re.IGNORECASE) or a is item["answers"][0]:
            if same_start and a["moves"] and a["moves"][0][0] == 1:
                if d.get("turn") and a["moves"][0][1] != d["turn"] and a["title"].lower().startswith("correct"):
                    d["issues"].append(f"The heading names the other side, but the book's answer starts with {'Black' if a['moves'][0][1] == 'B' else 'White'}")
                    turn = a["moves"][0][1]
                turn = turn or a["moves"][0][1]
                break
    item["turn"] = turn or "B"
    name = f"Problem {d['num']}" if d["num"] is not None else f"Problem on page {d['page'] + 1}"
    item.update(name=name, caption=f"{name}. {'Black' if item['turn'] == 'B' else 'White'} to play" if d.get("turn") or turn else name,
                text=d["description"], labels=labels_of(d, numbers=True))
    return item


def add_keys(items):
    """Give every item an address that stays the same between readings."""
    seen = set()
    for item in items:
        key = str(item["num"]) if item["kind"] == "problem" and item["num"] is not None else f"d{item['id'] or len(seen)}"
        if key in seen:
            key = f"{key}-p{item['page'] + 1}"
        while key in seen:
            key += "x"
        seen.add(key)
        item["key"] = key
    return items


# ---------------------------------------------------------------------------
# SGF
# ---------------------------------------------------------------------------

def sgf_text(s):
    return s.replace("\\", "\\\\").replace("]", "\\]")


def create_sgf(problem):
    def prop(name, pts):
        return name + "".join(f"[{p}]" for p in pts) if pts else ""

    def labels(d):
        return prop("LB", [f"{p}:{t}" for p, t in sorted(d["labels"].items())])

    def marks(d):
        kinds = (("TR", "triangle"), ("SQ", "square"), ("CR", "circle"), ("MA", "cross"))
        return "".join(prop(name, sorted(p for p, shape in d["marks"].items() if shape == kind)) for name, kind in kinds)

    def comment(*parts):
        return f"C[{sgf_text(BLANK_LINE.join(t for t in parts if t))}]"

    out = [f"(;GM[1]FF[4]CA[UTF-8]SZ[{problem['size']}]AP[KIFU-extract]GN[{sgf_text(problem['name'])}]PL[{problem['turn']}]\n",
           prop("AB", problem["black"]), prop("AW", problem["white"]), marks(problem), labels(problem),
           "\n", comment(problem["caption"], problem["text"]), "\n"]
    for a in problem["answers"]:
        text = comment(a["caption"], a["notes"], a["text"])
        out.append("(")
        setup = prop("AB", a["black"]) + prop("AW", a["white"]) + prop("AE", a["removed"])
        if setup or not a["moves"]:
            out.append(f";{setup}{marks(a)}{labels(a)}{text}")
            text = None
        for n, color, p in a["moves"]:
            out.append(f"\n;{color}[{p}]{labels(a)}")
            if text:
                out.append(marks(a) + text)
                text = None
            elif not p:
                out.append(f"C[{'Black' if color == 'B' else 'White'} {n} is not shown in the diagram.]")
        out.append(")\n")
    out.append(")\n")
    return "".join(out)


BLANK_LINE = "\n\n"


def sgf_name(item):
    if item["kind"] == "problem":
        return f"Problem_{item['key']}.sgf"
    return re.sub(r"[^\w.-]+", "_", f"Page_{item['page'] + 1:03d}_{item['name']}_{item['key']}").strip("_.") + ".sgf"


# ---------------------------------------------------------------------------

def check_tesseract():
    """Raise RuntimeError with a helpful message if Tesseract is missing."""
    try:
        pytesseract.get_tesseract_version()
    except pytesseract.TesseractNotFoundError:
        raise RuntimeError("Tesseract OCR was not found. Install it or set TESSERACT_CMD (see README).")


def page_pool():
    # Each worker holds a full-resolution page in memory; keep the pool small.
    return ProcessPoolExecutor(max_workers=max(1, min(6, (os.cpu_count() or 2) - 1)))


def number_diagrams(page_num, diagrams):
    """Reading order and ids ("64-2") for the diagrams of one page."""
    out = reading_order(diagrams)
    for k, d in enumerate(out, 1):
        d["id"] = f"{page_num + 1}-{k}"
    return out


def main():
    if len(sys.argv) < 2:
        print("Usage: python pdf_to_sgf.py <pdf_file> [output_dir] [first_page-last_page]")
        sys.exit(1)
    pdf_path = sys.argv[1]
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "output_sgf"
    try:
        page_count = len(fitz.open(pdf_path))
    except Exception as e:
        sys.exit(f"Cannot open {pdf_path}: {e}")
    first, last = 1, page_count
    if len(sys.argv) > 3:
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", sys.argv[3])
        if m:
            first, last = int(m.group(1)), int(m.group(2) or m.group(1))
        if not m or not 1 <= first <= last <= page_count:
            sys.exit(f"Page range must be like 19 or 19-30, within 1-{page_count}")
    try:
        check_tesseract()
    except RuntimeError as e:
        sys.exit(str(e))

    diagrams, told, failed = [], [], []
    with page_pool() as pool:
        for page_num, found in pool.map(analyse_page, [(pdf_path, p) for p in range(first - 1, last)]):
            if found is None:
                failed.append(page_num + 1)
                continue
            print(f"page {page_num + 1}: {len(found['diagrams'])} diagram(s)")
            diagrams += number_diagrams(page_num, found["diagrams"])
            told += [(page_num, *t) for t in found["passages"]]
    if failed:  # do not replace good files with incomplete ones
        sys.exit(f"Nothing written: page(s) {', '.join(map(str, failed))} could not be read")

    items, messages = assemble(diagrams, told)
    os.makedirs(out_dir, exist_ok=True)
    for item in add_keys(items):
        path = os.path.join(out_dir, sgf_name(item))
        with open(path, "w", encoding="utf-8") as f:
            f.write(create_sgf(item))
        print(f"Saved {path}")
    for message in messages:
        print(message)
    for item in items:
        for d in [item] + item["answers"]:
            for issue in d["issues"]:
                print(f"{d['caption']}: {issue}")


if __name__ == "__main__":
    main()
