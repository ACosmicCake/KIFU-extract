"""The books of the study app, stored under data/books/<id>/:

  book.pdf        the scan
  meta.json       title, page count
  pages-<v>/      what was read from each page (so a conversion can resume),
                  by version of the reader: a better reader reads again
  edits.json      corrections made in the Review screen, by diagram id
  progress.json   which problems were solved, and where the reader left off

Problems are never stored: they are assembled from the pages and the edits,
so a correction shows up everywhere at once.
"""
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import threading
import time
import zipfile

import fitz

import pdf_to_sgf as reader

ROOT = os.path.dirname(os.path.abspath(__file__))
BOOKS = os.path.join(os.environ.get("KIFU_DATA", os.path.join(ROOT, "data")), "books")
READER = 2
BOOK_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,80}")


class UserError(Exception):
    """A problem to show to the user as it is."""


def read_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return default


def write_json(path, data):
    """Replace the file in one step, so a crash cannot leave half of it."""
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:  # Windows: a reader has it open right now
            if attempt == 19:
                raise
            time.sleep(0.05)


# ---------------------------------------------------------------------------
# Diagrams <-> JSON. A diagram's stones and letters are keyed by point.
# ---------------------------------------------------------------------------

def point(s):
    if not re.fullmatch(r"[a-s]{2}", s):
        raise UserError(f"Not a point on the board: {s!r}")
    return ord(s[0]) - 97, ord(s[1]) - 97


def pack(d):
    d = dict(d)
    d["stones"] = {reader.sgf_point(p): s for p, s in d["stones"].items()}
    d["letters"] = {reader.sgf_point(p): t for p, t in d["letters"].items()}
    d["shapes"] = {reader.sgf_point(p): t for p, t in d.get("shapes", {}).items()}
    for key in ("pos", "box"):
        d[key] = [float(v) for v in d[key]]
    d["region"] = [int(v) for v in d["region"]]
    return d


def unpack(d):
    d = dict(d)
    d["stones"] = {point(p): s for p, s in d["stones"].items()}
    d["letters"] = {point(p): t for p, t in d["letters"].items()}
    d["shapes"] = {point(p): t for p, t in d.get("shapes", {}).items()}
    return d


def clean_shape(shape):
    if shape in (None, False, ""):
        return False
    if shape not in ("triangle", "square", "circle", "cross"):
        raise UserError("Unknown mark")
    return shape


def clean_edit(edit):
    """Check a correction sent by the Review screen."""
    stones = {}
    for p, s in dict(edit["stones"]).items():
        point(p)
        num = s.get("num")
        if s["color"] not in ("B", "W") or not (num is None or (isinstance(num, int) and 0 < num < 400)):
            raise UserError("That stone or number is not valid")
        stones[p] = {"color": s["color"], "num": num, "marked": clean_shape(s.get("marked")), "labelled": False}
    letters = {}
    for p, t in dict(edit["letters"]).items():
        point(p)
        if not re.fullmatch(r"[A-Za-z]", str(t)):
            raise UserError("A label must be a single letter")
        letters[p] = t
    shapes = {p: clean_shape(t) for p, t in dict(edit.get("shapes", {})).items() if point(p) and t}
    col, row, columns, rows, size = (int(edit[k]) for k in ("col", "row", "columns", "rows", "size"))
    if not (5 <= size <= 19 and 0 <= col <= size - columns and 0 <= row <= size - rows):
        raise UserError("The diagram does not fit on the board there")
    caption = str(edit["caption"]).strip()
    return {"stones": stones, "letters": letters, "shapes": shapes, "caption": caption, "size": size, "region": [col, row, columns, rows], "sure": True,
            "description": str(edit["description"]).strip(), "notes": str(edit.get("notes", "")).strip()}


# ---------------------------------------------------------------------------

class Book:
    def __init__(self, book_id):
        if not BOOK_ID.fullmatch(book_id):
            raise UserError("No such book")
        self.id = book_id
        self.dir = os.path.join(BOOKS, book_id)
        self.pdf = os.path.join(self.dir, "book.pdf")
        self.pages = os.path.join(self.dir, f"pages-{READER}")
        self.meta = read_json(self.path("meta.json"))
        if self.meta is None:
            raise UserError("No such book")

    def path(self, *parts):
        return os.path.join(self.dir, *parts)

    def pages_done(self):
        try:
            return sum(name.endswith(".json") for name in os.listdir(self.pages))
        except FileNotFoundError:
            return 0

    def page(self, n):
        return read_json(os.path.join(self.pages, f"{n}.json"), {"diagrams": [], "passages": []})

    def passages(self):
        return [(n, *found) for n in range(self.meta["pages"]) for found in self.page(n)["passages"]]

    def diagrams(self, with_edits=True):
        edits = read_json(self.path("edits.json"), {}) if with_edits else {}
        found = []
        for n in range(self.meta["pages"]):
            for d in reader.number_diagrams(n, [unpack(d) for d in self.page(n)["diagrams"]]):
                if d["id"] in edits:
                    d.update(unpack(dict(d, **edits[d["id"]])), edited=True)
                found.append(d)
        return found

    def stamp(self):
        """Changes whenever the assembled problems would."""
        try:
            edited = os.stat(self.path("edits.json")).st_mtime_ns
        except FileNotFoundError:
            edited = 0
        return self.pages_done(), edited

    _cache = {}
    _cache_lock = threading.Lock()

    def problems(self):
        stamp = self.stamp()
        with Book._cache_lock:
            if Book._cache.get(self.id, (None,))[0] != stamp:
                Book._cache[self.id] = (stamp, reader.add_keys(reader.assemble(self.diagrams(), self.passages())[0]))
            return Book._cache[self.id][1]

    def progress(self):
        return read_json(self.path("progress.json"), {"problems": {}, "last": None})

    _progress_lock = threading.Lock()

    def update_progress(self, key, status=None, revisit=None):
        with Book._progress_lock:
            data = self.progress()
            if not any(p["key"] == key for p in self.problems()):
                raise UserError("No such problem")
            entry = data["problems"].setdefault(key, {})
            # Solving is not undone by a later wrong try.
            order = [None, "seen", "tried", "solved"]
            if status in order and order.index(status) > order.index(entry.get("status")):
                entry["status"] = status
            if revisit is not None:
                entry["revisit"] = bool(revisit)
            data["last"] = key
            write_json(self.path("progress.json"), data)
            return data

    def save_edit(self, diagram_id, edit):
        if not any(d["id"] == diagram_id for d in self.diagrams(with_edits=False)):
            raise UserError("No such diagram")
        with Book._progress_lock:
            edits = read_json(self.path("edits.json"), {})
            if edit is None:
                edits.pop(diagram_id, None)
            else:
                edits[diagram_id] = clean_edit(edit)
            write_json(self.path("edits.json"), edits)

    def review(self):
        """Every diagram as read, with what is uncertain about it."""
        issues, home, captions = {}, {}, {}
        for p in self.problems():
            for d in [p] + ([] if p["kind"] == "example" else p["answers"]):
                issues[d["id"]], home[d["id"]] = d["issues"], p["key"]
                captions[d["id"]] = d["caption"]
        out = []
        for d in self.diagrams():
            item = pack(d)
            item["issues"] = issues.get(d["id"], ["This diagram does not belong to any problem"])
            item["title"] = captions.get(d["id"]) or d["caption"] or f"Diagram on page {d['page'] + 1}"
            if not d.get("edited") and d["info"]["kind"] in ("bare", "answer", "diagram") and home.get(d["id"]) and not item["title"].startswith("Diagram"):
                item["caption"] = item["title"]  # as understood: with its problem
            for key in ("info", "beside", "pos"):
                item.pop(key, None)
            item["problem"] = home.get(d["id"])
            item["edited"] = bool(d.get("edited"))
            out.append(item)
        return out

    def picture(self, diagram_id):
        """PNG of the scanned diagram with its caption."""
        m = re.fullmatch(r"(\d+)-(\d+)", diagram_id)
        d = next((d for d in self.diagrams(with_edits=False) if d["id"] == diagram_id), None) if m else None
        if d is None:
            raise UserError("No such diagram")
        x0, y0, x1, y1 = d["box"]
        with fitz.open(self.pdf) as doc:
            page = doc[d["page"]]
            clip = fitz.Rect(x0 - 8, y0 - 8, x1 + 8, y1 + 22) & page.rect
            return page.get_pixmap(dpi=220, clip=clip).tobytes("png")

    def sgf(self, key):
        for p in self.problems():
            if p["key"] == key:
                return reader.sgf_name(p), reader.create_sgf(p)
        raise UserError("No such problem")

    def sgf_zip(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
            for p in self.problems():
                z.writestr(reader.sgf_name(p), reader.create_sgf(p))
        return buffer.getvalue()

    def summary(self):
        job = jobs.status(self.id)
        done = self.pages_done()
        finished = done >= self.meta["pages"]
        out = {"id": self.id, "title": self.meta["title"], "pages": self.meta["pages"], "pagesDone": done,
               "finished": finished, "converting": job["running"], "error": job["error"]}
        if finished:
            items, progress = self.problems(), self.progress()
            states, problems = progress["problems"], [p for p in items if p["kind"] == "problem"]
            last = next((p for p in items if p["key"] == progress["last"]), None)
            out.update(problems=len(problems), examples=len(items) - len(problems), last=last and {"key": last["key"], "name": last["name"]},
                       solved=sum(states.get(p["key"], {}).get("status") == "solved" for p in problems),
                       seen=sum(bool(states.get(p["key"], {}).get("status")) for p in items),
                       revisit=sum(bool(states.get(p["key"], {}).get("revisit")) for p in items),
                       unsure=sum(bool(d["issues"]) and not d["edited"] for d in self.review()))
        return out


def list_books():
    if not os.path.isdir(BOOKS):
        return []
    return [Book(name) for name in sorted(os.listdir(BOOKS)) if os.path.isfile(os.path.join(BOOKS, name, "meta.json"))]


def book_title(stem):
    """A readable title from a file name full of ISBNs, publishers and sites."""
    t = re.sub(r"\[[^\]]*\]|\([^)]*\)|\{[^}]*\}", " ", stem)
    t = re.sub(r"[_\s]+", " ", t) if " " in stem.strip() else re.sub(r"[-_]+", " ", t)
    t = re.sub(r"\b(libgen(\.\w+)?|z-?lib(rary)?(\.\w+)?|anna.?s archive|compress(ed)?|ocr|pdf|ebook|scan(ned)?|isbn\S*)\b", " ", t, flags=re.IGNORECASE)
    t = re.sub(r"(\b\d{9,13}[xX]?\b)|(-\s*\d{9,}\S*)", " ", t)
    t = re.sub(r"\s+", " ", re.sub(r"(\s-)+\s*(?=-|$)", " ", t)).strip(" -,.")
    if t and t == t.lower():
        small = {"a", "an", "and", "at", "by", "for", "in", "of", "on", "the", "to"}
        t = " ".join(w if w in small and i else w[:1].upper() + w[1:] for i, w in enumerate(t.split()))
    return t


def add_book(data, filename):
    """Store a PDF; the same file twice gives the same book."""
    try:
        with fitz.open(stream=data, filetype="pdf") as doc:
            pages = len(doc)
            title = (doc.metadata or {}).get("title") or ""
    except Exception:
        raise UserError("That file could not be opened as a PDF")
    if not pages:
        raise UserError("That PDF has no pages")
    stem = os.path.splitext(os.path.basename(filename.replace("\\", "/")))[0]
    title = book_title(stem) or title.strip() or "Untitled book"
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:50]
    book_id = f"{slug or 'book'}-{hashlib.sha1(data).hexdigest()[:8]}"
    folder = os.path.join(BOOKS, book_id)
    if not os.path.exists(os.path.join(folder, "meta.json")):
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "book.pdf"), "wb") as f:
            f.write(data)
        write_json(os.path.join(folder, "meta.json"), {"title": title, "pages": pages})
    return Book(book_id)


def nearby_pdfs():
    """PDFs lying in the app's folder, offered for one-click adding."""
    return sorted(n for n in os.listdir(ROOT) if n.lower().endswith(".pdf"))


# ---------------------------------------------------------------------------
# Conversion, one at a time, in a separate process so it can be cancelled
# ---------------------------------------------------------------------------

class Jobs:
    def __init__(self):
        self.lock = threading.Lock()
        self.process = self.book_id = None
        self.errors = {}

    def _running(self):
        return self.process is not None and self.process.poll() is None

    def start(self, book):
        with self.lock:
            if self._running():
                if self.book_id == book.id:
                    return
                raise UserError("Another book is being read. Wait for it to finish or cancel it.")
            try:
                reader.check_tesseract()
            except RuntimeError as e:
                raise UserError(str(e))
            self.errors.pop(book.id, None)
            self.book_id = book.id
            self.process = subprocess.Popen([sys.executable, os.path.abspath(__file__), book.id], cwd=ROOT,
                                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                            stderr=subprocess.PIPE)
            threading.Thread(target=self._watch, args=(self.process, book.id), daemon=True).start()

    def _watch(self, process, book_id):
        _, err = process.communicate()
        if process.returncode:
            lines = err.decode("utf-8", "replace").strip().splitlines()
            with self.lock:
                if not getattr(process, "cancelled", False):
                    self.errors[book_id] = lines[-1] if lines else "Reading the book stopped unexpectedly"

    def cancel(self, book_id=None):
        with self.lock:
            if self._running() and book_id in (None, self.book_id):
                self.process.cancelled = True
                if os.name == "nt":  # its page workers too
                    subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.process.pid)],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                else:
                    self.process.terminate()
                self.process.wait(10)

    def status(self, book_id):
        with self.lock:
            return {"running": self._running() and self.book_id == book_id, "error": self.errors.get(book_id)}


jobs = Jobs()


def convert(book_id):
    book = Book(book_id)
    os.makedirs(book.pages, exist_ok=True)
    todo = [n for n in range(book.meta["pages"]) if not os.path.exists(os.path.join(book.pages, f"{n}.json"))]
    failed = []
    with reader.page_pool() as pool:
        for n, results in pool.map(reader.analyse_page, [(book.pdf, n) for n in todo]):
            if results is None:
                failed.append(n + 1)
            else:
                write_json(os.path.join(book.pages, f"{n}.json"), {"diagrams": [pack(d) for d in results["diagrams"]], "passages": results["passages"]})
    if failed:
        sys.exit(f"Could not read page {', '.join(map(str, failed))}. Press Resume to try again.")


if __name__ == "__main__":
    convert(sys.argv[1])
