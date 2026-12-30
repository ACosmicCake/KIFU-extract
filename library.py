"""The books of the study app, stored under data/books/<id>/:

  book.pdf        the scan
  meta.json       title, page count
  pages/<n>.json  what was read from each page (so a conversion can resume)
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
    for key in ("pos", "box"):
        d[key] = [float(v) for v in d[key]]
    d["region"] = [int(v) for v in d["region"]]
    return d


def unpack(d):
    d = dict(d)
    d["stones"] = {point(p): s for p, s in d["stones"].items()}
    d["letters"] = {point(p): t for p, t in d["letters"].items()}
    return d


def clean_edit(edit):
    """Check a correction sent by the Review screen."""
    stones = {}
    for p, s in dict(edit["stones"]).items():
        point(p)
        num = s.get("num")
        if s["color"] not in ("B", "W") or not (num is None or (isinstance(num, int) and 0 < num < 400)):
            raise UserError("That stone or number is not valid")
        stones[p] = {"color": s["color"], "num": num, "marked": bool(s.get("marked")), "labelled": False}
    letters = {}
    for p, t in dict(edit["letters"]).items():
        point(p)
        if not re.fullmatch(r"[A-Za-z]", str(t)):
            raise UserError("A label must be a single letter")
        letters[p] = t
    caption = str(edit["caption"]).strip()
    if not (reader.PROBLEM_RE.match(caption) or reader.ANSWER_RE.match(caption)):
        raise UserError('The caption must look like "Problem 12. Black to play" or "Problem 12: Correct Answer"')
    return {"stones": stones, "letters": letters, "caption": caption,
            "description": str(edit["description"]).strip(), "notes": str(edit.get("notes", "")).strip()}


# ---------------------------------------------------------------------------

class Book:
    def __init__(self, book_id):
        if not BOOK_ID.fullmatch(book_id):
            raise UserError("No such book")
        self.id = book_id
        self.dir = os.path.join(BOOKS, book_id)
        self.pdf = os.path.join(self.dir, "book.pdf")
        self.meta = read_json(self.path("meta.json"))
        if self.meta is None:
            raise UserError("No such book")

    def path(self, *parts):
        return os.path.join(self.dir, *parts)

    def pages_done(self):
        try:
            return sum(name.endswith(".json") for name in os.listdir(self.path("pages")))
        except FileNotFoundError:
            return 0

    def diagrams(self, with_edits=True):
        edits = read_json(self.path("edits.json"), {}) if with_edits else {}
        found = []
        for n in range(self.meta["pages"]):
            page = [unpack(d) for d in read_json(self.path("pages", f"{n}.json"), [])]
            for k, d in enumerate(reader.reading_order(page), 1):
                d["id"] = f"{n + 1}-{k}"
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
                Book._cache[self.id] = (stamp, reader.assemble(self.diagrams())[0])
            return Book._cache[self.id][1]

    def progress(self):
        return read_json(self.path("progress.json"), {"problems": {}, "last": None})

    _progress_lock = threading.Lock()

    def update_progress(self, num, status=None, revisit=None):
        with Book._progress_lock:
            data = self.progress()
            entry = data["problems"].setdefault(str(num), {})
            # Solving is not undone by a later wrong try.
            order = [None, "seen", "tried", "solved"]
            if status in order and order.index(status) > order.index(entry.get("status")):
                entry["status"] = status
            if revisit is not None:
                entry["revisit"] = bool(revisit)
            data["last"] = num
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
            for d in [p] + p["answers"]:
                issues[d["id"]], home[d["id"]], captions[d["id"]] = d["issues"], p["num"], d["caption"]
        out = []
        for d in self.diagrams():
            item = pack(d)
            item["issues"] = issues.get(d["id"], ["This diagram does not belong to any problem"])
            item["caption"] = captions.get(d["id"], d["caption"])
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

    def sgf(self, num):
        for p in self.problems():
            if p["num"] == num:
                return reader.create_sgf(p)
        raise UserError("No such problem")

    def sgf_zip(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
            for p in self.problems():
                z.writestr(f"Problem_{p['num']:03d}.sgf", reader.create_sgf(p))
        return buffer.getvalue()

    def summary(self):
        job = jobs.status(self.id)
        done = self.pages_done()
        finished = done >= self.meta["pages"]
        out = {"id": self.id, "title": self.meta["title"], "pages": self.meta["pages"], "pagesDone": done,
               "finished": finished, "converting": job["running"], "error": job["error"]}
        if finished:
            problems, progress = self.problems(), self.progress()
            states = progress["problems"]
            out.update(problems=len(problems), last=progress["last"],
                       solved=sum(states.get(str(p["num"]), {}).get("status") == "solved" for p in problems),
                       revisit=sum(bool(states.get(str(p["num"]), {}).get("revisit")) for p in problems),
                       unsure=sum(bool(d["issues"]) and not d["edited"] for d in self.review()))
        return out


def list_books():
    if not os.path.isdir(BOOKS):
        return []
    return [Book(name) for name in sorted(os.listdir(BOOKS)) if os.path.isfile(os.path.join(BOOKS, name, "meta.json"))]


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
    title = re.sub(r"[_\s]+", " ", stem).strip() or title or "Untitled book"
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:50]
    book_id = f"{slug or 'book'}-{hashlib.sha1(data).hexdigest()[:8]}"
    folder = os.path.join(BOOKS, book_id)
    if not os.path.exists(os.path.join(folder, "meta.json")):
        os.makedirs(os.path.join(folder, "pages"), exist_ok=True)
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
    os.makedirs(book.path("pages"), exist_ok=True)
    todo = [n for n in range(book.meta["pages"]) if not os.path.exists(book.path("pages", f"{n}.json"))]
    failed = []
    with reader.page_pool() as pool:
        for n, results in pool.map(reader.analyse_page, [(book.pdf, n) for n in todo]):
            if results is None:
                failed.append(n + 1)
            else:
                write_json(book.path("pages", f"{n}.json"), [pack(d) for d in results])
    if failed:
        sys.exit(f"Could not read page {', '.join(map(str, failed))}. Press Resume to try again.")


if __name__ == "__main__":
    convert(sys.argv[1])
