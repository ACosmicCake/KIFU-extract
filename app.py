"""The study app: a small web server for this computer only.

    python app.py            start it and open the browser
    python app.py --no-open  start it without opening the browser
"""
import json
import mimetypes
import os
import re
import shutil
import sys
import threading
import traceback
import urllib.error
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, unquote, urlsplit

import engine as katago
import library
from library import Book, UserError

PORT = int(os.environ.get("KIFU_PORT", 8371))
WEB = os.path.join(library.ROOT, "web")
MAX_UPLOAD = 500 * 1024 * 1024


def book_view(book):
    if not book.summary()["finished"]:
        raise UserError("This book has not been read completely yet")
    return {"id": book.id, "title": book.meta["title"], "problems": book.problems(), "progress": book.progress()}


def remove_book(book):
    library.jobs.cancel(book.id)
    shutil.rmtree(book.dir)
    return {}


def convert(book):
    library.jobs.start(book)
    return book.summary()


def cancel(book):
    library.jobs.cancel(book.id)
    return book.summary()


def progress(book, body):
    return book.update_progress(str(body["key"]), body.get("status"), body.get("revisit"))


def edit(book, diagram, body):
    book.save_edit(diagram, body.get("edit"))
    return next(d for d in book.review() if d["id"] == diagram)


def add_nearby(body):
    if body["name"] not in library.nearby_pdfs():
        raise UserError("That file is no longer there")
    with open(os.path.join(library.ROOT, body["name"]), "rb") as f:
        return library.add_book(f.read(), body["name"]).summary()


def engine_settings(body):
    before = katago.find_files()
    katago.save_settings(body)
    after = katago.find_files()
    if any(before[k] != after[k] for k in ("programs", "model", "human")):
        katago.engine.stop()
        katago.engine.start()
    return katago.engine.status()


def engine_switch(on):
    (katago.engine.start if on else katago.engine.stop)()
    return katago.engine.status()


def analyse(body):
    return katago.analyse(katago.clean_position(body["position"]), slot=str(body.get("slot", "")) or None,
                          share=0.3 if body.get("quick") else 1.0, near=body.get("near", []))


def judge(body):
    return katago.judge(katago.clean_position(body["position"]), body["move"], body.get("near", []))


def style_move(body):
    return katago.style_move(katago.clean_position(body["position"]), body["style"], body["styled"], body.get("near", []))


def explain(body):
    line = [[c, p] for c, p in body["line"]]
    return katago.explain(body["position"], line, body["style"], body["styled"])


BOOK = r"/api/books/([a-z0-9-]+)"
ROUTES = [
    ("GET", r"/api/library", lambda: {"books": [b.summary() for b in library.list_books()], "nearby": library.nearby_pdfs()}),
    ("POST", r"/api/nearby", add_nearby),
    ("GET", BOOK, lambda b: book_view(Book(b))),
    ("DELETE", BOOK, lambda b, body: remove_book(Book(b))),
    ("POST", BOOK + "/convert", lambda b, body: convert(Book(b))),
    ("POST", BOOK + "/cancel", lambda b, body: cancel(Book(b))),
    ("POST", BOOK + "/progress", lambda b, body: progress(Book(b), body)),
    ("GET", BOOK + "/review", lambda b: Book(b).review()),
    ("POST", BOOK + r"/diagram/([0-9-]+)", lambda b, d, body: edit(Book(b), d, body)),
    ("GET", r"/api/engine", lambda: katago.engine.status()),
    ("POST", r"/api/engine/start", lambda body: engine_switch(True)),
    ("POST", r"/api/engine/stop", lambda body: engine_switch(False)),
    ("POST", r"/api/engine/settings", engine_settings),
    ("POST", r"/api/engine/analyse", analyse),
    ("POST", r"/api/engine/judge", judge),
    ("POST", r"/api/engine/style", style_move),
    ("POST", r"/api/engine/explain", explain),
]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def reply(self, status, data, kind, headers=()):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        if not any(name == "Cache-Control" for name, _ in headers):
            self.send_header("Cache-Control", "no-cache")
        for name, value in headers:
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def reply_json(self, data, status=200):
        self.reply(status, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def handle_request(self):
        url = urlsplit(self.path)
        path = unquote(url.path)
        length = int(self.headers.get("Content-Length") or 0)
        try:
            # Only this computer's own pages may talk to the app, whatever other
            # web sites are open in the browser.
            if self.headers.get("Host", "") not in (f"127.0.0.1:{PORT}", f"localhost:{PORT}"):
                raise PermissionError
            if self.command != "GET" and self.headers.get("X-Kifu") != "1":
                raise PermissionError
            if length > MAX_UPLOAD:
                self.close_connection = True
                return self.reply_json({"error": "That file is too large"}, 413)
            body = self.rfile.read(length) if length else b""
            if self.command == "GET" and not path.startswith("/api/"):
                return self.send_static(path)
            if self.command == "POST" and path == "/api/books":
                return self.reply_json(library.add_book(body, parse_qs(url.query).get("name", ["book.pdf"])[0]).summary())
            if self.command == "GET" and self.send_download(path):
                return
            for method, pattern, action in ROUTES:
                m = re.fullmatch(pattern, path)
                if m and method == self.command:
                    args = m.groups() if method == "GET" else m.groups() + (json.loads(body or b"{}"),)
                    return self.reply_json(action(*args))
            self.reply_json({"error": "Not found"}, 404)
        except UserError as e:
            self.reply_json({"error": str(e)}, 400)
        except PermissionError:
            self.close_connection = True
            self.reply_json({"error": "Not allowed"}, 403)
        except (ConnectionError, TimeoutError):
            pass  # the page moved on
        except (KeyError, ValueError, TypeError) as e:
            traceback.print_exc()
            self.reply_json({"error": f"The app sent something unexpected ({e!r})"}, 400)
        except Exception as e:
            traceback.print_exc()
            self.reply_json({"error": f"Something went wrong: {e}"}, 500)

    do_GET = do_POST = do_DELETE = handle_request

    def send_static(self, path):
        name = "index.html" if path == "/" else path.lstrip("/")
        if not re.fullmatch(r"[a-z]+\.(html|js|css|svg)", name) or not os.path.isfile(os.path.join(WEB, name)):
            return self.reply_json({"error": "Not found"}, 404)
        kind = {"js": "text/javascript", "svg": "image/svg+xml"}.get(name.rsplit(".")[-1]) or mimetypes.guess_type(name)[0]
        with open(os.path.join(WEB, name), "rb") as f:
            self.reply(200, f.read(), kind + "; charset=utf-8")

    def send_download(self, path):
        m = re.fullmatch(BOOK + r"/(?:diagram/([0-9-]+)\.png|sgf/([\w-]+)|sgf\.zip)", path)
        if not m:
            return False
        book, diagram, key = Book(m.group(1)), m.group(2), m.group(3)
        if diagram:
            self.reply(200, book.picture(diagram), "image/png", [("Cache-Control", "max-age=86400")])
            return True
        if key:
            name, text = book.sgf(key)
            data = text.encode("utf-8")
        else:
            name, data = f"{book.meta['title']}.zip", book.sgf_zip()
        self.reply(200, data, "application/x-go-sgf" if key else "application/zip",
                   [("Content-Disposition", f"attachment; filename*=UTF-8''{quote(name)}")])
        return True


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"  # on Windows this would let two copies share the port

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):  # the browser hung up
            super().handle_error(request, client_address)


def main():
    address = f"http://127.0.0.1:{PORT}/"
    show = "--no-open" not in sys.argv
    try:
        server = Server(("127.0.0.1", PORT), Handler)
    except OSError:
        try:  # already running? then just show it
            with urllib.request.urlopen(address + "api/engine", timeout=5) as r:
                json.load(r)["state"]
        except (OSError, ValueError, KeyError):
            sys.exit(f"Port {PORT} is used by another program. Set KIFU_PORT to a different number.")
        print(f"The app is already running at {address}")
        if show:
            webbrowser.open(address)
        return
    print(f"The app is running at {address}\nKeep this window open while you use it; close it to stop.")
    if show:
        threading.Timer(0.3, webbrowser.open, [address]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        library.jobs.cancel()
        katago.engine.stop()


if __name__ == "__main__":
    main()
