"""A small web server for this computer only (127.0.0.1).

It refuses requests that another web page could cause: the Host must be this
computer, the Origin must be this page, and changes must be JSON. The content
security policy stops the page from loading anything from elsewhere.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from sardrone.searchmap import formats
from sardrone.searchmap.doc import Session, dumps
from sardrone.searchmap.formats import MapError
from sardrone.searchmap.rings import catalogue

HERE = Path(__file__).parent
MAX_BODY = 60_000_000
FILES = {
    "/": ("static/index.html", "text/html; charset=utf-8"),
    "/app.js": ("static/app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("static/style.css", "text/css; charset=utf-8"),
    "/demo/searched_area.geojson": ("demo/searched_area.geojson", "application/json"),
    "/demo/team_track.gpx": ("demo/team_track.gpx", "application/gpx+xml"),
    "/demo/photo_flags.geojson": ("demo/photo_flags.geojson", "application/json"),
}
POLICY = ("default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
          "img-src 'self' data:; base-uri 'none'; form-action 'none'; frame-ancestors 'self'")


def make_server(session: Session, port: int = 0) -> ThreadingHTTPServer:
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # no request log: names and places stay out of terminals
            pass

        def send(self, status: int, body, kind="application/json", download=None):
            if not isinstance(body, bytes):
                body = (body if isinstance(body, str) else json.dumps(body)).encode()
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Content-Security-Policy", POLICY)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Cache-Control", "no-store")
            if download:
                self.send_header("Content-Disposition", f'attachment; filename="{download}"')
            self.end_headers()
            self.wfile.write(body)

        def local(self) -> bool:
            host = self.headers.get("Host", "")
            origin = self.headers.get("Origin")
            port_here = self.server.server_address[1]
            return host in (f"127.0.0.1:{port_here}", f"localhost:{port_here}") and (
                origin is None or origin == f"http://{host}")

        def answer(self, work):
            if not self.local():
                return self.send(403, {"error": "Only this computer's own page may ask."})
            try:
                with lock:
                    reply = work()
            except MapError as error:
                return self.send(400, {"error": str(error)})
            except OSError as error:
                return self.send(500, {"error": f"The file could not be written: {error}"})
            except Exception as error:  # the page must hear about it; nothing was changed
                return self.send(500, {"error": f"That did not work ({type(error).__name__}). "
                                                "Nothing was changed."})
            return self.send(200, *reply)

        def do_GET(self):  # noqa: N802 (name set by the standard library)
            url = urlsplit(self.path)

            def work():
                if url.path in FILES:
                    name, kind = FILES[url.path]
                    return (HERE / name).read_bytes(), kind
                if url.path == "/api/catalogue":
                    return (catalogue(),)
                if url.path == "/api/state":
                    return (session.state(),)
                if url.path == "/api/background":
                    return (session.doc["background"],)
                if url.path == "/api/save":
                    session.saved = session.doc
                    return dumps(session.doc), "application/json", "search.sarmap.json"
                if url.path == "/api/export":
                    data = session.export(url.query == "cells=1")
                    return data, "application/geo+json", "search-export.geojson"
                raise MapError("There is nothing at this address.")

            self.answer(work)

        def do_POST(self):  # noqa: N802
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                length = -1
            kind = self.headers.get("Content-Type", "").split(";")[0].strip()
            if not 0 <= length <= MAX_BODY or kind != "application/json":
                self.close_connection = True
                return self.send(400, {"error": "The file is too large (limit 60 MB) or not JSON."})
            body = self.rfile.read(length)

            def work():
                try:
                    data = formats.parse_json(body.decode("utf-8"))
                except UnicodeDecodeError as error:
                    raise MapError("This is not a readable text file.") from error
                if not isinstance(data, dict):
                    raise MapError("Unknown request.")
                if self.path == "/api/parse":
                    content = str(data.get("text", ""))
                    return (formats.parse_shapes(str(data.get("name", "")), content),)
                extra = {}
                if self.path == "/api/op":
                    session.apply(data)
                    if data.get("op") == "import_flags":
                        flags, skipped, _ = formats.parse_flags(data["text"])
                        extra = {"imported": len(flags), "skipped": skipped}
                elif self.path == "/api/undo":
                    session.undo()
                elif self.path == "/api/redo":
                    session.redo()
                else:
                    raise MapError("There is nothing at this address.")
                return (session.state() | extra,)

            self.answer(work)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
