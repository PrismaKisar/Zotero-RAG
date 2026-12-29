"""A local server that plays the online sources: no test reaches the network."""

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


@pytest.fixture
def web():
    """Answers every request with ``reply``: status, body, extra headers, or with the
    one ``by_path`` gives for the path, or the next of ``replies`` if there are any; if ``trickle`` has headers, with those and a body that
    comes a byte at a time. Keeps the requests it got."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            http.requests.append((self.path, dict(self.headers), time.monotonic()))
            if http.trickle is not None:
                return self.trickle(http.trickle)
            status, body, headers = http.by_path(self.path) or (http.replies.pop(0) if http.replies else http.reply)
            self.send_response(status)
            for name, value in ({"Content-Length": len(body)} | headers).items():
                self.send_header(name, str(value))
            self.end_headers()
            self.wfile.write(body)
            if "Content-Length" in headers:  # more was promised than sent
                self.wfile.flush()
                http.stalled.wait(5)

        def trickle(self, headers):
            self.send_response(200)
            for name, value in headers.items():
                self.send_header(name, str(value))
            self.end_headers()
            self.wfile.write(b"%PDF-")
            for _ in range(100):  # a byte every 0.05 s, for 5 s
                if http.stalled.wait(0.05):
                    return
                try:
                    self.wfile.write(b"x")
                except OSError:
                    return

        def log_message(self, *args):
            pass

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    http.address = f"http://127.0.0.1:{http.server_port}"
    http.requests, http.replies, http.reply = [], [], (200, b"", {})
    http.by_path = lambda path: None
    http.trickle, http.stalled = None, threading.Event()
    threading.Thread(target=http.serve_forever, args=(0.01,), daemon=True).start()
    yield http
    http.stalled.set()
    http.shutdown()
    http.server_close()
