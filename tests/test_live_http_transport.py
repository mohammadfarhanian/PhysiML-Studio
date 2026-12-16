"""Regression tests: localhost HTTP errors must be informative, not JSONDecodeError."""

from __future__ import annotations

import http.server
import json
import threading

import pytest

from scripts.live_http_smoke import get_response


class LocalHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            status, content_type, body = 503, "text/html", b"<html>wrong service</html>"
        else:
            status, content_type, body = 200, "application/json", json.dumps({"ok": True}).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass


@pytest.fixture
def local_server(monkeypatch):
    server = http.server.HTTPServer(("127.0.0.1", 0), LocalHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("PHYSIML_HTTP_PORT", str(server.server_port))
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_non_json_http_error_has_diagnostics(local_server):
    with pytest.raises(RuntimeError, match="HTTP 503 returned a non-JSON response") as exc:
        get_response("/health")
    assert "wrong service" in str(exc.value)
    assert "reports/uvicorn.log" in str(exc.value)


def test_direct_tcp_json_response(local_server):
    status, result = get_response("/ok")
    assert status == 200
    assert result == {"ok": True}
