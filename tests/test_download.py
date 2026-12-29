import hashlib
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from domain_shift.data import download

CONTENT = bytes(range(256)) * 800


@pytest.fixture
def server(monkeypatch, request):
    drop_first = getattr(request, "param", False)
    requests = []
    dropped = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            asked = re.match(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
            requests.append(self.headers.get("Range"))
            body = CONTENT[int(asked[1]):int(asked[2]) + 1] if asked else CONTENT
            self.send_response(206 if asked else 200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if drop_first and asked and asked[1] == "50000" and not dropped:
                dropped.append(True)
                self.wfile.write(body[:1000])
                return
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    service = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=service.serve_forever, daemon=True).start()
    monkeypatch.setattr(download, "PART_BYTES", 50_000)
    monkeypatch.setattr(download, "RETRY_SECONDS", 0)
    yield f"http://127.0.0.1:{service.server_port}/file", requests
    service.shutdown()
    service.server_close()


def test_large_file_is_joined_verified_and_not_downloaded_twice(server, tmp_path):
    url, requests = server
    checksum = ("md5", hashlib.md5(CONTENT).hexdigest())
    target = download.download_file(url, tmp_path / "file.bin", checksum, len(CONTENT))
    assert target.read_bytes() == CONTENT
    count = len(requests)
    assert count == 5
    download.download_file(url, tmp_path / "file.bin", checksum, len(CONTENT))
    assert len(requests) == count
    assert [path.name for path in tmp_path.iterdir()] == ["file.bin"]


def test_interrupted_download_keeps_finished_parts(server, tmp_path):
    url, requests = server
    parts = tmp_path / "file.bin.parts"
    parts.mkdir()
    (parts / "0000").write_bytes(CONTENT[:50_000])
    (parts / "0001").write_bytes(CONTENT[50_000:70_000])
    target = download.download_file(url, tmp_path / "file.bin", None, len(CONTENT))
    assert target.read_bytes() == CONTENT
    assert "bytes=0-49999" not in requests and "bytes=50000-99999" in requests


def test_wrong_checksum_is_rejected(server, tmp_path):
    with pytest.raises(RuntimeError, match="checksum"):
        download.download_file(server[0], tmp_path / "file.bin", ("md5", "0" * 32))
    assert not (tmp_path / "file.bin").exists()


@pytest.mark.parametrize("server", [True], indirect=True)
def test_dropped_connection_is_retried(server, tmp_path):
    url, requests = server
    target = download.download_file(url, tmp_path / "file.bin", ("md5", hashlib.md5(CONTENT).hexdigest()), len(CONTENT))
    assert target.read_bytes() == CONTENT
    assert requests.count("bytes=50000-99999") == 2
