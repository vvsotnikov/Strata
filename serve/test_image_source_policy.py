"""Which image sources a request may name: data: always; a file path or an http(s) URL only when the config turns that
kind on ("image_files", "image_urls").  A refused source is refused before anything looks at it, with one error for all.

    python -m unittest serve.test_image_source_policy -v
"""
import http.client
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import server
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve

ROOT = Path(__file__).resolve().parents[1]
DATA = "data:image/png;base64,iVBORw0KGgo="
REFUSED = "an image must be a data: URL (the picture's bytes in base64) on this server"


class Vision:
    """An encoder stand-in: every picture is three image tokens; the sources it was handed are kept."""

    def __init__(self, d):
        self.dir = Path(d)
        self.rows = self.dir / "img.sve"
        self.rows.write_bytes(b"rows")
        self.got = []

    def encode(self, source):
        self.got.append(source)
        return self.rows, 3


class ImageSourcePolicy(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.file = self.dir / "there.png"
        self.file.write_bytes(b"\x89PNG\r\n\x1a\n")
        self.vision = Vision(self.dir)
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "</think>\n\nok", max_context=8192), tok,
                           ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=self.vision)
        self.addCleanup(lambda: getattr(self.svc.embeddings, "path", None) and
                        Path(self.svc.embeddings.path).unlink(missing_ok=True))

    def sources(self):
        """Every shape of source that is not a data: URL: files that exist and do not, file://, a network path, URLs."""
        return {"file": [str(self.file), str(self.dir / "missing.png"), "file://" + str(self.file), "there.png",
                         r"\\host\share\x.png", "//host/share/x.png", "", "HTTP://127.0.0.1/x.png"],
                "url": ["http://127.0.0.1:9/x.png", "https://example.com/x.png"]}

    @staticmethod
    def user(src):
        return [{"role": "user", "content": [{"type": "text", "text": "what is it?"}, {"type": "image", "source": src}]}]

    def watch_reads(self):
        """The loader's ways to look at a source (Vision.load, its isfile, Vision.download, urlopen), recorded."""
        looks = {}
        for name, patcher in (("load", mock.patch.object(server.Vision, "load", wraps=server.Vision.load)),
                              ("download", mock.patch.object(server.Vision, "download")),
                              ("urlopen", mock.patch.object(server.urllib.request, "urlopen")),
                              ("isfile", mock.patch("os.path.isfile", wraps=os.path.isfile))):
            looks[name] = patcher.start()
            self.addCleanup(patcher.stop)
        return looks

    def assert_unread(self, looks, sources):
        for name, look in looks.items():
            seen = [c.args[0] for c in look.call_args_list if c.args and c.args[0] in sources]
            self.assertEqual(seen, [], f"{name} looked at a refused source")
        self.assertEqual(self.vision.got, [])

    def test_by_default_only_data_images_are_taken_and_every_other_source_gets_the_same_error(self):
        looks = self.watch_reads()
        errors = set()
        every = [src for kind in self.sources().values() for src in kind]
        for src in every:
            with self.subTest(src=src), self.assertRaises(ValueError) as e:
                self.svc.prepare(self.user(src), None, {})
            errors.add(str(e.exception))
        self.assertEqual(errors, {REFUSED})
        self.assert_unread(looks, every + [self.file.name])
        ids, _, _ = self.svc.prepare(self.user(DATA), None, {})          # a data: image is read as always
        self.assertEqual(self.vision.got, [DATA])
        self.assertEqual(ids.count(self.svc.tok.encode("<|image_pad|>", parse_special=True)[0]), 3)

    def test_a_tool_picture_naming_a_file_or_url_becomes_the_same_note_unread(self):
        looks = self.watch_reads()
        refused = [str(self.file), str(self.dir / "missing.png"), "https://example.com/x.png"]
        for src in refused:
            with self.subTest(src=src):
                messages = [{"role": "user", "content": "look"},
                            {"role": "tool", "tool_call_id": "t1", "content": [{"type": "image", "source": src}]}]
                self.svc.prepare(messages, None, {})
                self.assertEqual(messages[1]["content"][0], {"type": "text", "text": f"[image omitted: {REFUSED}]"})
        self.assert_unread(looks, refused)

    def test_image_files_lets_paths_through_and_still_refuses_urls(self):
        self.svc.image_files = True
        self.svc.prepare(self.user(str(self.file)), None, {})
        self.assertEqual(self.vision.got, [str(self.file)])               # handed to the reader, which opens it
        self.vision.got.clear()
        looks = self.watch_reads()
        for src in self.sources()["url"]:
            with self.subTest(src=src), self.assertRaises(ValueError) as e:
                self.svc.prepare(self.user(src), None, {})
            self.assertEqual(str(e.exception), "an image must be a data: URL (the picture's bytes in base64) or a local "
                                               "file path on this server")
        self.assert_unread(looks, self.sources()["url"])

    def test_image_urls_lets_urls_through_and_still_refuses_paths(self):
        self.svc.image_urls = True
        with mock.patch.object(server.Vision, "download", return_value=b"the picture") as download:
            self.svc.prepare(self.user("https://example.com/x.png"), None, {})
        download.assert_called_once_with("https://example.com/x.png")
        self.assertEqual(self.vision.got, [b"the picture"])
        self.vision.got.clear()
        looks = self.watch_reads()
        for src in self.sources()["file"]:
            with self.subTest(src=src), self.assertRaises(ValueError) as e:
                self.svc.prepare(self.user(src), None, {})
            self.assertEqual(str(e.exception), "an image must be a data: URL (the picture's bytes in base64) or an "
                                               "http(s) URL on this server")
        self.assert_unread(looks, self.sources()["file"])

    def test_over_http_a_file_that_exists_one_that_does_not_and_a_url_get_the_same_400(self):
        httpd = serve(self.svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)

        def post(path, src):
            part = {"type": "image_url", "image_url": {"url": src}} if path.endswith("completions") else \
                {"type": "image", "source": {"type": "url", "url": src}}
            body = {"model": "m", "max_tokens": 8, "messages": [{"role": "user", "content": [
                {"type": "text", "text": "what is it?"}, part]}]}
            c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=30)
            try:
                c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
                r = c.getresponse()
                return r.status, json.loads(r.read())
            finally:
                c.close()

        for path in ("/v1/chat/completions", "/v1/messages"):
            answers = []
            for src in (str(self.file), str(self.dir / "missing.png"), "http://127.0.0.1:9/x.png"):
                with self.subTest(path=path, src=src):
                    status, body = post(path, src)
                    self.assertEqual(status, 400, body)
                    self.assertIn(REFUSED, json.dumps(body))
                    answers.append(body)
            self.assertEqual(answers[0], answers[1])
            self.assertEqual(answers[1], answers[2])
        self.assertEqual(self.vision.got, [])

    def test_an_allowed_url_follows_redirects_only_to_http_addresses(self):
        import http.server
        import threading

        class Redirects(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                target = {"/to-http": "/picture", "/to-ftp": "ftp://127.0.0.1:9/x.png",
                          "/to-file": "file://" + str(here)}.get(self.path)
                if target is not None:
                    self.send_response(302)
                    self.send_header("Location", target)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", "11")
                self.end_headers()
                self.wfile.write(b"the picture")

        here = self.file
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Redirects)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        self.assertEqual(server.Vision.download(base + "/to-http"), b"the picture")
        with mock.patch.object(server.urllib.request.FTPHandler, "ftp_open") as ftp, \
                mock.patch.object(server.urllib.request.FileHandler, "file_open") as file:
            for path, why in (("/to-ftp", "a redirect to an address that is not http"),     # urllib alone follows it
                              ("/to-file", "is not allowed")):                              # urllib refuses this one
                with self.subTest(path=path), self.assertRaisesRegex(ValueError, "could not be read: .*" + why):
                    server.Vision.download(base + path)
        ftp.assert_not_called()
        file.assert_not_called()


if __name__ == "__main__":
    unittest.main()
