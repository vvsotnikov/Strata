"""A request's own "fit_max_tokens": true shortens an output limit past the room left, false answers 400, absent follows
the server's setting.  On /v1/chat/completions, /v1/messages and /v1/responses, without a GPU or model pack.

    python -m unittest serve.test_request_fit -v
"""
import http.client
import json
import unittest
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve.server import CTX_SLACK, ByteTokenizer, MockEngine, Service, serve

ROOT = Path(__file__).resolve().parents[1]
CTX = 8192
PROMPT = 1024
ROOM = CTX - CTX_SLACK - PROMPT          # what the engine leaves of the context for this prompt
APIS = (("/v1/chat/completions", "max_tokens"),
        ("/v1/messages", "max_tokens"),
        ("/v1/responses", "max_output_tokens"))


class RequestFit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = MockEngine(tok, "</think>\n\nok", max_context=CTX)
        cls.svc = Service(cls.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def tearDown(self):
        self.svc.fit_max_tokens = True
        self.svc.api_monitor = False
        self.svc.public_errors = False

    def post(self, path, key, max_tokens, stream=False, **extra):
        body = {"input": "hi"} if path == "/v1/responses" else {"messages": [{"role": "user", "content": "hi"}]}
        body.update({key: max_tokens, "stream": stream, **extra})
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            with mock.patch.object(self.svc, "encode_prompt", return_value=[ord("x")] * PROMPT), \
                    mock.patch.object(self.engine, "generate", wraps=self.engine.generate) as generate:
                c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
                r = c.getresponse()
                raw = r.read()
            return r.status, (json.loads(raw) if not stream or r.status != 200 else raw), generate
        finally:
            c.close()

    def test_the_request_s_choice_wins_and_absent_follows_the_server(self):
        for path, key in APIS:
            for server_fit in (True, False):
                for field in (True, False, None):
                    with self.subTest(path=path, server=server_fit, request=field):
                        self.svc.fit_max_tokens = server_fit
                        extra = {} if field is None else {"fit_max_tokens": field}
                        status, body, generate = self.post(path, key, ROOM + 100, **extra)
                        if (server_fit if field is None else field):
                            self.assertEqual(status, 200, body)
                            self.assertEqual(generate.call_args.args[1], ROOM)      # shortened to the room left
                        else:
                            self.assertEqual(status, 400, body)
                            generate.assert_not_called()
                            self.assertIn(f"at most {ROOM} here", json.dumps(body))

    def test_a_limit_that_fits_is_untouched_either_way(self):
        for path, key in APIS:
            for field in (True, False):
                with self.subTest(path=path, request=field):
                    status, body, generate = self.post(path, key, ROOM, fit_max_tokens=field)
                    self.assertEqual(status, 200, body)
                    self.assertEqual(generate.call_args.args[1], ROOM)

    def test_streaming_requests_take_the_field_too(self):
        self.svc.fit_max_tokens = False
        for path, key in APIS:
            with self.subTest(path=path, request=True):
                status, _, generate = self.post(path, key, ROOM + 100, stream=True, fit_max_tokens=True)
                self.assertEqual(status, 200)
                self.assertEqual(generate.call_args.args[1], ROOM)
        self.svc.fit_max_tokens = True
        for path, key in APIS:
            with self.subTest(path=path, request=False):
                status, body, generate = self.post(path, key, ROOM + 100, stream=True, fit_max_tokens=False)
                self.assertEqual(status, 400, body)
                generate.assert_not_called()

    def test_the_field_is_taken_out_before_the_body_is_read(self):
        self.svc.api_monitor = True
        for path, key in APIS:
            with self.subTest(path=path):
                status, body, _ = self.post(path, key, ROOM + 100, fit_max_tokens=True)
                self.assertEqual(status, 200, body)
                record = self.svc.request_records(self.svc.request_records()[0]["id"])     # the newest, with its body
                self.assertEqual(record["path"], path)
                self.assertIn(key, record["input"])
                self.assertNotIn("fit_max_tokens", record["input"])

    def test_a_value_that_is_not_true_or_false_is_a_400(self):
        for path, key in APIS:
            for bad in ("true", 1, 0, [], {}):
                with self.subTest(path=path, value=bad):
                    status, body, generate = self.post(path, key, ROOM, fit_max_tokens=bad)
                    self.assertEqual(status, 400, body)
                    generate.assert_not_called()
                    self.assertIn("fit_max_tokens: true or false", json.dumps(body))
            with self.subTest(path=path, value=None):       # null: as if absent
                status, body, _ = self.post(path, key, ROOM, fit_max_tokens=None)
                self.assertEqual(status, 200, body)
        self.svc.public_errors = True
        status, body, _ = self.post("/v1/chat/completions", "max_tokens", ROOM, fit_max_tokens="true")
        self.assertEqual(status, 400)
        self.assertNotIn("fit_max_tokens", json.dumps(body))

    def test_respects_engine_ctx_margin_from_strata_3(self):
        self.svc.fit_max_tokens = False
        self.engine.ctx_margin = 0
        try:
            ds4_room = CTX - PROMPT
            status, body, generate = self.post("/v1/chat/completions", "max_tokens", ds4_room + 50, fit_max_tokens=True)
            self.assertEqual(status, 200, body)
            self.assertEqual(generate.call_args.args[1], ds4_room)
        finally:
            self.engine.ctx_margin = CTX_SLACK


if __name__ == "__main__":
    unittest.main()
