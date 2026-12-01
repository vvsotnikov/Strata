"""With ``Service.public_errors`` on (``"public_errors": true`` or ``--public-errors``), 400/403/413 client refusals
use clean OpenAI/Anthropic wording and omit local CLI flags, config filenames, env vars and Python exception reprs.
Off by default, keeping Strata's local CLI hints unchanged.

    python -m unittest serve.test_public_errors -v
"""
import http.client
import json
import unittest
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve.server import (CTX_SLACK, INPUT_TOO_LONG_PUBLIC, UNREADABLE_PUBLIC, ByteTokenizer, MockEngine, Service,
                          Vision, serve)

ROOT = Path(__file__).resolve().parents[1]
CTX = 8192
PROMPT = 1024
ROOM = CTX - CTX_SLACK - PROMPT


class PublicErrorsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = MockEngine(tok, "</think>\n\nok", max_context=CTX)
        cls.svc = Service(cls.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), fit_max_tokens=False)
        cls.httpd = serve(cls.svc, port=0)
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def tearDown(self):
        self.svc.public_errors = False
        self.svc.fit_max_tokens = False
        self.svc.vision = None

    def post(self, path: str, body: dict | bytes, headers: dict | None = None):
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        hdrs = {"Content-Type": "application/json", **(headers or {})}
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            c.request("POST", path, raw, hdrs)
            r = c.getresponse()
            return r.status, json.loads(r.read())
        finally:
            c.close()

    def test_context_overflow_uses_openai_and_anthropic_public_wording(self):
        self.svc.public_errors = True
        with mock.patch.object(self.svc, "encode_prompt", return_value=[ord("x")] * PROMPT):
            status, chat_over = self.post(
                "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": ROOM + 50}
            )
            self.assertEqual(status, 400)
            self.assertEqual(
                chat_over,
                {
                    "error": {
                        "type": "invalid_request_error",
                        "param": "max_tokens",
                        "message": f"max_tokens can be at most {ROOM} for this input.",
                    }
                },
            )

            status, resp_over = self.post("/v1/responses", {"input": "hi", "max_output_tokens": ROOM + 50})
            self.assertEqual(status, 400)
            self.assertEqual(resp_over["error"]["message"], f"max_output_tokens can be at most {ROOM} for this input.")
            self.assertEqual(resp_over["error"]["param"], "max_output_tokens")

            status, anth_over = self.post(
                "/v1/messages", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": ROOM + 50}
            )
            self.assertEqual(status, 400)
            self.assertNotIn("strata-", anth_over["error"]["message"])
            self.assertTrue(anth_over["error"]["message"].startswith("input length and `max_tokens` exceed context limit:"))

        with mock.patch.object(self.svc, "encode_prompt", return_value=[ord("x")] * CTX):
            for path in ("/v1/chat/completions", "/v1/chat/completions/input_tokens", "/v1/responses"):
                body = {"input": "hi"} if path == "/v1/responses" else {"messages": [{"role": "user", "content": "hi"}]}
                status, no_room = self.post(path, body)
                self.assertEqual(status, 400, path)
                self.assertEqual(no_room["error"]["message"], INPUT_TOO_LONG_PUBLIC, path)
                self.assertEqual(no_room["error"]["code"], "context_length_exceeded", path)

    def test_default_off_keeps_local_cli_overflow_hints(self):
        self.svc.public_errors = False
        with mock.patch.object(self.svc, "encode_prompt", return_value=[ord("x")] * PROMPT):
            status, body = self.post(
                "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": ROOM + 50}
            )
            self.assertEqual(status, 400)
            self.assertIn("fit_max_tokens", body["error"]["message"])

    def test_malformed_shapes_and_client_errors_omit_internals_when_public(self):
        self.svc.public_errors = True
        # Malformed shape raising TypeError/AttributeError inside normalization -> UNREADABLE_PUBLIC, no Python repr.
        with mock.patch.object(self.svc, "encode_prompt", side_effect=KeyError("secret_internal_key")):
            status, bad_shape = self.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 400)
        self.assertEqual(bad_shape, {"error": {"type": "invalid_request_error", "message": UNREADABLE_PUBLIC}})

        # Tool parameters wrong type omits Python type name (", not str").
        status, bad_tool = self.post(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "function", "function": {"name": "fn", "parameters": "not-an-object"}}],
            },
        )
        self.assertEqual(status, 400)
        self.assertEqual(
            bad_tool["error"]["message"],
            'tools[0] (fn): "parameters" must be an object (the JSON schema of its parameters)',
        )

        # Structured response_format + tools omits "/MCP".
        status, bad_fmt = self.post(
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"type": "function", "function": {"name": "fn", "parameters": {"type": "object"}}}],
                "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"}}},
            },
        )
        self.assertEqual(status, 400)
        self.assertEqual(bad_fmt["error"]["message"], "structured response_format with tools is not supported")

        # logit_bias without engine support omits "CUDA/HIP".
        status, bad_bias = self.post(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "logit_bias": {"1": 1.0}},
        )
        self.assertEqual(status, 400)
        self.assertEqual(bad_bias["error"]["message"], "logit_bias: this engine does not support token biases")

        # Vision off omits "--vision off" / "strata launch".
        status, no_vision = self.post(
            "/v1/chat/completions",
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}],
                    }
                ]
            },
        )
        self.assertEqual(status, 400)
        self.assertEqual(no_vision["error"]["message"], "this model does not accept images")

        # Bad data: image and corrupt image bytes omit base64 / Pillow exception text.
        class _LoaderVision:
            dir = Path("/tmp")

            def encode_all(self, sources, cancel=None):
                for src in sources:
                    Vision.normalize(Vision.load(src))
                return []

        self.svc.vision = _LoaderVision()
        for bad_url, expected in (
            ("data:image/png;base64", "the image's data: URL could not be read"),
            ("data:image/png;base64,bm90LWFuLWltYWdl", "the image could not be read"),
        ):
            status, bad_img = self.post(
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": bad_url}}]}]},
            )
            self.assertEqual(status, 400, bad_url)
            self.assertEqual(bad_img["error"]["message"], expected, bad_url)

        # Foreign web page 403 and oversized Content-Length 413 omit config / env hints.
        status, foreign = self.post(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}]},
            headers={"Origin": "https://evil.example"},
        )
        self.assertEqual(status, 403)
        self.assertEqual(foreign["error"]["message"], "web pages of https://evil.example may not use this server without an API key")

        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            c.putrequest("POST", "/v1/chat/completions")
            c.putheader("Content-Type", "application/json")
            c.putheader("Content-Length", str(512 << 20))
            c.endheaders()
            r = c.getresponse()
            over_413 = json.loads(r.read())
            self.assertEqual(r.status, 413)
            self.assertEqual(over_413["error"]["message"], "the request body is larger than 256 MiB")
        finally:
            c.close()


if __name__ == "__main__":
    unittest.main()
