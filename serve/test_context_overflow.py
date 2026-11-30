"""#1615: recognizable context-overflow errors over HTTP, without a GPU or model pack.

    python -m unittest serve.test_context_overflow -v
"""
import http.client
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import server
from serve.frontend import ChatTemplate
from serve.server import CTX_SLACK, ByteTokenizer, MockEngine, Service, serve

ROOT = Path(__file__).resolve().parents[1]
CTX = 131072
APIS = (("/v1/chat/completions", "max_tokens"),
        ("/v1/messages", "max_tokens"),
        ("/v1/responses", "max_output_tokens"))


class ContextOverflow(unittest.TestCase):
    MARGIN = 8      # `strata --serve` (and any engine that names no engine_kind) refuses prompt + max_new + 8 > context

    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.engine = MockEngine(tok, "ok", max_context=CTX)
        cls.svc = Service(cls.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self.svc.fit_max_tokens = False

    def post(self, path, budget_key, prompt_tokens, max_tokens=None, stream=False):
        body = {"input": "hi"} if path == "/v1/responses" else {
            "messages": [{"role": "user", "content": "hi"}]}
        body["stream"] = stream
        if max_tokens is not None:
            body[budget_key] = max_tokens
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            with mock.patch.object(self.svc, "encode_prompt", return_value=[ord("x")] * prompt_tokens):
                c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
                r = c.getresponse()
                return r.status, r.getheader("Content-Type"), json.loads(r.read())
        finally:
            c.close()

    def test_both_overflow_errors_are_recognizable_before_streaming(self):
        # The full prompt case reproduces #1615. fit_max_tokens cannot rescue it.
        cases = ((150722, None, False, "no room to answer"),
                 (150722, 16, True, "no room to answer"),
                 (150722, 16, False, "+ max tokens (16)"),
                 (1024, CTX, False, f"+ max tokens ({CTX})"))
        for path, key in APIS:
            for stream in (False, True):
                for prompt, budget, fit, detail in cases:
                    with self.subTest(path=path, stream=stream, prompt=prompt, budget=budget, fit=fit):
                        self.svc.fit_max_tokens = fit
                        with mock.patch.object(self.engine, "generate") as generate:
                            status, content_type, body = self.post(path, key, prompt, budget, stream)
                        generate.assert_not_called()
                        self.assertEqual(status, 400, body)
                        self.assertIn("application/json", content_type)
                        error = body["error"]
                        self.assertEqual(error["type"], "invalid_request_error")
                        message = error["message"]
                        # OpenAI's established wording, recognized by client overflow classifiers.
                        self.assertIn("exceeds the context window", message)
                        self.assertIn(f"prompt ({prompt} tokens)", message)
                        self.assertIn(detail, message)
                        self.assertIn(f"({CTX})", message)
                        self.assertIn("requests are never truncated", message)
                        if "+ max tokens" in detail:
                            room = max(0, CTX - self.MARGIN - prompt)
                            self.assertIn(f"max_tokens (at most {room} here)", message)
                            self.assertIn('"fit_max_tokens": true', message)
                        if path == "/v1/responses":
                            self.assertEqual(error["code"], "context_length_exceeded")
                            self.assertEqual(error["param"], "input")
                        else:
                            self.assertEqual(set(error), {"type", "message"})

    def test_the_anthropic_route_says_it_the_way_anthropic_does_and_keeps_strata_s_sentence(self):
        # #4838: Claude Code decides from the words of a 400: "prompt is too long" makes it compact, "input length and `max_tokens` exceed
        # context limit" makes it shorten max_tokens. Strata's own sentence stays after it, so the other clients' phrase is still in the message.
        for stream in (False, True):
            with self.subTest(stream=stream, case="prompt alone"):
                status, _, body = self.post("/v1/messages", "max_tokens", 150722, 16, stream)
                self.assertEqual(status, 400, body)
                message = body["error"]["message"]
                self.assertTrue(message.startswith(f"prompt is too long: 150722 tokens > {CTX - self.MARGIN - 1} maximum; "), message)
                self.assertIn("request exceeds the context window", message)
                self.assertEqual(body["error"]["type"], "invalid_request_error")
            with self.subTest(stream=stream, case="prompt plus max_tokens"):
                status, _, body = self.post("/v1/messages", "max_tokens", 1024, CTX, stream)
                self.assertEqual(status, 400, body)
                message = body["error"]["message"]
                self.assertTrue(message.startswith(f"input length and `max_tokens` exceed context limit: 1024 + {CTX} > {CTX - self.MARGIN}; "), message)
                self.assertIn("request exceeds the context window", message)
        for path, key in (("/v1/chat/completions", "max_tokens"), ("/v1/responses", "max_output_tokens")):
            with self.subTest(path=path):
                status, _, body = self.post(path, key, 150722, 16)
                self.assertEqual(status, 400, body)
                self.assertTrue(body["error"]["message"].startswith("request exceeds the context window"), body)   # the other dialects are unchanged

    def test_default_service_shortens_an_overshooting_budget_in_every_dialect(self):
        # the Service default (fit_max_tokens on): a prompt that fits is answered, streaming or not; the prompt that
        # alone leaves no room is the 400 of the strict test above
        self.assertTrue(Service(self.engine, ByteTokenizer(), self.svc.template).fit_max_tokens)
        self.svc.fit_max_tokens = True
        for path, key in APIS:
            for stream in (False, True):
                with self.subTest(path=path, stream=stream):
                    if not stream:      # (a 200 stream is SSE, not the JSON post() reads)
                        with mock.patch.object(self.engine, "generate", wraps=self.engine.generate) as generate:
                            status, _, body = self.post(path, key, 1024, CTX, stream)
                        self.assertEqual(status, 200, body)
                        self.assertEqual(generate.call_args.args[1], CTX - self.MARGIN - 1024)
                    status, _, body = self.post(path, key, CTX - self.MARGIN, CTX, stream)
                    self.assertEqual(status, 400, body)
                    self.assertIn("no room to answer", body["error"]["message"])

    def test_one_token_of_room_still_answers_but_zero_is_rejected(self):
        for path, key in APIS:
            for fit in (False, True):
                with self.subTest(path=path, fit=fit):
                    self.svc.fit_max_tokens = fit
                    status, _, body = self.post(path, key, CTX - self.MARGIN - 1, 1)
                    self.assertEqual(status, 200, body)
                    status, _, body = self.post(path, key, CTX - self.MARGIN, 1)
                    self.assertEqual(status, 400, body)
                    self.assertIn("exceeds the context window", body["error"]["message"])

    def test_prepare_preserves_prompt_and_budget_limits(self):
        ids = [ord("x")] * 1024
        room = CTX - self.MARGIN - len(ids)
        for fit in (False, True):
            self.svc.fit_max_tokens = fit
            for budget in (None, 0, -1, 1, room, room + 1):
                with self.subTest(fit=fit, budget=budget), \
                        mock.patch.object(self.svc, "encode_prompt", return_value=ids):
                    if budget == room + 1 and not fit:
                        with self.assertRaises(ValueError):
                            self.svc.prepare([], None, {}, budget)
                    else:
                        prepared, _, maximum = self.svc.prepare([], None, {}, budget)
                        self.assertEqual(prepared, ids)
                        self.assertEqual(maximum, 1 if budget == 1 else room)

    def test_a_request_may_fill_the_context_up_to_the_engines_margin_and_not_one_token_more(self):
        self.assertEqual(getattr(self.engine, "ctx_margin", CTX_SLACK), self.MARGIN)
        room = CTX - self.MARGIN - 1024
        for path, key in APIS:
            for fit in (False, True):
                with self.subTest(path=path, fit=fit):
                    self.svc.fit_max_tokens = fit
                    with mock.patch.object(self.engine, "generate", wraps=self.engine.generate) as generate:
                        status, _, body = self.post(path, key, 1024, room)
                    self.assertEqual(status, 200, body)
                    self.assertEqual(generate.call_args.args[1], room)          # prompt + max_tokens = context - margin: as asked
                    with mock.patch.object(self.engine, "generate", wraps=self.engine.generate) as generate:
                        status, _, body = self.post(path, key, 1024, room + 1)
                    if fit:
                        self.assertEqual(status, 200, body)
                        self.assertEqual(generate.call_args.args[1], room)      # one more: shortened by one
                    else:
                        generate.assert_not_called()
                        self.assertEqual(status, 400, body)
                        self.assertIn(f"max_tokens (at most {room} here)", body["error"]["message"])


class DeepSeekContextOverflow(ContextOverflow):
    """Every test above with the DeepSeek engine's margin: it refuses only prompt + max_new > context."""
    MARGIN = 0

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.engine.ctx_margin = 0       # what StrataEngine takes from the engine's INFO engine_kind=ds4 (EngineMargin below)


# A stand-in for the engine process: its INFO line, READY, then each GEN refused the way that engine refuses it, or
# answered with max_new tokens.  Each GEN's prompt length and max_new go to the --log file.
FAKE_ENGINE = r'''import sys
args = sys.argv[1:]
ctx = int(args[args.index("--max-context") + 1])
log = open(args[args.index("--log") + 1], "a")
if args[args.index("--kind") + 1] == "ds4":     # src/dsv41: ds4_model.cu's INFO line; ds4_main.cpp refuses prompt + max_new > context
    print(f"INFO context={ctx} kv=fp4 kv_resident={ctx} expert_slots=11008 engine_kind=ds4 cpu_experts=0 ram_experts=0 "
          "engine=ds4-0.1", flush=True)
    margin = 0
else:                                           # src/program/generate.cpp refuses prompt + max_new + 8 > context
    print("INFO engine=0.1.50", flush=True)
    margin = 8
print(f"READY {ctx} stop", flush=True)
for line in sys.stdin:
    f = line.split()
    if not f or f[0] == "QUIT":
        break
    if f[0] != "GEN":
        continue
    max_new, n = int(f[1]), len(f[-1].split(","))
    log.write(f"{n} {max_new}\n")
    log.flush()
    if n + max_new + margin > ctx:
        print(f"ERR the prompt ({n} tokens) and max_new {max_new} are more than the context {ctx}", flush=True)
        continue
    for i in range(max_new):
        print(f"T {120 + i % 2}", flush=True)
    print(f"DONE {max_new} {n} 1.0 1.0 length 0 0 0 0 0", flush=True)
'''


class EngineMargin(unittest.TestCase):
    """The real StrataEngine and Service over an engine process: the margin comes from the engine's INFO line, and a
    request that fills the context up to it reaches the engine and is served whole (a thinking budget's second pass too)."""
    CTX = 512

    def start(self, kind):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        script, self.log = Path(tmp.name) / "engine.py", Path(tmp.name) / "gen.log"
        script.write_text(FAKE_ENGINE, encoding="utf-8")
        real = server.subprocess.Popen
        with mock.patch.object(server.subprocess, "Popen", lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)), \
                mock.patch.object(server, "end_leftover_engines", lambda exe: None):
            engine = server.StrataEngine("strata", ["--max-context", str(self.CTX), "--kind", kind, "--log", str(self.log)])
        self.addCleanup(engine.unload)
        svc = Service(engine, ByteTokenizer(), ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.fit_max_tokens = False
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return engine, svc, httpd.server_address[1]

    def post(self, svc, port, prompt_tokens, max_tokens, **extra):
        body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": max_tokens, **extra}
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            with mock.patch.object(svc, "encode_prompt", return_value=[ord("x")] * prompt_tokens):
                c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
                r = c.getresponse()
                return r.status, json.loads(r.read())
        finally:
            c.close()

    def gens(self):
        return [tuple(map(int, line.split())) for line in self.log.read_text().splitlines()]

    def test_each_engine_s_margin_is_the_one_it_refuses_with(self):
        for kind, margin in (("ds4", 0), ("generic", 8)):
            with self.subTest(kind=kind):
                engine, svc, port = self.start(kind)
                self.assertEqual(engine.ctx_margin, margin)
                room = self.CTX - margin - 300
                status, body = self.post(svc, port, 300, room)
                self.assertEqual(status, 200, body)
                self.assertEqual(body["usage"]["completion_tokens"], room)
                self.assertEqual(self.gens(), [(300, room)])                # prompt + max_new = context - margin
                status, body = self.post(svc, port, 300, room + 1)
                self.assertEqual(status, 400, body)
                self.assertIn(f"max_tokens (at most {room} here)", body["error"]["message"])
                self.assertEqual(len(self.gens()), 1)                      # refused before the engine
                svc.fit_max_tokens = True
                status, body = self.post(svc, port, 300, room + 1)
                self.assertEqual(status, 200, body)
                self.assertEqual(self.gens()[-1], (300, room))              # shortened to the room the engine leaves

    def test_a_thinking_budget_s_second_pass_still_fits_the_deepseek_context(self):
        engine, svc, port = self.start("ds4")
        room = self.CTX - 300
        status, body = self.post(svc, port, 300, room, reasoning_budget_tokens=20)
        self.assertEqual(status, 200, body)
        self.assertEqual(body["usage"]["completion_tokens"], room)
        gens = self.gens()
        self.assertGreater(len(gens), 1, gens)                              # the wrap-up's pass ran
        self.assertTrue(all(n + max_new == self.CTX for n, max_new in gens), gens)


if __name__ == "__main__":
    unittest.main()
