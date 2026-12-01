"""Constrained decoding (serve/constrain.py): the answer's mask follows the schema, the thinking is free, the engine's
pump feeds and answers each request's matcher, a request is masked only where it can be, and a streamed answer goes
out as its mask writes it."""
import base64
import io
import json
import queue
import threading
import types
import unittest
from http.client import HTTPConnection
from unittest import mock

from serve import constrain, frontend
from serve.frontend import ChatTemplate
from serve.server import Service, StrataEngine, default_model_name, serve
from serve.test_dsv41 import TEMPLATE, DsEngine, WEATHER, call, mini_tokenizer

EOS, THINK, END_THINK = 256, 257, 258


class ByteVocabTokenizer:
    """One token a byte, then <eos> (control), <think> and </think> (user-defined), as the pack's tokenizer reads."""

    def __init__(self):
        self.tokens = [chr(0x100 + i) for i in range(256)] + ["<eos>", "<think>", "</think>"]
        self.token_types = [1] * 256 + [3, 4, 4]
        self.ids = {t: i for i, t in enumerate(self.tokens)}

    def token_bytes(self, i):
        return bytes([i]) if i < 256 else self.tokens[i].encode()

    def encode(self, s, parse_special=False):
        return list(s.encode())


SCHEMA = {"type": "object", "additionalProperties": False, "required": ["gaps", "level"],
          "properties": {"gaps": {"type": "array", "maxItems": 2, "items": {"type": "string"}},
                         "level": {"enum": ["low", "high"]}}}
FORMAT = {"type": "json_schema", "json_schema": {"name": "review", "schema": SCHEMA}}


def allowed(reply):
    kind, _, rest = reply.partition(" ")
    if kind == "MF":
        return None
    bits = base64.b64decode(rest.split(" ", 1)[1])
    return {i for i in range(len(bits) * 8) if bits[i // 8] >> (i % 8) & 1}


def feed_text(c, text):
    for t in text.encode():
        c.feed(t)


@unittest.skipUnless(constrain.available(), "llguidance is not installed")
class Mask(unittest.TestCase):
    def setUp(self):
        self.vocab = constrain.Vocab(ByteVocabTokenizer(), [EOS])

    def test_the_mask_follows_the_schema_token_by_token(self):
        c = constrain.Spec(self.vocab, FORMAT, thinking=False).for_pass([1, 2, 3])
        self.assertTrue(c.armed)
        self.assertNotIn(ord("`"), allowed(c.reply(5)))            # no fence, no prose: the JSON itself
        feed_text(c, '{"gaps": ["a", "b"')
        ok = allowed(c.reply(5))
        self.assertIn(ord("]"), ok)
        self.assertNotIn(ord(","), ok)                              # maxItems 2: a third gap cannot start
        feed_text(c, '], "level": "')
        ok = allowed(c.reply(5))
        self.assertEqual(ok & {ord("l"), ord("h"), ord("x")}, {ord("l"), ord("h")})   # the enum's values only
        feed_text(c, 'high"}')
        self.assertEqual(allowed(c.reply(5)), {EOS})                 # complete: only the end
        self.assertEqual(c.masked, 4)

    def test_whitespace_cannot_run_on(self):
        c = constrain.Spec(self.vocab, FORMAT, thinking=False).for_pass([1])
        feed_text(c, "\n\n\n\n")                                  # at most 4 before the JSON
        self.assertEqual(allowed(c.reply(1)) & {ord("\n"), ord(" "), ord("{")}, {ord("{")})
        feed_text(c, '{"gaps": ')                                     # compact, ", " and ": " between items
        self.assertNotIn(ord(" "), allowed(c.reply(1)))
        self.assertNotIn(ord("\n"), allowed(c.reply(1)))

    def test_no_special_token_is_allowed_inside_the_answer(self):
        c = constrain.Spec(self.vocab, FORMAT, thinking=False).for_pass([1])
        feed_text(c, '{"gaps": ["')
        self.assertFalse(allowed(c.reply(1)) & {EOS, THINK, END_THINK})

    def test_the_thinking_is_free_and_the_mask_starts_after_its_end(self):
        spec = constrain.Spec(self.vocab, FORMAT, thinking=True)
        c = spec.for_pass([1, 2, THINK])
        self.assertFalse(c.armed)
        self.assertEqual(spec.keys(c), f" mask=1 mask_after={END_THINK}")
        feed_text(c, "let me think {")
        self.assertFalse(c.armed)
        c.feed(END_THINK)
        self.assertTrue(c.armed)
        self.assertIn(ord("{"), allowed(c.reply(2)))

    def test_a_pass_whose_prompt_closed_the_thinking_is_masked_from_its_first_token(self):
        spec = constrain.Spec(self.vocab, FORMAT, thinking=True)
        wrapped = [1, THINK] + list(b"long thoughts") + [END_THINK] + list(b"\n\n")   # the budget's wrap-up
        c = spec.for_pass(wrapped)
        self.assertTrue(c.armed)
        self.assertEqual(spec.keys(c), " mask=1")
        self.assertTrue(constrain.Spec(self.vocab, FORMAT, thinking=False).for_pass([1, 2]).armed)

    def test_an_mq_before_the_answer_began_frees_it(self):
        c = constrain.Spec(self.vocab, FORMAT, thinking=True).for_pass([THINK])
        self.assertEqual(c.reply(3), "MF 3")
        c.feed(END_THINK)
        self.assertEqual(c.reply(3), "MF 3")                        # given up for the rest of the pass

    def test_a_token_outside_the_grammar_frees_the_rest_of_the_answer(self):
        c = constrain.Spec(self.vocab, FORMAT, thinking=False).for_pass([1])
        feed_text(c, "x")
        self.assertEqual(c.reply(4), "MF 4")
        self.assertEqual(c.failed, "a token outside the grammar")

    def test_keywords_the_grammar_cannot_express_leave_the_rest_masked(self):
        schema = {**SCHEMA, "properties": {**SCHEMA["properties"],
                                           "gaps": {"type": "array", "maxItems": 2, "uniqueItems": True,
                                                    "items": {"type": "string", "format": "unheard-of"}}}}
        c = constrain.Spec(self.vocab, {"type": "json_schema", "json_schema": {"schema": schema}},
                           thinking=False).for_pass([1])
        feed_text(c, '{"gaps": ["a", "a"')
        self.assertNotIn(ord(","), allowed(c.reply(1)))              # maxItems still holds

    def test_json_object_and_the_responses_format(self):
        c = constrain.Spec(self.vocab, {"type": "json_object"}, thinking=False).for_pass([1])
        self.assertEqual(allowed(c.reply(1)) & {ord("{"), ord("[")}, {ord("{")})
        rf = constrain.format_of({"text": {"format": {"type": "json_schema", "name": "r", "schema": SCHEMA}}})
        self.assertEqual(rf["json_schema"]["schema"], SCHEMA)
        self.assertIsNone(constrain.format_of({"response_format": {"type": "text"}}))


class _Stdin(io.StringIO):
    def flush(self):
        pass


@unittest.skipUnless(constrain.available(), "llguidance is not installed")
class Pump(unittest.TestCase):
    def engine(self):
        e = StrataEngine.__new__(StrataEngine)       # (no process: the pump's helpers and the registry alone)
        e.masks, e.masks_lock, e.wlock = {}, threading.Lock(), threading.Lock()
        e.proc = types.SimpleNamespace(stdin=_Stdin())
        return e

    def test_the_pump_feeds_each_request_its_tokens_and_answers_its_mq(self):
        e = self.engine()
        vocab = constrain.Vocab(ByteVocabTokenizer(), [EOS])
        c = constrain.Spec(vocab, FORMAT, thinking=False).for_pass([1])
        e.masks[5] = c
        for t in b'{"gaps": ["a", "b"':
            e._feed_mask(f"T 5 {t}\n", multi=True)
        e._feed_mask(f"T 6 {ord('x')}\n", multi=True)                 # another request's token
        e._answer_mask("MQ 5\n", e.proc)
        e._answer_mask("MQ 9\n", e.proc)                             # no matcher: no mask
        reply, other = e.proc.stdin.getvalue().splitlines()
        self.assertTrue(reply.startswith("MK 5 "))
        self.assertNotIn(ord(","), allowed(reply))
        self.assertEqual(other, "MF 9")

    def test_the_pump_answers_every_mq_even_with_no_pass_registered(self):
        import queue
        e = self.engine()
        e.proc.stdout = iter(["MQ 3\n", "T 3 65\n"])
        e.lines, e.slot_q, e.slot_busy, e.rid_q, e.multi = queue.Queue(), [], [], {3: queue.Queue()}, 4
        e._pump()
        self.assertEqual(e.proc.stdin.getvalue(), "MF 3\n")         # the engine never waits out its 5 s
        self.assertEqual(e.rid_q[3].get_nowait(), "T 65\n")         # and the request's lines still reach it

    def test_metrics_count_masked_answers_give_ups_and_misses(self):
        e = self.engine()
        vocab = constrain.Vocab(ByteVocabTokenizer(), [EOS])
        spec = constrain.Spec(vocab, FORMAT, thinking=False)
        before = constrain.counters.view()

        def answer(ids, max_new, sampling, cancel, embeddings, prefill_only, _proc, _rid, _lines, mask_keys=""):
            if _rid in (1, 2):
                e._answer_mask(f"MQ {_rid}\n", e.proc)           # one token masked
            if _rid == 2:
                e._mask_given_up(f"MG {_rid}\n")                # then the engine gave the mask up
            yield 1

        e._generate_pass = answer
        for rid in (1, 2):
            list(e._generate([1], 8, {constrain.KEY: spec}, threading.Event(), _rid=rid))
        list(e._generate([THINK], 8, {constrain.KEY: constrain.Spec(vocab, FORMAT, thinking=True)},
                         threading.Event(), _rid=3))            # thinking only: never reached its answer, not counted
        Service._with_constraint(types.SimpleNamespace(family="deepseek41", engine=e, tok=ByteVocabTokenizer(),
                                                       stop_ids={EOS}),
                                 {"response_format": {"type": "json_schema", "json_schema": {"schema": 5}}}, False, None)
        after = constrain.counters.view()
        self.assertEqual({k: after[k] - before[k] for k in after}, {"answers": 1, "tokens": 2, "given_up": 1, "off": 1})

    def test_one_conversation_is_rid_minus_one(self):
        e = self.engine()
        vocab = constrain.Vocab(ByteVocabTokenizer(), [EOS])
        e.masks[-1] = constrain.Spec(vocab, FORMAT, thinking=False).for_pass([1])
        e._feed_mask(f"T {ord('{')}\n", multi=False)
        e._answer_mask("MQ -1\n", e.proc)
        self.assertIn(ord('"'), allowed(e.proc.stdin.getvalue().strip()))

    def test_a_pass_registers_its_matcher_while_it_runs(self):
        e = self.engine()
        vocab = constrain.Vocab(ByteVocabTokenizer(), [EOS])
        spec = constrain.Spec(vocab, FORMAT, thinking=True)
        seen = {}

        def fake_pass(ids, max_new, sampling, cancel, embeddings, prefill_only, _proc, _rid, _lines, mask_keys=""):
            seen["keys"], seen["during"] = mask_keys, dict(e.masks)
            yield 1

        e._generate_pass = fake_pass
        self.assertEqual(list(e._generate([THINK], 8, {constrain.KEY: spec}, threading.Event(), _rid=7)), [1])
        self.assertEqual(seen["keys"], f" mask=1 mask_after={END_THINK}")
        self.assertIn(7, seen["during"])
        self.assertEqual(e.masks, {})                                # gone with the pass


@unittest.skipUnless(constrain.available(), "llguidance is not installed")
class Which(unittest.TestCase):
    def setUp(self):
        constrain._vocab = None

    def tearDown(self):
        constrain._vocab = None

    def service(self, family="deepseek41"):
        return types.SimpleNamespace(family=family, engine=types.SimpleNamespace(masks={}),
                                     tok=ByteVocabTokenizer(), stop_ids={EOS})

    def test_a_json_format_on_the_deepseek_engine_is_masked(self):
        out = Service._with_constraint(self.service(), {"response_format": FORMAT}, True, None)
        self.assertIsInstance(out[constrain.KEY], constrain.Spec)

    def test_tools_another_engine_or_plain_text_are_not(self):
        for svc, req, tools in ((self.service(), {"response_format": FORMAT}, [{"type": "function"}]),
                                (self.service("qwen35"), {"response_format": FORMAT}, None),
                                (self.service(), {"response_format": {"type": "text"}}, None),
                                (self.service(), {}, None)):
            self.assertNotIn(constrain.KEY, Service._with_constraint(svc, req, True, tools) or {})


REVIEW = {"type": "object", "additionalProperties": False, "required": ["title", "gaps", "level"],
          "properties": {"title": {"type": "string"},
                         "gaps": {"type": "array", "maxItems": 2, "items": {"type": "string"}},
                         "level": {"enum": ["low", "high"]}}}
REVIEW_FORMAT = {"type": "json_schema", "json_schema": {"name": "review", "schema": REVIEW}}
ANSWER = '{"title": "Photobooth", "gaps": ["light", "sound"], "level": "high"}'   # as the mask writes it
CHECKED = json.dumps(json.loads(ANSWER), separators=(",", ":"))                    # as the validation returns it
THOUGHT = "Weigh the gaps."


class MaskingEngine(DsEngine):
    """DsEngine behind StrataEngine's own mask wiring, in the pump's order: a pass registers its matcher (_generate);
    before each pick of the answer the engine asks MQ and the pump answers it (_answer_mask), then the pump feeds the
    token (_feed_mask) and the request reads it.  `give_up_at`: the engine writes MG before that answer token and
    picks the rest unmasked.  `gate_at`: it waits before that answer token until `release`."""
    _generate = StrataEngine._generate
    _feed_mask = StrataEngine._feed_mask
    _answer_mask = StrataEngine._answer_mask
    _mask_given_up = StrataEngine._mask_given_up

    def __init__(self, tok, script, give_up_at=None, gate_at=None):
        super().__init__(tok, script)
        self.masks, self.masks_lock, self.wlock = {}, threading.Lock(), threading.Lock()
        self.proc = types.SimpleNamespace(stdin=_Stdin())
        self.give_up_at, self.gate_at = give_up_at, gate_at
        self.blocked, self.release = threading.Event(), threading.Event()
        self.outside = []                    # answer tokens their mask did not allow: the script is not a masked answer

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        yield from self._generate(ids, max_new, sampling, cancel, embeddings)

    def _generate_pass(self, ids, max_new, sampling, cancel, embeddings=None, prefill_only=False, _proc=None,
                       _rid=None, _lines=None, mask_keys=""):
        c, free, n = self.masks.get(-1), not mask_keys, 0
        for t in DsEngine.generate(self, ids, max_new, sampling, cancel, embeddings):
            if c is not None and c.armed:            # a pick of the answer
                if n == self.gate_at:
                    self.blocked.set()
                    self.release.wait(10)
                if n == self.give_up_at and not free:
                    self._mask_given_up("MG -1\n")
                    free = True
                if not free:
                    self._answer_mask("MQ -1\n", self.proc)
                    reply = self.proc.stdin.getvalue().splitlines()[-1]
                    free = reply.startswith("MF")
                    if not free and t not in allowed(reply):
                        self.outside.append(t)
                n += 1
            self._feed_mask(f"T {t}\n", 0)
            yield t


def deltas(chunks, key):
    return [c["choices"][0]["delta"][key] for c in chunks if c.get("choices") and c["choices"][0]["delta"].get(key)]


@unittest.skipUnless(constrain.available(), "llguidance is not installed")
class Stream(unittest.TestCase):
    """A JSON answer streamed from /v1/chat/completions on the DeepSeek engine: as its mask writes it while the mask
    holds, held to be checked where it does not."""

    @classmethod
    def setUpClass(cls):
        cls.tok = mini_tokenizer()

    def setUp(self):
        constrain._vocab = None                  # the server's one Vocab: this tokenizer's, not another test's
        self.addCleanup(setattr, constrain, "_vocab", None)
        self.before = constrain.counters.view()

    def start(self, script, **engine_kw):
        engine = MaskingEngine(self.tok, script, **engine_kw)
        svc = Service(engine, self.tok, ChatTemplate(TEMPLATE), model_name=default_model_name({"arch": "deepseek41"}))
        svc.model_arch = "deepseek41"
        svc.set_family("deepseek41")
        svc.answer_room = False
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.addCleanup(frontend.use_family, None)
        self.addCleanup(engine.release.set)      # (first: a gated request must end before the server closes)
        self.port, self.engine = httpd.server_address[1], engine
        return engine

    def counted(self):
        after = constrain.counters.view()
        return {k: after[k] - self.before[k] for k in after}

    def body(self, **extra):
        return {"messages": [{"role": "user", "content": "Review the plan."}], "response_format": REVIEW_FORMAT,
                "reasoning_effort": "low", **extra}

    def request(self, method, path, body=None):
        conn = HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            conn.request(method, path, json.dumps(body) if body is not None else None,
                         {"Content-Type": "application/json"})
            response = conn.getresponse()
            return response.status, json.loads(response.read())
        finally:
            conn.close()

    def open_stream(self, body):
        """The streamed reply's `data:` items as they arrive, on a queue that ends with None."""
        conn = HTTPConnection("127.0.0.1", self.port, timeout=30)
        conn.request("POST", "/v1/chat/completions", json.dumps({**body, "stream": True}),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        self.assertEqual(response.status, 200)
        items = queue.Queue()

        def read():
            try:
                for line in response:
                    line = line.decode().strip()
                    if line.startswith("data: "):
                        items.put(line[6:])
            finally:
                items.put(None)
                conn.close()
        threading.Thread(target=read, daemon=True).start()
        return items

    @staticmethod
    def take(items, quiet=10.0):
        """The items until the stream ends, or until none came for `quiet` seconds."""
        out = []
        while True:
            try:
                item = items.get(timeout=quiet)
            except queue.Empty:
                return out
            if item is None:
                return out
            out.append(item)

    def stream(self, body):
        data = self.take(self.open_stream(body))
        self.assertEqual(data[-1], "[DONE]")
        return [json.loads(x) for x in data[:-1]]

    def assertOneFieldEach(self, chunks):
        for c in chunks:
            for choice in c.get("choices", []):
                self.assertFalse(choice["delta"].get("reasoning_content") and choice["delta"].get("content"), c)

    @staticmethod
    def finish(chunks):
        return [c["choices"][0]["finish_reason"] for c in chunks
                if c.get("choices") and c["choices"][0]["finish_reason"]]

    def test_a_masked_answer_reaches_the_client_while_it_is_written(self):
        engine = self.start(THOUGHT + "</think>" + ANSWER, gate_at=12)
        items = self.open_stream(self.body())
        self.assertTrue(engine.blocked.wait(10))
        early = [json.loads(x) for x in self.take(items, quiet=0.5)]
        # the engine waits before the answer's 13th token: the first 12 are with the client already, one chunk each
        self.assertEqual(deltas(early, "content"), list(ANSWER[:12]))
        self.assertEqual("".join(deltas(early, "reasoning_content")), THOUGHT)
        engine.release.set()
        data = self.take(items)
        self.assertEqual(data[-1], "[DONE]")
        chunks = early + [json.loads(x) for x in data[:-1]]
        self.assertOneFieldEach(chunks)
        self.assertEqual("".join(deltas(chunks, "content")), ANSWER)       # the model's own spelling, not CHECKED
        self.assertEqual(self.finish(chunks), ["stop"])
        self.assertIn("usage", chunks[-1])
        self.assertEqual(engine.outside, [])
        self.assertEqual(self.counted(), {"answers": 1, "tokens": len(ANSWER) + 1, "given_up": 0, "off": 0})

    def test_a_mask_given_up_partway_holds_the_rest_until_the_answer_is_checked(self):
        engine = self.start(THOUGHT + "</think>" + ANSWER, give_up_at=6, gate_at=20)
        items = self.open_stream(self.body())
        self.assertTrue(engine.blocked.wait(10))
        early = [json.loads(x) for x in self.take(items, quiet=0.5)]
        self.assertEqual("".join(deltas(early, "content")), ANSWER[:6])     # the masked part only
        engine.release.set()
        data = self.take(items)
        self.assertEqual(data[-1], "[DONE]")
        chunks = early + [json.loads(x) for x in data[:-1]]
        self.assertOneFieldEach(chunks)
        self.assertEqual("".join(deltas(chunks, "content")), ANSWER)
        self.assertEqual(self.finish(chunks), ["stop"])
        self.assertEqual(self.counted(), {"answers": 0, "tokens": 6, "given_up": 1, "off": 0})

    def test_what_follows_a_given_up_mask_never_goes_out_unless_it_completes_the_json(self):
        self.start(THOUGHT + "</think>" + ANSWER + " That is all.", give_up_at=6)
        chunks = self.stream(self.body())
        self.assertEqual("".join(deltas(chunks, "content")), ANSWER[:6])
        self.assertEqual(chunks[-1]["error"]["code"], "structured_output_failed")
        self.assertEqual(self.finish(chunks), [])
        self.assertEqual(self.counted()["given_up"], 1)

    def test_a_masked_answer_cut_by_max_tokens_ends_length_with_the_text_so_far(self):
        self.start(ANSWER)                                                  # thinking off: masked from its first token
        chunks = self.stream(self.body(reasoning_effort="none", max_tokens=10))
        self.assertEqual("".join(deltas(chunks, "content")), ANSWER[:10])
        self.assertNotIn("error", chunks[-1])
        self.assertEqual(self.finish(chunks), ["length"])
        self.assertEqual(chunks[-1]["usage"]["completion_tokens"], 10)

    def test_a_mask_given_up_and_then_cut_short_sends_the_rest_as_written(self):
        self.start(ANSWER, give_up_at=6)
        chunks = self.stream(self.body(reasoning_effort="none", max_tokens=12))
        self.assertOneFieldEach(chunks)
        self.assertEqual("".join(deltas(chunks, "content")), ANSWER[:12])
        self.assertEqual(self.finish(chunks), ["length"])

    def test_a_masked_answer_a_stop_string_cuts_ends_with_the_error_after_what_was_sent(self):
        self.start(ANSWER)
        chunks = self.stream(self.body(reasoning_effort="none", stop=["sound"]))
        self.assertEqual("".join(deltas(chunks, "content")), ANSWER[:ANSWER.index("sound")])
        self.assertEqual(chunks[-1]["error"]["code"], "structured_output_failed")
        self.assertEqual(self.finish(chunks), [])

    def test_the_latex_repair_completes_a_rest_written_after_the_mask_was_given_up(self):
        # the rest is unmasked, so it can hold \a: repaired, it completes what went out; not streamed, the same answer
        written = '{"title": "\\alpha", "gaps": ["light"], "level": "high"}'
        fmt = {**REVIEW_FORMAT, "repair_latex_escapes": True}
        self.start(written, give_up_at=4)
        chunks = self.stream(self.body(reasoning_effort="none", response_format=fmt))
        self.assertEqual(deltas(chunks, "content")[:4], list(written[:4]))           # the masked start, as written
        sent = "".join(deltas(chunks, "content"))
        self.assertEqual(sent, written.replace("\\", "\\\\"))
        self.assertEqual(json.loads(sent), {"title": "\\alpha", "gaps": ["light"], "level": "high"})
        self.assertEqual(self.finish(chunks), ["stop"])
        status, reply = self.request("POST", "/v1/chat/completions",
                                     self.body(reasoning_effort="none", response_format=fmt))
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(reply["choices"][0]["message"]["content"]), json.loads(sent))
        # without the repair, the same rest does not complete the JSON: the error, after the masked start
        self.start(written, give_up_at=4)
        chunks = self.stream(self.body(reasoning_effort="none"))
        self.assertEqual("".join(deltas(chunks, "content")), written[:4])
        self.assertEqual(chunks[-1]["error"]["code"], "structured_output_failed")

    def test_an_answer_the_mask_never_saw_is_held_and_checked(self):
        # no </think>: the whole turn is thinking, and the DSML parser hands it over as the answer at its end
        self.start(THOUGHT + " " + ANSWER)
        chunks = self.stream(self.body())
        self.assertOneFieldEach(chunks)
        self.assertEqual(deltas(chunks, "content"), [CHECKED])               # in one piece, after the check
        self.assertEqual("".join(deltas(chunks, "reasoning_content")), THOUGHT + " " + ANSWER)
        self.assertEqual(self.finish(chunks), ["stop"])
        self.assertEqual(self.counted(), {"answers": 0, "tokens": 0, "given_up": 0, "off": 0})

    def test_with_the_mask_off_the_answer_is_held_and_the_thinking_comes_first(self):
        self.start(THOUGHT + "</think>" + ANSWER)
        with mock.patch.object(constrain, "available", return_value=False):
            chunks = self.stream(self.body())
        fields = [sorted(k for k, v in c["choices"][0]["delta"].items() if v) for c in chunks]
        self.assertEqual(fields, [["role"], ["reasoning_content"], ["content"], []])
        self.assertEqual(deltas(chunks, "reasoning_content"), [THOUGHT])
        self.assertEqual(deltas(chunks, "content"), [CHECKED])
        self.assertEqual(self.finish(chunks), ["stop"])
        self.assertEqual(self.counted(), {"answers": 0, "tokens": 0, "given_up": 0, "off": 1})

    def test_a_reply_that_is_not_streamed_is_the_checked_json(self):
        self.start(THOUGHT + "</think>" + ANSWER)
        status, reply = self.request("POST", "/v1/chat/completions", self.body())
        self.assertEqual(status, 200)
        message = reply["choices"][0]["message"]
        self.assertEqual((message["content"], message["reasoning_content"]), (CHECKED, THOUGHT))
        self.assertEqual(self.counted()["answers"], 1)

    def test_no_chunk_has_both_the_thinking_and_the_answer_without_a_format_or_with_a_call(self):
        self.start([THOUGHT + "</think>Plain words.",
                    THOUGHT + "</think>" + call(("get_weather", [("city", "Paris", True)]))])
        plain = self.stream({"messages": [{"role": "user", "content": "Say it."}], "reasoning_effort": "low"})
        self.assertOneFieldEach(plain)
        self.assertEqual(("".join(deltas(plain, "reasoning_content")), "".join(deltas(plain, "content"))),
                         (THOUGHT, "Plain words."))
        called = self.stream({"messages": [{"role": "user", "content": "Weather?"}], "reasoning_effort": "low",
                              "tools": [WEATHER]})
        self.assertOneFieldEach(called)
        self.assertEqual("".join(deltas(called, "reasoning_content")), THOUGHT)
        self.assertEqual(self.finish(called), ["tool_calls"])

    def test_status_says_whether_a_json_answer_streams(self):
        self.start("x")
        _, status = self.request("GET", "/v1/status")
        so = status["structured_output"]
        self.assertEqual((so["method"], so["constrained_decoding"], so["stream_buffered"]), ("grammar", True, False))
        with mock.patch.object(constrain, "available", return_value=False):
            _, status = self.request("GET", "/v1/status")
        so = status["structured_output"]
        self.assertEqual((so["method"], so["constrained_decoding"], so["stream_buffered"]),
                         ("prompt_and_validate", False, True))


if __name__ == "__main__":
    unittest.main()
