"""Constrained decoding (serve/constrain.py): the answer's mask follows the schema, the thinking is free, the engine's
pump feeds and answers each request's matcher, and a request is masked only where it can be."""
import base64
import io
import threading
import types
import unittest

from serve import constrain
from serve.server import Service, StrataEngine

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


if __name__ == "__main__":
    unittest.main()
