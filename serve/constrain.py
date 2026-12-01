"""serve/constrain.py - constrained decoding for the JSON response formats on the DeepSeek engine.

Each token of a JSON answer is picked among those the request's grammar allows (llguidance), so the answer follows
its schema by construction instead of being checked only after it was written.  The engine (GEN mask=1,
src/dsv41/ds4_mask.hpp) writes `MQ <rid>` before each token of a masked answer; StrataEngine's pump answers on stdin
with `MK <rid> <base64 bitmask>` (little-endian uint32 words, bit v: token v allowed) or `MF <rid>` (no mask for the
rest of the answer).  The pump also feeds every token the engine writes to the request's matcher, in order, before it
answers the next MQ: the answer never waits for the request's own thread.

The thinking is free: a pass that starts inside the thinking is masked from the token after </think> (GEN
mask_after=<id>), a pass whose prompt has closed it (thinking off, the budget's wrap-up, the close retry) from its first
token.  Not masked: a request with tools (its turn may be a call), a schema llguidance refuses, and llguidance not
installed.  The prompt directive and the validation after the turn (serve/structured.py) stay on for every answer,
masked or not: the validation is the check that the mask and the schema agree.  A streamed answer streams while its
mask holds (Spec.live) and is checked at its end; one that is not masked is held until it is checked.
"""
from __future__ import annotations

import base64
import json
import threading

try:
    import llguidance as _llg
except ImportError:                     # optional: without it nothing is masked
    _llg = None

KEY = "_strata_constraint"              # the sampling dict's key the engine reads (never sent to the engine as text)
SPECIAL_MARK = b"\xff"                  # llguidance: a special token's bytes are 0xFF + its text
_noted: set[str] = set()
_note_lock = threading.Lock()


def available() -> bool:
    return _llg is not None


class Counters:
    """/metrics "constrained": answers written under their mask to the end, the tokens that took, answers whose mask
    was given up partway (by this server or by the engine: MG), and requests that would have been masked but were
    not (llguidance missing, a schema it cannot compile)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.answers = self.tokens = self.given_up = self.off = 0

    def passed(self, c: "Constraint") -> None:
        if not c.masked and c.failed is None:
            return                              # a pass that never reached its answer (thinking only, or stopped)
        with self.lock:
            self.tokens += c.masked
            if c.failed is None:
                self.answers += 1
            else:
                self.given_up += 1

    def unmasked(self) -> None:
        with self.lock:
            self.off += 1

    def view(self) -> dict:
        with self.lock:
            return {"answers": self.answers, "tokens": self.tokens, "given_up": self.given_up, "off": self.off}


counters = Counters()


def note_once(msg: str) -> None:
    with _note_lock:
        if msg in _noted:
            return
        _noted.add(msg)
    print(f"[strata] {msg}", flush=True)


class Vocab:
    """The pack's tokenizer as llguidance sees it: every token's bytes, the control and user-defined tokens (types 3
    and 4: <think>, </think>, the DSML markers) marked special, so the grammar never allows them inside the JSON."""

    def __init__(self, tok, eos_ids):
        if _llg is None:
            raise ValueError("llguidance is not installed")
        types = getattr(tok, "token_types", None) or []
        self.n = len(tok.tokens)
        self.specials = [i for i, ty in enumerate(types[:self.n]) if ty in (3, 4)]
        special = set(self.specials)
        self.tokens = [SPECIAL_MARK + tok.token_bytes(i) if i in special else tok.token_bytes(i) for i in range(self.n)]
        self.eos = sorted(set(int(e) for e in eos_ids))
        ids = getattr(tok, "ids", {})
        self.think_start, self.think_end = ids.get("<think>"), ids.get("</think>")
        if self.think_end not in special:
            raise ValueError("this tokenizer has no </think> token")

        class _Wrapper:                 # what llguidance.TokenizerWrapper reads
            def __init__(w):
                w.tokens, w.special_token_ids = self.tokens, self.specials
                w.eos_token_id, w.bos_token_id = self.eos[0], None

            def __call__(w, s):
                if isinstance(s, (bytes, bytearray)):
                    s = bytes(s).decode("utf-8", errors="replace")
                return list(tok.encode(s))

        self.lltok = _llg.LLTokenizer(_llg.TokenizerWrapper(_Wrapper()), eos_token=self.eos)

    def armed_at_start(self, ids, thinking: bool) -> bool:
        """Whether a pass over prompt `ids` starts in the answer: the last thinking marker in it is </think> (DeepSeek's
        template ends a prompt with <think> to think, </think> to answer; a wrap-up's prompt ends with its </think>)."""
        for t in reversed(ids):
            if t == self.think_end:
                return True
            if t == self.think_start:
                return False
        return not thinking


_vocab = None
_vocab_lock = threading.Lock()


def vocab_for(tok, eos_ids):
    """The server's one Vocab (about 0.3 s to build for DeepSeek's 129,280 tokens), built on first use."""
    global _vocab
    with _vocab_lock:
        if _vocab is None:
            _vocab = Vocab(tok, eos_ids)
        return _vocab


def format_of(req: dict):
    """The request's JSON format: chat's response_format, or the Responses API's text.format; None: plain text."""
    rf = req.get("response_format")
    if rf is None and isinstance(req.get("text"), dict):
        fmt = req["text"].get("format")
        if isinstance(fmt, dict) and fmt.get("type") == "json_schema":
            rf = {"type": "json_schema", "json_schema": {"schema": fmt.get("schema")}}
        elif isinstance(fmt, dict) and fmt.get("type") == "json_object":
            rf = {"type": "json_object"}
    if not isinstance(rf, dict) or rf.get("type") not in ("json_object", "json_schema"):
        return None
    return rf


def grammar(rf: dict) -> str:
    """The Lark grammar of the answer: at most 4 whitespace characters, then one JSON value of the schema
    (json_object: any object), written compact with ", " and ": " between items - a grammar that lets whitespace run
    on lets a model write blank lines up to max_tokens (vLLM's xgrammar did, until disable_any_whitespace); the
    answer the client gets is the validated JSON written compact anyway.  Lenient: a keyword the grammar cannot
    express (not, if/then, uniqueItems, an unknown format) is left to the validation after the turn, and every other
    rule of the schema is still masked."""
    if rf["type"] == "json_object":
        schema = {"type": "object"}
    else:
        schema = (rf.get("json_schema") or {}).get("schema")
        if not isinstance(schema, dict):
            raise ValueError("json_schema without a schema object")
    schema = {**schema, "x-guidance": {"lenient": True, "whitespace_flexible": False, "item_separator": ", ",
                                       "key_separator": ": "}}
    return _llg.LLMatcher.grammar_from_lark(
        "start: WS? json\nWS: /[ \\t\\r\\n]{1,4}/\njson: %json " + json.dumps(schema, ensure_ascii=False) + "\n")


class Spec:
    """A request's JSON format, checked once: each pass of its generation gets a Constraint of its own."""

    def __init__(self, vocab: Vocab, rf: dict, thinking: bool):
        self.vocab, self.thinking = vocab, thinking
        self.grammar = grammar(rf)
        probe = _llg.LLMatcher(vocab.lltok, self.grammar, log_level=0)
        if probe.is_error():                 # (its message quotes the schema, which is the request's text)
            raise ValueError("llguidance could not compile the schema")
        self.passes: list[Constraint] = []

    def for_pass(self, ids) -> "Constraint":
        c = Constraint(self, self.vocab.armed_at_start(ids, self.thinking))
        self.passes.append(c)
        return c

    def live(self) -> bool:
        """Whether the answer is being written under its mask now: the latest pass is in its answer, the engine has
        asked for its mask, and no pass has let the mask go.  Asked by the request's thread, which reads a token only
        after the pump fed it; plain attributes only, since the matcher belongs to the pump."""
        if not self.passes or not self.passes[-1].armed or not self.passes[-1].masked:
            return False
        return all(p.failed is None and not p.freed for p in self.passes)

    def keys(self, c: "Constraint") -> str:
        """The GEN keys of a pass: masked from the first token, or from the token after </think>."""
        return " mask=1" if c.armed else f" mask=1 mask_after={self.vocab.think_end}"


class Constraint:
    """One generation pass of one request: its matcher, and whether its answer (the masked part) has begun.  Fed and
    asked only by the engine's pump thread."""

    def __init__(self, spec: Spec, armed: bool):
        self.spec, self.armed = spec, armed
        self.m = _llg.LLMatcher(spec.vocab.lltok, spec.grammar, log_level=0)
        self.failed = None                   # why the mask was given up (the validation after the turn then decides)
        self.masked = 0                      # tokens answered with a mask (tests, the log)
        self.freed = False                   # an MF went out: the engine masks nothing more of this pass

    def feed(self, t: int) -> None:
        """A token the engine wrote, in order."""
        if self.failed is not None:
            return
        if not self.armed:
            self.armed = t == self.spec.vocab.think_end
            return
        if not self.m.consume_token(t):     # (llguidance's message would quote the answer: only the fact is kept)
            self.failed = "a token outside the grammar"
            note_once("constrained decoding: gave the mask up in an answer (a token outside the grammar); the answer "
                      "is validated after")

    def reply(self, rid) -> str:
        """The answer to the engine's MQ for request `rid`."""
        if self.failed is None and not self.armed:
            self.failed = "the engine asked for a mask before the answer began"
            note_once(f"constrained decoding: {self.failed}; the answer is validated after")
        if self.failed is not None or self.m.is_error():
            self.freed = True
            return f"MF {rid}"
        self.masked += 1
        return f"MK {rid} " + base64.b64encode(self.m.compute_bitmask()).decode("ascii")
