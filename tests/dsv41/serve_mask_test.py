#!/usr/bin/env python3
"""serve_mask_test.py <ds4_serve_fake>

Constrained decoding in the serve loop (ds4_main.cpp over tests/dsv41/serve_fake_model.cpp: no GPU, no weights).  A
GEN with mask=1 asks `MQ <rid>` before each token of its answer and picks only among the tokens the reply's mask allows
(`MK <rid> <base64>`); `MF <rid>` frees the rest of the answer; mask_after=<id> starts the mask after that token, and no
draft at or past it is verified before.  This test plays the server: it answers every MQ itself.
"""
import base64
import os
import queue
import subprocess
import sys
import tempfile
import threading
import unittest

EXE = None
VOCAB = 1024        # serve_fake_model.cpp's
THINK_END = 900     # this test's </think>
EOS = 1


def mask_of(*allowed):
    words = [0] * (VOCAB // 32)
    for t in allowed:
        words[t >> 5] |= 1 << (t & 31)
    return base64.b64encode(b"".join(w.to_bytes(4, "little") for w in words)).decode("ascii")


class Engine:
    """The fake engine; `answer(rid, n)` -> the reply to that request's n-th MQ (n from 0), or None for no reply."""

    def __init__(self, folder, script, parallel=0, drafts=False, answer=None, wait_ms=None):
        self.parallel, self.rid = parallel, 0
        self.answer = answer or (lambda rid, n: f"MF {rid}")
        self.asked = {}                                  # rid -> MQ count
        self.lines = []                                  # every line, in order
        self.log = open(os.path.join(folder, "engine.log"), "a+")
        args = [EXE, "--serve", "--pack", folder, "--max-context", "65536", "--eos", str(EOS)]
        if parallel:
            args += ["--parallel", str(parallel)]
        env = {**os.environ, "DS4_FAKE_SCRIPT": ",".join(map(str, script))}
        if drafts:
            env["DS4_FAKE_DRAFT"] = "1"
        if wait_ms is not None:
            env["DS4_MASK_WAIT_MS"] = str(wait_ms)
        self.p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True,
                                  bufsize=1, env=env)
        self.q = queue.Queue()
        self.by_rid = {}                                 # --parallel: each request's lines, in order
        self.qlock = threading.Lock()
        self.wlock = threading.Lock()
        threading.Thread(target=self._pump, daemon=True).start()
        while True:
            line = self.q.get(timeout=30)
            if line is None:
                raise RuntimeError("the engine ended before READY")
            if line.startswith("READY"):
                break

    def _pump(self):
        for line in self.p.stdout:
            line = line.rstrip("\n")
            if line.startswith("MQ "):                  # answered here at once, as the server's pump does
                rid = int(line.split()[1])
                n = self.asked.get(rid, 0)
                self.asked[rid] = n + 1
                self.lines.append(line)
                reply = self.answer(rid, n)
                if reply is not None:
                    self.write(reply)
                continue
            self.lines.append(line)
            f = line.split()
            if self.parallel and len(f) > 1 and f[0] in ("T", "DONE", "ERR") and f[1].lstrip("-").isdigit():
                self.rid_q(int(f[1])).put(line)
                continue
            self.q.put(line)
        self.q.put(None)
        with self.qlock:
            for q in self.by_rid.values():
                q.put(None)

    def rid_q(self, rid):
        with self.qlock:
            return self.by_rid.setdefault(rid, queue.Queue())

    def write(self, text):
        with self.wlock:
            self.p.stdin.write(text + "\n")
            self.p.stdin.flush()

    def send(self, ids, keys="", answer=8):
        rid = None
        if self.parallel:
            self.rid += 1
            rid = self.rid
            keys += f" rid={rid}"
        self.write(f"GEN {answer}{keys} {','.join(map(str, ids))}")
        return rid

    def done(self, rid=None, timeout=30):
        """-> (tokens, DONE line) of the request `rid` (one conversation: the next one's)."""
        toks = []
        q = self.rid_q(rid) if self.parallel else self.q
        while True:
            line = q.get(timeout=timeout)
            if line is None:
                raise RuntimeError("the engine ended")
            f = line.split()
            if f[0] == "T":
                toks.append(int(f[-1]))
            elif f[0] == "DONE":
                return toks, line
            elif f[0] == "ERR":
                raise RuntimeError(line)

    def close(self):
        try:
            self.write("QUIT")
        except OSError:
            pass
        self.p.wait(timeout=30)
        self.p.stdin.close()
        self.p.stdout.close()
        self.log.close()


def prompt(seed, n=12):
    return [10 + (seed * 7919 + i * 31) % 800 for i in range(n)]


class Mask(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.engines = []

    def tearDown(self):
        for e in self.engines:
            e.close()
        self.dir.cleanup()

    def engine(self, script, **kw):
        e = Engine(self.dir.name, script, **kw)
        self.engines.append(e)
        return e

    def test_every_token_of_a_masked_answer_is_one_the_mask_allows(self):
        # the model wants 50 51 52 53; the server allows 60, then 61, then only the end
        allow = [60, 61, EOS]
        e = self.engine([50, 51, 52, 53], answer=lambda rid, n: f"MK {rid} {mask_of(allow[min(n, 2)])}")
        e.send(prompt(1), " mask=1")
        toks, done = e.done()
        self.assertEqual(toks, [60, 61, EOS])
        self.assertIn(" stop ", done)
        self.assertEqual(e.asked, {-1: 3})              # one MQ a token, the first one's too

    def test_without_mask_nothing_is_asked(self):
        e = self.engine([50, 51, 52, 53, EOS])
        e.send(prompt(2))
        toks, _ = e.done()
        self.assertEqual(toks, [50, 51, 52, 53, EOS])
        self.assertEqual(e.asked, {})

    def test_mf_frees_the_rest_of_the_answer(self):
        e = self.engine([50, 51, 52, EOS], answer=lambda rid, n: f"MK {rid} {mask_of(70)}" if n == 0 else f"MF {rid}")
        e.send(prompt(3), " mask=1")
        toks, _ = e.done()
        self.assertEqual(toks, [70, 51, 52, EOS])
        self.assertEqual(e.asked, {-1: 2})              # after MF the engine asks no more

    def test_the_mask_starts_after_mask_after_and_no_draft_runs_past_it(self):
        # thinking 20 21 22 </think>, then the answer 30 31 32: with drafts of three, a round could carry </think>
        # and the answer's first tokens unmasked; the mask turns 30 31 32 into 40 41 and the end
        script = [20, 21, 22, THINK_END, 30, 31, 32, EOS]
        allow = [40, 41, EOS]
        for drafts in (False, True):
            with self.subTest(drafts=drafts):
                e = self.engine(script, drafts=drafts,
                                answer=lambda rid, n: f"MK {rid} {mask_of(allow[min(n, 2)])}")
                e.send(prompt(4), f" mask=1 mask_after={THINK_END}", answer=20)
                toks, _ = e.done()
                self.assertEqual(toks, [20, 21, 22, THINK_END, 40, 41, EOS])
                # an MQ before every token after </think>, none before it
                seq = [ln.split()[0] for ln in e.lines if ln.split()[0] in ("T", "MQ")]
                self.assertEqual(seq[:4], ["T"] * 4)
                self.assertEqual(seq[4:], ["MQ", "T"] * 3)

    def test_several_conversations_each_their_own_mask(self):
        script = [20, THINK_END, 30, 31, 32, 33, EOS]
        allow = {1: [41, 42, EOS], 2: [51, 52, 53, EOS]}
        for drafts in (False, True):
            with self.subTest(drafts=drafts):
                e = self.engine(script, parallel=3, drafts=drafts,
                                answer=lambda rid, n: f"MK {rid} {mask_of(allow[rid][min(n, len(allow[rid]) - 1)])}")
                a = e.send(prompt(5), f" mask=1 mask_after={THINK_END}", answer=20)
                b = e.send(prompt(6), " mask=1", answer=20)
                c = e.send(prompt(7), "", answer=20)       # no mask: never asks, writes the script
                ta, _ = e.done(a)
                tb, _ = e.done(b)
                tc, _ = e.done(c)
                self.assertEqual(ta, [20, THINK_END, 41, 42, EOS])
                self.assertEqual(tb, [51, 52, 53, EOS])
                self.assertEqual(tc, script)
                self.assertEqual(e.asked, {1: 3, 2: 4})

    def test_a_request_stopped_while_it_waits_for_its_mask_ends_and_the_others_go_on(self):
        for parallel in (0, 2):
            with self.subTest(parallel=parallel):
                e = self.engine([50, 51, EOS], parallel=parallel, answer=lambda rid, n: None,   # never answers
                                wait_ms=30000)
                rid = e.send(prompt(8), " mask=1")
                for _ in range(200):
                    if e.asked:
                        break
                    threading.Event().wait(0.01)
                self.assertTrue(e.asked)
                e.write("STOP" if rid is None else f"STOP {rid}")
                toks, done = e.done(rid)
                self.assertEqual(toks, [])
                self.assertIn(" cancel ", done)
                other = e.send(prompt(9))
                toks, _ = e.done(other)
                self.assertEqual(toks, [50, 51, EOS])

    def test_one_conversation_masks_again_after_a_stop(self):
        # a bare STOP (one conversation) ends that request only: the next masked request still gets its masks
        allow = [60, 61, EOS]
        e = self.engine([50, 51, 52, EOS], answer=lambda rid, n: f"MK {rid} {mask_of(allow[min(n, 2)])}")
        e.send(prompt(11), "", answer=200)
        e.write("STOP")
        e.done()
        e.send(prompt(12), " mask=1")
        toks, done = e.done()
        self.assertEqual(toks, [60, 61, EOS])
        self.assertIn(" stop ", done)

    def test_a_reply_the_engine_cannot_use_leaves_the_answer_unmasked(self):
        for bad in ("MK {rid} !!not-base64!!", "MK {rid} " + base64.b64encode(bytes(VOCAB // 8)).decode()):
            with self.subTest(bad=bad[:12]):
                e = self.engine([50, 51, EOS], answer=lambda rid, n, bad=bad: bad.format(rid=rid))
                e.send(prompt(10), " mask=1")
                toks, _ = e.done()
                self.assertEqual(toks, [50, 51, EOS])
                self.assertEqual(e.asked, {-1: 1})       # given up after the first
                self.assertIn("MG -1", e.lines)          # and the server told

    def test_no_reply_in_time_leaves_the_answer_unmasked_and_the_server_told(self):
        for parallel in (0, 2):
            with self.subTest(parallel=parallel):
                e = self.engine([50, 51, EOS], parallel=parallel, answer=lambda rid, n: None, wait_ms=100)
                rid = e.send(prompt(13), " mask=1")
                toks, done = e.done(rid)
                self.assertEqual(toks, [50, 51, EOS])
                self.assertIn(" stop ", done)
                self.assertIn(f"MG {-1 if rid is None else rid}", e.lines)
                self.assertEqual(sum(e.asked.values()), 1)


if __name__ == "__main__":
    EXE = sys.argv.pop(1)
    unittest.main()
