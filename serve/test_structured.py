"""Exercise the JSON contract through HTTP, including H3's strict Story shape."""
import json
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve import structured
from serve.server import ByteTokenizer, MockEngine, Service, serve

try:
    import jsonschema  # noqa: F401
    HAVE_JSONSCHEMA = True
except ImportError:                  # optional: json_schema answers are then only checked to be one object
    HAVE_JSONSCHEMA = False


STORY = {"title": "Photobooth", "sheet": "A single continuous shot.", "cast": [],
         "boxes": [{"box": 1, "duration_ms": 15000, "new_shot": True, "beat": "Hailee changes poses.",
                    "on_screen": ["Hailee"], "references": [], "ends": "She smiles."}], "suggestions": []}


def object_schema(properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


TEXT = {"type": "string"}
STORY_SCHEMA = object_schema({
    "title": TEXT, "sheet": TEXT, "cast": {"type": "array", "items": object_schema({"name": TEXT,
        "references": {"type": "array", "items": TEXT, "maxItems": 0}})},
    "boxes": {"type": "array", "minItems": 1, "maxItems": 1, "items": object_schema({
        "box": {"type": "integer", "minimum": 1, "maximum": 1},
        "duration_ms": {"type": "integer", "minimum": 1, "maximum": 15000}, "new_shot": {"type": "boolean"},
        "beat": TEXT, "on_screen": {"type": "array", "items": TEXT},
        "references": {"type": "array", "items": TEXT, "maxItems": 0}, "ends": TEXT})},
    "suggestions": {"type": "array", "items": object_schema({"what": TEXT, "why": TEXT,
        "boxes": {"type": "array", "items": {"type": "integer"}}, "description": TEXT})}})
FORMAT = {"type": "json_schema", "json_schema": {"name": "h3_story", "strict": True, "schema": STORY_SCHEMA}}


class Structured(unittest.TestCase):
    def request(self, path, body=None, headers=None):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            response = urllib.request.urlopen(req, timeout=10)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            data = response.read().decode()
            return response.status, data if "event-stream" in response.headers.get("Content-Type", "") else json.loads(data)

    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, json.dumps(STORY), max_context=16384)
        self.svc = Service(self.engine, self.tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def chat(self, script=None, **kwargs):
        if script is not None:
            self.engine = self.svc.engine = MockEngine(self.tok, script, max_context=16384)
        req = {"messages": [{"role": "system", "content": "Write a film plan."},
                            {"role": "user", "content": "Photobooth. 15 seconds."}],
               "response_format": FORMAT, "reasoning_effort": "none", **kwargs}
        return self.request("/v1/chat/completions", req)

    def test_h3_schema_success_and_stream_with_reasoning(self):
        code, reply = self.chat()
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(reply["choices"][0]["message"]["content"]), STORY)
        prompt = self.tok.decode(self.engine.last_prompt)
        self.assertIn("OUTPUT FORMAT REQUIREMENT", prompt)
        self.assertIn('"duration_ms"', prompt)
        code, raw = self.chat("Consider the shot.</think>\n" + json.dumps(STORY), stream=True, reasoning_effort="low")
        self.assertEqual(code, 200)
        chunks = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
        content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
        self.assertEqual(json.loads(content), STORY)
        self.assertIn("reasoning_content", raw)
        self.assertIn("data: [DONE]", raw)
        # held until checked, then the thinking and the answer in chunks of their own, the thinking first
        fields = [sorted(k for k, v in c["choices"][0]["delta"].items() if v) for c in chunks]
        self.assertEqual(fields, [["role"], ["reasoning_content"], ["content"], []])

    @unittest.skipUnless(HAVE_JSONSCHEMA, "jsonschema is not installed")
    def test_invalid_generation_is_an_error_and_never_streams_content(self):
        for script in ("## Film Plan - Photobooth", '{"title":"Only a title"}',
                       json.dumps({**STORY, "extra": True}),
                       json.dumps({**STORY, "boxes": [{**STORY["boxes"][0], "duration_ms": "15000"}]})):
            with self.subTest(script=script):
                code, reply = self.chat(script)
                self.assertEqual(code, 502)
                self.assertEqual(reply["error"]["code"], "structured_output_failed")
                _, raw = self.chat(script, stream=True)
                self.assertIn('"structured_output_failed"', raw)
                self.assertNotIn('"delta"', raw)
                self.assertIn("data: [DONE]", raw)

    def test_object_mode_strict_json_and_truncation(self):
        fmt = {"type": "json_object"}
        self.assertEqual(self.chat('{"answer":4}', response_format=fmt)[0], 200)
        for script in ('[]', '{"x":NaN}', '{"x":1,"x":2}', '{"x":1e999}', 'no json at all', '{"x":'):
            self.assertEqual(self.chat(script, response_format=fmt)[0], 502)
        # #762: the JSON object is taken out of a code fence or the prose around it (the object itself stays strict)
        for script in ('```json\n{}\n```', 'Here it is: {"answer":4} - done'):
            self.assertEqual(self.chat(script, response_format=fmt)[0], 200, script)
        # cut by max_tokens: the words so far, as OpenAI returns them (not checked, so not a 502)
        code, reply = self.chat('{"answer":4}', response_format=fmt, max_tokens=5)
        self.assertEqual((code, reply["choices"][0]["finish_reason"]), (200, "length"))
        self.assertEqual(reply["choices"][0]["message"]["content"], '{"ans')
        # Plain text callers retain normal streaming, without a JSON validation gate.
        self.assertEqual(self.chat("Prose.", response_format={"type": "text"})[0], 200)

    def test_latex_escape_repair_is_opt_in_and_only_after_a_strict_failure(self):
        # #2893: \alpha is not a JSON escape. Off by default: still a 502. On: one retry after the strict parse failed.
        bad = r'{"answer":"the angle \alpha and \gamma_0"}'
        self.assertEqual(self.chat(bad, response_format={"type": "json_object"})[0], 502)
        self.assertEqual(self.chat(bad, response_format={"type": "json_object", "repair_latex_escapes": False})[0], 502)
        code, reply = self.chat(bad, response_format={"type": "json_object", "repair_latex_escapes": True})
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(reply["choices"][0]["message"]["content"]),
                         {"answer": "the angle \\alpha and \\gamma_0"})
        # streaming asks for the same check before any content leaves
        _, raw = self.chat(bad, stream=True, response_format={"type": "json_object", "repair_latex_escapes": True})
        self.assertIn(r"\\alpha", raw)
        # the repair does not hide what is wrong with the answer itself
        fmt = {"type": "json_object", "repair_latex_escapes": True}
        for script in ('[]', r'{"x":NaN}', r'{"a":"\alpha","a":2}', 'no json at all', r'{"x":"\alpha'):
            self.assertEqual(self.chat(script, response_format=fmt)[0], 502, script)
        # an answer cut short is not checked, so not repaired either: it comes back as written
        code, reply = self.chat(r'{"answer":"\alpha"}', response_format=fmt, max_tokens=13)
        self.assertEqual((code, reply["choices"][0]["finish_reason"]), (200, "length"))
        self.assertEqual(reply["choices"][0]["message"]["content"], r'{"answer":"\a')

    def test_an_answer_cut_short_is_returned_as_written_on_every_api(self):
        # as OpenAI answers it: the words so far, finish "length" (Anthropic: max_tokens, Responses: incomplete), the
        # usage as for any answer.  A schema the server cannot use is still a 400, cut or not.
        cut = json.dumps(STORY)[:20]
        fmt = {"type": "json_object"}
        for rf in (FORMAT, fmt):
            with self.subTest(format=rf["type"]):
                code, reply = self.chat(response_format=rf, max_tokens=20)
                self.assertEqual(code, 200, reply)
                choice = reply["choices"][0]
                self.assertEqual((choice["finish_reason"], choice["message"]["content"]), ("length", cut))
                self.assertEqual(reply["usage"]["completion_tokens"], 20)
                code, raw = self.chat(response_format=rf, max_tokens=20, stream=True,
                                      stream_options={"include_usage": True})
                chunks = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
                self.assertEqual(code, 200)
                self.assertNotIn("error", raw)
                self.assertEqual("".join(c["choices"][0]["delta"].get("content", "") for c in chunks), cut)
                self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "length")
                self.assertEqual(chunks[-1]["usage"]["completion_tokens"], 20)
                self.assertTrue(raw.rstrip().endswith("data: [DONE]"))
        # /v1/messages reads no JSON format of its own: a cut answer ends max_tokens there with or without one
        for extra in ({}, {"response_format": fmt},
                      {"output_format": {"type": "json_schema", "schema": STORY_SCHEMA}}):
            with self.subTest(messages=sorted(extra)):
                body = {"model": "m", "max_tokens": 20, "thinking": {"type": "disabled"},
                        "messages": [{"role": "user", "content": "Photobooth. 15 seconds."}], **extra}
                code, reply = self.request("/v1/messages", body)
                self.assertEqual((code, reply["stop_reason"]), (200, "max_tokens"), reply)
                self.assertEqual(reply["content"][-1]["text"], cut)
                self.assertEqual(reply["usage"]["output_tokens"], 20)
                code, raw = self.request("/v1/messages", {**body, "stream": True})
                events = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
                end = [e for e in events if e["type"] == "message_delta"][-1]
                self.assertEqual((end["delta"]["stop_reason"], end["usage"]["output_tokens"]), ("max_tokens", 20))
        # /v1/responses (test_responses.py has the stream and the other cuts)
        code, reply = self.request("/v1/responses", {"model": "m", "input": "Photobooth.", "max_output_tokens": 20,
                                                      "reasoning": {"effort": "none"},
                                                      "text": {"format": {"type": "json_object"}}})
        self.assertEqual((code, reply["status"], reply["incomplete_details"]),
                         (200, "incomplete", {"reason": "max_output_tokens"}))
        self.assertEqual(reply["output"][-1]["content"][0]["text"], cut)
        self.assertEqual(reply["usage"]["output_tokens"], 20)
        bad = {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "array"}}}
        self.assertEqual(self.chat(response_format=bad, max_tokens=20)[0], 400)

    def test_latex_escape_repair_helper(self):
        fix = structured.repair_latex_escapes
        self.assertEqual(fix(r'{"a":"\alpha \gamma_0"}'), r'{"a":"\\alpha \\gamma_0"}')
        for same in (r'{"a":"x\ny\t\"q\" \\ \/ \u00e9"}', '{"a": 1}', ''):
            self.assertEqual(fix(same), same)
        self.assertEqual(fix(r'{"a":"\u12"}'), r'{"a":"\\u12"}')        # \u without four hex digits
        self.assertEqual(fix(r'{"a":"\\alpha"}'), r'{"a":"\\alpha"}')    # an escaped backslash is skipped as a pair
        self.assertEqual(fix("\\"), "\\\\")                              # a lone trailing backslash
        # \b is a valid escape: untouched, so it parses (as a backspace), as it does without the option
        self.assertEqual(json.loads(fix(r'{"a":"\beta \alpha"}'))["a"], "\beta \\alpha")

    def test_the_repair_option_reaches_the_responses_format(self):
        from serve.responses import text_format
        self.assertEqual(text_format({"text": {"format": {"type": "json_object", "repair_latex_escapes": True}}}),
                         {"type": "json_object", "repair_latex_escapes": True})
        self.assertEqual(text_format({"text": {"format": {"type": "json_object"}}}), {"type": "json_object"})

    def test_rejected_schema_does_not_load_the_engine_or_retry(self):
        with mock.patch.object(self.svc, "load") as load:
            code, _ = self.chat(response_format={"type": "json_schema"})
            self.assertEqual(code, 400)
            load.assert_not_called()
        self.engine = self.svc.engine = MockEngine(self.tok, "Markdown is not JSON", max_context=16384)
        with mock.patch.object(self.engine, "generate", wraps=self.engine.generate) as generate:
            self.assertEqual(self.chat()[0], 502)
            self.assertEqual(generate.call_count, 1)

    @unittest.skipUnless(HAVE_JSONSCHEMA, "jsonschema is not installed")
    def test_invalid_schema_is_400_and_local_refs_work(self):
        for schema in ({"type": "object", "properties": {"x": {"type": "invalid"}}},
                       {"type": "object", "$ref": "https://other.example/schema"}):
            fmt = {"type": "json_schema", "json_schema": {"name": "test", "strict": True, "schema": schema}}
            self.assertEqual(self.chat(response_format=fmt)[0], 400)
        schema = object_schema({"answer": {"$ref": "#/$defs/n"}})
        schema["$defs"] = {"n": {"type": "integer"}}
        fmt = {"type": "json_schema", "json_schema": {"name": "local", "schema": schema}}
        self.assertEqual(self.chat('{"answer":4}', response_format=fmt)[0], 200)

    def test_malformed_formats_and_tools_are_rejected_before_loading(self):
        formats = ([], {"type": "unsupported"},
                   {"type": "json_schema", "json_schema": {"schema": {"type": "object"}}},
                   {"type": "json_schema", "json_schema": {"name": "x", "strict": "true", "schema": {"type": "object"}}})
        with mock.patch.object(self.svc, "load") as load:
            for fmt in formats:
                with self.subTest(fmt=fmt):
                    self.assertEqual(self.chat(response_format=fmt)[0], 400)
            self.assertEqual(self.chat(tools=[{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}])[0], 400)
            self.assertEqual(self.chat(strata_mcp=True)[0], 400)
            self.assertEqual(self.request("/v1/chat/completions", [])[0], 400)
            load.assert_not_called()

    def test_without_jsonschema_an_object_is_still_required(self):
        # jsonschema is optional: without it json_schema answers are checked to be one JSON object, json_object
        # never needs it, and nothing is imported at server start
        with mock.patch.object(structured, "_jsonschema", False):
            self.assertEqual(self.chat()[0], 200)
            for script in ("## Film Plan - Photobooth", "[1, 2]"):
                code, reply = self.chat(script)
                self.assertEqual(code, 502, script)
                self.assertEqual(reply["error"]["code"], "structured_output_failed")
            self.assertEqual(self.chat('{"answer":4}', response_format={"type": "json_object"})[0], 200)

    def test_root_unions_of_object_shapes_are_accepted(self):
        # A root anyOf of object shapes (sent by apps written against llama.cpp's grammar path) still means
        # "one JSON object", so it is accepted; a non-object answer is still refused.
        claim = {"type": "object", "additionalProperties": False, "required": ["claim_text"],
                 "properties": {"claim_text": {"type": "string", "minLength": 1}}}
        empty = {"type": "object", "additionalProperties": False, "required": ["outcome"],
                 "properties": {"outcome": {"type": "string", "enum": ["no_substantive_content"]}}}
        schemas = [
            {"anyOf": [claim, empty]},
            {"oneOf": [claim, empty]},
            {"allOf": [claim, {"required": ["claim_text"]}]},
            {"$ref": "#/$defs/claim", "$defs": {"claim": claim}},
            {"anyOf": [{"$ref": "#/$defs/claim"}, {"anyOf": [empty]}], "$defs": {"claim": claim}},
        ]
        for schema in schemas:
            fmt = {"type": "json_schema", "json_schema": {"name": "union", "strict": True, "schema": schema}}
            with self.subTest(schema=schema):
                self.assertEqual(self.chat('{"claim_text":"The term is 12 months."}', response_format=fmt)[0], 200)
                self.assertEqual(self.chat("[1, 2]", response_format=fmt)[0], 502)

    def test_schemas_that_allow_non_objects_are_still_rejected(self):
        obj = {"type": "object"}
        schemas = [
            {"type": "array", "items": obj},
            {"type": "string"},
            {"type": ["object", "null"]},
            {"anyOf": [obj, {"type": "string"}]},
            {"anyOf": []},
            {"oneOf": [obj, {"type": "array"}]},
            {"allOf": [{"type": "string"}]},
            {"properties": {"x": {"type": "string"}}},           # no type: any JSON value validates
            {"$ref": "#/$defs/a", "$defs": {"a": {"$ref": "#/$defs/a"}}},   # reference cycle
            {"$ref": "#/$defs/missing", "$defs": {}},
            {"$ref": "#/$defs/s", "$defs": {"s": {"type": "string"}}},
        ]
        with mock.patch.object(self.svc, "load") as load:
            for schema in schemas:
                fmt = {"type": "json_schema", "json_schema": {"name": "bad", "schema": schema}}
                with self.subTest(schema=schema):
                    code, reply = self.chat(response_format=fmt)
                    self.assertEqual(code, 400)
                    self.assertIn("only JSON objects", reply["error"]["message"])
            load.assert_not_called()

    def test_the_server_does_not_import_jsonschema_at_start(self):
        import subprocess
        import sys
        code = ("import sys; import serve.server; "
                "sys.exit(1 if any(m == 'jsonschema' or m.startswith('jsonschema.') for m in sys.modules) else 0)")
        r = subprocess.run([sys.executable, "-c", code], cwd=str(Path(__file__).resolve().parents[1]))
        self.assertEqual(r.returncode, 0)


if __name__ == "__main__":
    unittest.main()
