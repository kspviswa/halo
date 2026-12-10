import json
import os
import subprocess
import tempfile
import unittest

from prw.free_client import (
    FreeClient,
    build_prompt,
    classify_error,
    parse_json_array,
    parse_transcript,
)

ITEM = {
    "id": "C1_p0_9",
    "passage": "The patient was seen.",
    "pairs": [("first_name", "Maria")],
}

QUOTA = (
    "Free usage limit reached. Free models work in OpenCode "
    "(https://opencode.ai); subscribe to OpenCode Go to keep going: "
    "https://opencode.ai/go"
)


def _event(kind, **payload):
    return json.dumps({"type": kind, **payload})


class PromptTests(unittest.TestCase):
    def test_prompt_inlines_ids_values_and_collapses_newlines(self):
        prompt = build_prompt(
            [
                {
                    "id": "C1_p0_10",
                    "passage": "Line one.\nLine two.",
                    "pairs": [("first_name", "Maria"), ("city", "Boston")],
                }
            ]
        )
        self.assertIn("id=C1_p0_10", prompt)
        self.assertIn("first name=Maria", prompt)
        self.assertIn("city=Boston", prompt)
        self.assertIn("Line one. Line two.", prompt)
        self.assertNotIn("Line one.\nLine two.", prompt)
        self.assertIn("JSON array", prompt)


class TranscriptTests(unittest.TestCase):
    def test_joins_text_and_sums_tokens(self):
        stdout = "\n".join(
            [
                _event("step_start", part={}),
                _event("text", part={"text": "hello "}),
                _event("text", part={"text": "world"}),
                _event("step_finish", part={"tokens": {"total": 42}}),
            ]
        )
        text, error, tokens = parse_transcript(stdout)
        self.assertEqual(text, "hello world")
        self.assertIsNone(error)
        self.assertEqual(tokens, 42)

    def test_extracts_error_message(self):
        stdout = _event(
            "error",
            error={"name": "APIError", "data": {"message": QUOTA}},
        )
        text, error, tokens = parse_transcript(stdout)
        self.assertEqual(text, "")
        self.assertEqual(error, QUOTA)
        self.assertEqual(tokens, 0)

    def test_ignores_noise(self):
        stdout = "not json\n" + _event("text", part={"text": "ok"})
        text, error, _ = parse_transcript(stdout)
        self.assertEqual(text, "ok")
        self.assertIsNone(error)


class ClassifyTests(unittest.TestCase):
    def test_quota(self):
        self.assertEqual(classify_error(QUOTA, 1), "quota")

    def test_unavailable(self):
        self.assertEqual(
            classify_error("Upstream request failed: Model is unavailable.", 1),
            "unavailable",
        )

    def test_transient(self):
        self.assertEqual(classify_error("boom", 1), "transient")

    def test_no_error(self):
        self.assertIsNone(classify_error(None, 0))


class JsonArrayTests(unittest.TestCase):
    def test_plain(self):
        parsed = parse_json_array('[{"id": "a", "rewritten": "x"}]')
        self.assertEqual(parsed, [{"id": "a", "rewritten": "x"}])

    def test_code_fence_and_prose(self):
        parsed = parse_json_array(
            'here you go\n```json\n[{"id": "a", "rewritten": "x"}]\n```\n'
        )
        self.assertEqual(parsed, [{"id": "a", "rewritten": "x"}])

    def test_non_array(self):
        self.assertIsNone(parse_json_array('{"id": "a"}'))
        self.assertIsNone(parse_json_array("no brackets here"))


class FreeClientTests(unittest.TestCase):
    def _client(self, kind):
        def runner(model, prompt):
            if kind == "quota":
                return 1, _event(
                    "error", error={"data": {"message": QUOTA}}
                ), ""
            if kind == "empty":
                return 0, "", ""
            if kind == "parse":
                return 0, _event("text", part={"text": "not json"}), ""
            body = [
                {"id": "C1_p0_9", "rewritten": "The patient Maria was seen."},
            ]
            return 0, _event("text", part={"text": json.dumps(body)}), ""

        return FreeClient(runner=runner, cwd="/tmp", log_path="/tmp/no-such-free-log")

    def _runner_raises_after_log(self, model_id, message):
        fd, path = tempfile.mkstemp(suffix=".log")
        os.close(fd)
        self.addCleanup(os.unlink, path)

        def runner(model, prompt):
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(
                    'timestamp=2026-12-08T08:20:47.631Z level=ERROR '
                    'message="stream error" providerID=opencode '
                    f'modelID={model_id} small=false error.error="{message}"\n'
                )
            raise subprocess.TimeoutExpired(cmd="opencode", timeout=1)

        return FreeClient(runner=runner, cwd="/tmp", timeout=1, log_path=path)

    def test_timeout_reads_quota_from_cli_log(self):
        client = self._runner_raises_after_log(
            "flint-40b-free", f"AI_APICallError: {QUOTA}"
        )
        result = client.invoke("opencode/flint-40b-free", [ITEM])
        self.assertEqual(result.error_kind, "quota")

    def test_timeout_reads_unavailable_from_cli_log(self):
        client = self._runner_raises_after_log(
            "flint-40b-free",
            "AI_APICallError: Upstream request failed: Model is unavailable.",
        )
        result = client.invoke("opencode/flint-40b-free", [ITEM])
        self.assertEqual(result.error_kind, "unavailable")

    def test_timeout_without_log_line_is_transient(self):
        client = self._runner_raises_after_log(
            "some-other-model", f"AI_APICallError: {QUOTA}"
        )
        result = client.invoke("opencode/flint-40b-free", [ITEM])
        self.assertEqual(result.error_kind, "transient")

    def test_valid_reply(self):
        result = self._client("valid").invoke("m", [ITEM])
        self.assertIsNone(result.error_kind)
        self.assertEqual(result.results["C1_p0_9"], "The patient Maria was seen.")

    def test_quota_reply(self):
        result = self._client("quota").invoke("m", [ITEM])
        self.assertEqual(result.error_kind, "quota")

    def test_empty_reply(self):
        result = self._client("empty").invoke("m", [ITEM])
        self.assertEqual(result.error_kind, "empty")

    def test_parse_reply(self):
        result = self._client("parse").invoke("m", [ITEM])
        self.assertEqual(result.error_kind, "parse")

    def test_array_without_rewrites_is_parse(self):
        def runner(model, prompt):
            body = [{"id": "C1_p0_9"}]
            return 0, _event("text", part={"text": json.dumps(body)}), ""

        result = FreeClient(runner=runner, cwd="/tmp").invoke(
            "m", [ITEM]
        )
        self.assertEqual(result.error_kind, "parse")


if __name__ == "__main__":
    unittest.main()
