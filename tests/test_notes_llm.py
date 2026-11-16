"""Notes replies are one JSON line, so markdown can contain newlines."""

from __future__ import annotations

import io
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "host"))

import notes_llm  # noqa: E402


class NotesProtocolTests(unittest.TestCase):
    def test_a_markdown_fence_is_removed(self) -> None:
        self.assertEqual(notes_llm._strip_fence("```markdown\n# Hi\n```"), "# Hi")
        self.assertEqual(notes_llm._strip_fence("# Hi"), "# Hi")

    def test_serve_answers_each_request_on_one_line(self) -> None:
        notes_llm._generate = lambda system, user: f"line one\n{user}"
        payload = json.dumps({"system": "s", "user": "hello"}) + "\n"
        payload += json.dumps({"system": "s", "user": "again"}) + "\n"
        stdout = io.StringIO()
        code = notes_llm._serve(io.StringIO(payload), stdout)
        self.assertEqual(code, 0)
        rows = [json.loads(line) for line in stdout.getvalue().splitlines()]
        self.assertEqual([row["text"] for row in rows], ["line one\nhello", "line one\nagain"])
        self.assertTrue(all(row["ok"] for row in rows))

    def test_a_generate_error_is_one_json_line(self) -> None:
        def blow(system: str, user: str) -> str:
            raise RuntimeError("boom")

        notes_llm._generate = blow
        stdout = io.StringIO()
        code = notes_llm._serve(io.StringIO(json.dumps({"user": "x"}) + "\n"), stdout)
        self.assertEqual(code, 1)
        message = json.loads(stdout.getvalue())
        self.assertFalse(message["ok"])
        self.assertIn("boom", message["error"])

    def test_an_empty_request_stays_in_the_loop(self) -> None:
        calls: list[str] = []

        def fake(system: str, user: str) -> str:
            calls.append(user)
            return "ok"

        notes_llm._generate = fake
        payload = "{}\n" + json.dumps({"user": "next"}) + "\n"
        stdout = io.StringIO()
        code = notes_llm._serve(io.StringIO(payload), stdout)
        self.assertEqual(code, 0)
        rows = [json.loads(line) for line in stdout.getvalue().splitlines()]
        self.assertFalse(rows[0]["ok"])
        self.assertEqual(rows[1]["text"], "ok")
        self.assertEqual(calls, ["next"])

    def test_one_shot_writes_plain_markdown(self) -> None:
        notes_llm._generate = lambda system, user: "hello"
        stdout = io.StringIO()
        code = notes_llm._oneshot(io.StringIO(json.dumps({"user": "hi"})), stdout)
        self.assertEqual(code, 0)
        self.assertEqual(stdout.getvalue().strip(), "hello")


if __name__ == "__main__":
    unittest.main()
