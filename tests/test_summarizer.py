"""The notes process stays warm, and a stop or a timeout releases it."""

from __future__ import annotations

import asyncio
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from stenopod.summarizer import Summarizer  # noqa: E402

FAKE_NOTES = """
import json
import sys
import time

while True:
    line = sys.stdin.readline()
    if not line:
        break
    req = json.loads(line)
    user = req.get("user") or ""
    if "BOOMNOW" in user:
        sys.stdout.write(json.dumps({"ok": False, "error": "nope"}) + "\\n")
    elif "SLEEPNOW" in user:
        time.sleep(3)
        sys.stdout.write(json.dumps({"ok": True, "text": "late"}) + "\\n")
    else:
        sys.stdout.write(json.dumps({"ok": True, "text": "notes\\nmore"}) + "\\n")
    sys.stdout.flush()
"""


class WarmNotesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="stenopod-notes-"))
        script = self.tmp / "fake_notes.py"
        script.write_text(FAKE_NOTES)
        self.summarizer = Summarizer(model="test", timeout=5, command=[sys.executable, str(script)])

    def tearDown(self) -> None:
        self.summarizer.release()

    def test_a_second_request_reuses_the_process(self) -> None:
        async def twice() -> tuple[str, str, int, int]:
            first = await self.summarizer.summarize("", "hello")
            pid = self.summarizer._proc.pid
            second = await self.summarizer.summarize("", "again")
            return first, second, pid, self.summarizer._proc.pid

        first, second, pid1, pid2 = asyncio.run(twice())
        self.assertEqual(first, "notes\nmore")
        self.assertEqual(second, "notes\nmore")
        self.assertEqual(pid1, pid2)

    def test_long_transcript_is_folded_in_bounded_turn_chunks(self) -> None:
        transcript = "[Speaker A] " + ("first " * 1_500) + "\n[Speaker B] " + ("second " * 1_500)
        chunks = Summarizer.split_transcript(transcript, limit=1_000)
        self.assertGreater(len(chunks), 2)
        self.assertEqual("".join(chunks), transcript.strip())
        self.assertTrue(all(len(chunk) <= 1_000 for chunk in chunks))

        notes = asyncio.run(self.summarizer.summarize("", transcript))
        self.assertEqual(notes, "notes\nmore")

    def test_a_failed_reply_leaves_the_process_warm(self) -> None:
        asyncio.run(self.summarizer.summarize("", "hello"))
        pid = self.summarizer._proc.pid
        with self.assertRaises(RuntimeError) as caught:
            asyncio.run(self.summarizer.summarize("", "BOOMNOW"))
        self.assertIn("nope", str(caught.exception))
        self.assertIsNotNone(self.summarizer._proc)
        self.assertIsNone(self.summarizer._proc.poll())
        self.assertEqual(self.summarizer._proc.pid, pid)

    def test_cancel_stops_the_request(self) -> None:
        box: dict[str, BaseException | str] = {}

        def run() -> None:
            try:
                box["text"] = asyncio.run(self.summarizer.summarize("", "SLEEPNOW"))
            except BaseException as exc:
                box["err"] = exc

        thread = threading.Thread(target=run)
        thread.start()
        for _ in range(50):
            if self.summarizer._proc is not None:
                break
            time.sleep(0.02)
        self.summarizer.cancel()
        thread.join(4)
        self.assertFalse(thread.is_alive())
        self.assertEqual(str(box.get("err")), "stopped")

    def test_a_hung_model_is_released_on_timeout(self) -> None:
        self.summarizer.timeout = 0.4
        started = time.monotonic()
        with self.assertRaises(RuntimeError) as caught:
            asyncio.run(self.summarizer.summarize("", "SLEEPNOW"))
        self.assertLess(time.monotonic() - started, 2.5)
        self.assertIn("timed out", str(caught.exception))
        proc = self.summarizer._proc
        self.assertTrue(proc is None or proc.poll() is not None)


if __name__ == "__main__":
    unittest.main()
