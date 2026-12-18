"""The transcript cursor must not append the same turn twice."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="stenopod-cursor-")
os.environ["STENOPOD_ROOT"] = str(ROOT)
sys.path.insert(0, str(ROOT / "app"))

from stenopod.models import Segment, Session  # noqa: E402


def turn(text: str, speaker: str = "A", start: float | None = None, end: float | None = None) -> Segment:
    return Segment(
        t="2020-01-01T00:00:00+00:00",
        lang="en",
        text=text,
        speaker=speaker,
        duration_ms=1000,
        audio_start_s=start,
        audio_end_s=end,
    )


class AppendTurnTests(unittest.TestCase):
    def test_same_span_replaces_instead_of_appending(self) -> None:
        session = Session()
        session.append_turn(turn("Hello", start=0.0, end=1.2), covered_s=1.2)
        session.append_turn(turn("Hello there", start=0.0, end=1.2), covered_s=1.2)
        self.assertEqual([item.text for item in session.segments], ["Hello there"])
        self.assertEqual(session.audio_cursor_s, 1.2)

    def test_other_speaker_overlap_is_kept(self) -> None:
        session = Session()
        session.append_turn(turn("I can hear you", speaker="A", start=0.0, end=4.0), covered_s=0.0)
        session.append_turn(turn("Go on", speaker="B", start=1.0, end=2.0), covered_s=2.0)
        self.assertEqual([item.speaker for item in session.segments], ["A", "B"])

    def test_touching_turns_both_stay(self) -> None:
        session = Session()
        session.append_turn(turn("First.", start=0.0, end=1.0), covered_s=1.0)
        session.append_turn(turn("Second.", start=1.0, end=2.0), covered_s=2.0)
        self.assertEqual([item.text for item in session.segments], ["First.", "Second."])

    def test_cursor_follows_the_safe_prefix_and_does_not_rewind(self) -> None:
        session = Session()
        session.append_turn(turn("First.", start=0.0, end=2.0), covered_s=2.0)
        session.append_turn(turn("Second.", start=4.0, end=6.0), covered_s=1.0)
        self.assertEqual(session.audio_cursor_s, 2.0)
        self.assertEqual([item.text for item in session.segments], ["First.", "Second."])

    def test_unanchored_turns_are_replaced_when_the_cursor_is_still_at_the_start(self) -> None:
        session = Session()
        session.segments = [turn("old hello")]
        session.notes = "stale notes"
        session.last_summarized_index = 1
        session.append_turn(turn("new hello", start=0.0, end=1.0), covered_s=1.0)
        self.assertEqual([item.text for item in session.segments], ["new hello"])
        self.assertEqual(session.notes, "")
        self.assertEqual(session.last_summarized_index, 0)
        self.assertEqual(session.audio_cursor_s, 1.0)

    def test_a_later_pass_keeps_the_unanchored_prefix(self) -> None:
        session = Session()
        session.audio_cursor_s = 30.0
        session.segments = [turn("already saved")]
        session.append_turn(turn("the rest", start=30.0, end=34.0), covered_s=34.0)
        self.assertEqual([item.text for item in session.segments], ["already saved", "the rest"])
        self.assertEqual(session.audio_cursor_s, 34.0)


class IngestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from contextlib import asynccontextmanager

        import stenopod.main as main
        from fastapi.testclient import TestClient

        @asynccontextmanager
        async def _noop(_app):
            yield

        main.app.router.lifespan_context = _noop
        cls.main = main
        cls.client = TestClient(main.app)
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client.__exit__(None, None, None)

    def setUp(self) -> None:
        session = self.main.store.current
        session.segments = []
        session.notes = ""
        session.audio_cursor_s = 0.0
        session.title = "Untitled session"
        session.last_summarized_index = 0
        session.capture_diagnostics = {}

    def test_posting_a_turn_advances_the_cursor(self) -> None:
        first = self.client.post(
            "/api/segments",
            json={
                "text": "Hello",
                "speaker": "A",
                "audio_start_s": 0,
                "audio_end_s": 1.5,
                "covered_s": 1.5,
            },
        )
        self.assertEqual(first.status_code, 200, first.text)
        again = self.client.post(
            "/api/segments",
            json={
                "text": "Hello there",
                "speaker": "A",
                "audio_start_s": 0,
                "audio_end_s": 1.5,
                "covered_s": 1.5,
            },
        )
        self.assertEqual(again.status_code, 200, again.text)
        state = self.client.get("/api/state").json()
        self.assertEqual([block["text"] for block in state["blocks"]], ["Hello there"])
        self.assertEqual(state["audio_cursor_s"], 1.5)
        self.assertEqual(state["segment_count"], 1)

    def test_nan_audio_time_does_not_move_the_cursor(self) -> None:
        import json

        response = self.client.post(
            "/api/segments",
            content=json.dumps(
                {
                    "text": "Hello",
                    "speaker": "A",
                    "audio_start_s": 0,
                    "audio_end_s": 1,
                    "covered_s": float("nan"),
                }
            ),
            headers={"content-type": "application/json"},
        )
        self.assertEqual(response.status_code, 200, response.text)
        state = self.client.get("/api/state").json()
        self.assertEqual(state["audio_cursor_s"], 0.0)
        self.assertEqual(state["segments"][0]["audio_end_s"], 1.0)

    def test_an_unchanged_recording_list_is_not_rebuilt(self) -> None:
        import wave
        from unittest import mock

        main = self.main
        previous = (
            main.store.current.audio_path,
            main.store.current.title,
            main.store.current.audio_duration_s,
            main.store.current.audio_cursor_s,
        )
        cap = Path(tempfile.mkdtemp(prefix="stenopod-recs-"))
        wav = cap / "meeting.wav"
        with wave.open(str(wav), "w") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(16000)
            handle.writeframes(b"\x00\x00" * 16000)
        calls = {"n": 0}
        original = main.store.sessions_by_audio

        def wrapped():
            calls["n"] += 1
            return original()

        main.store.sessions_by_audio = wrapped
        try:
            main.store.current.audio_path = str(wav.resolve())
            main.store.current.title = "Cached meeting"
            main.store.current.audio_duration_s = 1.0
            main.store.current.audio_cursor_s = 0.0
            main.store.save()
            with mock.patch.object(main, "captures_dir", lambda: cap):
                first = main.list_recordings()
                once = calls["n"]
                second = main.list_recordings()
            self.assertEqual(once, 1)
            self.assertEqual(calls["n"], once)
            self.assertEqual(len(first), 1)
            self.assertEqual(first[0]["title"], "Cached meeting")
            self.assertEqual(second[0]["title"], "Cached meeting")
        finally:
            main.store.sessions_by_audio = original
            (
                main.store.current.audio_path,
                main.store.current.title,
                main.store.current.audio_duration_s,
                main.store.current.audio_cursor_s,
            ) = previous
            main.store.save()

    def test_capture_diagnostics_are_saved_with_the_meeting(self) -> None:
        response = self.client.post(
            "/api/capture/diagnostics",
            json={
                "channels": {
                    "mic": {"duration_s": 120, "speech_s": 34, "longest_silence_s": 61},
                    "unknown": {"duration_s": 120},
                }
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        state = self.client.get("/api/state").json()
        self.assertEqual(
            state["capture_diagnostics"],
            {"mic": {"duration_s": 120.0, "speech_s": 34.0, "longest_silence_s": 61.0}},
        )


if __name__ == "__main__":
    unittest.main()
