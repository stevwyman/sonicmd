"""Session files survive a torn write, and polls do not reparse every meeting."""

from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from stenopod.store import SessionStore  # noqa: E402


class SessionFileTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp(prefix="stenopod-store-"))
        self.store = SessionStore(self.dir)

    def test_save_replaces_the_file_and_leaves_no_temp(self) -> None:
        self.store.current.title = "Kept"
        self.store.save()
        path = self.dir / f"{self.store.current.id}.json"
        self.assertTrue(path.is_file())
        self.assertEqual(list(self.dir.glob("*.tmp")), [])
        reloaded = SessionStore(self.dir)
        self.assertEqual(reloaded.current.id, self.store.current.id)
        self.assertEqual(reloaded.current.title, "Kept")

    def test_a_torn_newest_file_falls_back_to_the_previous_session(self) -> None:
        self.store.current.title = "Kept"
        self.store.save()
        kept_id = self.store.current.id
        time.sleep(0.05)
        torn = self.dir / "zzzz-torn.json"
        torn.write_text("{")
        os.utime(torn, None)
        reloaded = SessionStore(self.dir)
        self.assertEqual(reloaded.current.id, kept_id)
        self.assertEqual(reloaded.current.title, "Kept")

    def test_all_corrupt_files_open_a_blank_meeting(self) -> None:
        (self.dir / "bad.json").write_text("{")
        reloaded = SessionStore(self.dir)
        self.assertEqual(reloaded.current.title, "Untitled session")
        self.assertEqual(reloaded.current.segments, [])

    def test_a_temp_file_is_not_opened_as_a_meeting(self) -> None:
        self.store.current.title = "Kept"
        self.store.save()
        (self.dir / "newer.json.tmp").write_text('{"title": "Torn"}')
        reloaded = SessionStore(self.dir)
        self.assertEqual(reloaded.current.title, "Kept")

    def test_unchanged_session_files_are_not_parsed_again(self) -> None:
        wav_a = self.dir / "a.wav"
        wav_b = self.dir / "b.wav"
        wav_a.write_bytes(b"RIFF")
        wav_b.write_bytes(b"RIFF")
        self.store.current.title = "First"
        self.store.current.audio_path = str(wav_a)
        self.store.save()
        first_id = self.store.current.id
        self.store.new_session()
        self.store.current.title = "Second"
        self.store.current.audio_path = str(wav_b)
        self.store.save()
        reads: list[str] = []
        original = self.store._meta_from_file

        def wrapped(path: Path):
            reads.append(path.name)
            return original(path)

        self.store._meta_from_file = wrapped  # type: ignore[method-assign]
        self.store.sessions_by_audio()
        after_first = len(reads)
        self.assertGreaterEqual(after_first, 2)
        self.store.sessions_by_audio()
        self.assertEqual(len(reads), after_first)
        self.store.current.title = "Second edited"
        self.store.save()
        found = self.store.sessions_by_audio()
        self.assertEqual(len(reads), after_first + 1)
        self.assertEqual(reads[-1], f"{self.store.current.id}.json")
        self.assertEqual(found[str(wav_b.resolve())]["title"], "Second edited")
        self.assertEqual(self.store.find_id_for_audio(wav_a), first_id)

    def test_the_open_meeting_overlays_the_index(self) -> None:
        wav = self.dir / "a.wav"
        wav.write_bytes(b"RIFF")
        self.store.current.audio_path = str(wav)
        self.store.current.title = "On disk"
        self.store.save()
        self.store.sessions_by_audio()
        reads: list[str] = []
        original = self.store._meta_from_file

        def wrapped(path: Path):
            reads.append(path.name)
            return original(path)

        self.store._meta_from_file = wrapped  # type: ignore[method-assign]
        self.store.current.title = "Live title"
        found = self.store.sessions_by_audio()
        self.assertEqual(found[str(wav.resolve())]["title"], "Live title")
        self.assertEqual(reads, [])
        self.assertEqual(self.store.find_id_for_audio(wav), self.store.current.id)


if __name__ == "__main__":
    unittest.main()
