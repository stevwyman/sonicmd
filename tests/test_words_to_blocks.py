"""Sentence grouping, the retry cursor, and a short reply moved by voice."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "host"))

from chunk_transcribe import (  # noqa: E402
    SAMPLE_RATE,
    covered_prefix,
    emit_blocks,
    words_to_blocks,
)


def _texts(blocks: list[tuple]) -> list[str]:
    return [block[3] for block in blocks]


class CoveredPrefixTests(unittest.TestCase):
    def test_a_finished_list_ends_at_the_last_turn(self) -> None:
        self.assertEqual(covered_prefix([(0.0, 2.0), (2.0, 5.0)], []), 5.0)

    def test_the_next_turn_is_the_cursor_when_nothing_runs_past_it(self) -> None:
        self.assertEqual(covered_prefix([(0.0, 2.0)], [5.0]), 5.0)

    def test_a_turn_that_overlaps_the_next_one_holds_the_cursor(self) -> None:
        self.assertEqual(covered_prefix([(0.0, 10.0)], [5.0]), 0.0)

    def test_a_failed_post_keeps_the_cursor_at_the_hole(self) -> None:
        self.assertEqual(covered_prefix([(2.0, 4.0)], [0.0]), 0.0)


class EmitCursorTests(unittest.TestCase):
    def test_posts_carry_the_safe_prefix(self) -> None:
        class Client:
            def __init__(self) -> None:
                self.rows: list[tuple] = []

            def send_segment(self, text, lang, source, speaker, duration_ms, score=None, **times):
                self.rows.append((text, times.get("audio_start_s"), times.get("audio_end_s"), times.get("covered_s")))

        client = Client()
        blocks = [
            ("A", 0.0, 2.0, "First.", "en"),
            ("B", 2.0, 4.5, "Second.", "en"),
        ]
        self.assertEqual(emit_blocks(blocks, client, "file", None, 0.0, None), 2)
        self.assertEqual(
            client.rows,
            [("First.", 0.0, 2.0, 2.0), ("Second.", 2.0, 4.5, 4.5)],
        )

    def test_a_failed_post_does_not_let_the_next_turn_skip_the_hole(self) -> None:
        class Client:
            def __init__(self) -> None:
                self.rows: list[float] = []
                self.failed = False

            def send_segment(self, text, lang, source, speaker, duration_ms, score=None, **times):
                if not self.failed:
                    self.failed = True
                    raise RuntimeError("down")
                self.rows.append(times["covered_s"])

        client = Client()
        blocks = [
            ("A", 0.0, 2.0, "First.", "en"),
            ("A", 2.0, 4.0, "Second.", "en"),
        ]
        self.assertEqual(emit_blocks(blocks, client, "file", None, 0.0, None), 1)
        self.assertEqual(client.rows, [0.0])


class WordsToBlocksTests(unittest.TestCase):
    def test_words_in_one_sentence_share_a_block(self) -> None:
        words = [(0.2, 0.5, "Hello", "en"), (0.6, 1.0, "there.", "en")]
        blocks = words_to_blocks(words, [(0.0, 2.0, "A")], 0.0)
        self.assertEqual(_texts(blocks), ["Hello there."])
        self.assertEqual(blocks[0][0], "A")

    def test_a_pause_splits_sentences(self) -> None:
        # The gap has to clear both the clause split and the one-second merge.
        words = [
            (0.2, 0.6, "Hello.", "en"),
            (2.2, 2.6, "Next.", "en"),
        ]
        blocks = words_to_blocks(words, [(0.0, 4.0, "A")], 0.0)
        self.assertEqual(_texts(blocks), ["Hello.", "Next."])

    def test_words_at_the_cursor_are_not_posted_again(self) -> None:
        words = [
            (0.2, 1.0, "Hello", "en"),
            (1.1, 2.0, "there.", "en"),
            (3.0, 3.4, "Next.", "en"),
        ]
        blocks = words_to_blocks(words, [(0.0, 4.0, "A")], transcribe_from=2.0)
        self.assertEqual(_texts(blocks), ["Next."])

    def test_a_short_reply_moves_to_the_voice_it_matches(self) -> None:
        # 0 marks speaker A, 1 marks speaker B. The reply sits in A's span
        # but the samples there are B, and the change is a second away.
        audio = np.zeros(16 * SAMPLE_RATE, dtype=np.float32)
        audio[int(7.2 * SAMPLE_RATE) :] = 1.0

        def embed(clip: np.ndarray) -> np.ndarray:
            if float(np.max(clip)) > 0.5:
                return np.array([0.0, 1.0], dtype=np.float64)
            return np.array([1.0, 0.0], dtype=np.float64)

        words = [
            (1.2, 1.6, "We", "en"),
            (1.7, 2.1, "should", "en"),
            (2.2, 2.6, "wait", "en"),
            (2.7, 3.2, "until", "en"),
            (3.3, 4.0, "Monday.", "en"),
            (7.3, 7.7, "Yes.", "en"),
            (9.2, 9.6, "Let's", "en"),
            (9.7, 10.2, "ship", "en"),
            (10.3, 10.8, "the", "en"),
            (10.9, 11.4, "notes", "en"),
            (11.5, 12.2, "today.", "en"),
        ]
        spans = [(0.0, 8.0, "A"), (8.0, 16.0, "B")]
        blocks = words_to_blocks(words, spans, 0.0, audio=audio, embed=embed)
        by_speaker = {letter: text for letter, _start, _end, text, _lang in blocks}
        self.assertIn("Monday", by_speaker["A"])
        self.assertNotIn("A", [letter for letter, _s, _e, text, _l in blocks if text == "Yes."])
        yes = [block for block in blocks if block[3] == "Yes."]
        self.assertEqual(len(yes), 1)
        self.assertEqual(yes[0][0], "B")
        self.assertIn("ship", by_speaker["B"])


if __name__ == "__main__":
    unittest.main()
