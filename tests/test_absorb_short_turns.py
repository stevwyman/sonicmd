"""Short speaker islands collapse. A real turn of about a second stays."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "host"))

from pyannote_diarize import absorb_short_turns, merge_turns, resolve_overlaps  # noqa: E402


class AbsorbShortTurnsTests(unittest.TestCase):
    def test_merge_joins_a_short_gap_and_leaves_a_long_one(self) -> None:
        self.assertEqual(
            merge_turns([(0, 1, "A"), (1.2, 2, "A"), (4, 5, "B")]),
            [(0, 2, "A"), (4, 5, "B")],
        )
        self.assertEqual(merge_turns([(0, 1, "A"), (3, 4, "A")]), [(0, 1, "A"), (3, 4, "A")])

    def test_longer_turn_wins_a_nested_island(self) -> None:
        self.assertEqual(resolve_overlaps([(0, 10, "A"), (2, 3, "B")]), [(0, 10, "A")])

    def test_flicker_shorter_than_a_second_joins_the_surrounding_speaker(self) -> None:
        absorbed = absorb_short_turns([(0, 5, "A"), (5, 5.4, "B"), (5.4, 10, "A")], min_on=1.0)
        self.assertEqual(absorbed, [(0, 10, "A")])

    def test_a_real_turn_is_kept(self) -> None:
        kept = absorb_short_turns([(0, 4, "A"), (4, 6, "B")], min_on=1.0)
        self.assertEqual(kept, [(0, 4, "A"), (4, 6, "B")])

    def test_unlabeled_gap_takes_the_neighbor(self) -> None:
        absorbed = absorb_short_turns([(0, 4, "A"), (4, 4.4, "UNLABELED"), (4.4, 8, "A")], min_on=1.0)
        self.assertEqual(absorbed, [(0, 8, "A")])


if __name__ == "__main__":
    unittest.main()
