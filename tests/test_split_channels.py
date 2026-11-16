"""A headphone recording loads one pyannote pipeline at a time."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "host"))

import chunk_transcribe  # noqa: E402
from chunk_transcribe import SAMPLE_RATE, process_split_channels, release_pipeline  # noqa: E402


class Pipe:
    def __init__(self, name: str, events: list) -> None:
        self.name = name
        self.pipeline = {"weights": name}

        def _embed(_audio: object, speaker: str = name) -> list[float]:
            events.append(("embed", speaker))
            return [1.0, 0.0]

        self.embed = _embed


class Client:
    def __init__(self) -> None:
        self.voices: list[dict] = []

    def send_segment(self, *_args, **_kwargs) -> None:
        return None

    def send_voices(self, voices: list[dict]) -> None:
        self.voices = voices


def _loud() -> np.ndarray:
    return np.full(SAMPLE_RATE * 2, 0.2, dtype=np.float32)


class SplitPipelineTests(unittest.TestCase):
    def test_the_second_pipeline_is_built_after_the_first_is_released(self) -> None:
        events: list = []
        built: dict[str, Pipe] = {}

        def remote_factory() -> Pipe:
            pipe = Pipe("remote", events)
            built["remote"] = pipe
            events.append(("build", "remote"))
            return pipe

        def local_factory() -> Pipe:
            events.append(("build", "local"))
            self.assertIsNone(built["remote"].pipeline)
            return Pipe("local", events)

        def fake_blocks(_audio, _origin_s, _clip, _model, _pipeline, **kwargs):
            label = kwargs.get("label")
            events.append(("blocks", label))
            if label == "them":
                return [("A", 0.0, 2.0, "remote", "en")]
            return [("A", 0.2, 1.8, "local", "en")]

        def fake_release(pipeline) -> None:
            if pipeline is None:
                return
            pipeline.pipeline = None
            pipeline.embed = None
            events.append(("release", pipeline.name))

        client = Client()
        with (
            mock.patch.object(chunk_transcribe, "blocks_from_audio", fake_blocks),
            mock.patch.object(chunk_transcribe, "release_pipeline", fake_release),
        ):
            posted = process_split_channels(
                _loud(),
                _loud(),
                0.0,
                None,
                client,
                "whisper-test",
                "file",
                remote_factory,
                local_factory,
            )
        self.assertEqual(posted, 2)
        self.assertEqual(
            events,
            [
                ("build", "remote"),
                ("blocks", "them"),
                ("embed", "remote"),
                ("release", "remote"),
                ("build", "local"),
                ("blocks", "you"),
                ("embed", "local"),
                ("release", "local"),
            ],
        )
        self.assertEqual({row["id"] for row in client.voices}, {"A", "B"})

    def test_a_quiet_side_does_not_load_that_pipeline(self) -> None:
        events: list = []

        def remote_factory() -> Pipe:
            events.append("remote")
            return Pipe("remote", events)

        def local_factory() -> Pipe:
            events.append("local")
            return Pipe("local", events)

        def fake_blocks(*_args, **kwargs):
            events.append(("blocks", kwargs.get("label")))
            return []

        def fake_release(pipeline) -> None:
            if pipeline is not None:
                events.append(("release", pipeline.name))

        with (
            mock.patch.object(chunk_transcribe, "blocks_from_audio", fake_blocks),
            mock.patch.object(chunk_transcribe, "release_pipeline", fake_release),
        ):
            process_split_channels(
                _loud(),
                np.zeros(1600, dtype=np.float32),
                0.0,
                None,
                Client(),
                "whisper-test",
                "file",
                remote_factory,
                local_factory,
                local_present=True,
            )
        self.assertEqual(events, ["local", ("blocks", "you"), ("release", "local")])

        events.clear()
        with (
            mock.patch.object(chunk_transcribe, "blocks_from_audio", fake_blocks),
            mock.patch.object(chunk_transcribe, "release_pipeline", fake_release),
        ):
            process_split_channels(
                _loud(),
                _loud(),
                0.0,
                None,
                Client(),
                "whisper-test",
                "file",
                remote_factory,
                local_factory,
                local_present=False,
            )
        self.assertEqual(events[0], "remote")
        self.assertNotIn("local", events)

    def test_release_drops_the_loaded_model(self) -> None:
        emptied: list[bool] = []

        class _Mps:
            def empty_cache(self) -> None:
                emptied.append(True)

        previous = sys.modules.get("torch")
        sys.modules["torch"] = SimpleNamespace(mps=_Mps())
        pipe = SimpleNamespace(pipeline="weights", embed="embedder")
        try:
            release_pipeline(pipe)
        finally:
            if previous is None:
                sys.modules.pop("torch", None)
            else:
                sys.modules["torch"] = previous
        self.assertIsNone(pipe.pipeline)
        self.assertIsNone(pipe.embed)
        self.assertEqual(emptied, [True])


if __name__ == "__main__":
    unittest.main()
