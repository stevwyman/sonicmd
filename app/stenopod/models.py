from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime) -> str:
    return dt.isoformat()


def format_duration(ms: int) -> str:
    total = max(0, int(round(ms / 1000)))
    minutes, seconds = divmod(total, 60)
    if minutes >= 60:
        hours, minutes = divmod(minutes, 60)
        return f"{hours}h {minutes:02d}m {seconds:02d}s"
    return f"{minutes}:{seconds:02d}"


class Segment(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex[:10])
    t: str
    lang: str = "und"
    source: str = "system"
    text: str
    speaker: str = "A"
    duration_ms: int = 0
    speaker_score: float | None = None
    # Position in the recording. Empty on turns saved before this was recorded.
    audio_start_s: float | None = None
    audio_end_s: float | None = None


def _same_speaker_overlap(old: Segment, speaker: str, start: float, end: float) -> bool:
    """True when two turns are the same person and the times overlap, not merely touch."""
    if old.speaker != speaker or old.audio_start_s is None or old.audio_end_s is None:
        return False
    return old.audio_end_s > start + 0.05 and old.audio_start_s < end - 0.05


def _turn_sort_key(item: tuple[int, Segment]) -> tuple[int, int, float]:
    # Turns saved before they had a position stay in front, in the order they
    # arrived. Timed turns follow, in recording order.
    index, segment = item
    if segment.audio_start_s is None:
        return (0, index, 0.0)
    return (1, 0, segment.audio_start_s)


class Session(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex[:8])
    title: str = "Untitled session"
    started_at: datetime = Field(default_factory=utc_now)
    segments: list[Segment] = Field(default_factory=list)
    speaker_names: dict[str, str] = Field(default_factory=dict)
    speaker_embeddings: dict[str, list[float]] = Field(default_factory=dict)
    min_speakers: int | None = None
    max_speakers: int | None = None
    speaker_bounds_saved: bool = False
    notes: str = ""
    notes_updated_at: datetime | None = None
    last_summarized_index: int = 0
    summarizing: bool = Field(default=False, exclude=True)
    transcribing: bool = Field(default=False, exclude=True)
    summary_error: str | None = None
    transcribe_error: str | None = None
    audio_path: str | None = None
    audio_cursor_s: float = 0.0
    audio_duration_s: float = 0.0
    capture_source: str | None = None
    # Per-channel energy summary saved with the recording, so a capture-route
    # failure is visible after the sidecar exits.
    capture_diagnostics: dict[str, dict[str, float]] = Field(default_factory=dict)
    # Timeline spans reported by the host after transcription.
    coverage: dict[str, list[list[float]]] = Field(default_factory=dict)
    job_kind: str | None = Field(default=None, exclude=True)
    job_stage: str | None = Field(default=None, exclude=True)
    job_progress: float | None = Field(default=None, exclude=True)
    job_label: str | None = Field(default=None, exclude=True)
    job_chunk: int = Field(default=0, exclude=True)
    job_chunks: int = Field(default=0, exclude=True)

    def speaker_label(self, speaker: str) -> str:
        custom = self.speaker_names.get(speaker, "").strip()
        return custom or f"Speaker {speaker}"

    def append_turn(self, segment: Segment, covered_s: float | None = None) -> None:
        """Store a turn and remember how much of the recording is safe to skip.

        A second pass over the same speaker and time replaces the old turn.
        Turns with no audio position are dropped when the cursor is still at
        the start, because that pass would otherwise append them again.
        ``covered_s`` is the prefix a retry can skip. It stays put when a
        posted turn still overlaps something that is not posted yet.
        """
        start = segment.audio_start_s
        end = segment.audio_end_s
        anchored = start is not None and end is not None
        drop_unanchored = anchored and self.audio_cursor_s <= 0.05
        kept: list[tuple[int, Segment]] = []
        dropped_unanchored = False
        for index, old in enumerate(self.segments):
            if drop_unanchored and old.audio_end_s is None:
                dropped_unanchored = True
                continue
            if (
                anchored
                and start is not None
                and end is not None
                and _same_speaker_overlap(old, segment.speaker, start, end)
            ):
                continue
            kept.append((index, old))
        kept.append((len(self.segments), segment))
        kept.sort(key=_turn_sort_key)
        self.segments = [item for _index, item in kept]
        if dropped_unanchored:
            self.notes = ""
            self.notes_updated_at = None
            self.last_summarized_index = 0
        elif self.last_summarized_index > len(self.segments):
            self.last_summarized_index = len(self.segments)
        if covered_s is not None and covered_s > self.audio_cursor_s:
            self.audio_cursor_s = covered_s

    def pending_text(self, start: int | None = None) -> str:
        index = self.last_summarized_index if start is None else max(0, start)
        lines = []
        for s in self.segments[index:]:
            lines.append(f"[{self.speaker_label(s.speaker)} | {s.t} | {s.lang}] {s.text}")
        return "\n".join(lines).strip()

    def speaker_stats(self) -> list[dict[str, Any]]:
        totals: dict[str, dict[str, Any]] = {}
        for s in self.segments:
            row = totals.setdefault(
                s.speaker,
                {"id": s.speaker, "duration_ms": 0, "turns": 0, "utterances": 0},
            )
            row["duration_ms"] += s.duration_ms
            row["utterances"] += 1
        last = None
        for s in self.segments:
            if s.speaker != last:
                totals[s.speaker]["turns"] += 1
                last = s.speaker
        spoken = sum(r["duration_ms"] for r in totals.values()) or 1
        out = []
        for speaker, row in totals.items():
            out.append(
                {
                    **row,
                    "name": self.speaker_label(speaker),
                    "duration": format_duration(row["duration_ms"]),
                    "share": round(row["duration_ms"] / spoken, 3),
                }
            )
        out.sort(key=lambda r: r["duration_ms"], reverse=True)
        return out

    def blocks(self, segments: list[Segment] | None = None) -> list[dict[str, Any]]:
        items = segments if segments is not None else self.segments
        grouped: list[dict[str, Any]] = []
        for s in items:
            if grouped and grouped[-1]["speaker"] == s.speaker:
                block = grouped[-1]
                block["texts"].append(s.text)
                block["segment_ids"].append(s.id)
                block["duration_ms"] += s.duration_ms
                block["end"] = s.t
                if s.audio_end_s is not None:
                    block["audio_end_s"] = s.audio_end_s
                if s.lang not in block["langs"]:
                    block["langs"].append(s.lang)
            else:
                grouped.append(
                    {
                        "speaker": s.speaker,
                        "name": self.speaker_label(s.speaker),
                        "start": s.t,
                        "end": s.t,
                        "langs": [s.lang],
                        "source": s.source,
                        "audio_start_s": s.audio_start_s,
                        "audio_end_s": s.audio_end_s,
                        "texts": [s.text],
                        "segment_ids": [s.id],
                        "duration_ms": s.duration_ms,
                    }
                )
        for block in grouped:
            block["duration"] = format_duration(block["duration_ms"])
            block["text"] = " ".join(block["texts"])
        return grouped

    def transcript_text(self) -> str:
        lines = [
            f"# Transcript — {self.title}",
            f"Started: {iso(self.started_at)}",
            "",
        ]
        stats = self.speaker_stats()
        if stats:
            lines.append("## Speakers")
            for row in stats:
                lines.append(f"- {row['name']}: {row['duration']} ({row['turns']} turns)")
            lines.append("")
        for block in self.blocks():
            langs = ", ".join(block["langs"])
            lines.append(f"## {block['name']} · {block['duration']} · {langs}")
            lines.append(block["text"])
            lines.append("")
        return "\n".join(lines)

    def snapshot(self) -> dict[str, Any]:
        recent = self.segments[-400:]
        return {
            "id": self.id,
            "title": self.title,
            "started_at": iso(self.started_at),
            "segment_count": len(self.segments),
            "notes": self.notes,
            "notes_updated_at": iso(self.notes_updated_at) if self.notes_updated_at else None,
            "pending_chars": len(self.pending_text()),
            "summarizing": self.summarizing,
            "transcribing": self.transcribing,
            "summary_error": self.summary_error,
            "transcribe_error": self.transcribe_error,
            "speaker_names": self.speaker_names,
            "min_speakers": self.min_speakers,
            "max_speakers": self.max_speakers,
            "speaker_bounds_saved": self.speaker_bounds_saved,
            "speakers": self.speaker_stats(),
            "blocks": self.blocks(recent),
            "segments": [s.model_dump() for s in recent],
            "audio_path": self.audio_path,
            "audio_cursor_s": self.audio_cursor_s,
            "audio_duration_s": self.audio_duration_s,
            "capture_source": self.capture_source,
            "capture_diagnostics": self.capture_diagnostics,
            "coverage": {
                **self.coverage,
                "transcript": [
                    [float(s.audio_start_s), float(s.audio_end_s)]
                    for s in self.segments
                    if s.audio_start_s is not None and s.audio_end_s is not None
                ],
            },
            "job": (
                {
                    "kind": self.job_kind,
                    "stage": self.job_stage,
                    "progress": self.job_progress,
                    "label": self.job_label,
                    "chunk": self.job_chunk,
                    "chunks": self.job_chunks,
                }
                if self.job_kind
                else None
            ),
        }
