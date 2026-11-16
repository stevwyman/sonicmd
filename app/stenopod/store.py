from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from stenopod.models import Session, utc_now

log = logging.getLogger("stenopod.store")


class SessionStore:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.current = Session()
        # Parsed session headers, keyed by (name, mtime_ns, size). A poll can
        # reuse these instead of reading every meeting again.
        self._file_meta: dict[tuple[str, int, int], dict[str, Any] | None] = {}
        self._load_latest()

    def _session_path(self, session: Session) -> Path:
        return self.data_dir / f"{session.id}.json"

    def _write_json(self, path: Path, text: str) -> None:
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)

    def _read_session(self, path: Path) -> Session | None:
        try:
            payload = json.loads(path.read_text())
            session = Session.model_validate(payload)
        except Exception:
            log.warning("Skipping unreadable session %s", path.name)
            return None
        # Runtime-only: a restart never has an in-flight LLM job.
        session.summarizing = False
        session.transcribing = False
        return session

    def _load_latest(self) -> None:
        files = []
        for path in self.data_dir.glob("*.json"):
            try:
                files.append((path.stat().st_mtime, path))
            except OSError:
                continue
        files.sort(key=lambda item: item[0], reverse=True)
        for _mtime, path in files:
            session = self._read_session(path)
            if session is not None:
                self.current = session
                return

    def save(self) -> None:
        path = self._session_path(self.current)
        self._write_json(path, self.current.model_dump_json(indent=2))

    def session_file_stamp(self) -> tuple[tuple[str, int, int], ...]:
        items: list[tuple[str, int, int]] = []
        for path in self.data_dir.glob("*.json"):
            try:
                st = path.stat()
            except OSError:
                continue
            items.append((path.name, st.st_mtime_ns, st.st_size))
        items.sort()
        return tuple(items)

    def new_session(self) -> Session:
        self.save()
        self.current = Session()
        self.save()
        return self.current

    def load(self, session_id: str) -> Session:
        path = self.data_dir / f"{session_id}.json"
        if not path.is_file():
            raise FileNotFoundError(session_id)
        if self.current.id != session_id:
            self.save()
        payload = json.loads(path.read_text())
        self.current = Session.model_validate(payload)
        self.current.summarizing = False
        self.current.transcribing = False
        return self.current

    def _file_token(self, path: Path) -> tuple[str, int, int] | None:
        try:
            st = path.stat()
        except OSError:
            return None
        return (path.name, st.st_mtime_ns, st.st_size)

    def _meta_from_file(self, path: Path) -> dict[str, Any] | None:
        try:
            payload = json.loads(path.read_text())
        except Exception:
            log.warning("Skipping unreadable session %s", path.name)
            return None
        audio = payload.get("audio_path") or ""
        if not audio:
            return None
        try:
            key = str(Path(audio).resolve())
        except OSError:
            return None
        segments = payload.get("segments") or []
        try:
            cursor = float(payload.get("audio_cursor_s") or 0.0)
        except (TypeError, ValueError):
            cursor = 0.0
        return {
            "audio_key": key,
            "id": str(payload.get("id") or path.stem),
            "title": payload.get("title") or "Untitled session",
            "segments": len(segments) if isinstance(segments, list) else 0,
            "cursor": cursor,
        }

    def _disk_index(self) -> dict[str, tuple[int, dict[str, Any]]]:
        used: dict[tuple[str, int, int], dict[str, Any] | None] = {}
        best: dict[str, tuple[int, dict[str, Any]]] = {}
        for path in self.data_dir.glob("*.json"):
            token = self._file_token(path)
            if token is None:
                continue
            if token in self._file_meta:
                meta = self._file_meta[token]
            else:
                meta = self._meta_from_file(path)
            used[token] = meta
            if not meta:
                continue
            mtime_ns = token[1]
            prev = best.get(meta["audio_key"])
            if prev is None or mtime_ns >= prev[0]:
                best[meta["audio_key"]] = (mtime_ns, meta)
        self._file_meta = used
        return best

    def _public_meta(self, meta: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": meta["id"],
            "title": meta["title"],
            "segments": meta["segments"],
            "cursor": meta["cursor"],
        }

    def find_id_for_audio(self, wav: Path) -> str | None:
        try:
            target = str(wav.resolve())
        except OSError:
            return None
        if self.current.audio_path:
            try:
                if str(Path(self.current.audio_path).resolve()) == target:
                    return self.current.id
            except OSError:
                pass
        meta = self.sessions_by_audio().get(target)
        if not meta:
            return None
        return str(meta["id"])

    def sessions_by_audio(self) -> dict[str, dict[str, Any]]:
        found = {key: self._public_meta(meta) for key, (_mtime, meta) in self._disk_index().items()}
        if self.current.audio_path:
            try:
                key = str(Path(self.current.audio_path).resolve())
            except OSError:
                return found
            found[key] = {
                "id": self.current.id,
                "title": self.current.title,
                "segments": len(self.current.segments),
                "cursor": float(self.current.audio_cursor_s or 0.0),
            }
        return found

    def bind_wav(self, wav: Path, duration_s: float, title: str) -> Session:
        self.save()
        self.current = Session()
        self.current.audio_path = str(wav.resolve())
        self.current.audio_duration_s = duration_s
        self.current.audio_cursor_s = 0.0
        self.current.title = title
        self.save()
        return self.current

    def forget_wav(self, wav: Path) -> list[str]:
        """Remove the wav and any meeting whose audio file is that path."""
        try:
            target = wav.resolve()
        except OSError:
            target = wav
        doomed: list[Path] = []
        for path in self.data_dir.glob("*.json"):
            try:
                payload = json.loads(path.read_text())
                audio = payload.get("audio_path") or ""
                if audio and Path(audio).resolve() == target:
                    doomed.append(path)
            except Exception:
                continue
        doomed_ids = {path.stem for path in doomed}
        current_doomed = self.current.id in doomed_ids
        if self.current.audio_path:
            try:
                if Path(self.current.audio_path).resolve() == target:
                    current_doomed = True
            except OSError:
                pass
        if current_doomed:
            others = [path for path in self.data_dir.glob("*.json") if path.stem not in doomed_ids]
            others.sort(key=lambda path: path.stat().st_mtime, reverse=True)
            loaded = False
            for path in others:
                session = self._read_session(path)
                if session is None:
                    continue
                self.current = session
                loaded = True
                break
            if not loaded:
                self.current = Session()
        for path in doomed:
            if path.stem == self.current.id:
                continue
            path.unlink(missing_ok=True)
        if current_doomed and not (self.data_dir / f"{self.current.id}.json").is_file():
            self.save()
        try:
            target.unlink()
        except OSError:
            pass
        return sorted(doomed_ids)

    def persist_notes(self, notes: str, summarized_index: int | None = None) -> None:
        self.current.notes = notes.strip()
        self.current.notes_updated_at = utc_now()
        self.current.last_summarized_index = (
            summarized_index if summarized_index is not None else len(self.current.segments)
        )
        self.current.summary_error = None
        self.save()
