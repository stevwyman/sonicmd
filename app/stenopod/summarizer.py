from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import subprocess
import threading
from pathlib import Path
from typing import Any

from stenopod.prompt import SYSTEM_PROMPT, build_user_prompt

log = logging.getLogger("stenopod.summarizer")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
HOST_PYTHON = REPO_ROOT / ".venv-host" / "bin" / "python"
NOTES_SCRIPT = REPO_ROOT / "host" / "notes_llm.py"
# Keep one request small enough that a local 7B model can finish reliably.
# Splits keep word boundaries so speaker and timing context remains readable
# in every bounded prompt.
MAX_TRANSCRIPT_CHARS = 9_000


def _drain_stderr(proc: subprocess.Popen[str]) -> None:
    try:
        stream = proc.stderr
        if stream is None:
            return
        for line in stream:
            log.info("notes: %s", line.rstrip())
    except Exception:
        return


class Summarizer:
    def __init__(self, model: str, timeout: float = 300.0, command: list[str] | None = None) -> None:
        self.model = model
        self.timeout = timeout
        self._command = list(command) if command else None
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self._io_lock = threading.Lock()

    def _env(self) -> dict[str, str]:
        env = os.environ.copy()
        env["LLM_MODEL"] = self.model
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        return env

    def cancel(self) -> None:
        self.release()

    def _close_pipes(self, proc: subprocess.Popen[str] | None) -> None:
        if proc is None:
            return
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is None:
                continue
            try:
                stream.close()
            except Exception:
                pass

    def release(self) -> None:
        """Stop the warm notes process so Qwen is not resident for Whisper."""
        with self._lock:
            proc = self._proc
            self._proc = None
        if proc is None:
            return
        if proc.poll() is None:
            log.info("Releasing the notes model")
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=5)
            except Exception:
                pass
        self._close_pipes(proc)

    def _run(self, args: list[str], payload: str | None = None) -> subprocess.CompletedProcess[str]:
        """One-shot helper for the cache check. It does not touch the warm process."""
        if not HOST_PYTHON.is_file():
            raise RuntimeError("Host venv missing. Run `make sidecar-venv`.")
        proc = subprocess.Popen(
            [str(HOST_PYTHON), str(NOTES_SCRIPT), *args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(REPO_ROOT),
            env=self._env(),
        )
        try:
            stdout, stderr = proc.communicate(input=payload, timeout=self.timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout, stderr = proc.communicate()
            return subprocess.CompletedProcess(proc.args, proc.returncode or 1, stdout, stderr)
        return subprocess.CompletedProcess(proc.args, proc.returncode, stdout, stderr)

    def _serve_argv(self) -> list[str]:
        if self._command is not None:
            return list(self._command)
        if not HOST_PYTHON.is_file():
            raise RuntimeError("Host venv missing. Run `make sidecar-venv`.")
        return [str(HOST_PYTHON), str(NOTES_SCRIPT), "--serve"]

    def _spawn(self) -> subprocess.Popen[str]:
        proc = subprocess.Popen(
            self._serve_argv(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            cwd=str(REPO_ROOT),
            env=self._env(),
        )
        threading.Thread(target=_drain_stderr, args=(proc,), daemon=True).start()
        return proc

    def _ensure(self) -> subprocess.Popen[str]:
        with self._lock:
            proc = self._proc
            if proc is not None and proc.poll() is None and proc.stdin and proc.stdout:
                return proc
            proc = self._spawn()
            self._proc = proc
            return proc

    def _drop(self, proc: subprocess.Popen[str]) -> None:
        with self._lock:
            if self._proc is proc:
                self._proc = None

    def _was_stopped(self, proc: subprocess.Popen[str]) -> bool:
        if proc.poll() is None:
            try:
                proc.wait(timeout=1)
            except Exception:
                pass
        code = proc.poll()
        return code is not None and code < 0

    def _write_line(self, proc: subprocess.Popen[str], line: str) -> None:
        if proc.stdin is None:
            raise RuntimeError("notes model has no pipes")
        try:
            proc.stdin.write(line)
            proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            stopped = self._was_stopped(proc)
            self._drop(proc)
            self._close_pipes(proc)
            if stopped:
                raise RuntimeError("stopped") from exc
            raise RuntimeError("notes model closed the pipe") from exc

    def _read_reply(self, proc: subprocess.Popen[str]) -> str:
        box: list[str] = []
        errors: list[BaseException] = []

        def _read() -> None:
            try:
                if proc.stdout is None:
                    return
                box.append(proc.stdout.readline())
            except BaseException as exc:
                errors.append(exc)

        reader = threading.Thread(target=_read, daemon=True)
        reader.start()
        reader.join(self.timeout)
        if reader.is_alive():
            self._drop(proc)
            try:
                proc.kill()
            except OSError:
                pass
            reader.join(2)
            try:
                proc.wait(timeout=2)
            except Exception:
                pass
            self._close_pipes(proc)
            raise RuntimeError(f"notes model timed out after {self.timeout:.0f}s")
        if errors:
            self._drop(proc)
            self._was_stopped(proc)
            self._close_pipes(proc)
            raise RuntimeError(str(errors[0]) or "notes model failed")
        return box[0] if box else ""

    def _text_from_reply(self, proc: subprocess.Popen[str], reply: str) -> str:
        if not reply.strip():
            stopped = self._was_stopped(proc)
            self._drop(proc)
            self._close_pipes(proc)
            if stopped:
                raise RuntimeError("stopped")
            raise RuntimeError("notes model closed the pipe")
        try:
            msg = json.loads(reply)
        except json.JSONDecodeError as exc:
            self._drop(proc)
            try:
                proc.kill()
            except OSError:
                pass
            self._was_stopped(proc)
            self._close_pipes(proc)
            raise RuntimeError("notes model returned a broken reply") from exc
        if not isinstance(msg, dict) or not msg.get("ok"):
            detail = str(msg.get("error") or "notes failed") if isinstance(msg, dict) else "notes failed"
            if proc.poll() is not None:
                self._drop(proc)
                self._close_pipes(proc)
            raise RuntimeError(detail)
        return str(msg.get("text") or "").strip()

    def _request(self, payload: dict[str, Any]) -> str:
        proc = self._ensure()
        outgoing = json.dumps(payload, ensure_ascii=False) + "\n"
        with self._io_lock:
            self._write_line(proc, outgoing)
            reply = self._read_reply(proc)
        return self._text_from_reply(proc, reply)

    async def healthy(self) -> bool:
        try:
            proc = await asyncio.to_thread(self._run, ["--check"])
        except (OSError, subprocess.TimeoutExpired):
            return False
        return proc.returncode == 0

    @staticmethod
    def split_transcript(transcript: str, limit: int = MAX_TRANSCRIPT_CHARS) -> list[str]:
        """Split a long meeting at turn boundaries without dropping text."""
        text = transcript.strip()
        if not text:
            return [""]
        chunks: list[str] = []
        current = ""
        # Keep each word with its following whitespace so splitting never
        # joins two words or drops a turn boundary.
        for piece in re.findall(r"\S+\s*|\s+", text):
            if len(piece) > limit:
                if current:
                    chunks.append(current)
                    current = ""
                chunks.extend(piece[i : i + limit] for i in range(0, len(piece), limit))
                continue
            if current and len(current) + len(piece) > limit:
                chunks.append(current)
                current = ""
            current += piece
        if current:
            chunks.append(current)
        return chunks or [""]

    async def summarize(self, previous_notes: str, new_transcript: str, language: str = "") -> str:
        """Fold a long transcript in bounded passes through the warm model."""
        notes = previous_notes
        chunks = self.split_transcript(new_transcript)
        for index, chunk in enumerate(chunks):
            # Earlier passes are compact checkpoints. The final pass gets more
            # room for the completed markdown document.
            max_tokens = 700 if index < len(chunks) - 1 else 1_000
            payload = {
                "system": SYSTEM_PROMPT,
                "user": build_user_prompt(notes, chunk, language),
                "max_tokens": max_tokens,
            }
            notes = await asyncio.to_thread(self._request, payload)
        return notes
