#!/usr/bin/env python3
"""Local notes model.

One-shot mode reads a JSON payload and writes markdown. ``--serve`` keeps the
weights loaded and answers one JSON request per line, so a second notes pass
does not load Qwen again. The web app releases that process before capture or
transcription so the 7B model is not resident next to Whisper.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, TextIO

HOST_DIR = Path(__file__).resolve().parent
if str(HOST_DIR) not in sys.path:
    sys.path.insert(0, str(HOST_DIR))

from hf_offline import QWEN_REPO, force_hf_offline, notes_model, require_cached
from pyannote_diarize import load_repo_env

load_repo_env()
force_hf_offline()

_MODEL = None
_TOKENIZER = None
_LOADED = False


def _check() -> int:
    model = notes_model()
    try:
        require_cached([model])
    except SystemExit as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(model)
    return 0


def _strip_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("markdown"):
            text = text[len("markdown") :].lstrip()
    return text.strip()


def _ensure_weights() -> None:
    global _MODEL, _TOKENIZER, _LOADED
    if _LOADED:
        return
    model_id = notes_model()
    require_cached([model_id])
    from mlx_lm import load

    _MODEL, _TOKENIZER = load(model_id)
    _LOADED = True


def _generate(system: str, user: str, max_tokens: int = 1200) -> str:
    _ensure_weights()
    from mlx_lm.generate import generate

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    prompt = _TOKENIZER.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    try:
        from mlx_lm.sample_utils import make_sampler

        sampler = make_sampler(temp=0.2)
        text = generate(
            _MODEL,
            _TOKENIZER,
            prompt=prompt,
            max_tokens=max(64, min(int(max_tokens), 1200)),
            sampler=sampler,
            verbose=False,
        )
    except TypeError:
        text = generate(
            _MODEL,
            _TOKENIZER,
            prompt=prompt,
            max_tokens=max(64, min(int(max_tokens), 1200)),
            temp=0.2,
            verbose=False,
        )
    return _strip_fence(str(text))


def _write_reply(stdout: TextIO, payload: dict[str, Any]) -> None:
    stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    stdout.flush()


def _serve(stdin: TextIO | None = None, stdout: TextIO | None = None) -> int:
    incoming = stdin or sys.stdin
    outgoing = stdout or sys.stdout
    while True:
        line = incoming.readline()
        if not line:
            return 0
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            _write_reply(outgoing, {"ok": False, "error": str(exc)})
            return 1
        system = str(payload.get("system") or "")
        user = str(payload.get("user") or "")
        max_tokens = payload.get("max_tokens")
        if not user.strip():
            _write_reply(outgoing, {"ok": False, "error": "notes request was empty"})
            continue
        try:
            text = _generate(system, user) if max_tokens is None else _generate(system, user, int(max_tokens))
        except SystemExit as exc:
            _write_reply(outgoing, {"ok": False, "error": str(exc) or "notes model is not available"})
            return 1
        except Exception as exc:
            _write_reply(outgoing, {"ok": False, "error": str(exc)})
            return 1
        _write_reply(outgoing, {"ok": True, "text": text})


def _oneshot(stdin: TextIO | None = None, stdout: TextIO | None = None) -> int:
    incoming = stdin or sys.stdin
    outgoing = stdout or sys.stdout
    payload = json.loads(incoming.read() or "{}")
    system = str(payload.get("system") or "")
    user = str(payload.get("user") or "")
    max_tokens = payload.get("max_tokens")
    if not user.strip():
        print("notes request was empty", file=sys.stderr)
        return 1
    text = _generate(system, user) if max_tokens is None else _generate(system, user, int(max_tokens))
    outgoing.write(text)
    if text and not text.endswith("\n"):
        outgoing.write("\n")
    return 0


def main() -> int:
    if "--check" in sys.argv:
        return _check()
    if "--serve" in sys.argv:
        return _serve()
    return _oneshot()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"{QWEN_REPO}: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
