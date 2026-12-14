"""Start the local, pinned Qwen3 model only when a chat needs it."""

from collections.abc import Iterator
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess
import threading
import time

from . import local_chat
from .ollama_chat import ChatError

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / ".tools/llama.cpp/b12503/llama-server"
MANIFEST = json.loads(Path(__file__).with_name("qwen_manifest.json").read_text(encoding="utf-8"))
WEIGHTS = ROOT / "models" / MANIFEST["filename"]


class QwenRuntime:
    def __init__(self):
        self._child = None
        self._verified = None
        self._lock = threading.Lock()

    @staticmethod
    def available() -> bool:
        """Cheap availability probe. Verify the complete digest before a fresh load."""
        try:
            return (BINARY.is_file() and os.access(BINARY, os.X_OK) and WEIGHTS.is_file()
                    and WEIGHTS.stat().st_size == MANIFEST["size_bytes"])
        except OSError:
            return False

    def _check_weights(self):
        stat = WEIGHTS.stat()
        revision = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
        if revision != self._verified:
            with WEIGHTS.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != MANIFEST["sha256"]:
                    raise ChatError("The Qwen model failed verification. Restore the verified weights.")
            self._verified = revision

    def _start(self):
        with self._lock:
            if not self.available():
                raise ChatError("The local Qwen model or its runtime is missing. Reinstall MiniGPT.")
            port = local_chat.port()
            if not 1 <= port <= 65535:
                raise ChatError("The local Qwen server port is invalid.")
            # An existing compatible server belongs to its original launcher.
            if local_chat.ready():
                return
            if self._child is None or self._child.poll() is not None:
                self._check_weights()
                command = [
                    str(BINARY), "-m", str(WEIGHTS), "--host", "127.0.0.1", "--port", str(port),
                    "--alias", local_chat.MODEL_ID, "--ctx-size", str(local_chat.CONTEXT_TOKENS),
                    "--parallel", "1", "--gpu-layers", "all", "--jinja", "--reasoning", "off",
                    "--offline", "--no-webui", "--cors-origins", "localhost", "--no-slots",
                ]
                self._child = subprocess.Popen(
                    command, cwd=ROOT, stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            child = self._child
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline and child.poll() is None:
            if local_chat.ready():
                return
            time.sleep(0.2)
        with self._lock:
            if child is self._child:
                self._stop()
        raise ChatError("Qwen could not start on this Mac. Retry or choose a different model.")

    def stream(self, messages: list[dict]) -> Iterator[str]:
        try:
            self._start()
            yield from local_chat.stream_reply(messages)
        except local_chat.LocalChatError as exc:
            raise ChatError(str(exc)) from exc
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            raise ChatError("Qwen could not complete this reply. Please retry.") from exc

    def _stop(self):
        child = self._child
        self._child = None
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=4)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()

    def close(self):
        """Release only our own child. A subsequent request can start it again."""
        with self._lock:
            self._stop()
