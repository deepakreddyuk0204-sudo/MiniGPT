"""Loopback-only streaming chat with a private Ollama fallback on this Mac."""

from collections.abc import Iterator
from contextlib import closing
import http.client
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time

MODEL = "gemma4:latest"
HOST = "127.0.0.1"
SHARED_PORT = 11434
PRIVATE_PORT = 11439
MISSING_MODEL = "Gemma 4 is missing locally. Run ollama pull gemma4 once, then retry."
SYSTEM = (
    "You are MiniGPT, a local assistant powered by Gemma 4. "
    "Answer the user's request directly and use the conversation for follow-ups. "
    "If you are unsure, say so."
)


class ChatError(RuntimeError):
    """A recoverable error suitable for display in the chat UI."""


def _executable() -> str | None:
    binary = Path("/Applications/Ollama.app/Contents/Resources/ollama")
    if os.access(binary, os.X_OK):
        return str(binary)
    return shutil.which("ollama")


def _has_model(port: int) -> bool | None:
    """True for a local model, False if missing, None if Ollama is unreachable."""
    try:
        with closing(http.client.HTTPConnection(HOST, port, timeout=0.8)) as conn:
            conn.request("GET", "/api/tags")
            with conn.getresponse() as response:
                if response.status != 200:
                    return None
                data = json.load(response)
        if not isinstance(data, dict) or not isinstance(data.get("models"), list):
            return None
        return any(
            isinstance(item, dict)
            and item.get("name") == MODEL
            and not item.get("remote_model")
            and not item.get("remote_host")
            for item in data["models"]
        )
    except (OSError, http.client.HTTPException, ValueError):
        return None


def _messages(turns: list[dict]) -> list[dict]:
    if not turns or len(turns) % 2 == 0:
        raise ChatError("Send a message to start or continue the conversation.")
    history = []
    for i, turn in enumerate(turns):
        role = "user" if i % 2 == 0 else "assistant"
        if not isinstance(turn, dict) or turn.get("role") != role:
            raise ChatError("Invalid chat history. Start a new conversation.")
        text = turn.get("content")
        if not isinstance(text, str) or not text.strip():
            raise ChatError("Please enter a message.")
        # Keep only text and the expected role. No external tools, files or images.
        history.append({"role": role, "content": text})
    # Bound JSON transfer over a long-running chat. Ollama fits recent turns to num_ctx.
    return [{"role": "system", "content": SYSTEM}, *history[-25:]]


def _reply(port: int, messages: list[dict]) -> Iterator[str]:
    body = {
        "model": MODEL,
        "messages": messages,
        "stream": True,
        "think": False,
        "keep_alive": "2m",
        "options": {"num_ctx": 8192, "num_predict": 1024},
    }
    with closing(http.client.HTTPConnection(HOST, port, timeout=120)) as conn:
        conn.request("POST", "/api/chat", json.dumps(body), {"Content-Type": "application/json"})
        with conn.getresponse() as response:
            if response.status == 404:
                raise ChatError(MISSING_MODEL)
            if response.status != 200:
                raise ChatError(f"Ollama could not generate a reply (HTTP {response.status}). Try again.")
            received = False
            for line in response:
                if not line.strip():
                    continue
                event = json.loads(line)
                if not isinstance(event, dict) or event.get("error"):
                    raise ChatError("Ollama interrupted the reply. Try again.")
                message = event.get("message", {})
                content = message.get("content", "") if isinstance(message, dict) else None
                if not isinstance(content, str):
                    raise ChatError("Ollama returned an invalid message. Try again.")
                if content:
                    received = received or bool(content.strip())
                    yield content
                if event.get("done") is True:
                    if not received:
                        raise ChatError("Gemma returned an empty reply. Try again.")
                    return
    raise ChatError("The response ended early. Retry the message.")


class Runtime:
    """Use the user's local Ollama or start a separate instance for this app."""

    def __init__(self):
        self._child = None
        self._lock = threading.Lock()
        self._closed = False

    def status(self) -> dict:
        """Check readiness without starting a process or loading weights into memory."""
        if self._closed:
            return {"ready": False, "model": MODEL, "detail": "MiniGPT is shutting down."}
        child = self._child
        private = child is not None and child.poll() is None
        available = _has_model(PRIVATE_PORT if private else SHARED_PORT)
        if available is not None:
            detail = "Ready on this Mac" if available else MISSING_MODEL
            return {"ready": available, "model": MODEL, "detail": detail}
        if not _executable():
            return {"ready": False, "model": MODEL, "detail": "Install Ollama on this Mac to chat."}
        models = Path(os.environ.get("OLLAMA_MODELS", Path.home() / ".ollama/models"))
        if not (models / "manifests/registry.ollama.ai/library/gemma4/latest").is_file():
            return {"ready": False, "model": MODEL, "detail": MISSING_MODEL}
        return {"ready": True, "model": MODEL, "detail": "Ready to start on this Mac"}

    def _start_private(self) -> int:
        with self._lock:
            if self._closed:
                raise ChatError("MiniGPT is shutting down.")
            if self._child is None or self._child.poll() is not None:
                if _has_model(PRIVATE_PORT) is not None:
                    raise ChatError("The private Ollama port is in use. Open Ollama and retry.")
                executable = _executable()
                if not executable:
                    raise ChatError("Install Ollama on this Mac to chat.")
                env = dict(os.environ, OLLAMA_HOST=f"{HOST}:{PRIVATE_PORT}", OLLAMA_NO_CLOUD="1",
                           OLLAMA_NOPRUNE="1", OLLAMA_NUM_PARALLEL="1", OLLAMA_MAX_LOADED_MODELS="1")
                self._child = subprocess.Popen(
                    [executable, "serve"], env=env, stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            child = self._child

        # Poll outside the lock so a shutdown can interrupt a slow startup.
        deadline = time.monotonic() + 12
        while time.monotonic() < deadline and child.poll() is None:
            available = _has_model(PRIVATE_PORT)
            if available is False:
                raise ChatError(MISSING_MODEL)
            if available and child.poll() is None:
                return PRIVATE_PORT
            time.sleep(0.2)
        raise ChatError("Could not start the local model service. Open Ollama and retry.")

    def stream(self, messages: list[dict]) -> Iterator[str]:
        history = _messages(messages)
        if self._closed:
            raise ChatError("MiniGPT is shutting down.")
        child = self._child
        private = child is not None and child.poll() is None
        sent = False
        try:
            if not private:
                available = _has_model(SHARED_PORT)
                if available is False:
                    raise ChatError(MISSING_MODEL)
                if available:
                    try:
                        for text in _reply(SHARED_PORT, history):
                            sent = True
                            yield text
                        return
                    except (OSError, http.client.HTTPException):
                        # Never replay a partially displayed answer or duplicate a slow request.
                        if sent or _has_model(SHARED_PORT) is not None:
                            raise
            try:
                yield from _reply(self._start_private(), history)
            except (ChatError, OSError, http.client.HTTPException, ValueError):
                # A hung child may still have a PID. Let the next turn try the
                # shared service or start a clean private instance.
                self._stop_private()
                raise
        except (OSError, http.client.HTTPException, ValueError) as err:
            raise ChatError("The local reply was interrupted. Please retry.") from err

    def _stop_private(self) -> None:
        """Stop only the child this instance created."""
        with self._lock:
            child = self._child
            self._child = None
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=4)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=4)

    def close(self) -> None:
        with self._lock:
            self._closed = True
        self._stop_private()
