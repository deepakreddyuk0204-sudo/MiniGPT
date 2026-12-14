"""Run the MiniGPT desktop web app on loopback only. See install_mac.py for login startup."""

import argparse
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import signal
import sys
from threading import Event, Lock, Thread
import time
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from minigpt.ollama_chat import ChatError, Runtime
from minigpt.qwen_runtime import QwenRuntime

WEB = ROOT / "minigpt/web"
FILES = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
         "/app.css": ("app.css", "text/css"), "/icon.svg": ("icon.svg", "image/svg+xml")}
MAX_REQUEST = 512 * 1024


def sample_options(options):
    if not isinstance(options, dict):
        raise ChatError("Expected sampling settings.")
    result = {}
    for name, default, low, high in [
        ("max_new_tokens", 96, 1, 256), ("top_k", 20, 1, 256),
        ("temperature", 0.8, 0, 2), ("seed", 42, 0, 2**31 - 1),
    ]:
        value = options.get(name, default)
        valid_types = (int, float) if name == "temperature" else (int,)
        if type(value) not in valid_types or not low <= value <= high or not math.isfinite(value):
            raise ChatError(f"Check the {name} setting.")
        result[name] = value
    return result


def parse_turns(body):
    if not isinstance(body, dict):
        raise ChatError("Invalid request.")
    messages = body.get("messages")
    if not isinstance(messages, list) or not 1 <= len(messages) <= 25 or len(messages) % 2 == 0:
        raise ChatError("Send a prompt after the previous reply.")
    turns = []
    for i, msg in enumerate(messages):
        role = "assistant" if i % 2 else "user"
        if not isinstance(msg, dict) or msg.get("role") != role:
            raise ChatError("The conversation is incomplete. Start a new chat.")
        content = msg.get("content")
        if not isinstance(content, str) or not content.strip() or len(content) > 32768:
            raise ChatError("Enter a message of up to 32,768 characters.")
        turns.append({"role": role, "content": content})
    return turns


class Assistant:
    """Serialize inference and release idle weights while keeping the UI available."""

    def __init__(self):
        self.gemma = Runtime()
        self.qwen = QwenRuntime()
        self.checkpoint = ROOT / "runs/alice/last.pt"
        self.decoder = None
        self.busy = Lock()
        self.last_use = time.monotonic()

    def health(self):
        return {"name": "MiniGPT", "version": 2, "chat": self.gemma.status(),
                "qwen": self.qwen.available(), "mini": self.checkpoint.is_file()}

    def complete(self, prompt, settings):
        if not self.checkpoint.is_file():
            raise ChatError("The MiniGPT checkpoint is missing. Select a chat model instead.")
        from minigpt.engine import load_checkpoint
        from minigpt.generate import continuation
        if self.decoder is None:
            self.decoder, _ = load_checkpoint(self.checkpoint, "cpu")
        return continuation(self.decoder, prompt, **sample_options(settings))

    def stream(self, body):
        turns = parse_turns(body)
        model = body.get("model", "gemma")
        if model not in ("qwen", "gemma", "mini"):
            raise ChatError("Select an available model.")
        if not self.busy.acquire(timeout=2):
            raise ChatError("Another answer is still running. Please retry in a moment.")
        try:
            if model != "qwen":
                self.qwen.close()
            if model == "mini":
                yield {"model": "mini", "text": self.complete(turns[-1]["content"], body.get("options", {}))}
                return
            emitted = False
            runtime = self.qwen if model == "qwen" else self.gemma
            try:
                for chunk in runtime.stream(turns):
                    emitted = True
                    yield {"model": model, "text": chunk}
            except ChatError:
                # Recovery is allowed only before any output, never splice two answers.
                if emitted or model != "gemma" or not self.qwen.available():
                    raise
                yield {"notice": "Gemma is unavailable. Answering with local Qwen3."}
                for chunk in self.qwen.stream(turns):
                    yield {"model": "qwen", "text": chunk}
        finally:
            self.last_use = time.monotonic()
            self.busy.release()

    def release_idle(self):
        if not self.busy.acquire(blocking=False):
            return
        try:
            if time.monotonic() - self.last_use >= 120:
                self.qwen.close()
                self.decoder = None
        finally:
            self.busy.release()

    def close(self):
        self.qwen.close()
        self.gemma.close()


class Handler(BaseHTTPRequestHandler):
    # Close each streamed HTTP/1.0 response. A final done record distinguishes normal EOF.
    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def allowed(self):
        port = self.server.server_port
        host = self.headers.get("Host")
        if host not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
            return False
        return self.headers.get("Origin") in {None, f"http://{host}"}

    def headers_for(self, status, mime, size=None):
        self.send_response(status)
        self.send_header("Content-Type", f"{mime}; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        if size is not None:
            self.send_header("Content-Length", str(size))
        self.end_headers()

    def reply(self, data, status=200):
        raw = json.dumps(data).encode()
        self.headers_for(status, "application/json", len(raw))
        self.wfile.write(raw)

    def do_GET(self):
        if not self.allowed():
            return self.reply({"error": "Local requests only."}, 403)
        path = urlsplit(self.path).path
        if path == "/api/health":
            return self.reply(self.server.assistant.health())
        if path not in FILES:
            return self.reply({"error": "Page not found."}, 404)
        name, mime = FILES[path]
        raw = (WEB / name).read_bytes()
        self.headers_for(200, mime, len(raw))
        self.wfile.write(raw)

    def do_POST(self):
        if not self.allowed() or self.headers.get_content_type() != "application/json":
            return self.reply({"error": "Only local JSON requests are supported."}, 403)
        if self.path != "/api/chat":
            return self.reply({"error": "Unknown request."}, 404)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_REQUEST:
                return self.reply({"error": "Please shorten this message."}, 413)
            body = json.loads(self.rfile.read(length))
        except (ValueError, RecursionError):
            return self.reply({"error": "Invalid message format."}, 400)
        self.headers_for(200, "application/x-ndjson")

        def send(record):
            self.wfile.write((json.dumps(record) + "\n").encode())
            self.wfile.flush()

        try:
            with closing(self.server.assistant.stream(body)) as reply:
                for event in reply:
                    send(event)
            send({"done": True})
        except (BrokenPipeError, ConnectionResetError):
            return
        except ChatError as exc:
            send({"error": str(exc)})
        except Exception:
            send({"error": "The local model could not finish this answer. Retry or select another model."})


class MiniServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, port, assistant):
        self.assistant = assistant
        super().__init__(("127.0.0.1", port), Handler)

    def handle_error(self, request, client_address):
        if not isinstance(sys.exception(), (BrokenPipeError, ConnectionResetError, TimeoutError)):
            super().handle_error(request, client_address)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()
    stop = Event()
    assistant = Assistant()
    with MiniServer(args.port, assistant) as server:
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: stop.set())
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        print(f"MiniGPT is ready at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            while not stop.wait(10):
                if not worker.is_alive():
                    raise RuntimeError("Local HTTP service stopped")
                assistant.release_idle()
        finally:
            server.shutdown()
            assistant.close()


if __name__ == "__main__":
    main()
