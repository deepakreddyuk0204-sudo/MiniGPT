"""Exercise the desktop HTTP app on loopback with no model downloads or inference."""

from contextlib import closing
from http.client import HTTPConnection
import json
from threading import Thread

import pytest

from scripts import serve


class FakeRuntime:
    def __init__(self):
        self.calls = []
        self.output = ["Hello", " 🌍"]
        self.error = None
        self.present = True
        self.closes = 0

    def status(self):
        return {"model": "fake", "ready": self.present}

    def available(self):
        return self.present

    def stream(self, turns):
        self.calls.append(turns)
        yield from self.output
        if self.error:
            raise serve.ChatError(self.error)

    def close(self):
        self.closes += 1


@pytest.fixture
def server(monkeypatch, tmp_path):
    monkeypatch.setattr(serve, "Runtime", FakeRuntime)
    monkeypatch.setattr(serve, "QwenRuntime", FakeRuntime)
    assistant = serve.Assistant()
    assistant.checkpoint = tmp_path / "missing.pt"
    with serve.MiniServer(0, assistant) as httpd:
        worker = Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01})
        worker.start()
        try:
            yield httpd
        finally:
            httpd.shutdown()
            worker.join()
            assistant.close()


def request(server, path, body=None, **headers):
    with closing(HTTPConnection(*server.server_address, timeout=4)) as client:
        if body is not None:
            headers.setdefault("Content-Type", "application/json")
        client.request("GET" if body is None else "POST", path, body, headers)
        with client.getresponse() as response:
            return response.status, response.headers.get_content_type(), response.read()


def chat(server, **payload):
    payload.setdefault("messages", [{"role": "user", "content": "Hello"}])
    status, mime, data = request(server, "/api/chat", json.dumps(payload),
                                 Origin=f"http://127.0.0.1:{server.server_port}")
    assert (status, mime) == (200, "application/x-ndjson")
    return [json.loads(line) for line in data.splitlines()]


def test_static_assets_and_health(server):
    for path, (file, mime) in serve.FILES.items():
        status, content_type, body = request(server, path + "?cache=1")
        assert (status, content_type) == (200, mime)
        assert body and body == (serve.WEB / file).read_bytes()
    assert request(server, "/../scripts/serve.py")[0] == 404
    status, mime, body = request(server, "/api/health")
    assert (status, mime) == (200, "application/json")
    info = json.loads(body)
    assert info["chat"]["ready"] and info["qwen"] and not info["mini"]
    assert not server.assistant.gemma.calls and not server.assistant.qwen.calls


def test_rejects_foreign_origins_wrong_host_and_malformed_requests(server):
    url = "/api/chat"
    assert request(server, url, "{}", Origin="https://example.invalid")[0] == 403
    assert request(server, "/api/health", Host="example.invalid")[0] == 403
    assert request(server, url, "{}", **{"Content-Type": "text/plain"})[0] == 403
    assert request(server, url, "{broken json")[0] == 400
    assert request(server, url, "{}", **{"Content-Length": str(serve.MAX_REQUEST + 1)})[0] == 413
    assert not server.assistant.gemma.calls and not server.assistant.qwen.calls


def test_rejects_invalid_turns_before_inference(server):
    user = {"role": "user", "content": "Hi"}
    assistant = {"role": "assistant", "content": "Hello"}
    for turns in ([], [assistant], [user, assistant], [user, user, user],
                  [user, assistant] * 13 + [user], [dict(user, content=" ")],
                  [dict(user, content="x" * 32769)], [dict(user, role="system")]):
        result = chat(server, messages=turns)
        assert len(result) == 1 and "error" in result[0]
    assert not server.assistant.gemma.calls and not server.assistant.qwen.calls


def test_follow_up_stream_ends_with_done(server):
    turns = [{"role": "user", "content": "My cat is Marmalade."},
             {"role": "assistant", "content": "Got it."},
             {"role": "user", "content": "What's its name?"}]
    events = chat(server, messages=turns)
    assert events == [{"model": "gemma", "text": "Hello"}, {"model": "gemma", "text": " 🌍"},
                      {"done": True}]
    assert server.assistant.gemma.calls == [turns]
    assert not server.assistant.qwen.calls


def test_gemma_failure_before_output_falls_back_once(server):
    gemma, qwen = server.assistant.gemma, server.assistant.qwen
    gemma.output = []
    gemma.error = "unavailable"
    events = chat(server)
    assert "notice" in events[0]
    assert events[1:] == [{"model": "qwen", "text": "Hello"}, {"model": "qwen", "text": " 🌍"},
                          {"done": True}]
    assert gemma.calls == qwen.calls and len(gemma.calls) == 1
    qwen.present = False
    assert chat(server) == [{"error": "unavailable"}]
    assert len(qwen.calls) == 1


def test_partial_failure_never_splices_and_releases_lock_for_retry(server):
    gemma, qwen = server.assistant.gemma, server.assistant.qwen
    gemma.output = ["partial"]
    gemma.error = "interrupted"
    assert chat(server) == [{"model": "gemma", "text": "partial"}, {"error": "interrupted"}]
    assert not qwen.calls
    assert chat(server, model="qwen")[-1] == {"done": True}
    assert len(qwen.calls) == 1 and len(gemma.calls) == 1


def test_idle_release_skips_active_reply_and_reclaims_both_models(server):
    assistant = server.assistant
    assistant.decoder = object()
    assistant.last_use -= 121
    with assistant.busy:
        assistant.release_idle()
        assert assistant.decoder is not None and not assistant.qwen.closes
    assistant.release_idle()
    assert assistant.decoder is None and assistant.qwen.closes == 1
    assert chat(server, model="qwen")[-1] == {"done": True}


@pytest.mark.parametrize("name,low,high", [
    ("max_new_tokens", 1, 256), ("temperature", 0, 2), ("top_k", 1, 256), ("seed", 0, 2**31 - 1),
])
def test_sampler_bounds(name, low, high):
    for valid in (low, high):
        assert serve.sample_options({name: valid})[name] == valid
    for invalid in (low - 1, high + 1, True, "2", None, float("nan")):
        with pytest.raises(serve.ChatError):
            serve.sample_options({name: invalid})
