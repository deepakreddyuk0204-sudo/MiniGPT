"""Exercise the Ollama service and stream lifecycle without starting a real model."""

import io
import json
from unittest.mock import Mock

import pytest

from minigpt import ollama_chat as chat

PROMPT = [{"role": "user", "content": "hello"}]


def response(*events, status=200):
    stream = io.BytesIO(b"".join(json.dumps(event).encode() + b"\n" for event in events))
    stream.status = status
    return stream


@pytest.fixture
def connections(monkeypatch):
    calls = []
    queue = []

    def new_connection(host, port, timeout):
        assert host == "127.0.0.1"
        assert 0 < timeout <= 120
        conn = Mock()
        calls.append((port, conn))
        event = queue.pop(0)
        if isinstance(event, Exception):
            conn.request.side_effect = event
        else:
            conn.getresponse.return_value = event
        return conn

    monkeypatch.setattr(chat.http.client, "HTTPConnection", new_connection)
    return queue, calls


def test_sends_only_local_text_and_streams_visible_content(connections):
    queue, calls = connections
    queue.extend([
        response({"models": [{"name": chat.MODEL}]}),
        response({"message": {"thinking": "omit", "content": ""}, "done": False},
                 {"message": {"content": "Hi, "}, "done": False},
                 {"message": {"content": "Mélanie!"}, "done": True}),
    ])
    history = [*PROMPT, {"role": "assistant", "content": "Hi"},
               {"role": "user", "content": "Again", "images": ["omit"]}]
    assert list(chat.Runtime().stream(history)) == ["Hi, ", "Mélanie!"]
    assert [port for port, _ in calls] == [chat.SHARED_PORT, chat.SHARED_PORT]
    assert all(conn.close.called for _, conn in calls)
    method, path, raw, _ = calls[-1][1].request.call_args.args
    assert (method, path) == ("POST", "/api/chat")
    payload = json.loads(raw)
    assert payload["messages"][1:] == history[:2] + [{"role": "user", "content": "Again"}]
    assert payload["messages"][0]["role"] == "system"
    assert payload["model"] == "gemma4:latest"
    assert payload["stream"] and not payload["think"]
    assert payload["keep_alive"] == "2m"


def test_offline_probe_does_not_start_or_download(monkeypatch, tmp_path, connections):
    queue, _ = connections
    queue.extend([ConnectionRefusedError(), ConnectionRefusedError()])
    monkeypatch.setattr(chat, "_executable", lambda: "ollama")
    monkeypatch.setenv("OLLAMA_MODELS", str(tmp_path))
    runtime = chat.Runtime()
    assert not runtime.status()["ready"]
    manifest = tmp_path / "manifests/registry.ollama.ai/library/gemma4/latest"
    manifest.parent.mkdir(parents=True)
    manifest.touch()
    assert runtime.status()["ready"]
    assert runtime._child is None


@pytest.mark.parametrize("models", [[], [{"name": "qwen3.8:27b"}],
                                     [{"name": chat.MODEL, "remote_host": "example.invalid"}]])
def test_missing_or_cloud_models_are_never_contacted(connections, models):
    queue, calls = connections
    queue.append(response({"models": models}))
    with pytest.raises(chat.ChatError, match="missing locally"):
        list(chat.Runtime().stream(PROMPT))
    assert len(calls) == 1


def test_private_service_starts_once_recovers_and_only_closes_own_child(monkeypatch, connections):
    queue, calls = connections
    first, second = Mock(), Mock()
    first.poll.return_value = second.poll.return_value = None
    start = Mock(side_effect=[first, second])
    monkeypatch.setattr(chat.subprocess, "Popen", start)
    monkeypatch.setattr(chat, "_executable", lambda: "/local/ollama")
    runtime = chat.Runtime()
    for i in range(3):
        if i == 2:
            first.poll.return_value = 1
        if i != 1:
            queue.append(ConnectionRefusedError())
            queue.append(ConnectionRefusedError())
        queue.extend([response({"models": [{"name": chat.MODEL}]}),
                      response({"message": {"content": "OK"}, "done": True})])
        assert list(runtime.stream(PROMPT)) == ["OK"]
        assert calls[-1][0] == chat.PRIVATE_PORT
    assert start.call_count == 2
    assert start.call_args.args[0] == ["/local/ollama", "serve"]
    env = start.call_args.kwargs["env"]
    assert env["OLLAMA_HOST"] == "127.0.0.1:11439"
    assert env["OLLAMA_NO_CLOUD"] == env["OLLAMA_NOPRUNE"] == "1"
    runtime.close()
    runtime.close()
    first.terminate.assert_not_called()
    second.terminate.assert_called_once()
    assert not runtime.status()["ready"]
    with pytest.raises(chat.ChatError, match="shutting down"):
        list(runtime.stream(PROMPT))


@pytest.mark.parametrize("failure", ["startup", "reply"])
def test_hung_private_child_released_before_reusing_shared_service(monkeypatch, connections, failure):
    queue, calls = connections
    runtime = chat.Runtime()
    child = Mock()
    child.poll.return_value = None
    runtime._child = child
    if failure == "startup":
        monkeypatch.setattr(chat.time, "monotonic", Mock(side_effect=[0, 13]))
    else:
        queue.extend([response({"models": [{"name": chat.MODEL}]}), TimeoutError()])
    with pytest.raises(chat.ChatError):
        list(runtime.stream(PROMPT))
    child.terminate.assert_called_once()
    assert runtime._child is None
    queue.extend([response({"models": [{"name": chat.MODEL}]}),
                  response({"message": {"content": "Back"}, "done": True})])
    assert list(runtime.stream(PROMPT)) == ["Back"]
    assert calls[-1][0] == chat.SHARED_PORT


def test_shared_service_failure_before_first_token_can_recover(monkeypatch, connections):
    queue, _ = connections
    queue.extend([response({"models": [{"name": chat.MODEL}]}),
                  ConnectionResetError(), ConnectionRefusedError(),
                  response({"message": {"content": "Recovered"}, "done": True})])
    runtime = chat.Runtime()
    fallback = Mock(return_value=chat.PRIVATE_PORT)
    monkeypatch.setattr(runtime, "_start_private", fallback)
    assert list(runtime.stream(PROMPT)) == ["Recovered"]
    fallback.assert_called_once()


@pytest.mark.parametrize("ending", ["empty", "error", "cutoff", "bad_json"])
def test_failed_replies_do_not_get_replayed(connections, ending):
    queue, calls = connections
    reply = response({"message": {"content": "partial"}, "done": False})
    if ending == "empty":
        reply = response({"done": True})
    elif ending == "error":
        reply = response({"error": "overloaded"})
    elif ending == "bad_json":
        reply = io.BytesIO(b'{"message":')
        reply.status = 200
    queue.extend([response({"models": [{"name": chat.MODEL}]}), reply])
    with pytest.raises(chat.ChatError):
        list(chat.Runtime().stream(PROMPT))
    assert len(calls) == 2
    assert reply.closed


def test_history_window_keeps_complete_pairs():
    messages = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i}"}
                for i in range(33)]
    assert chat._messages(messages)[1:] == messages[-25:]
    for invalid in [[], [None], [{}], [{"role": "user", "content": "  "}], messages[:2]]:
        with pytest.raises(chat.ChatError):
            chat._messages(invalid)
