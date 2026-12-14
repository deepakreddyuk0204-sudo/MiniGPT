"""Test lazy Qwen startup and recovery with tiny local fixtures and fake children."""

from hashlib import sha256
from unittest.mock import Mock

import pytest

from minigpt import qwen_runtime as qwen


@pytest.fixture
def assets(tmp_path, monkeypatch):
    binary = tmp_path / "llama-server"
    binary.touch(mode=0o700)
    weights = tmp_path / "model.gguf"
    weights.write_bytes(b"fixture")
    monkeypatch.setattr(qwen, "BINARY", binary)
    monkeypatch.setattr(qwen, "WEIGHTS", weights)
    monkeypatch.setattr(qwen, "MANIFEST", {"size_bytes": 7, "sha256": sha256(b"fixture").hexdigest()})
    monkeypatch.setattr(qwen.local_chat, "ready", Mock(return_value=False))
    monkeypatch.setattr(qwen.local_chat, "stream_reply", Mock(return_value=["hi", "!"]))
    monkeypatch.setattr(qwen.subprocess, "Popen", Mock())
    return weights


def test_verify_weights_before_start_and_after_replacement(assets):
    runtime = qwen.QwenRuntime()
    assert runtime.available()
    runtime._check_weights()
    assets.unlink()
    assert not runtime.available()
    with pytest.raises(qwen.ChatError, match="missing"):
        list(runtime.stream([]))
    assets.write_bytes(b"corrupt")
    with pytest.raises(qwen.ChatError, match="verification"):
        list(runtime.stream([]))
    qwen.subprocess.Popen.assert_not_called()


def test_uses_running_server_without_owning_it(assets):
    qwen.local_chat.ready.return_value = True
    runtime = qwen.QwenRuntime()
    messages = [{"role": "user", "content": "hello"}]
    assert list(runtime.stream(messages)) == ["hi", "!"]
    qwen.local_chat.stream_reply.assert_called_once_with(messages)
    runtime.close()
    qwen.subprocess.Popen.assert_not_called()


def test_restart_after_crash_and_after_idle(assets):
    children = [Mock(), Mock(), Mock()]
    for child in children:
        child.poll.return_value = None
    qwen.subprocess.Popen.side_effect = children
    qwen.local_chat.ready.side_effect = [False, True, False, True, False, True]
    runtime = qwen.QwenRuntime()
    assert list(runtime.stream([])) == ["hi", "!"]
    command = qwen.subprocess.Popen.call_args.args[0]
    assert "--offline" in command and "--no-webui" in command
    assert command[command.index("--host") + 1] == "127.0.0.1"
    assert command[command.index("--cors-origins") + 1] == "localhost"
    children[0].poll.return_value = 9
    assert list(runtime.stream([])) == ["hi", "!"]
    runtime.close()
    runtime.close()
    assert list(runtime.stream([])) == ["hi", "!"]
    runtime.close()
    assert qwen.subprocess.Popen.call_count == 3
    children[0].terminate.assert_not_called()
    for child in children[1:]:
        child.terminate.assert_called_once()
        child.wait.assert_called_once()


def test_startup_timeout_stops_owned_child(assets, monkeypatch):
    child = qwen.subprocess.Popen.return_value
    child.poll.return_value = None
    monkeypatch.setattr(qwen.time, "monotonic", Mock(side_effect=[10, 110]))
    with pytest.raises(qwen.ChatError, match="could not start"):
        list(qwen.QwenRuntime().stream([]))
    child.terminate.assert_called_once()


def test_stream_error_conversion_without_replay(assets):
    def stream(messages):
        yield "partial"
        raise qwen.local_chat.LocalChatError("Disconnected")

    qwen.local_chat.ready.return_value = True
    qwen.local_chat.stream_reply.side_effect = stream
    reply = qwen.QwenRuntime().stream([])
    assert next(reply) == "partial"
    with pytest.raises(qwen.ChatError, match="Disconnected"):
        next(reply)
    qwen.local_chat.stream_reply.assert_called_once()
