"""Check the installer entirely in temporary folders without starting services."""

import hashlib
import json
from pathlib import Path
import plistlib
import subprocess
from types import SimpleNamespace

import pytest

from scripts import install_mac as mac


@pytest.fixture
def layout(tmp_path, monkeypatch):
    base = tmp_path / "Application Support/MiniGPT"
    base.mkdir(parents=True)
    monkeypatch.setattr(mac, "SUPPORT", base)
    monkeypatch.setattr(mac, "CURRENT", base / "current")
    monkeypatch.setattr(mac, "APP", tmp_path / "Applications/MiniGPT.app")
    monkeypatch.setattr(mac, "AGENT", tmp_path / "LaunchAgents/test.plist")
    return base


def test_stage_only_runtime_and_checkpoint(layout, tmp_path):
    source = tmp_path / "Downloads"
    files = [*mac.METADATA, "minigpt/__init__.py", "minigpt/web/style.css",
             "minigpt/web/icons/logo.png", "scripts/serve.py", "scripts/install_mac.py",
             "scripts/download_chat_model.py", "scripts/setup_llama.py"]
    for name in [*files, "runs/chat.log", "data/user.txt", "minigpt/__pycache__/a.pyc",
                 "minigpt/private.log", "models/model.gguf", str(mac.CHECKPOINT)]:
        file = source / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(name)
    release = layout / "release"
    release.mkdir()
    mac.copy_project(source, release)
    assert {str(p.relative_to(release)) for p in release.rglob("*") if p.is_file()} == {
        *files, str(mac.CHECKPOINT),
    }
    mac.switch_to(release)
    (source / mac.CHECKPOINT).unlink()
    new = layout / "new"
    new.mkdir()
    mac.copy_project(source, new)
    assert (new / mac.CHECKPOINT).read_text() == str(mac.CHECKPOINT)


def test_login_job_only_depends_on_installed_release(layout):
    job = mac.launch_config()
    assert job["KeepAlive"] and job["RunAtLoad"]
    assert job["ThrottleInterval"] >= 5
    assert Path(job["WorkingDirectory"]) == mac.CURRENT
    assert all(Path(p).is_relative_to(mac.CURRENT) for p in job["ProgramArguments"])
    assert str(mac.ROOT) not in str(job)
    assert job["StandardErrorPath"] == job["StandardOutPath"] == "/dev/null"


def test_runtime_is_managed_and_frozen(layout, monkeypatch):
    release = layout / "release"
    release.mkdir()
    for item in mac.METADATA:
        (release / item).write_text("3.12.14\n")
    commands = []

    def fake_command(args, **kwargs):
        commands.append(args)
        if "sync" in args:
            env = kwargs["env"]
            assert Path(env["UV_PYTHON_INSTALL_DIR"]) == layout / "python"
            runtime = Path(env["UV_PROJECT_ENVIRONMENT"])
            assert runtime.is_relative_to(layout)
            (runtime / "bin").mkdir(parents=True)
            (runtime / "bin/python").touch()
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(mac.subprocess, "run", fake_command)
    mac.setup_runtime(release)
    assert set(commands[0]) >= {"install", "3.12.14", "--no-bin"}
    assert set(commands[1]) >= {"sync", "--frozen", "--no-dev", "--managed-python"}
    assert (release / ".venv/bin/python").resolve() == commands[2][0]


def test_bootstrap_retries_until_launchd_releases_old_job(layout, monkeypatch):
    calls = []
    pauses = []

    def launch(cmd, **kwargs):
        calls.append(cmd)
        if len(calls) < 3:
            raise subprocess.CalledProcessError(5, cmd)

    monkeypatch.setattr(mac.time, "sleep", pauses.append)
    monkeypatch.setattr(mac.subprocess, "run", launch)
    mac.bootstrap()
    assert calls == [["/bin/launchctl", "bootstrap", mac.DOMAIN, mac.AGENT]] * 3
    assert pauses == [0.5, 1]


def test_bootstrap_gives_up_on_persistent_error(layout, monkeypatch, capsys):
    pauses = []

    def fail(cmd, **kwargs):
        raise subprocess.CalledProcessError(5, cmd, stderr="Launch failure")

    monkeypatch.setattr(mac.time, "sleep", pauses.append)
    monkeypatch.setattr(mac.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        mac.bootstrap()
    assert pauses == [0.5, 1, 2, 3]
    assert "Launch failure" in capsys.readouterr().err


def test_failed_upgrade_restores_previous_agent_and_release(layout, monkeypatch):
    old = layout / "old"
    new = layout / "new"
    old.mkdir()
    new.mkdir()
    mac.switch_to(old)
    mac.AGENT.parent.mkdir()
    original = plistlib.dumps({**mac.launch_config(), "ThrottleInterval": 11})
    mac.AGENT.write_bytes(original)
    monkeypatch.setattr(mac, "registered", lambda: True)
    attempts = []

    def mock_launchctl(cmd, **kwargs):
        if cmd[1] == "bootstrap":
            attempts.append(mac.CURRENT.resolve())
            if len(attempts) == 1:
                raise subprocess.CalledProcessError(78, cmd)

    monkeypatch.setattr(mac.subprocess, "run", mock_launchctl)
    with pytest.raises(subprocess.CalledProcessError):
        mac.activate(new)
    assert attempts == [new, old]
    assert mac.AGENT.read_bytes() == original
    assert mac.CURRENT.resolve() == old


def test_shortcut_ownership_and_uninstall_preserve_data(layout, monkeypatch):
    resource = mac.APP / "Contents/Resources"
    resource.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="unrelated application"):
        mac.validate_ownership()
    (resource / mac.LABEL).touch()
    mac.AGENT.parent.mkdir()
    mac.AGENT.write_bytes(plistlib.dumps(mac.launch_config()))
    data = layout / "data"
    data.mkdir()
    (data / "chat.json").write_text("private")
    mac.validate_ownership()
    actions = []
    monkeypatch.setattr(mac, "unload", lambda: actions.append("bootout"))
    mac.uninstall()
    assert actions == ["bootout"]
    assert not mac.APP.exists() and not mac.AGENT.exists()
    assert (data / "chat.json").read_text() == "private"


def test_offline_model_is_verified_and_its_libraries_survive_checkout_removal(layout, tmp_path):
    source = tmp_path / "checkout"
    release = layout / "release"
    (release / "minigpt").mkdir(parents=True)
    fixture = b"example weights"
    manifest = {"filename": "fixture.gguf", "size_bytes": len(fixture), "sha256": hashlib.sha256(fixture).hexdigest()}
    (release / "minigpt/qwen_manifest.json").write_text(json.dumps(manifest))
    mac.stage_qwen(source, release)
    assert not (release / "models").exists()
    (source / "models").mkdir(parents=True)
    source_model = source / "models" / manifest["filename"]
    source_model.write_bytes(b"corrupt weights")
    binaries = source / mac.BINARY_DIR
    binaries.mkdir(parents=True)
    (binaries / "llama-server").touch()
    (binaries / "test.1.dylib").write_bytes(b"library")
    (binaries / "test.dylib").symlink_to("test.1.dylib")
    with pytest.raises(ValueError, match="SHA-256"):
        mac.stage_qwen(source, release)
    assert not (layout / "models/fixture.gguf").exists()
    source_model.write_bytes(fixture)
    mac.stage_qwen(source, release)
    source.rename(tmp_path / "moved-checkout")
    assert (release / "models/fixture.gguf").read_bytes() == fixture
    lib = release / mac.BINARY_DIR / "test.dylib"
    assert lib.is_symlink() and lib.read_bytes() == b"library"


@pytest.mark.skipif(mac.sys.platform != "darwin", reason="Requires macOS automation tools")
def test_shortcut_compiles_and_verifies_without_launching(layout):
    mac.make_shortcut()
    mac.validate_ownership()
    subprocess.run(["/usr/bin/codesign", "--verify", mac.APP], check=True)


@pytest.fixture
def legacy_shortcut(layout):
    if mac.sys.platform != "darwin":
        pytest.skip("Requires macOS automation tools")
    mac.APP.parent.mkdir()
    old_source = """
    const application = Application.currentApplication();
    application.includeStandardAdditions = true;
    application.doShellScript("/usr/bin/open http://127.0.0.1:8501");
    """
    subprocess.run(["/usr/bin/osacompile", "-l", "JavaScript", "-o", mac.APP, "-e", old_source],
                   check=True)
    (mac.APP / "Contents/Resources" / mac.LABEL).touch()
    subprocess.run(["/usr/bin/codesign", "--force", "--sign", "-", mac.APP], check=True)
    return mac.APP.stat().st_ino


def test_upgrade_preserves_alias_and_opens_only_safari(legacy_shortcut):
    mac.make_shortcut()
    assert mac.APP.stat().st_ino == legacy_shortcut
    mac.validate_ownership()
    info = plistlib.loads((mac.APP / "Contents/Info.plist").read_bytes())
    assert info["CFBundleIdentifier"] == "local.minigpt.launcher"
    script = mac.APP / "Contents/Resources/Scripts/main.scpt"
    source = subprocess.check_output(["/usr/bin/osadecompile", script], text=True)
    assert "/usr/bin/open -b com.apple.Safari http://127.0.0.1:8501/" in source
    assert source.count("/usr/bin/open ") == 1
    assert "openLocation(" not in source
    subprocess.run(["/usr/bin/codesign", "--verify", mac.APP], check=True)


def test_failed_signing_preserves_legacy_shortcut(legacy_shortcut, monkeypatch):
    def bundle_files():
        return {p.relative_to(mac.APP): p.read_bytes() for p in mac.APP.rglob("*") if p.is_file()}

    original = bundle_files()
    run = subprocess.run

    def fail_signing(cmd, **kwargs):
        if Path(cmd[0]).name == "codesign" and "--sign" in cmd:
            raise subprocess.CalledProcessError(1, cmd)
        return run(cmd, **kwargs)

    monkeypatch.setattr(mac.subprocess, "run", fail_signing)
    with pytest.raises(subprocess.CalledProcessError):
        mac.make_shortcut()
    assert mac.APP.stat().st_ino == legacy_shortcut
    assert bundle_files() == original
    run(["/usr/bin/codesign", "--verify", mac.APP], check=True)
