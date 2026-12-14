"""Install the local MiniGPT server as a per-user macOS login service."""

import argparse
import errno
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import plistlib
import shutil
import socket
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.download_chat_model import verify
from scripts.setup_llama import VERSION

BINARY_DIR = Path(".tools/llama.cpp") / VERSION
LABEL = "local.minigpt.assistant"
DOMAIN = f"gui/{os.getuid()}"
SERVICE = f"{DOMAIN}/{LABEL}"
SUPPORT = Path.home() / "Library/Application Support/MiniGPT"
CURRENT = SUPPORT / "current"
AGENT = Path.home() / "Library/LaunchAgents" / f"{LABEL}.plist"
APP = Path.home() / "Applications/MiniGPT.app"
ADDRESS = "127.0.0.1"
PORT = 8501
URL = f"http://{ADDRESS}:{PORT}"
CHECKPOINT = Path("runs/alice/last.pt")
METADATA = (".python-version", "pyproject.toml", "uv.lock")


def launch_config():
    return {
        "Label": LABEL,
        "ProgramArguments": [str(CURRENT / ".venv/bin/python"), str(CURRENT / "scripts/serve.py")],
        "WorkingDirectory": str(CURRENT),
        "RunAtLoad": True,
        "KeepAlive": True,
        "ThrottleInterval": 10,
        "EnvironmentVariables": {
            "MINIGPT_DATA_DIR": str(SUPPORT / "data"),
            "PATH": "/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin",
            "PYTHONNOUSERSITE": "1",
        },
        "StandardOutPath": "/dev/null",
        "StandardErrorPath": "/dev/null",
    }


def healthy():
    conn = http.client.HTTPConnection(ADDRESS, PORT, timeout=4)
    try:
        conn.request("GET", "/api/health")
        response = conn.getresponse()
        if response.status != 200:
            return False
        info = json.load(response)
        return isinstance(info, dict) and info.get("name") == "MiniGPT" and info.get("version") == 2
    except (ValueError, OSError, http.client.HTTPException):
        return False
    finally:
        conn.close()


def registered():
    return subprocess.run(["/bin/launchctl", "print", SERVICE], capture_output=True).returncode == 0


def unload():
    if registered():
        subprocess.run(["/bin/launchctl", "bootout", SERVICE], check=True)


def bootstrap():
    """Allow launchd time to release the previous job after bootout."""
    command = ["/bin/launchctl", "bootstrap", DOMAIN, AGENT]
    delays = (0.5, 1, 2, 3)
    for attempt in range(len(delays) + 1):
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
            return
        except subprocess.CalledProcessError as exc:
            if exc.returncode != errno.EIO or attempt == len(delays):
                if exc.stderr:
                    print(exc.stderr.strip(), file=sys.stderr)
                raise
            time.sleep(delays[attempt])


def validate_ownership():
    # Leave unrelated items at similarly named locations alone.
    if APP.is_symlink() or (APP.exists() and not (APP / "Contents/Resources" / LABEL).is_file()):
        raise RuntimeError(f"An unrelated application already exists at {APP}.")
    if AGENT.exists() and plistlib.loads(AGENT.read_bytes()).get("ProgramArguments") != launch_config()["ProgramArguments"]:
        raise RuntimeError(f"An unrelated launch agent already exists at {AGENT}.")
    if CURRENT.exists() and not CURRENT.is_symlink():
        raise RuntimeError(f"Expected a release symlink at {CURRENT}.")


def make_shortcut():
    """Open chat in Safari without changing the user's default browser."""
    validate_ownership()
    source = f'''
    function run() {{
        const app = Application.currentApplication();
        app.includeStandardAdditions = true;
        try {{
            app.doShellScript("/bin/launchctl kickstart {SERVICE}");
        }} catch (err) {{}}
        for (let i = 0; i < 30; i++) {{
            try {{
                app.doShellScript("/usr/bin/curl --noproxy '*' -fsS --max-time 3 {URL}/api/health | /usr/bin/grep -q MiniGPT");
            }} catch (err) {{
                delay(0.5);
                continue;
            }}
            try {{
                app.doShellScript("/usr/bin/open -b com.apple.Safari {URL}/");
            }} catch (err) {{
                app.displayAlert("Safari could not open MiniGPT", {{
                    message: "Open Safari and go to {URL}/"
                }});
            }}
            return;
        }}
        app.displayAlert("MiniGPT could not start", {{
            message: "Check that MiniGPT can run in the background in System Settings, then open it again."
        }});
    }}
    '''
    APP.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=APP.parent) as staging:
        app = Path(staging) / APP.name
        subprocess.run(["/usr/bin/osacompile", "-l", "JavaScript", "-o", app, "-e", source], check=True)
        info = app / "Contents/Info.plist"
        metadata = plistlib.loads(info.read_bytes())
        metadata["CFBundleIdentifier"] = "local.minigpt.launcher"
        info.write_bytes(plistlib.dumps(metadata))
        (app / "Contents/Resources" / LABEL).touch()
        subprocess.run(["/usr/bin/codesign", "--force", "--sign", "-", app], check=True)
        subprocess.run(["/usr/bin/codesign", "--verify", "--strict", app], check=True)
        if not APP.exists():
            app.rename(APP)
            return
        # Keep the bundle directory so Finder aliases keep pointing to this app.
        previous = Path(staging) / "previous"
        contents = APP / "Contents"
        contents.rename(previous)
        try:
            (app / "Contents").rename(contents)
        except BaseException:
            previous.rename(contents)
            raise


def copy_project(source, release):
    for name in METADATA:
        shutil.copyfile(source / name, release / name)
    (release / "scripts").mkdir()
    for name in ("serve.py", "install_mac.py", "download_chat_model.py", "setup_llama.py"):
        shutil.copyfile(source / "scripts" / name, release / "scripts" / name)
    package = source / "minigpt"
    # Copy only source, data manifests and bundled web assets. Keep chat data separate.
    for path in package.rglob("*"):
        relative = path.relative_to(package)
        if path.is_symlink() or not path.is_file() or "__pycache__" in relative.parts:
            continue
        if relative.parts[0] != "web" and path.suffix not in {".py", ".json"}:
            continue
        target = release / "minigpt" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    checkpoint = source / CHECKPOINT
    if not checkpoint.is_file():
        checkpoint = CURRENT / CHECKPOINT
    if checkpoint.is_file():
        (release / CHECKPOINT).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(checkpoint, release / CHECKPOINT)


def stage_qwen(source, release):
    """Keep the optional native model and libraries independent of the checkout."""
    spec = json.loads((release / "minigpt/qwen_manifest.json").read_text())
    folder = SUPPORT / "models"
    model = folder / spec["filename"]
    original = source / "models" / spec["filename"]
    binaries = source / BINARY_DIR
    if not (binaries / "llama-server").is_file():
        binaries = CURRENT / BINARY_DIR
    if not (binaries / "llama-server").is_file() or not (model.is_file() or original.is_file()):
        return

    folder.mkdir(exist_ok=True)
    if model.is_file():
        verify(model, spec)
    else:
        # Prefer a copy-on-write clone on APFS. Verify before publishing to all releases.
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            candidate = Path(temp) / model.name
            if subprocess.run(["/bin/cp", "-c", original, candidate], capture_output=True).returncode:
                shutil.copyfile(original, candidate)
            verify(candidate, spec)
            candidate.replace(model)
    (release / "models").symlink_to(folder, target_is_directory=True)
    for link in binaries.rglob("*"):
        if link.is_symlink() and (link.readlink().is_absolute() or
                                  not link.resolve(strict=True).is_relative_to(binaries.resolve())):
            raise RuntimeError(f"Expected a self-contained llama.cpp bundle. Check {link}.")
    shutil.copytree(binaries, release / BINARY_DIR, symlinks=True)


def setup_runtime(release):
    uv = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
    pin = (release / ".python-version").read_text().strip()
    # An upgrade with a new lockfile prepares a separate environment first.
    key = hashlib.sha256(b"".join((release / name).read_bytes() for name in METADATA)).hexdigest()[:16]
    runtime = SUPPORT / "runtimes" / key
    env = dict(os.environ, UV_PYTHON_INSTALL_DIR=str(SUPPORT / "python"),
               UV_PROJECT_ENVIRONMENT=str(runtime), UV_LINK_MODE="clone")
    env.pop("VIRTUAL_ENV", None)
    subprocess.run([uv, "--system-certs", "python", "install", "--no-bin", pin],
                   cwd=release, env=env, check=True)
    subprocess.run([uv, "--system-certs", "sync", "--frozen", "--no-dev", "--managed-python",
                    "--python", pin], cwd=release, env=env, check=True)
    python = runtime / "bin/python"
    if not python.resolve().is_relative_to(SUPPORT.resolve()):
        raise RuntimeError("The installed interpreter must live inside MiniGPT's support folder.")
    (release / ".venv").symlink_to(runtime, target_is_directory=True)
    probe = """
from pathlib import Path
import psutil, torch
from minigpt.engine import load_checkpoint
compile(Path("scripts/serve.py").read_bytes(), "scripts/serve.py", "exec")
path = Path("runs/alice/last.pt")
if path.exists():
    model, _ = load_checkpoint(path, "cpu")
    with torch.inference_mode():
        logits = model(torch.tensor([[65]]))
        if logits.shape != (1, 1, 256) or not torch.isfinite(logits).all():
            raise RuntimeError("Unusable educational checkpoint")
"""
    subprocess.run([python, "-c", probe], cwd=release, check=True)


def switch_to(release):
    link = SUPPORT / ".next"
    link.unlink(missing_ok=True)
    link.symlink_to(release, target_is_directory=True)
    link.replace(CURRENT)


def activate(release):
    previous = CURRENT.resolve() if CURRENT.is_dir() else None
    old_config = AGENT.read_bytes() if AGENT.exists() else None
    was_active = registered()
    if not was_active:
        with socket.socket() as sock:
            if sock.connect_ex((ADDRESS, PORT)) == 0:
                raise RuntimeError(f"Another service is using {URL}. Stop it and run this installer again.")
    AGENT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=AGENT.parent, delete=False) as temp:
        plistlib.dump(launch_config(), temp)
    staged = Path(temp.name)
    try:
        # Both paths are replaced atomically only after all files have been verified.
        switch_to(release)
        staged.replace(AGENT)
        unload()
        subprocess.run(["/bin/launchctl", "enable", SERVICE], check=True)
        bootstrap()
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if healthy():
                return
            time.sleep(0.5)
        raise RuntimeError(f"The new service failed its health check at {URL}.")
    except BaseException:
        unload()
        if previous:
            switch_to(previous)
        else:
            CURRENT.unlink(missing_ok=True)
        if old_config is not None:
            AGENT.write_bytes(old_config)
            if was_active:
                bootstrap()
        else:
            AGENT.unlink(missing_ok=True)
        raise
    finally:
        staged.unlink(missing_ok=True)


def install():
    releases = SUPPORT / "releases"
    releases.mkdir(exist_ok=True)
    (SUPPORT / "data").mkdir(mode=0o700, exist_ok=True)
    release = Path(tempfile.mkdtemp(prefix="build-", dir=releases))
    try:
        copy_project(ROOT, release)
        stage_qwen(ROOT, release)
        setup_runtime(release)
        make_shortcut()
        activate(release)
    finally:
        if CURRENT.resolve() != release:
            shutil.rmtree(release)
    print(f"MiniGPT is ready at {URL}")
    print(f"Open {APP} to return to chat. Automatic restart is active while signed in.")


def uninstall():
    unload()
    AGENT.unlink(missing_ok=True)
    if APP.exists():
        shutil.rmtree(APP)
    print(f"Removed automatic startup and the app shortcut. Local files are kept in {SUPPORT}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["install", "status", "shortcut", "uninstall"], nargs="?", default="install")
    args = parser.parse_args()
    if sys.platform != "darwin":
        raise SystemExit("The login service uses macOS launchd.")
    if args.command == "status":
        if not registered() or not healthy():
            raise SystemExit("MiniGPT is stopped or starting.")
        print(f"MiniGPT is running at {URL}")
        return
    SUPPORT.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (SUPPORT / ".install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        validate_ownership()
        if args.command == "shortcut":
            make_shortcut()
            print(f"Updated {APP} to open {URL}/ in Safari.")
        elif args.command == "uninstall":
            uninstall()
        else:
            install()


if __name__ == "__main__":
    main()
