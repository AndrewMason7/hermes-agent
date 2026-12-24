"""Driver endpoints follow the remote device OS, not the agent host (#166200)."""
import json
import os
import shlex
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hermes_constants import get_hermes_home
from tools.computer_use import cua_backend_device as device


@pytest.mark.parametrize("os_name", ["windows", "linux"])
def test_device_driver_endpoint(monkeypatch, os_name):
    temp = "/c/Users/Test User/Temp" if os_name == "windows" else "/tmp"
    route = SimpleNamespace(descriptor={"os": os_name, "temp_dir": temp})
    monkeypatch.setattr(device, "env_route_for_task", lambda _: route)
    session = device.device_backend("test-device", "standard")._session
    endpoint = shlex.split(session._driver("status"))[-1]
    if os_name == "windows":
        assert endpoint.startswith("//./pipe/hcua-")
    else:
        assert endpoint.startswith(temp + "/hcua-") and endpoint.endswith(".sock")
    assert shlex.split(session._heartbeat)[0].startswith(temp + "/hcua-")


def test_capture_in_device_temp_directory():
    env = Mock()
    temp = "/c/Users/Test User/Temp"
    session = device._DeviceCuaSession(lambda: env, temp, "standard", windows=True)

    files = []

    def run(script, **kwargs):
        assert kwargs["cwd"] == temp
        if "get_window_state" not in script:
            return {}
        args = shlex.split(script)
        shot = json.loads(args[args.index("get_window_state") + 1])["screenshot_out_file"]
        assert "/" not in shot  # the native driver cannot resolve Git Bash's /c/ paths inside JSON
        files.append(shot)
        return {"output": json.dumps({"screenshot_file_path": "\\\\?\\C:\\Temp\\" + shot})}

    env.execute.side_effect = run
    env.fetch_file.side_effect = lambda remote, local, **kw: local.write_bytes(b"png")
    assert session._call_tool_via_cli("get_window_state", {}, 10)["images"]
    filename, = files
    assert env.fetch_file.call_args.args[0] == f"{temp}/{filename}"


def _sockets(script):
    args = shlex.split(script.replace(";", " ; "))
    return [args[i + 1] for i, arg in enumerate(args) if arg == "--socket"]


def test_windows_capture_and_click_share_one_pipe():
    env = Mock()
    session = device._DeviceCuaSession(lambda: env, "/c/Users/Test User/Temp", "standard", windows=True)
    scripts = []

    def run(script, **kwargs):
        scripts.append(script)
        if "get_window_state" in script:
            return {"output": json.dumps({"windows": []})}
        return {"returncode": 0, "output": json.dumps({"ok": True})}

    env.execute.side_effect = run
    env.fetch_file.side_effect = lambda remote, local, **kw: local.write_bytes(b"png")
    session.start()
    session.call_tool("get_window_state", {"pid": 1, "window_id": 2})
    session.call_tool("click", {"pid": 1, "x": 3, "y": 4})
    expected_pipe = session._socket
    assert expected_pipe.startswith("//./pipe/hcua-")
    capture = [s for s in scripts if "get_window_state" in s]
    click = [s for s in scripts if " click " in s]
    assert capture and click
    for script in capture + click:
        assert _sockets(script) == [expected_pipe]


def test_backend_defaults_to_a_unix_socket():
    session = device.DeviceCuaBackend(Mock, "/tmp")._session
    assert shlex.split(session._driver("status"))[-1].endswith(".sock")


@pytest.mark.parametrize("os_name,cfg_val,expect_flag,expect_wayland_guard", [
    ("macos", None, True, False),
    ("windows", None, False, False),
    ("linux", None, True, True),
    ("macos", False, False, False),
    ("windows", True, True, False),
])
def test_device_serve_no_overlay_policy_follows_device_os_and_config(
    monkeypatch, os_name, cfg_val, expect_flag, expect_wayland_guard
):
    cfg_path = get_hermes_home() / "config.yaml"
    if cfg_val is None:
        cfg_path.write_text("{}\n", encoding="utf-8")
    else:
        cfg_path.write_text(f"computer_use:\n  no_overlay: {'true' if cfg_val else 'false'}\n", encoding="utf-8")
    temp = "/c/Users/Test User/Temp" if os_name == "windows" else "/tmp"
    route = SimpleNamespace(descriptor={"os": os_name, "temp_dir": temp})
    monkeypatch.setattr(device, "env_route_for_task", lambda _: route)
    session = device.device_backend("test-device", "standard")._session
    script = session._watched_serve()
    if expect_flag:
        assert "--no-overlay" in script
        assert "serve --help" in script
    else:
        assert "--no-overlay" not in script
    if expect_wayland_guard:
        assert "WAYLAND_DISPLAY" in script
    else:
        assert "WAYLAND_DISPLAY" not in script


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("policy,supports_flag,extra_env,expect_no_overlay", [
    ("on", True, {}, True),
    ("on", False, {}, False),
    ("on", True, {"WAYLAND_DISPLAY": "wayland-0"}, True),
    ("off", True, {}, False),
    ("non_wayland", True, {}, True),
    ("non_wayland", True, {"WAYLAND_DISPLAY": "wayland-0"}, False),
    ("non_wayland", True, {"XDG_SESSION_TYPE": "wayland"}, False),
    ("non_wayland", False, {}, False),
])
def test_watched_serve_overlay_probe_executes_cleanly(tmp_path, policy, supports_flag, extra_env, expect_no_overlay):
    """Execute the generated shell prefix against a stub cua-driver so flag probing, explicit overrides,
    and Wayland gating are verified end-to-end rather than by substring matching alone."""
    args_log = tmp_path / "serve-args.txt"
    stub = tmp_path / "cua-driver"
    help_line = "  --no-overlay  Disable cursor overlay" if supports_flag else "  --socket <path>"
    stub.write_text(
        f"#!/bin/sh\n"
        f"if [ \"$1\" = serve ] && [ \"$2\" = --help ]; then printf '%s\\n' '{help_line}'; exit 0; fi\n"
        f"if [ \"$1\" = serve ]; then printf '%s\\n' \"$@\" > {shlex.quote(str(args_log))}; exit 0; fi\n"
        f"exit 0\n",
        encoding="utf-8",
    )
    stub.chmod(0o755)
    session = device._DeviceCuaSession(lambda: Mock(), str(tmp_path), "standard", no_overlay=policy)
    # Run the serve command line generated by _watched_serve (up to ` & d=$!`) under real /bin/sh.
    launch_cmd = session._watched_serve().split(" & d=$!", 1)[0]
    env = {
        "PATH": f"{tmp_path}:{os.environ.get('PATH', '/usr/bin:/bin')}",
        **extra_env,
    }
    res = subprocess.run(
        ["/bin/sh", "-c", launch_cmd],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert res.returncode == 0, res.stderr
    recorded = args_log.read_text(encoding="utf-8-sig").splitlines()
    assert "" not in recorded
    assert recorded[0] == "serve"
    assert "--permission-mode" in recorded
    assert "--socket" in recorded
    assert ("--no-overlay" in recorded) is expect_no_overlay
