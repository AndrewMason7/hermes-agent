"""Regression tests for code-execution & kernel audit fixes."""

from __future__ import annotations

import io
import json
import os
import shlex
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import tools.code_kernel as ck
import tools.code_kernel_remote as ckr
import tools.code_execution_tool as cet
from tools.code_execution_rpc import RpcLog


def test_serve_rpc_connection_enforces_max_request_bytes(monkeypatch):
    monkeypatch.setattr(ck, "MAX_RPC_REQUEST_BYTES", 128)
    s_srv, s_cli = socket.socketpair()
    kernel = ck.SessionKernel(("owner", "home", "strict", sys.executable, ()))
    kernel.rpc_token = "tok"
    t = threading.Thread(
        target=ck._serve_rpc_connection,
        args=(kernel, s_srv, 5, frozenset(["read_file"])),
        daemon=True,
    )
    t.start()
    try:
        # Unterminated oversized payload must be rejected immediately without unbounded buffering.
        s_cli.sendall(b"x" * 256)
        s_cli.settimeout(5)
        resp = s_cli.recv(4096).decode("utf-8")
        data = json.loads(resp.strip())
        assert "too large" in data["error"].lower()
    finally:
        s_cli.close()
        t.join(timeout=5)
        s_srv.close()


def test_dispatch_rpc_line_catches_recursion_and_value_error(monkeypatch):
    kernel = ck.SessionKernel(("owner", "home", "strict", sys.executable, ()))
    kernel.rpc_token = "tok"

    huge_int = b'{"x": ' + (b"9" * 5000) + b"}"
    resp_int = json.loads(ck._dispatch_rpc_line(kernel, huge_int, 5, frozenset(["read_file"])))
    assert "Invalid RPC request" in resp_int["error"]

    real_loads = json.loads

    def _boom(_s):
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(ck.json, "loads", _boom)
    raw_deep = ck._dispatch_rpc_line(kernel, b"{}", 5, frozenset(["read_file"]))
    resp_deep = real_loads(raw_deep)
    assert "Invalid RPC request" in resp_deep["error"]


def test_serve_rpc_connection_escapes_lone_surrogates(monkeypatch):
    s_srv, s_cli = socket.socketpair()
    kernel = ck.SessionKernel(("owner", "home", "strict", sys.executable, ()))
    kernel.rpc_token = "tok"
    monkeypatch.setattr(ck, "_dispatch_rpc_line", lambda *a, **kw: '{"ok": "\udce9"}')
    t = threading.Thread(
        target=ck._serve_rpc_connection,
        args=(kernel, s_srv, 5, frozenset(["read_file"])),
        daemon=True,
    )
    t.start()
    try:
        s_cli.sendall(b'{"tool":"read_file","args":{},"token":"tok"}\n')
        s_cli.settimeout(5)
        raw = s_cli.recv(4096).decode("utf-8")
        assert "\\udce9" in raw
        assert "\ufffd" not in raw
    finally:
        s_cli.close()
        t.join(timeout=5)
        s_srv.close()


def test_shutdown_kernels_for_owner_isolated_by_profile_home_key(monkeypatch):
    reg = ck.KernelRegistry(lambda k: k.teardown())
    k_a = MagicMock()
    k_b = MagicMock()
    key_a = ("sess-1", "/profiles/a", "strict", sys.executable, ())
    key_b = ("sess-1", "/profiles/b", "strict", sys.executable, ())
    reg.kernels[key_a] = k_a
    reg.kernels[key_b] = k_b

    monkeypatch.setattr(ck, "_REGISTRY", reg)
    monkeypatch.setattr(ck, "get_hermes_home_override", lambda: "/profiles/a")
    monkeypatch.setattr(ck, "hermes_home_key", lambda: "/profiles/a")
    ck.shutdown_kernels_for_owner("sess-1")

    assert key_a not in reg.kernels
    assert key_b in reg.kernels
    k_a.teardown.assert_called_once()
    k_b.teardown.assert_not_called()


def test_shutdown_remote_kernels_for_owner_isolated_by_profile_home_key(monkeypatch):
    reg = ck.KernelRegistry(lambda k: k.kill())
    k_a = MagicMock()
    k_b = MagicMock()
    key_a = ("sess-1", "/profiles/a", "remote", "ssh", "t1", ())
    key_b = ("sess-1", "/profiles/b", "remote", "ssh", "t1", ())
    reg.kernels[key_a] = k_a
    reg.kernels[key_b] = k_b

    monkeypatch.setattr(ckr, "_REGISTRY", reg)
    monkeypatch.setattr(ckr, "get_hermes_home_override", lambda: "/profiles/a")
    monkeypatch.setattr(ckr, "hermes_home_key", lambda: "/profiles/a")
    ckr.shutdown_remote_kernels_for_owner("sess-1")

    assert key_a not in reg.kernels
    assert key_b in reg.kernels
    k_a.kill.assert_called_once()
    k_b.kill.assert_not_called()


def test_cell_result_reads_in_flight_from_authority_log():
    key = ("owner", "home", "strict", sys.executable, ())
    kernel = ck.SessionKernel(key)
    kernel.tool_call_log = RpcLog()
    kernel.tool_call_log.in_flight = None

    authority = ck.CellAuthority("t1")
    authority.tool_call_log.in_flight = "terminal"

    result = ck._cell_result(
        kernel, key, "timeout", {},
        timeout=10, sandbox_tools=frozenset(["terminal"]),
        reused=True, state_reset=False, exec_start=time.monotonic(),
        authority=authority,
    )
    assert result["tool_in_flight"] == "terminal"


def test_cell_result_skips_redundant_head_spill_when_cell_spill_succeeds(tmp_path, monkeypatch):
    key = ("owner", "home", "strict", sys.executable, ())
    kernel = ck.SessionKernel(key)
    kernel.tmpdir = str(tmp_path)
    spill_file = tmp_path / "cell_000001_stdout.txt"
    spill_file.write_text("A" * 120_000, encoding="utf-8")

    spill_calls: list[str] = []
    real_spill = cet._spill_full_stdout

    def counting_spill(text, env=None, *, already_sanitized=False):
        spill_calls.append(f"len={len(text)}")
        return real_spill(text, env, already_sanitized=already_sanitized)

    monkeypatch.setattr(cet, "_spill_full_stdout", counting_spill)
    payload = {
        "status": "ok",
        "stdout": "A" * 80_000,
        "stderr": "",
        "stdout_clipped": True,
        "stdout_spill_path": str(spill_file),
        "execution_count": 1,
    }
    result = ck._cell_result(
        kernel, key, "success", payload,
        timeout=10, sandbox_tools=frozenset(),
        reused=True, state_reset=False, exec_start=time.monotonic(),
    )
    # Only _sanitize_cell_spill should have called _spill_full_stdout (not _truncate_stdout_text).
    assert len(spill_calls) == 1
    assert result.get("stdout_spill_path")


def test_stdout_reader_handles_large_multichunk_frame():
    key = ("owner", "home", "strict", sys.executable, ())
    kernel = ck.SessionKernel(key)
    kernel.sentinel = "@@TEST-SENTINEL@@"
    payload = {"status": "ok", "id": "abc", "stdout": "Z" * 150_000, "execution_count": 1}
    body = json.dumps(payload).encode("utf-8")
    stream_data = b"raw-prefix" + (f"\n{kernel.sentinel} {len(body)}\n").encode("utf-8") + body

    class _ChunkedStream:
        def __init__(self, data: bytes):
            self._buf = io.BytesIO(data)

        def read1(self, n: int) -> bytes:
            return self._buf.read(min(n, 4096))

        read = read1

    kernel.proc = MagicMock()
    kernel.proc.stdout = _ChunkedStream(stream_data)
    ck._stdout_reader(kernel)

    got = kernel.response_q.get_nowait()
    assert got["id"] == "abc"
    assert len(got["stdout"]) == 150_000
    assert kernel.raw.drain() == "raw-prefix"


def test_remote_runner_calls_setsid_and_spawn_uses_absolute_runner_path():
    assert "os.setsid()" in ckr.REMOTE_KERNEL_RUNNER_SOURCE
    cmd, _b64 = ckr._build_remote_spawn_cmd("/tmp/kdir_abc", "print(1)", "x=1", "tok")
    assert "/tmp/kdir_abc/kernel_runner.py" in cmd


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX ps/kill guard")
def test_remote_kill_ps_guard_rejects_other_kernel_dir(tmp_path):
    """On hosts without /proc (macOS), a runner launched with an absolute path belonging to
    another kernel_dir must NOT be killed even if its PID matches."""
    other_dir = tmp_path / "other_kdir"
    other_dir.mkdir()
    runner = other_dir / "kernel_runner.py"
    runner.write_text("import time; time.sleep(30)\n", encoding="utf-8")
    proc = subprocess.Popen([sys.executable, str(runner)])
    try:
        target_dir = tmp_path / "target_kdir"
        target_dir.mkdir()

        class _ShellEnv:
            def execute(self, cmd, cwd="/", timeout=15):
                r = subprocess.run(["bash", "-c", cmd], cwd=cwd, capture_output=True, text=True, timeout=timeout)
                return {"returncode": r.returncode, "output": r.stdout + r.stderr}

        rk = ckr.RemoteKernel(
            env=_ShellEnv(), env_type="ssh", kernel_dir=str(target_dir),
            pid=str(proc.pid), rpc_token="tok", owner="o1",
        )
        rk.kill()
        # Other session's runner must survive; target_dir is cleaned up.
        assert proc.poll() is None
        assert not target_dir.exists()
    finally:
        proc.terminate()
        proc.wait(timeout=5)
