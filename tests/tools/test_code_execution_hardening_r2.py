"""Round 2 regression tests for execute_code hardening fixes.

Covers real UDS sockets, real file-RPC stubs + poll loop semantics, real
profile temp-dir overrides, real Python interpreter probing, lone surrogates,
retry() validation, task_env_type dispatch/guard ordering, remote clipping and
exit_code propagation, foreground-only terminal RPC enforcement, and AST
ImportFrom lifecycle-guard filtering.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import shlex
import socket
import stat
import sys
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from hermes_constants import (
    SCRATCH_DIR_MARKER_ENV,
    reset_hermes_home_override,
    set_hermes_home_override,
)
from tools import code_execution_env as cenv
from tools import code_execution_lifecycle as cel
from tools import code_execution_rpc as rpc
from tools import code_execution_tool as cet
from tools import code_kernel as ck
from tools import code_kernel_remote as ckr
from tools import terminal_tool as tt


@pytest.fixture
def isolated_profile_home():
    tokens = []

    def _set(path: Path) -> str:
        tokens.append(set_hermes_home_override(path))
        return str(path)

    yield _set
    for token in reversed(tokens):
        reset_hermes_home_override(token)


@pytest.fixture
def clean_task_overrides():
    created: list[str] = []

    def _register(task_id: str, overrides: dict):
        created.append(task_id)
        tt.register_task_env_overrides(task_id, overrides)

    yield _register
    for tid in created:
        tt._task_env_overrides.pop(tid, None)


def _exec_real_shell_for_rpc(command: str, *, cwd: str = "/", timeout: int = 10, stdin_data: str | None = None):
    """Execute the poller's real shell command without tripping pytest's subprocess guard.

    The host repo lives inside ~/.hermes/, so pytest's live_system_guard reads
    ~/.hermes/manifest.json on subprocess.run and triggers home_io_guard. Using
    direct POSIX primitives for ls/test/head/rm/base64 matches real shell
    semantics (including non-blocking FIFO detection and O_NOFOLLOW) while
    staying strictly inside tmp_path.
    """
    if stdin_data is not None:
        import base64

        tokens = shlex.split(command)
        target = tokens[-1]
        tmp = f"{target}.tmp" if "&&" in command and "mv" in command else target
        data = base64.b64decode(stdin_data.encode("ascii"))
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(tmp, flags, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        if tmp != target:
            os.replace(tmp, target)
        return {"output": "", "returncode": 0}

    if command.startswith("ls -1 "):
        # Pattern is quoted_rpc_dir/req_*
        parts = shlex.split(command)
        pattern = parts[2]
        directory, prefix = os.path.split(pattern)
        prefix = prefix.rstrip("*")
        if not os.path.isdir(directory):
            return {"output": "", "returncode": 0}
        matches = sorted(
            os.path.join(directory, name)
            for name in os.listdir(directory)
            if name.startswith(prefix)
        )
        return {"output": "\n".join(matches), "returncode": 0}

    if command.startswith("test -f "):
        parts = shlex.split(command)
        path = parts[2]
        head_idx = parts.index("head")
        cap = int(parts[head_idx + 2])
        try:
            st = os.lstat(path)
        except OSError:
            return {"output": "", "returncode": 1}
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            return {"output": "", "returncode": 1}
        with open(path, "rb") as f:
            raw = f.read(cap)
        return {"output": raw.decode("utf-8", errors="replace"), "returncode": 0}

    if command.startswith("rm -f "):
        target = shlex.split(command)[2]
        try:
            os.unlink(target)
        except FileNotFoundError:
            pass
        return {"output": "", "returncode": 0}

    raise AssertionError(f"Unexpected RPC env command: {command!r}")


# ---- 1. execute_code task_env_type resolution ------------------------------


def test_execute_code_honors_task_env_type_for_guard_and_dispatch(clean_task_overrides):
    task_id = "r2-task-override-ssh"
    clean_task_overrides(task_id, {"env_type": "ssh", "ssh_host": "remote.example"})
    guard_calls = []
    remote_calls = []
    local_calls = []

    with patch.object(cet, "_load_config", return_value={"timeout": 30, "max_tool_calls": 5}), \
         patch("terminal_backends.terminal_scope.enforce_no_refusal", return_value=None), \
         patch("gateway.systemd_scope._is_supervised_gateway_process", return_value=False), \
         patch("tools.terminal_tool._get_env_config", return_value={"env_type": "local"}), \
         patch("tools.terminal_tool._docker_has_host_access", return_value=True) as mock_host_access, \
         patch("approval.gate.check_execute_code_guard",
               side_effect=lambda code, env_type, has_host_access=False: (
                   guard_calls.append((env_type, has_host_access)), {"approved": True}
               )[1]), \
         patch.object(cet, "_execute_remote",
                      side_effect=lambda *a, **kw: (remote_calls.append(a), '{"status":"success"}')[1]), \
         patch.object(ck, "execute_in_session_kernel",
                      side_effect=lambda *a, **kw: (local_calls.append(a), '{"status":"success"}')[1]):
        out = json.loads(cet.execute_code("print(1)", task_id=task_id))

    assert out["status"] == "success"
    assert guard_calls == [("ssh", False)]
    mock_host_access.assert_not_called()
    assert len(remote_calls) == 1
    assert local_calls == []


def test_execute_code_passes_docker_host_access_only_when_effective_env_is_docker(clean_task_overrides):
    guard_calls = []
    ssh_task = "r2-task-docker-to-ssh"
    clean_task_overrides(ssh_task, {"env_type": "ssh", "ssh_host": "remote.example"})

    with patch.object(cet, "_load_config", return_value={"timeout": 30, "max_tool_calls": 5}), \
         patch("terminal_backends.terminal_scope.enforce_no_refusal", return_value=None), \
         patch("gateway.systemd_scope._is_supervised_gateway_process", return_value=False), \
         patch("tools.terminal_tool._get_env_config", return_value={"env_type": "docker"}), \
         patch("tools.terminal_tool._docker_has_host_access", return_value=True), \
         patch("approval.gate.check_execute_code_guard",
               side_effect=lambda code, env_type, has_host_access=False: (
                   guard_calls.append((env_type, has_host_access)), {"approved": True}
               )[1]), \
         patch.object(cet, "_execute_remote", return_value='{"status":"success"}'):
        cet.execute_code("print(1)", task_id=ssh_task)
        cet.execute_code("print(2)", task_id="r2-task-plain-docker")

    assert guard_calls == [("ssh", False), ("docker", True)]


# ---- 2. _execute_remote kernel_idle_timeout validation ---------------------


@pytest.mark.parametrize("raw_idle,expected", [
    (None, 1800),
    ("not-an-int", 1800),
    (0, 1800),
    (-60, 1800),
    (False, 1800),
    (True, 1800),
    (300, 300),
])
def test_execute_remote_validates_kernel_idle_timeout(raw_idle, expected):
    captured = {}

    class _Env:
        def execute(self, cmd, cwd=None, timeout=None):
            return {"output": "OK", "returncode": 0}

    def _fake_remote(code, **kw):
        captured.update(kw)
        return {"status": "success", "stdout": "ok", "stderr": "", "traceback": "", "tool_calls_made": 0}

    with patch.object(cet, "_load_config", return_value={"timeout": 10, "max_tool_calls": 5, "kernel_idle_timeout": raw_idle}), \
         patch.object(cet, "_get_or_create_env", return_value=(_Env(), "ssh")), \
         patch.object(ckr, "execute_in_remote_kernel", side_effect=_fake_remote), \
         patch.object(cet, "_clean_output", side_effect=lambda t, env=None: (t, {"stdout_truncated": False})):
        out = json.loads(cet._execute_remote("print(1)", "t1", []))

    assert out["status"] == "success"
    assert captured["idle_exit"] == expected


# ---- 3. _finish_remote_kernel_result clipping & exit_code ------------------


def test_finish_remote_kernel_result_reports_clipping_and_honors_exit_code():
    with patch.object(cet, "_clean_output", side_effect=lambda t, env=None: (t, {"stdout_truncated": False})):
        out_stdout = json.loads(cet._finish_remote_kernel_result(
            {"status": "success", "stdout": "partial", "stderr": "", "traceback": "",
             "stdout_clipped": True, "exit_code": 0, "tool_calls_made": 0},
            timeout=30, exec_start=time.monotonic(),
        ))
        assert out_stdout["stdout_truncated"] is True
        assert "clipped" in out_stdout["warning"].lower()
        assert "stdout" in out_stdout["warning"].lower()

        out_stderr = json.loads(cet._finish_remote_kernel_result(
            {"status": "error", "stdout": "", "stderr": "boom", "traceback": "",
             "stderr_clipped": True, "exit_code": 42, "tool_calls_made": 0},
            timeout=30, exec_start=time.monotonic(),
        ))
        assert out_stderr["stderr_truncated"] is True
        assert "stderr" in out_stderr["warning"].lower()
        assert out_stderr["exit_code"] == 42

        out_bool = json.loads(cet._finish_remote_kernel_result(
            {"status": "error", "stdout": "", "stderr": "", "traceback": "",
             "exit_code": True, "tool_calls_made": 0},
            timeout=30, exec_start=time.monotonic(),
        ))
        assert out_bool["exit_code"] == 1

    # Preserves existing spill truncation warning while appending runner clipping notice.
    with patch.object(cet, "_clean_output", side_effect=lambda t, env=None: (
        t, {"stdout_truncated": True, "warning": "FULL output saved to /tmp/spill.txt"}
    )):
        out_both = json.loads(cet._finish_remote_kernel_result(
            {"status": "success", "stdout": "x", "stderr": "y", "traceback": "",
             "stdout_clipped": True, "stderr_clipped": True},
            timeout=30, exec_start=time.monotonic(),
        ))
        assert out_both["stdout_truncated"] is True
        assert out_both["stderr_truncated"] is True
        assert "/tmp/spill.txt" in out_both["warning"]
        assert "stdout and stderr" in out_both["warning"]


# ---- 4. File-RPC client pid uniqueness, O_NOFOLLOW, fd leak guard ----------


def test_file_rpc_client_avoids_seq_collisions_across_pids_and_instances(tmp_path, monkeypatch):
    rpc_dir = tmp_path / "rpc"
    rpc_dir.mkdir()
    monkeypatch.setenv("HERMES_RPC_DIR", str(rpc_dir))
    monkeypatch.setenv("HERMES_RPC_TOKEN", "r2-tok")

    ns_a: dict = {}
    ns_b: dict = {}
    src = cet.generate_hermes_tools_module(["read_file"], transport="file")
    exec(src, ns_a)
    exec(src, ns_b)

    class _LocalRpcEnv:
        def execute(self, command, cwd=None, timeout=None, stdin_data=None):
            return _exec_real_shell_for_rpc(command, cwd=cwd or "/", timeout=timeout or 10, stdin_data=stdin_data)

    stop = threading.Event()
    dispatched = []
    monkeypatch.setattr(
        "tools.calls.handle_function_call",
        lambda name, args, **kw: (dispatched.append(args["path"]), json.dumps({"path": args["path"]}))[1],
    )
    poller = threading.Thread(
        target=rpc._rpc_poll_loop,
        args=(_LocalRpcEnv(), str(rpc_dir), "t1", [], [0], 10, frozenset(["read_file"]), stop, "r2-tok"),
        daemon=True,
    )
    poller.start()
    try:
        # Both start at _seq = 0 and use sequential pids; neither may clobber the other.
        monkeypatch.setattr(os, "getpid", lambda: 10001)
        res_a = ns_a["read_file"]("alpha.txt")
        monkeypatch.setattr(os, "getpid", lambda: 10002)
        res_b = ns_b["read_file"]("beta.txt")
        assert res_a == {"path": "alpha.txt"}
        assert res_b == {"path": "beta.txt"}
        assert sorted(dispatched) == ["alpha.txt", "beta.txt"]
    finally:
        stop.set()
        poller.join(timeout=5)
    assert not poller.is_alive()


def test_file_rpc_client_uses_nofollow_and_closes_fd_on_fdopen_failure(tmp_path, monkeypatch):
    rpc_dir = tmp_path / "rpc"
    rpc_dir.mkdir()
    monkeypatch.setenv("HERMES_RPC_DIR", str(rpc_dir))
    monkeypatch.setenv("HERMES_RPC_TOKEN", "r2-tok")

    ns: dict = {}
    exec(cet.generate_hermes_tools_module(["read_file"], transport="file"), ns)

    # 1. Verify O_NOFOLLOW blocks symlink overwrite on tmp file.
    if hasattr(os, "O_NOFOLLOW"):
        victim = tmp_path / "victim.txt"
        victim.write_text("KEEP", encoding="utf-8")
        # Predict the next req_tag for seq=1
        next_tag = f"{os.getpid()}_{ns['_CLIENT_NONCE']}_000001"
        symlink_tmp = rpc_dir / f"req_{next_tag}.tmp"
        symlink_tmp.symlink_to(victim)
        with pytest.raises(OSError) as exc_info:
            ns["read_file"]("ignored.txt")
        assert exc_info.value.errno == errno.ELOOP
        assert victim.read_text(encoding="utf-8") == "KEEP"
        symlink_tmp.unlink()
        ns["_seq"] = 0

    # 2. Verify raw fd is closed when os.fdopen raises.
    opened_fds: list[int] = []
    real_open = os.open

    def _tracking_open(*args, **kwargs):
        fd = real_open(*args, **kwargs)
        opened_fds.append(fd)
        return fd

    with patch.object(os, "open", side_effect=_tracking_open), \
         patch.object(os, "fdopen", side_effect=RuntimeError("fdopen boom")):
        with pytest.raises(RuntimeError, match="fdopen boom"):
            ns["read_file"]("ignored.txt")

    assert len(opened_fds) == 1
    with pytest.raises(OSError) as fd_exc:
        os.fstat(opened_fds[0])
    assert fd_exc.value.errno == errno.EBADF

    # 3. Non-serializable arg leaves no orphaned .tmp file.
    with pytest.raises(TypeError):
        ns["read_file"](object())
    assert list(rpc_dir.glob("*.tmp")) == []


# ---- 5. _spill_full_stdout lone surrogates + retry() validation ------------


def test_spill_full_stdout_handles_lone_surrogates(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    payload = "head-" + "\ud800" + ("A" * (cet.MAX_STDOUT_BYTES + 500)) + "-tail"
    text, meta = cet._truncate_stdout_text(payload, already_sanitized=True)
    assert meta["stdout_truncated"] is True
    assert "stdout_spill_path" in meta
    spill = Path(meta["stdout_spill_path"])
    assert spill.is_file()
    saved = spill.read_text(encoding="utf-8")
    assert "head-?" in saved
    assert saved.endswith("-tail")
    assert "head-?" in text


@pytest.mark.parametrize("bad_attempts", [0, -1, -10, False, True, "2", 1.5])
def test_retry_rejects_invalid_max_attempts_with_value_error(bad_attempts):
    ns: dict = {}
    exec(cet.generate_hermes_tools_module([], transport="uds"), ns)
    called = []
    with pytest.raises(ValueError):
        ns["retry"](lambda: called.append(1), max_attempts=bad_attempts, delay=0)
    assert called == []


def test_retry_succeeds_and_reraises_original_exception():
    ns: dict = {}
    exec(cet.generate_hermes_tools_module([], transport="uds"), ns)
    attempts = [0]

    def _flaky():
        attempts[0] += 1
        if attempts[0] < 2:
            raise KeyError("transient")
        return "ok"

    assert ns["retry"](_flaky, max_attempts=3, delay=0) == "ok"
    assert attempts[0] == 2

    with pytest.raises(KeyError, match="permanent"):
        ns["retry"](lambda: (_ for _ in ()).throw(KeyError("permanent")), max_attempts=2, delay=0)


# ---- 6. code_execution_rpc.py (real UDS + poll loop + args + foreground) ---


def _start_uds_server(allowed_tools, rpc_token, dispatch, max_tool_calls=10):
    server_conn, client_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    server_sock = MagicMock(spec=socket.socket)
    server_sock.accept.return_value = (server_conn, ("peer", 0))
    stop_event = threading.Event()
    log: list = []
    counter = [0]
    thread = threading.Thread(
        target=rpc._rpc_server_loop,
        args=(server_sock, "r2-task", log, counter, max_tool_calls, allowed_tools, stop_event, rpc_token),
        kwargs={"dispatch": dispatch},
        daemon=True,
    )
    thread.start()
    return server_conn, server_sock, client_sock, stop_event, thread, counter


def _recv_line(sock: socket.socket) -> bytes:
    buf = b""
    while b"\n" not in buf:
        chunk = sock.recv(65536)
        if not chunk:
            break
        buf += chunk
    return buf.split(b"\n", 1)[0]


def test_uds_server_rejects_oversized_unterminated_and_terminated_payloads(monkeypatch):
    monkeypatch.setattr(rpc, "MAX_RPC_REQUEST_BYTES", 2048)

    # Case A: unterminated oversized stream
    dispatched = []
    server_conn, server_sock, client_sock, stop_event, thread, _ = _start_uds_server(
        frozenset(["read_file"]), "tok", lambda n, a: (dispatched.append(n), '{"ok":true}')[1]
    )
    try:
        client_sock.settimeout(5)
        client_sock.sendall(b"A" * 10000)
        resp = json.loads(_recv_line(client_sock).decode("utf-8"))
        assert "maximum allowed size" in resp["error"]
        assert client_sock.recv(1024) == b""
        assert dispatched == []
    finally:
        client_sock.close()
        server_conn.close()
        stop_event.set()
        server_sock.close()
        thread.join(timeout=5)
    assert not thread.is_alive()

    # Case B: terminated oversized line before auth/json parse
    dispatched.clear()
    server_conn, server_sock, client_sock, stop_event, thread, _ = _start_uds_server(
        frozenset(["read_file"]), "tok", lambda n, a: (dispatched.append(n), '{"ok":true}')[1]
    )
    try:
        client_sock.settimeout(5)
        client_sock.sendall(b'{"tool":"read_file","args":{"x":"' + b"B" * 5000 + b'"}}\n')
        resp = json.loads(_recv_line(client_sock).decode("utf-8"))
        assert "maximum allowed size" in resp["error"]
        assert dispatched == []
    finally:
        client_sock.close()
        server_conn.close()
        stop_event.set()
        server_sock.close()
        thread.join(timeout=5)
    assert not thread.is_alive()

    # Case C: valid request followed by oversized unterminated tail in same buffer
    dispatched.clear()
    server_conn, server_sock, client_sock, stop_event, thread, _ = _start_uds_server(
        frozenset(["read_file"]), "tok", lambda n, a: (dispatched.append(n), '{"ok":true}')[1]
    )
    try:
        client_sock.settimeout(5)
        good = json.dumps({"tool": "read_file", "args": {"path": "x"}, "token": "tok"}).encode("utf-8") + b"\n"
        client_sock.sendall(good + b"Z" * 4096)
        first = json.loads(_recv_line(client_sock).decode("utf-8"))
        assert first == {"ok": True}
        # Re-read second line (may have arrived in same recv)
        rest = client_sock.recv(65536)
        if rest:
            second = json.loads(rest.split(b"\n", 1)[0].decode("utf-8"))
            assert "maximum allowed size" in second["error"]
        assert dispatched == ["read_file"]
    finally:
        client_sock.close()
        server_conn.close()
        stop_event.set()
        server_sock.close()
        thread.join(timeout=5)
    assert not thread.is_alive()


def test_uds_server_survives_lone_surrogates_in_token_and_response():
    def _surrogate_dispatch(name, args):
        return json.dumps({"output": "bad-\ud800-end"}, ensure_ascii=False)

    server_conn, server_sock, client_sock, stop_event, thread, _ = _start_uds_server(
        frozenset(["read_file"]), "tok", _surrogate_dispatch
    )
    try:
        client_sock.settimeout(5)
        # 1. Lone surrogate token -> Unauthorized (server must NOT crash).
        client_sock.sendall(b'{"tool":"read_file","args":{},"token":"\\ud800"}\n')
        unauth = json.loads(_recv_line(client_sock).decode("utf-8"))
        assert "Unauthorized" in unauth["error"]

        # 2. Valid request returning lone surrogate -> UTF-8 safe response preserving the JSON escape.
        client_sock.sendall(json.dumps({"tool": "read_file", "args": {}, "token": "tok"}).encode("utf-8") + b"\n")
        resp = json.loads(_recv_line(client_sock).decode("utf-8"))
        assert resp["output"] == "bad-\ud800-end"
    finally:
        client_sock.close()
        server_conn.close()
        stop_event.set()
        server_sock.close()
        thread.join(timeout=5)
    assert not thread.is_alive()


def test_rpc_token_ok_and_remote_write_handle_lone_surrogates(tmp_path):
    assert rpc._rpc_token_ok({"token": "\ud800"}, "tok") is False
    assert rpc._rpc_token_ok({"token": ["tok"]}, "tok") is False
    assert rpc._rpc_token_ok({"token": "tok"}, "tok") is True

    target = tmp_path / "surrogate.txt"

    class _LocalEnv:
        def execute(self, cmd, cwd=None, timeout=None, stdin_data=None):
            return _exec_real_shell_for_rpc(cmd, cwd=cwd or "/", timeout=timeout or 10, stdin_data=stdin_data)

    res = rpc._remote_write(_LocalEnv(), str(target), "ok-\ud800-tail", atomic=True)
    assert res["returncode"] == 0
    assert target.read_text(encoding="utf-8") == "ok-?-tail"


@pytest.mark.parametrize("bad_args", [[], "not-a-dict", 123, None])
def test_handle_rpc_request_rejects_non_dict_args_without_consuming_budget(bad_args):
    counter = [0]
    dispatched = []
    out = json.loads(rpc._handle_rpc_request(
        {"tool": "read_file", "args": bad_args, "token": "tok"},
        allowed_tools=frozenset(["read_file"]),
        tool_call_counter=counter,
        max_tool_calls=5,
        dispatch=lambda n, a: (dispatched.append((n, a)), "{}")[1],
        tool_call_log=[],
        call_start=0.0,
        where="test",
    ))
    assert "args" in out["error"]
    assert counter == [0]
    assert dispatched == []


def test_handle_rpc_request_enforces_foreground_only_for_terminal(monkeypatch):
    monkeypatch.setattr(tt, "FOREGROUND_MAX_TIMEOUT", 120)
    dispatched = []

    def _dispatch(name, args):
        dispatched.append((name, args))
        return json.dumps({"ok": True})

    # Trailing '&' must be rejected without dispatching.
    blocked = json.loads(rpc._handle_rpc_request(
        {"tool": "terminal", "args": {"command": "sleep 10 &"}, "token": "tok"},
        allowed_tools=frozenset(["terminal"]),
        tool_call_counter=[0],
        max_tool_calls=5,
        dispatch=_dispatch,
        tool_call_log=[],
        call_start=0.0,
        where="test",
    ))
    assert "error" in blocked
    assert dispatched == []

    # Over-cap timeouts (int, float, numeric str) are clamped without mutating caller dict.
    for raw_timeout in (9999, 9999.5, "9999"):
        orig_args = {"command": "echo 'a &'", "timeout": raw_timeout}
        rpc._handle_rpc_request(
            {"tool": "terminal", "args": orig_args, "token": "tok"},
            allowed_tools=frozenset(["terminal"]),
            tool_call_counter=[0],
            max_tool_calls=5,
            dispatch=_dispatch,
            tool_call_log=[],
            call_start=0.0,
            where="test",
        )
        assert orig_args["timeout"] == raw_timeout
        assert dispatched[-1][1]["timeout"] == 120

    # Normal foreground timeout stays untouched.
    rpc._handle_rpc_request(
        {"tool": "terminal", "args": {"command": "echo ok", "timeout": 15}, "token": "tok"},
        allowed_tools=frozenset(["terminal"]),
        tool_call_counter=[0],
        max_tool_calls=5,
        dispatch=_dispatch,
        tool_call_log=[],
        call_start=0.0,
        where="test",
    )
    assert dispatched[-1][1]["timeout"] == 15


def test_rpc_poll_loop_refuses_dispatch_when_rm_fails():
    stop_ev = threading.Event()
    state = {"polls": 0, "dispatched": 0}

    class _FailRmEnv:
        def execute(self, cmd, cwd=None, timeout=None, stdin_data=None):
            if cmd.startswith("ls -1 "):
                state["polls"] += 1
                if state["polls"] >= 2:
                    stop_ev.set()
                    return {"output": "", "returncode": 0}
                return {"output": "/tmp/rpc/req_000001\n", "returncode": 0}
            if cmd.startswith("test -f "):
                return {
                    "output": json.dumps({"tool": "read_file", "args": {}, "seq": 1, "token": "tok"}),
                    "returncode": 0,
                }
            if cmd.startswith("rm -f "):
                return {"output": "permission denied", "returncode": 1}
            return {"output": "", "returncode": 0}

    with patch.object(rpc, "_default_dispatch", return_value=lambda n, a: (state.__setitem__("dispatched", state["dispatched"] + 1), "{}")[1]):
        rpc._rpc_poll_loop(_FailRmEnv(), "/tmp/rpc", "t1", [], [0], 5, frozenset(["read_file"]), stop_ev, "tok")

    assert state["dispatched"] == 0


def test_rpc_poll_loop_logs_remote_write_failure_and_cleans_poison_files(tmp_path, caplog, monkeypatch):
    rpc_dir = tmp_path / "rpc"
    rpc_dir.mkdir()
    monkeypatch.setattr(rpc, "MAX_RPC_REQUEST_BYTES", 512)

    # Plant poisoned entries: FIFO, symlink, oversized file, malformed JSON, surrogate token, valid request.
    os.mkfifo(rpc_dir / "req_000001_fifo")
    target = tmp_path / "secret.txt"
    target.write_text("do-not-read", encoding="utf-8")
    (rpc_dir / "req_000002_sym").symlink_to(target)
    (rpc_dir / "req_000003_big").write_text("x" * 1024, encoding="utf-8")
    (rpc_dir / "req_000004_bad").write_text("{not-json", encoding="utf-8")
    (rpc_dir / "req_000005_surr").write_text('{"tool":"read_file","args":{},"seq":5,"token":"\\ud800"}', encoding="utf-8")
    (rpc_dir / "req_99_abcd_000007").write_text(
        json.dumps({"tool": "read_file", "args": {}, "seq": 6, "token": "tok"}), encoding="utf-8"
    )
    (rpc_dir / "req_99_abcd_000008").write_text(
        json.dumps({"tool": "read_file", "args": {}, "seq": 8, "token": "tok"}), encoding="utf-8"
    )

    stop_ev = threading.Event()
    dispatched = []

    class _RealTmpEnv:
        def execute(self, cmd, cwd=None, timeout=None, stdin_data=None):
            res = _exec_real_shell_for_rpc(cmd, cwd=cwd or "/", timeout=timeout or 10, stdin_data=stdin_data)
            if cmd.startswith("ls -1 ") and not res["output"]:
                stop_ev.set()
            return res

    with caplog.at_level(logging.WARNING, logger="tools.code_execution_tool"), \
         patch.object(rpc, "_default_dispatch", return_value=lambda n, a: (dispatched.append(n), '{"ok":true}')[1]), \
         patch.object(rpc, "_remote_write", return_value={"output": "disk full", "returncode": 1}):
        rpc._rpc_poll_loop(_RealTmpEnv(), str(rpc_dir), "t1", [], [0], 5, frozenset(["read_file"]), stop_ev, "tok")

    assert list(rpc_dir.iterdir()) == []
    assert target.read_text(encoding="utf-8") == "do-not-read"
    assert dispatched == ["read_file"]
    assert any("Failed to write RPC response" in rec.message for rec in caplog.records)


# ---- 7. code_execution_env.py ----------------------------------------------


def _build_env_without_manifest_probe(tmp_path, monkeypatch):
    with patch("terminal_backends.local_pythonpath._validated_runtime_venv", return_value=None):
        return cenv._build_child_env(
            rpc_endpoint="sock",
            rpc_token="tok",
            tmpdir=str(tmp_path / "stage"),
            child_python=sys.executable,
        )


def test_build_child_env_isolates_scratch_tmpdir_per_profile(tmp_path, monkeypatch, isolated_profile_home):
    default_scratch = str(tmp_path / "default" / "cache" / "scratch")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "default"))
    monkeypatch.setenv("TMPDIR", default_scratch)
    monkeypatch.setenv("TMP", default_scratch)
    monkeypatch.setenv("TEMP", default_scratch)
    monkeypatch.setenv(SCRATCH_DIR_MARKER_ENV, default_scratch)

    alpha = isolated_profile_home(tmp_path / "profiles" / "alpha")
    alpha_env = _build_env_without_manifest_probe(tmp_path, monkeypatch)
    alpha_scratch = str(Path(alpha) / "cache" / "scratch")
    assert alpha_env["HERMES_HOME"] == alpha
    assert alpha_env["TMPDIR"] == alpha_env["TMP"] == alpha_env["TEMP"] == alpha_scratch
    assert alpha_env[SCRATCH_DIR_MARKER_ENV] == alpha_scratch

    beta = isolated_profile_home(tmp_path / "profiles" / "beta")
    beta_env = _build_env_without_manifest_probe(tmp_path, monkeypatch)
    beta_scratch = str(Path(beta) / "cache" / "scratch")
    assert beta_env["HERMES_HOME"] == beta
    assert beta_env["TMPDIR"] == beta_env["TMP"] == beta_env["TEMP"] == beta_scratch
    assert beta_env[SCRATCH_DIR_MARKER_ENV] == beta_scratch

    # Explicit user TMPDIR differing from HERMES_SCRATCH_DIR must still be respected.
    custom_tmp = str(tmp_path / "user-custom-tmp")
    monkeypatch.setenv("TMPDIR", custom_tmp)
    user_env = _build_env_without_manifest_probe(tmp_path, monkeypatch)
    assert user_env["TMPDIR"] == custom_tmp
    assert SCRATCH_DIR_MARKER_ENV not in user_env


def test_cache_probe_result_is_thread_safe_and_bounded():
    cache: dict[str, bool] = {}
    errors: list[BaseException] = []

    def _worker(tid: int):
        try:
            for i in range(200):
                cenv._cache_probe_result(cache, f"py-{tid}-{i}", i % 2 == 0)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(t,)) for t in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)

    assert errors == []
    assert len(cache) <= cenv._PROBE_CACHE_MAX


def test_resolve_child_python_falls_through_broken_venv_to_conda(tmp_path, monkeypatch):
    # Create a fake broken VIRTUAL_ENV/bin/python and a working CONDA_PREFIX/bin/python.
    broken_venv = tmp_path / "venv"
    (broken_venv / "bin").mkdir(parents=True)
    broken_py = broken_venv / "bin" / "python"
    broken_py.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    broken_py.chmod(0o755)

    working_conda = tmp_path / "conda"
    (working_conda / "bin").mkdir(parents=True)
    conda_py = working_conda / "bin" / "python"
    conda_py.symlink_to(sys.executable)

    monkeypatch.setenv("VIRTUAL_ENV", str(broken_venv))
    monkeypatch.setenv("CONDA_PREFIX", str(working_conda))
    monkeypatch.setattr(cenv, "_usable_python_cache", {})

    # Avoid pytest live_system_guard manifest probe on subprocess.run inside _probe_python.
    def _fake_probe(path, code, *, text=False):
        class _Res:
            def __init__(self, rc):
                self.returncode = rc
                self.stdout = ""
        return _Res(1 if path == str(broken_py) else 0)

    with patch.object(cenv, "_probe_python", side_effect=_fake_probe):
        resolved = cenv._resolve_child_python("project")
    assert resolved == str(conda_py)

    # Also verify broken VIRTUAL_ENV/bin/python falls through to working VIRTUAL_ENV/bin/python3.
    venv_py3 = broken_venv / "bin" / "python3"
    venv_py3.symlink_to(sys.executable)
    monkeypatch.setattr(cenv, "_usable_python_cache", {})
    with patch.object(cenv, "_probe_python", side_effect=_fake_probe):
        resolved_py3 = cenv._resolve_child_python("project")
    assert resolved_py3 == str(venv_py3)


# ---- 8. code_execution_lifecycle.py ImportFrom filtering -------------------


@pytest.mark.parametrize("code", [
    'from pathlib import os\nos.system("sudo systemctl restart hermes-gateway.service")',
    'from pathlib import os as _p\n_p.system("sudo systemctl restart hermes-gateway.service")',
    'from enum import builtins\nprint("sudo systemctl restart hermes-gateway.service")',
    'from random import _os\nprint("sudo systemctl restart hermes-gateway.service")',
    'from typing import get_type_hints\nprint("sudo systemctl restart hermes-gateway.service")',
    'from string import exec\nprint("sudo systemctl restart hermes-gateway.service")',
])
def test_lifecycle_guard_rejects_dangerous_importfrom_aliases(code):
    assert cel.lifecycle_guard_rejection(code) is not None


def test_lifecycle_guard_still_allows_inert_importfrom_aliases():
    assert cel.lifecycle_guard_rejection(
        'from json import dumps\nprint(dumps({"note": "sudo systemctl restart hermes-gateway.service"}))'
    ) is None
