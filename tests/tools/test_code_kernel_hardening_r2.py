"""Round 2 hardening regression tests for tools/code_kernel.py and tools/code_kernel_remote.py.

Uses real local SessionKernel subprocesses, real execution of REMOTE_KERNEL_RUNNER_SOURCE in
temp directories, real pipes/sockets, and real POSIX processes where applicable.
"""

from __future__ import annotations

import io
import json
import os
import queue
import shlex
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import pytest

from tools import code_kernel as ck
from tools import code_kernel_remote as ckr


@contextmanager
def _local_kernel_cfg(**overrides):
    cfg = {"timeout": 15, "max_tool_calls": 10, "mode": "project"}
    cfg.update(overrides)
    with patch("tools.code_execution_tool._load_config", return_value=cfg):
        yield


def _run_local(
    code: str,
    *,
    task_id: str = "r2-local",
    timeout: int = 15,
    reset: bool = False,
    enabled_tools: frozenset = frozenset({"read_file"}),
    is_interrupted=lambda: False,
) -> dict:
    raw = ck.execute_in_session_kernel(
        code,
        task_id=task_id,
        mode="project",
        child_python=sys.executable,
        child_cwd="",
        sandbox_tools=enabled_tools,
        timeout=timeout,
        max_tool_calls=10,
        reset=reset,
        is_interrupted=is_interrupted,
    )
    return json.loads(raw)


def _stage_remote_runner(tmp_path: Path, *, idle_exit: float = 5.0, capture_limit: int = 100_000):
    kdir = tmp_path / "rkernel"
    cells = kdir / "cells"
    rpc = kdir / "rpc"
    kdir.mkdir(mode=0o700, exist_ok=True)
    cells.mkdir(mode=0o700, exist_ok=True)
    rpc.mkdir(mode=0o700, exist_ok=True)
    runner_path = kdir / "kernel_runner.py"
    source = ckr.REMOTE_KERNEL_RUNNER_SOURCE.format(
        cell_source=ck.RUNNER_CELL_SOURCE,
        live_name=ck._LIVE_OUTPUT_NAME,
        capture_limit=capture_limit,
        idle_exit=idle_exit,
    )
    runner_path.write_text(source, encoding="utf-8")
    env = os.environ.copy()
    env["HERMES_KERNEL_DIR"] = str(kdir)
    env["PYTHONPATH"] = str(kdir)
    return kdir, cells, runner_path, env


class _LocalDirEnv:
    """Real subprocess-backed env implementing the remote env contract against local fs."""

    def __init__(self, tmp_root: Path):
        self.tmp_root = tmp_root
        self.commands: list[str] = []

    def get_temp_dir(self) -> str:
        return str(self.tmp_root)

    def execute(self, command: str, cwd: str | None = None, timeout: int = 15, stdin_data: str | None = None):
        self.commands.append(command)
        proc = subprocess.run(
            ["bash", "-c", command],
            input=stdin_data,
            cwd=cwd if cwd and os.path.isdir(cwd) else None,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return {"output": proc.stdout + proc.stderr, "returncode": proc.returncode}


def _wait_for_file(path: Path, timeout: float = 10.0) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return path.read_text(encoding="utf-8")
        time.sleep(0.05)
    raise AssertionError(f"Timed out waiting for {path}")


def _cleanup_all():
    ck.shutdown_all_kernels()
    ckr.shutdown_all_remote_kernels()


@pytest.fixture(autouse=True)
def _isolate_registries(monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    _cleanup_all()
    yield
    _cleanup_all()


# ---------------------------------------------------------------------------
# 1. Lone UTF-16 surrogates (local & remote)
# ---------------------------------------------------------------------------


def test_local_kernel_survives_lone_surrogates():
    with _local_kernel_cfg():
        r1 = _run_local('x = "\\ud800"\nprint("SUR:" + x)', task_id="r2-surrogate")
        assert r1["status"] == "success", r1
        assert "SUR:" in r1["output"]
        assert r1["output"].encode("utf-8")  # valid UTF-8, no lone surrogates

        r2 = _run_local('raise ValueError("bad\\ud800val")', task_id="r2-surrogate")
        assert r2["status"] == "error", r2
        assert r2["kernel"]["reused"] is True
        assert "ValueError" in r2["error"]
        assert r2["output"].encode("utf-8")

        # Sending code that literally contains a lone surrogate must not crash host
        # serialization (CPython compile() itself rejects raw surrogate codepoints in source,
        # so the kernel catches UnicodeEncodeError cleanly and stays alive).
        r3 = _run_local('s = "\ud800"\nprint("LEN", len(s))', task_id="r2-surrogate")
        assert r3["status"] == "error", r3
        assert "UnicodeEncodeError" in r3["error"]
        assert r3["kernel"]["reused"] is True

        # A surrogateescape filename / runtime chr(0xD800) must also round-trip cleanly.
        r4 = _run_local(
            'fn = b"/tmp/bad\\xffname".decode("utf-8", "surrogateescape")\nprint("FN:" + fn + ":" + chr(0xD800))',
            task_id="r2-surrogate",
        )
        assert r4["status"] == "success", r4
        assert "FN:/tmp/bad" in r4["output"]
        assert r4["output"].encode("utf-8")
        assert r4["kernel"]["reused"] is True


def test_remote_runner_and_ship_handle_lone_surrogates(tmp_path):
    _kdir, cells, runner_path, env = _stage_remote_runner(tmp_path, idle_exit=5.0)
    proc = subprocess.Popen(
        [sys.executable, str(runner_path)],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        # Runtime lone surrogate + surrogateescape filename written as valid UTF-8 JSON.
        req1 = cells / "cell_req_000001.json"
        req1.write_text(
            json.dumps(
                {
                    "id": "000001",
                    "code": (
                        'print("HI\\ud800")\n'
                        'fn = b"bad\\xff".decode("utf-8", "surrogateescape")\n'
                        'print("FN:" + fn)\n'
                    ),
                },
                ensure_ascii=True,
            ),
            encoding="utf-8",
        )
        res1_raw = _wait_for_file(cells / "cell_res_000001.json")
        res1 = json.loads(res1_raw)
        assert res1["status"] == "ok", res1
        assert "HI" in res1["stdout"]
        assert "FN:bad" in res1["stdout"]
        res1_raw.encode("utf-8")  # strictly valid UTF-8

        req2 = cells / "cell_req_000002.json"
        req2.write_text(json.dumps({"id": "000002", "code": 'raise RuntimeError("boom\\ud800")'}, ensure_ascii=True), encoding="utf-8")
        res2 = json.loads(_wait_for_file(cells / "cell_res_000002.json"))
        assert res2["status"] == "error", res2
        assert "RuntimeError" in res2["traceback"]

        # Verify _run_remote_cell serializes lone-surrogate code cleanly with ensure_ascii=True.
        captured = {}

        def _fake_write(_env, path, content, atomic=False, check=False):
            captured["content"] = content
            # Simulate UTF-8 encoding performed by real remote transports.
            content.encode("utf-8")
            # Immediately publish result for seq 000003 without racing the live runner.
            (cells / "cell_res_000003.json").write_text(
                json.dumps({"id": "000003", "status": "ok", "stdout": "done\n", "execution_count": 3}),
                encoding="utf-8",
            )

        local_env = _LocalDirEnv(tmp_path)
        kernel = ckr.RemoteKernel(
            env=local_env, env_type="ssh", kernel_dir=str(_kdir), pid=str(proc.pid),
            rpc_token="tok", owner="r2-sur", cell_seq=2,
        )
        with patch.object(ckr, "_remote_write", side_effect=_fake_write):
            status, payload = ckr._run_remote_cell(kernel, 'x = "\ud800"', timeout=5)
        assert status == "ok", payload
        assert "\\ud800" in captured["content"]
    finally:
        proc.terminate()
        proc.wait(timeout=5)


# ---------------------------------------------------------------------------
# 2, 13, 14f. Remote runner corrupt files, idle exit, non-dict JSON, O_NOFOLLOW
# ---------------------------------------------------------------------------


def test_remote_runner_drops_corrupt_requests_without_busyspin_and_idle_exits(tmp_path):
    _kdir, cells, runner_path, env = _stage_remote_runner(tmp_path, idle_exit=0.8)
    (cells / "cell_req_000001.json").write_text("{corrupt json", encoding="utf-8")
    (cells / "cell_req_000002.json").write_bytes(b"\xff\xfe\x00\x01not-utf8")
    (cells / "cell_req_000003.json").write_text("[1, 2, 3]", encoding="utf-8")

    # One valid request should still run while corrupt siblings sit alongside it.
    (cells / "cell_req_000004.json").write_text(
        json.dumps({"id": "000004", "code": 'print("still-alive")'}), encoding="utf-8"
    )

    t0 = time.monotonic()
    proc = subprocess.Popen(
        [sys.executable, str(runner_path)],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    proc.wait(timeout=6)
    elapsed = time.monotonic() - t0
    assert proc.returncode == 0, proc.stderr.read().decode("utf-8", errors="replace")
    assert elapsed < 4.0, f"runner took {elapsed:.2f}s instead of idle-exiting"
    assert not (cells / "cell_req_000001.json").exists()
    assert not (cells / "cell_req_000002.json").exists()
    assert not (cells / "cell_req_000003.json").exists()
    res4 = json.loads((cells / "cell_res_000004.json").read_text(encoding="utf-8"))
    assert res4["status"] == "ok"
    assert "still-alive" in res4["stdout"]
    assert res4["execution_count"] == 1  # non-dict [1, 2, 3] did not bump execution_count


def test_remote_runner_does_not_busyspin_on_corrupt_file(tmp_path):
    _kdir, cells, runner_path, env = _stage_remote_runner(tmp_path, idle_exit=0.6)
    (cells / "cell_req_000001.json").write_text("{broken", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, str(runner_path)],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    t0 = time.monotonic()
    proc.wait(timeout=5)
    elapsed = time.monotonic() - t0
    assert proc.returncode == 0
    assert not (cells / "cell_req_000001.json").exists()
    assert elapsed >= 0.5 and elapsed < 4.0


@pytest.mark.platforms("posix")
def test_remote_runner_result_write_refuses_tmp_symlink_and_is_0600(tmp_path):
    assert "O_EXCL" in ckr.REMOTE_KERNEL_RUNNER_SOURCE
    assert "O_NOFOLLOW" in ckr.REMOTE_KERNEL_RUNNER_SOURCE
    _kdir, cells, runner_path, env = _stage_remote_runner(tmp_path, idle_exit=3.0)
    victim = tmp_path / "victim.txt"
    victim.write_text("KEEP_ME", encoding="utf-8")
    (cells / "cell_res_000001.json.tmp").symlink_to(victim)
    (cells / "cell_req_000001.json").write_text(
        json.dumps({"id": "000001", "code": 'print("safe")'}), encoding="utf-8"
    )
    proc = subprocess.Popen(
        [sys.executable, str(runner_path)],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        res_path = cells / "cell_res_000001.json"
        payload = json.loads(_wait_for_file(res_path))
        assert payload["status"] == "ok"
        assert "safe" in payload["stdout"]
        assert victim.read_text(encoding="utf-8") == "KEEP_ME"
        assert stat.S_IMODE(os.stat(res_path).st_mode) == 0o600
    finally:
        proc.terminate()
        proc.wait(timeout=5)


# ---------------------------------------------------------------------------
# 13. Non-dict JSON request safety (local runner + run_cell)
# ---------------------------------------------------------------------------


def test_local_runner_ignores_non_dict_json_lines(tmp_path):
    runner = tmp_path / "runner.py"
    runner.write_text(ck.KERNEL_RUNNER_SOURCE, encoding="utf-8")
    env = os.environ.copy()
    env["HERMES_KERNEL_SENTINEL"] = "@@TEST-SENTINEL@@"
    env["HERMES_KERNEL_SPILL_DIR"] = str(tmp_path)
    stdin_data = "\n".join([
        "[1, 2, 3]",
        '"hello"',
        "123",
        "null",
        json.dumps({"id": "valid-1", "code": 'print("AFTER_BAD")'}),
        json.dumps({"id": "exit-1", "code": "import sys; sys.exit(0)"}),
    ]) + "\n"
    proc = subprocess.run(
        [sys.executable, str(runner)],
        input=stdin_data,
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "AFTER_BAD" in proc.stdout
    assert '"execution_count": 1' in proc.stdout

    # Also test run_cell directly on non-dict input.
    ns: dict = {"contextlib": __import__("contextlib"), "io": io, "os": os, "sys": sys,
                "traceback": __import__("traceback"), "_CAPTURE_LIMIT": 10_000}
    exec(ck.RUNNER_CELL_SOURCE, ns)
    payload, full_out = ns["run_cell"]([1, 2, 3], 7)
    assert payload["status"] == "error"
    assert payload["exit_code"] == 1
    assert payload["execution_count"] == 7
    assert full_out == ""


# ---------------------------------------------------------------------------
# 7. Unclipped traceback > 32 MiB does not hang local cell
# ---------------------------------------------------------------------------


def test_local_kernel_clips_oversized_traceback_without_hanging():
    with _local_kernel_cfg(timeout=15):
        t0 = time.monotonic()
        r1 = _run_local('raise ValueError("A" * 35_000_000)', task_id="r2-bigtb", timeout=15)
        elapsed = time.monotonic() - t0
        assert r1["status"] == "error", r1["status"]
        assert elapsed < 10.0, f"oversized traceback took {elapsed:.2f}s"
        assert "[traceback truncated]" in r1["error"]
        assert "ValueError" in r1["error"]

        # Kernel remains alive and healthy after the oversized traceback.
        r2 = _run_local('print("STILL_OK")', task_id="r2-bigtb", timeout=10)
        assert r2["status"] == "success", r2
        assert r2["kernel"]["reused"] is True
        assert "STILL_OK" in r2["output"]

        # Oversized SystemExit message must also clip cleanly and not hang.
        r3 = _run_local('import sys; sys.exit("Z" * 35_000_000)', task_id="r2-bigtb", timeout=15)
        assert r3["status"] == "error"
        assert r3["exit_code"] == 1
        assert r3["kernel"]["ended"] is True


# ---------------------------------------------------------------------------
# 8. Local _stdout_reader bounded header buffering on marker without newline
# ---------------------------------------------------------------------------


def test_stdout_reader_bounds_header_buffer_without_newline():
    kernel = ck.SessionKernel(("r2-hdr", "project", sys.executable, ()))
    kernel.sentinel = "@@TEST-MARKER@@"
    r_fd, w_fd = os.pipe()
    reader = io.BufferedReader(os.fdopen(r_fd, "rb", closefd=True))

    class _DummyProc:
        stdout = reader

    kernel.proc = _DummyProc()  # type: ignore[assignment]
    t = threading.Thread(target=ck._stdout_reader, args=(kernel,), daemon=True)
    t.start()
    marker = ("\n" + kernel.sentinel + " ").encode("utf-8")
    real_payload = {"id": "ok-1", "status": "ok", "stdout": "real\n", "execution_count": 1}
    real_body = json.dumps(real_payload).encode("utf-8")
    try:
        with os.fdopen(w_fd, "wb", closefd=True) as writer:
            # Emit marker followed by 5 MB of digits with NO newline.
            writer.write(marker)
            chunk = b"9" * 65536
            for _ in range(80):
                writer.write(chunk)
            # Then emit a valid frame right after a newline separating the garbage.
            writer.write(marker + str(len(real_body)).encode("utf-8") + b"\n" + real_body)
            writer.flush()
        status, payload = ck._await_cell(kernel, timeout=5, is_interrupted=lambda: False, req_id="ok-1")
        assert status == "success"
        assert payload["id"] == "ok-1"
        assert payload["stdout"] == "real\n"
        t.join(timeout=5)
        assert not t.is_alive()
    finally:
        reader.close()


# ---------------------------------------------------------------------------
# 6. Local response_q draining & payload["id"] matching
# ---------------------------------------------------------------------------


def test_await_cell_matches_req_id_and_drains_stale_entries():
    kernel = ck.SessionKernel(("r2-qid", "project", sys.executable, ()))
    kernel.response_q.put({"id": "forged-wrong", "status": "ok", "stdout": "WRONG"})
    kernel.response_q.put({"id": "expected-id", "status": "ok", "stdout": "RIGHT"})
    status, payload = ck._await_cell(kernel, timeout=2, is_interrupted=lambda: False, req_id="expected-id")
    assert status == "success"
    assert payload["stdout"] == "RIGHT"

    # protocol-error and kernel-eof must still terminate immediately.
    kernel.response_q.put({"status": "protocol-error"})
    status2, payload2 = ck._await_cell(kernel, timeout=2, is_interrupted=lambda: False, req_id="x")
    assert status2 == "error"
    assert payload2["status"] == "protocol-error"

    # _drain_stale_responses drops stale replies but preserves kernel-eof.
    kernel.response_q.put({"id": "stale-1", "status": "ok"})
    kernel.response_q.put({"id": "stale-2", "status": "ok"})
    ck._drain_stale_responses(kernel.response_q)
    assert kernel.response_q.empty()

    kernel.response_q.put({"id": "stale-3", "status": "ok"})
    kernel.response_q.put({"status": "kernel-eof"})
    ck._drain_stale_responses(kernel.response_q)
    assert kernel.response_q.get_nowait()["status"] == "kernel-eof"

    # End-to-end on a real SessionKernel: inject a stale frame before cell 2.
    with _local_kernel_cfg():
        r1 = _run_local("x = 41", task_id="r2-qid-e2e")
        assert r1["status"] == "success"
        k = next(iter(ck._KERNELS.values()))
        k.response_q.put({"id": "stale-from-previous", "status": "ok", "stdout": "STALE\n", "execution_count": 999})
        r2 = _run_local("print(x + 1)", task_id="r2-qid-e2e")
        assert r2["status"] == "success"
        assert "42" in r2["output"]
        assert "STALE" not in r2["output"]
        assert r2["kernel"]["execution_count"] == 2


# ---------------------------------------------------------------------------
# 11. sys.exit semantics (local & remote)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "code,expected_status,expected_exit,expected_sub",
    [
        ("import sys; sys.exit(0)", "success", 0, ""),
        ("import sys; sys.exit()", "success", 0, ""),
        ("import sys; sys.exit(False)", "success", 0, ""),
        ("import sys; sys.exit(True)", "error", 1, ""),
        ("import sys; sys.exit(1)", "error", 1, "SystemExit: 1"),
        ("import sys; sys.exit(7)", "error", 7, "SystemExit: 7"),
        ('import sys; sys.exit("fatal")', "error", 1, "fatal"),
    ],
)
def test_local_sys_exit_status_and_exit_code(code, expected_status, expected_exit, expected_sub):
    with _local_kernel_cfg():
        res = _run_local(code, task_id=f"r2-exit-{expected_exit}-{len(code)}")
    assert res["status"] == expected_status, res
    assert res["exit_code"] == expected_exit, res
    assert res["kernel"]["ended"] is True, res
    assert len(ck._KERNELS) == 0
    if expected_sub:
        assert expected_sub in (res.get("error", "") + res.get("output", "")), res


@pytest.mark.parametrize(
    "code,expected_status,expected_exit,expected_err",
    [
        ("import sys; sys.exit(0)", "success", 0, ""),
        ("import sys; sys.exit()", "success", 0, ""),
        ("import sys; sys.exit(7)", "error", 7, "SystemExit: 7"),
        ('import sys; sys.exit("fatal")', "error", 1, "fatal"),
    ],
)
def test_remote_sys_exit_status_and_exit_code(tmp_path, code, expected_status, expected_exit, expected_err):
    kdir, _cells, runner_path, env = _stage_remote_runner(tmp_path, idle_exit=5.0)
    proc = subprocess.Popen(
        [sys.executable, str(runner_path)],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    local_env = _LocalDirEnv(tmp_path)
    kernel = ckr.RemoteKernel(
        env=local_env, env_type="ssh", kernel_dir=str(kdir), pid=str(proc.pid),
        rpc_token="tok", owner="r2-rem-exit", _registered=True,
    )
    key = ckr._kernel_key("r2-rem-exit", "ssh", "r2-rem-exit", frozenset())
    ckr._REMOTE_KERNELS[key] = kernel

    def _local_write(_env, path, content, atomic=False, check=False):
        p = Path(path)
        tmp_p = p.with_suffix(".tmp")
        tmp_p.write_text(content, encoding="utf-8")
        os.replace(tmp_p, p)

    try:
        with patch.object(ckr, "_remote_write", side_effect=_local_write), \
             patch("tools.code_execution_tool._rpc_poll_loop"):
            res = ckr._run_attached_cell(
                kernel, key, code, env=local_env, task_env_id="r2-rem-exit",
                sandbox_tools=frozenset(), timeout=10, max_tool_calls=5,
                reused=False, state_reset=False, lost_why="",
            )
        assert res["status"] == expected_status, res
        assert res["exit_code"] == expected_exit, res
        assert res["kernel"]["ended"] is True, res
        assert "stdout_clipped" in res
        assert "stderr_clipped" in res
        if expected_err:
            assert expected_err in res.get("error", ""), res
            if expected_err == "fatal":
                assert "fatal" in res.get("stderr", ""), res
        assert key not in ckr._REMOTE_KERNELS
    finally:
        proc.wait(timeout=5)


# ---------------------------------------------------------------------------
# 5. Concurrent cells queued on a dying/discarded kernel (local & remote)
# ---------------------------------------------------------------------------


def test_local_concurrent_cell_queued_on_exiting_kernel_retries_fresh():
    results: list[dict] = []
    cell1_holding_lock = threading.Event()
    cell2_attached = threading.Event()
    orig_acquire = ck._acquire_kernel
    orig_await = ck._await_cell

    def _tracking_acquire(key, reset, *, pinned=False):
        res = orig_acquire(key, reset, pinned=pinned)
        if cell1_holding_lock.is_set():
            cell2_attached.set()
        return res

    def _tracking_await(kernel, timeout, is_interrupted, req_id=""):
        if not cell1_holding_lock.is_set():
            cell1_holding_lock.set()
            cell2_attached.wait(timeout=5)
        return orig_await(kernel, timeout, is_interrupted, req_id=req_id)

    def _cell1():
        results.append(_run_local("import sys; sys.exit(0)", task_id="r2-race"))

    def _cell2():
        cell1_holding_lock.wait(timeout=5)
        results.append(_run_local('print("SURVIVED_RACE")', task_id="r2-race"))

    with _local_kernel_cfg():
        # Warm up so both attach to the same live kernel.
        warm = _run_local("v = 1", task_id="r2-race")
        assert warm["status"] == "success"
        with patch.object(ck, "_acquire_kernel", side_effect=_tracking_acquire), \
             patch.object(ck, "_await_cell", side_effect=_tracking_await):
            t1 = threading.Thread(target=_cell1)
            t2 = threading.Thread(target=_cell2)
            t1.start()
            t2.start()
            t1.join(timeout=15)
            t2.join(timeout=15)
    assert len(results) == 2
    assert all(r["status"] == "success" for r in results), results
    assert any("SURVIVED_RACE" in r.get("output", "") for r in results), results


# ---------------------------------------------------------------------------
# 3. Remote _acquire_remote_kernel cold-spawn race & attached==0 TOCTOU
# ---------------------------------------------------------------------------


def test_remote_cold_spawn_race_spawns_once_and_attaches_atomically():
    spawn_calls = 0
    spawn_lock = threading.Lock()
    acquired_count = 0
    acquired_lock = threading.Lock()
    all_acquired = threading.Event()
    orig_acquire = ckr._acquire_remote_kernel
    results: list[dict | None] = []

    def _tracking_acquire(*args, **kwargs):
        nonlocal acquired_count
        res = orig_acquire(*args, **kwargs)
        with acquired_lock:
            acquired_count += 1
            if acquired_count == 6:
                all_acquired.set()
        return res

    def _slow_spawn(env, env_type, owner, task_env_id, sandbox_tools, *, idle_exit):
        nonlocal spawn_calls
        all_acquired.wait(timeout=5)
        with spawn_lock:
            spawn_calls += 1
        return ckr.RemoteKernel(
            env=env, env_type=env_type, kernel_dir="/tmp/fake-race-k", pid="99999",
            rpc_token="tok", owner=owner,
        )

    class _HealthyEnv:
        def execute(self, cmd, cwd="/", timeout=15, stdin_data=None):
            if "kill -0" in cmd:
                return {"output": "ALIVE\n", "returncode": 0}
            if "cat " in cmd and "cell_res_" in cmd:
                return {"output": json.dumps({"id": "000001", "status": "ok", "stdout": "ok\n", "execution_count": 1}), "returncode": 0}
            return {"output": "", "returncode": 0}

    env = _HealthyEnv()
    with patch.object(ckr, "_acquire_remote_kernel", side_effect=_tracking_acquire), \
         patch.object(ckr, "_spawn_remote_kernel", side_effect=_slow_spawn), \
         patch.object(ckr, "_remote_write"), \
         patch("tools.code_execution_tool._rpc_poll_loop"):
        threads = [
            threading.Thread(
                target=lambda: results.append(
                    ckr.execute_in_remote_kernel(
                        "print(1)", env=env, env_type="ssh", task_env_id="r2-cold",
                        sandbox_tools=frozenset(), timeout=10, max_tool_calls=5, reset=False,
                    )
                )
            )
            for _ in range(6)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15)

    assert spawn_calls == 1, f"expected 1 spawn, got {spawn_calls}"
    assert len(results) == 6
    assert all(r is not None and r["status"] == "success" for r in results), results
    assert len(ckr._REMOTE_KERNELS) == 1
    assert next(iter(ckr._REMOTE_KERNELS.values())).attached == 0

    # Verify _acquire_remote_kernel bumps attached atomically before returning.
    k, _reused, _reset, _lost = ckr._acquire_remote_kernel(
        env, "ssh", "r2-atomic", "r2-atomic", frozenset(), reset=False, idle_exit=1800
    )
    assert k.attached == 1
    assert k.pid == ""  # pending placeholder
    with ckr._REGISTRY.lock:
        k.attached -= 1


def test_remote_concurrent_cell_queued_on_exiting_kernel_retries_fresh(tmp_path):
    local_env = _LocalDirEnv(tmp_path)

    def _local_write(_env, path, content, atomic=False, check=False):
        p = Path(path)
        tmp_p = p.with_suffix(".tmp")
        tmp_p.write_text(content, encoding="utf-8")
        os.replace(tmp_p, p)

    results: list[dict | None] = []
    cell1_running = threading.Event()
    cell2_attached = threading.Event()
    orig_acquire = ckr._acquire_remote_kernel
    orig_run_cell = ckr._run_remote_cell

    def _tracking_acquire(*args, **kwargs):
        res = orig_acquire(*args, **kwargs)
        if cell1_running.is_set():
            cell2_attached.set()
        return res

    def _tracking_run_cell(kernel, code, timeout, is_interrupted=None):
        if not cell1_running.is_set():
            cell1_running.set()
            cell2_attached.wait(timeout=5)
        return orig_run_cell(kernel, code, timeout, is_interrupted=is_interrupted)

    with patch.object(ckr, "_remote_write", side_effect=_local_write), \
         patch("tools.code_execution_tool._rpc_poll_loop"), \
         patch("tools.code_execution_tool._env_temp_dir", return_value=str(tmp_path)):
        warm = ckr.execute_in_remote_kernel(
            "x = 1", env=local_env, env_type="ssh", task_env_id="r2-rem-race",
            sandbox_tools=frozenset(), timeout=10, max_tool_calls=5, reset=False,
        )
        assert warm is not None and warm["status"] == "success"

        def _c1():
            results.append(ckr.execute_in_remote_kernel(
                "import sys; sys.exit(0)",
                env=local_env, env_type="ssh", task_env_id="r2-rem-race",
                sandbox_tools=frozenset(), timeout=10, max_tool_calls=5, reset=False,
            ))

        def _c2():
            cell1_running.wait(timeout=5)
            results.append(ckr.execute_in_remote_kernel(
                'print("REM_SURVIVED")',
                env=local_env, env_type="ssh", task_env_id="r2-rem-race",
                sandbox_tools=frozenset(), timeout=10, max_tool_calls=5, reset=False,
            ))

        with patch.object(ckr, "_acquire_remote_kernel", side_effect=_tracking_acquire), \
             patch.object(ckr, "_run_remote_cell", side_effect=_tracking_run_cell):
            t1 = threading.Thread(target=_c1)
            t2 = threading.Thread(target=_c2)
            t1.start()
            t2.start()
            t1.join(timeout=15)
            t2.join(timeout=15)
    assert len(results) == 2
    assert all(r is not None and r["status"] == "success" for r in results), results
    assert any("REM_SURVIVED" in r.get("stdout", "") for r in results if r), results


# ---------------------------------------------------------------------------
# 4 & 9. _sh_result transport errors + is_alive() / is_interrupted() polling
# ---------------------------------------------------------------------------


def test_remote_poll_ignores_transient_ssh_error_with_nonzero_rc():
    polls = {"n": 0}

    class _FlakyEnv:
        def execute(self, cmd, cwd="/", timeout=15, stdin_data=None):
            if "test -f" in cmd and "cat " in cmd:
                polls["n"] += 1
                if polls["n"] == 1:
                    return {"output": "ssh: connect to host example port 22: Connection reset", "returncode": 255}
                return {"output": json.dumps({"id": "000001", "status": "ok", "stdout": "ok\n", "execution_count": 1}), "returncode": 0}
            if "kill -0" in cmd:
                return {"output": "ALIVE\n", "returncode": 0}
            return {"output": "", "returncode": 0}

    kernel = ckr.RemoteKernel(
        env=_FlakyEnv(), env_type="ssh", kernel_dir="/tmp/fake-flaky", pid="1234",
        rpc_token="tok", owner="r2-flaky",
    )
    with patch.object(ckr, "_remote_write"):
        status, payload = ckr._run_remote_cell(kernel, "print('ok')", timeout=5)
    assert status == "ok"
    assert payload["stdout"] == "ok\n"
    assert polls["n"] == 2

    # Nonzero returncode on is_alive must return False even if output contains ALIVE.
    class _BadAliveEnv:
        def execute(self, cmd, cwd="/", timeout=15, stdin_data=None):
            return {"output": "ALIVE (error text)", "returncode": 255}

    dead_k = ckr.RemoteKernel(
        env=_BadAliveEnv(), env_type="ssh", kernel_dir="/tmp/fake", pid="1234",
        rpc_token="tok", owner="r2-flaky",
    )
    assert dead_k.is_alive() is False


def test_remote_run_cell_detects_death_and_interrupt_without_hanging():
    class _DeadRunnerEnv:
        def execute(self, cmd, cwd="/", timeout=15, stdin_data=None):
            if "test -f" in cmd and "cat " in cmd:
                return {"output": "", "returncode": 1}
            if "kill -0" in cmd:
                return {"output": "", "returncode": 1}
            return {"output": "", "returncode": 0}

    dead_k = ckr.RemoteKernel(
        env=_DeadRunnerEnv(), env_type="ssh", kernel_dir="/tmp/fake-dead", pid="1234",
        rpc_token="tok", owner="r2-dead", _registered=True,
    )
    t0 = time.monotonic()
    with patch.object(ckr, "_remote_write"):
        status, _payload = ckr._run_remote_cell(dead_k, "import time; time.sleep(60)", timeout=30)
    assert status == "dead"
    assert time.monotonic() - t0 < 5.0

    # Interrupt callback stops polling promptly.
    calls = {"n": 0}

    def _interrupt_after_one():
        calls["n"] += 1
        return calls["n"] >= 2

    class _SlowEnv:
        def execute(self, cmd, cwd="/", timeout=15, stdin_data=None):
            if "test -f" in cmd and "cat " in cmd:
                return {"output": "", "returncode": 1}
            if "kill -0" in cmd:
                return {"output": "ALIVE\n", "returncode": 0}
            return {"output": "", "returncode": 0}

    int_k = ckr.RemoteKernel(
        env=_SlowEnv(), env_type="ssh", kernel_dir="/tmp/fake-int", pid="1234",
        rpc_token="tok", owner="r2-int", _registered=True,
    )
    t1 = time.monotonic()
    with patch.object(ckr, "_remote_write"):
        status2, _payload2 = ckr._run_remote_cell(
            int_k, "import time; time.sleep(60)", timeout=30, is_interrupted=_interrupt_after_one
        )
    assert status2 == "interrupted"
    assert time.monotonic() - t1 < 5.0

    # Race: runner wrote cell_res right before exiting (is_alive returns False).
    cat_calls = {"n": 0}

    class _ExitRaceEnv:
        def execute(self, cmd, cwd="/", timeout=15, stdin_data=None):
            if "test -f" in cmd and "cat " in cmd:
                cat_calls["n"] += 1
                if cat_calls["n"] == 1:
                    return {"output": "", "returncode": 1}
                return {"output": json.dumps({"id": "000001", "status": "exit", "exit_code": 0, "execution_count": 1}), "returncode": 0}
            if "kill -0" in cmd:
                return {"output": "", "returncode": 1}
            return {"output": "", "returncode": 0}

    race_k = ckr.RemoteKernel(
        env=_ExitRaceEnv(), env_type="ssh", kernel_dir="/tmp/fake-race-exit", pid="1234",
        rpc_token="tok", owner="r2-race-exit", _registered=True,
    )
    with patch.object(ckr, "_remote_write"):
        status3, payload3 = ckr._run_remote_cell(race_k, "import sys; sys.exit(0)", timeout=10)
    assert status3 == "exit"
    assert payload3["exit_code"] == 0


# ---------------------------------------------------------------------------
# 10. Remote kill() escalation & PID-reuse guard (real POSIX processes)
# ---------------------------------------------------------------------------


@pytest.mark.platforms("posix")
@pytest.mark.live_system_guard_bypass
def test_remote_kill_escalates_to_sigkill_and_guards_pid_reuse(tmp_path):
    local_env = _LocalDirEnv(tmp_path)
    # 1. PID-reuse guard: unrelated process must NEVER be killed.
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        decoy_dir = tmp_path / "decoy_kdir"
        decoy_dir.mkdir()
        decoy = ckr.RemoteKernel(
            env=local_env, env_type="ssh", kernel_dir=str(decoy_dir), pid=str(unrelated.pid),
            rpc_token="tok", owner="r2-decoy",
        )
        decoy.kill()
        assert unrelated.poll() is None, "PID-reuse guard failed: killed unrelated process!"
        assert not decoy_dir.exists()
    finally:
        unrelated.terminate()
        unrelated.wait(timeout=5)

    # 2. Real runner launched with setsid + </dev/null spawns a SIGTERM-ignoring child.
    kdir, cells, _runner_path, env = _stage_remote_runner(tmp_path, idle_exit=30.0)
    launch = (
        f"cd {shlex.quote(str(kdir))} && "
        "if command -v setsid >/dev/null 2>&1; then "
        "nohup setsid " + shlex.quote(sys.executable) + " kernel_runner.py </dev/null >runner.log 2>&1 & "
        "else nohup " + shlex.quote(sys.executable) + " kernel_runner.py </dev/null >runner.log 2>&1 & fi; "
        'echo "PID:$!"'
    )
    proc = subprocess.run(["bash", "-c", launch], env=env, capture_output=True, text=True, timeout=10, check=True)
    pid = next(line.strip()[4:].strip() for line in proc.stdout.splitlines() if line.startswith("PID:"))
    child_pid_file = tmp_path / "child.pid"
    (cells / "cell_req_000001.json").write_text(
        json.dumps({
            "id": "000001",
            "code": (
                "import subprocess, sys\n"
                "p = subprocess.Popen([sys.executable, '-c', "
                "'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'])\n"
                f"open({str(child_pid_file)!r}, 'w').write(str(p.pid))\n"
                "print('SPAWNED')\n"
            ),
        }),
        encoding="utf-8",
    )
    res = json.loads(_wait_for_file(cells / "cell_res_000001.json"))
    assert res["status"] == "ok"
    child_pid = int(_wait_for_file(child_pid_file).strip())

    def _pid_alive(p: int) -> bool:
        try:
            os.kill(p, 0)
            return True
        except ProcessLookupError:
            return False

    try:
        assert _pid_alive(int(pid))
        assert _pid_alive(child_pid)

        rk = ckr.RemoteKernel(
            env=local_env, env_type="ssh", kernel_dir=str(kdir), pid=pid,
            rpc_token="tok", owner="r2-kill",
        )
        rk.kill()
        assert any("kill -TERM" in c and "kill -KILL" in c for c in local_env.commands)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and (_pid_alive(int(pid)) or _pid_alive(child_pid)):
            time.sleep(0.05)
        assert not _pid_alive(int(pid)), "runner survived kill()"
        assert not _pid_alive(child_pid), "TERM-ignoring child survived kill() escalation"
        assert not kdir.exists()
    finally:
        for leftover in (int(pid), child_pid):
            try:
                os.kill(leftover, signal.SIGKILL)
            except ProcessLookupError:
                pass


# ---------------------------------------------------------------------------
# 14d. Local teardown() FD cleanup
# ---------------------------------------------------------------------------


def test_local_teardown_closes_pipes_rpc_conn_and_unlinks_socket():
    with _local_kernel_cfg():
        r = _run_local("x = 1", task_id="r2-fd")
        assert r["status"] == "success"
        kernel = next(iter(ck._KERNELS.values()))
        stdin, stdout, stderr = kernel.proc.stdin, kernel.proc.stdout, kernel.proc.stderr
        server_sock = kernel.server_sock
        sock_path = kernel.sock_path
        tmpdir = kernel.tmpdir

        # Connect a real RPC client so active_rpc_conn is live during teardown.
        client = None
        if sock_path:
            client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            client.connect(sock_path)
            deadline = time.monotonic() + 2.0
            while kernel.active_rpc_conn is None and time.monotonic() < deadline:
                time.sleep(0.02)
            assert kernel.active_rpc_conn is not None
            active_conn = kernel.active_rpc_conn
        else:
            active_conn = None

        try:
            ck.shutdown_all_kernels()
            assert stdin.closed
            assert stdout.closed
            assert stderr.closed
            assert server_sock.fileno() == -1
            if active_conn is not None:
                assert active_conn.fileno() == -1
            if sock_path:
                assert not os.path.exists(sock_path)
            assert not os.path.exists(tmpdir)
            # Idempotent second teardown.
            kernel.teardown()
        finally:
            if client is not None:
                client.close()


# ---------------------------------------------------------------------------
# 12. _lifecycle_limits() & _background_reaper()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_val",
    [True, False, 0, -5, float("inf"), float("-inf"), float("nan"), "inf", "nan", "abc", None],
)
def test_lifecycle_limits_rejects_invalid_values(bad_val):
    cfg = {"max_session_kernels": bad_val, "kernel_idle_timeout": bad_val}
    with patch("tools.code_execution_tool._load_config", return_value=cfg):
        cap, idle = ck._lifecycle_limits()
    assert cap == ck.DEFAULT_MAX_SESSION_KERNELS
    assert idle == ck.DEFAULT_KERNEL_IDLE_TIMEOUT


def test_lifecycle_limits_accepts_valid_values():
    cfg = {"max_session_kernels": "3", "kernel_idle_timeout": 120.0}
    with patch("tools.code_execution_tool._load_config", return_value=cfg):
        assert ck._lifecycle_limits() == (3, 120)


def test_background_reaper_survives_lifecycle_limits_errors():
    calls = {"limits": 0, "reap": 0}

    def _flaky_limits():
        calls["limits"] += 1
        if calls["limits"] == 1:
            raise RuntimeError("transient config failure")
        if calls["limits"] == 2:
            return (4, 10**500)  # triggers OverflowError on float division
        return (4, 1800)

    def _counting_reap():
        calls["reap"] += 1
        if calls["reap"] >= 3:
            raise SystemExit("stop-loop")

    with patch.object(ck, "_lifecycle_limits", side_effect=_flaky_limits), \
         patch.object(ck, "_reap_once", side_effect=_counting_reap), \
         patch.object(ck.time, "sleep"):
        with pytest.raises(SystemExit, match="stop-loop"):
            ck._background_reaper()
    assert calls["limits"] == 3
    assert calls["reap"] == 3


# ---------------------------------------------------------------------------
# 14a, 14b, 14c, 14e. Parity & cleanup checks
# ---------------------------------------------------------------------------


def test_cell_authority_isolates_per_cell_counters_and_logs():
    a1 = ck.CellAuthority("t1")
    a2 = ck.CellAuthority("t2")
    a1.tool_call_counter[0] = 5
    a1.tool_call_log.append({"tool": "web_search", "error": "boom"})
    assert a2.tool_call_counter[0] == 0
    assert list(a2.tool_call_log) == []


def test_cell_result_uses_already_sanitized_and_rejects_bad_execution_count():
    kernel = ck.SessionKernel(("r2-parity", "project", sys.executable, ()))
    seen: dict = {}
    import tools.code_execution_tool as cet

    orig_truncate = cet._truncate_stdout_text

    def _spy(text, env=None, *, already_sanitized=False):
        seen["already_sanitized"] = already_sanitized
        return orig_truncate(text, env, already_sanitized=already_sanitized)

    with patch.object(cet, "_truncate_stdout_text", side_effect=_spy):
        for bad_count in (True, False, "not-an-int", ["x"], float("inf")):
            res = ck._cell_result(
                kernel, kernel.key, "success",
                {"status": "ok", "stdout": "hi\n", "execution_count": bad_count},
                timeout=5, sandbox_tools=frozenset(), reused=True,
                state_reset=False, exec_start=time.monotonic(),
            )
            assert res["status"] == "success"
    assert seen["already_sanitized"] is True


def test_remote_run_attached_cell_coerces_non_string_fields():
    class _OkEnv:
        def execute(self, cmd, cwd="/", timeout=15, stdin_data=None):
            if "test -f" in cmd and "cat " in cmd:
                return {"output": json.dumps({
                    "id": "000001", "status": "error", "stdout": None, "stderr": 123,
                    "traceback": "   \n  ", "execution_count": 1,
                }), "returncode": 0}
            return {"output": "", "returncode": 0}

    kernel = ckr.RemoteKernel(
        env=_OkEnv(), env_type="ssh", kernel_dir="/tmp/fake-coerce", pid="1234",
        rpc_token="tok", owner="r2-coerce", _registered=True,
    )
    key = ckr._kernel_key("r2-coerce", "ssh", "r2-coerce", frozenset())
    ckr._REMOTE_KERNELS[key] = kernel
    with patch.object(ckr, "_remote_write"), \
         patch("tools.code_execution_tool._rpc_poll_loop"):
        res = ckr._run_attached_cell(
            kernel, key, "1/0", env=_OkEnv(), task_env_id="r2-coerce",
            sandbox_tools=frozenset(), timeout=5, max_tool_calls=5,
            reused=True, state_reset=False, lost_why="",
        )
    assert res["status"] == "error"
    assert res["stdout"] == ""
    assert res["stderr"] == "123"
    assert "error" not in res  # whitespace-only traceback does not IndexError
