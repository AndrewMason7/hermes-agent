"""Performance and safety-preservation regression tests for execute_code optimizations."""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import threading
import time
from unittest.mock import patch

import pytest

import cron.lifecycle_guard as lg
import tools.code_execution_env as cenv
import tools.code_execution_rpc as rpc
import tools.code_execution_tool as cet
import tools.code_kernel as ck
import tools.code_kernel_remote as ckr
from terminal_backends.local import LocalEnvironment
from tools.code_execution_lifecycle import lifecycle_guard_rejection


class _CountingEnv:
    """Delegate env.execute() to a real LocalEnvironment while counting RTTs."""

    def __init__(self, inner: LocalEnvironment):
        self._inner = inner
        self.calls: list[str] = []
        self._lock = threading.Lock()

    def get_temp_dir(self) -> str:
        return self._inner.get_temp_dir()

    def reset_count(self) -> None:
        with self._lock:
            self.calls.clear()

    @property
    def call_count(self) -> int:
        with self._lock:
            return len(self.calls)

    def execute(self, cmd: str, *args, **kwargs):
        with self._lock:
            self.calls.append(cmd)
        return self._inner.execute(cmd, *args, **kwargs)


class _BashTransport:
    """Real POSIX bash transport with 0ms network RTT and call counting."""

    def __init__(self, tmp_dir: str):
        self._tmp_dir = tmp_dir
        self.calls: list[str] = []
        self._lock = threading.Lock()

    def get_temp_dir(self) -> str:
        return self._tmp_dir

    def reset_count(self) -> None:
        with self._lock:
            self.calls.clear()

    @property
    def call_count(self) -> int:
        with self._lock:
            return len(self.calls)

    def execute(self, cmd: str, cwd: str = "/", timeout: int = 30, stdin_data: str | None = None):
        with self._lock:
            self.calls.append(cmd)
        res = subprocess.run(
            ["bash", "-c", cmd], cwd=cwd, timeout=timeout,
            input=stdin_data or "", capture_output=True, text=True, check=False,
        )
        return {"output": res.stdout, "returncode": res.returncode}


@pytest.mark.platforms("posix")
def test_remote_warm_cell_low_rtt_and_skips_python3_precheck(tmp_path):
    ckr.shutdown_all_remote_kernels()
    env = _BashTransport(str(tmp_path))
    task_id = "perf-remote-warm"
    try:
        with patch("tools.code_execution_tool._get_or_create_env", return_value=(env, "ssh")):
            cold = json.loads(cet._execute_remote("x = 41\nprint(x)", task_id, ["read_file"], reset=True))
            assert cold["status"] == "success", cold
            assert "41" in cold["output"]
            assert cold["kernel"]["reused"] is False

            # Warm repeat must skip `command -v python3` and finish in <= 3 calls and < 120ms.
            env.reset_count()
            t0 = time.perf_counter()
            warm = json.loads(cet._execute_remote("print(x + 1)", task_id, ["read_file"], reset=False))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert warm["status"] == "success", warm
            assert "42" in warm["output"]
            assert warm["kernel"]["reused"] is True
            assert not any("command -v python3" in c for c in env.calls), env.calls
            assert env.call_count <= 3, f"expected <= 3 calls, got {env.call_count}: {env.calls}"
            assert elapsed_ms < 120.0, f"expected < 120ms at 0ms RTT, got {elapsed_ms:.1f}ms ({env.call_count} calls)"
    finally:
        ckr.shutdown_all_remote_kernels()


@pytest.mark.platforms("posix")
def test_remote_5x_rpc_low_rtt():
    ckr.shutdown_all_remote_kernels()
    env = _CountingEnv(LocalEnvironment(cwd="/", timeout=30))
    task_id = "perf-remote-rpc"
    try:
        first = ckr.execute_in_remote_kernel(
            "print('ready')", env=env, env_type="local", task_env_id=task_id,
            sandbox_tools=frozenset({"read_file"}), timeout=30, max_tool_calls=10, reset=True,
        )
        assert first is not None and first["status"] == "success"
        env.reset_count()
        with patch("tools.code_execution_rpc._default_dispatch", return_value=lambda _n, _a: '{"ok":true}'):
            res = ckr.execute_in_remote_kernel(
                'from hermes_tools import read_file\n'
                'for i in range(5): assert read_file(f"f{i}") == {"ok": True}\n'
                'print("done")',
                env=env, env_type="local", task_env_id=task_id,
                sandbox_tools=frozenset({"read_file"}), timeout=30, max_tool_calls=10, reset=False,
            )
        assert res is not None and res["status"] == "success", res
        assert res["tool_calls_made"] == 5
        assert env.call_count <= 18, f"expected <= 18 calls for 5x RPC, got {env.call_count}"
    finally:
        ckr.shutdown_all_remote_kernels()


@pytest.mark.platforms("posix")
def test_remote_batch_rpc_guards_symlink_fifo_oversize_and_rm_failure(tmp_path, monkeypatch):
    rpc_dir = tmp_path / "rpc"
    rpc_dir.mkdir()
    monkeypatch.setattr(rpc, "MAX_RPC_REQUEST_BYTES", 512)

    secret = tmp_path / "secret.txt"
    secret.write_text("do-not-read", encoding="utf-8")
    os.mkfifo(rpc_dir / "req_000001_fifo")
    (rpc_dir / "req_000002_sym").symlink_to(secret)
    (rpc_dir / "req_000003_big").write_text("x" * 1024, encoding="utf-8")
    (rpc_dir / "req_000004_bad").write_text("{not-json", encoding="utf-8")
    (rpc_dir / "req_000005_valid").write_text(
        json.dumps({"tool": "read_file", "args": {"path": "ok"}, "seq": 5, "token": "tok"}),
        encoding="utf-8",
    )

    stop_ev = threading.Event()
    dispatched: list[str] = []
    polls = {"n": 0}

    class _BashEnv:
        def execute(self, cmd, cwd="/", timeout=15, stdin_data=None):
            res = subprocess.run(
                ["bash", "-c", cmd], cwd=cwd, timeout=timeout,
                input=stdin_data or "", capture_output=True, text=True, check=False,
            )
            if rpc._RPC_BATCH_MARKER in cmd:
                polls["n"] += 1
                if polls["n"] >= 2:
                    stop_ev.set()
            return {"output": res.stdout, "returncode": res.returncode}

    with patch.object(rpc, "_default_dispatch", return_value=lambda n, _a: (dispatched.append(n), '{"ok":true}')[1]):
        rpc._rpc_poll_loop(_BashEnv(), str(rpc_dir), "t", [], [0], 5, frozenset({"read_file"}), stop_ev, "tok")

    assert secret.read_text(encoding="utf-8") == "do-not-read"
    assert dispatched == ["read_file"]
    assert not any(p.name.startswith("req_") for p in rpc_dir.iterdir())
    assert (rpc_dir / "res_000005").exists()

    # Verify RM_FAIL on batch path strictly refuses dispatch.
    stop_ev2 = threading.Event()
    dispatched2: list[str] = []
    import base64

    pf = base64.b64encode(b"/tmp/rpc/req_000009").decode("ascii")
    payload = base64.b64encode(
        json.dumps({"tool": "read_file", "args": {}, "seq": 9, "token": "tok"}).encode("utf-8")
    ).decode("ascii")

    class _BatchRmFailEnv:
        def execute(self, cmd, cwd="/", timeout=15, stdin_data=None):
            stop_ev2.set()
            return {"output": f"{rpc._RPC_BATCH_MARKER}\nDATA {pf} {payload}\nRM_FAIL {pf}\n", "returncode": 0}

    with patch.object(rpc, "_default_dispatch", return_value=lambda n, _a: (dispatched2.append(n), "{}")[1]):
        rpc._rpc_poll_loop(_BatchRmFailEnv(), "/tmp/rpc", "t", [], [0], 5, frozenset({"read_file"}), stop_ev2, "tok")

    assert dispatched2 == []


def test_local_cold_kernel_lazy_imports_traceback_and_formats_errors():
    ck.shutdown_all_kernels()
    try:
        clean = json.loads(ck.execute_in_session_kernel(
            'import sys; print("traceback" in sys.modules)',
            task_id="perf-local-lazy", mode="strict", child_python=sys.executable,
            child_cwd="", sandbox_tools=frozenset(), timeout=30, max_tool_calls=5,
            reset=True, is_interrupted=lambda: False,
        ))
        assert clean["status"] == "success", clean
        assert clean["output"].strip() == "False"

        err = json.loads(ck.execute_in_session_kernel(
            "raise ValueError('lazy-boom')",
            task_id="perf-local-lazy", mode="strict", child_python=sys.executable,
            child_cwd="", sandbox_tools=frozenset(), timeout=30, max_tool_calls=5,
            reset=False, is_interrupted=lambda: False,
        ))
        assert err["status"] == "error"
        assert "Traceback (most recent call last):" in err["error"]
        assert "ValueError: lazy-boom" in err["error"]
    finally:
        ck.shutdown_all_kernels()


def test_cold_venv_probe_runs_single_subprocess(tmp_path):
    py_link = tmp_path / "python3"
    py_link.symlink_to(sys.executable)
    cenv._usable_python_cache.clear()
    cenv._python_prefix_cache.clear()
    orig_run = subprocess.run
    count = {"n": 0}

    def _counting_run(*args, **kwargs):
        count["n"] += 1
        return orig_run(*args, **kwargs)

    try:
        with patch("subprocess.run", side_effect=_counting_run):
            assert cenv._is_usable_python(str(py_link)) is True
            # A symlink outside the venv's bin/ loses pyvenv.cfg and reports base_prefix.
            assert cenv._python_environment_prefix(str(py_link)) == os.path.realpath(sys.base_prefix)
        assert count["n"] == 1
    finally:
        cenv._usable_python_cache.clear()
        cenv._python_prefix_cache.clear()


def test_execute_code_caches_gateway_probe_and_config_load(tmp_path, monkeypatch):
    pid_file = tmp_path / "gateway.pid"
    pid_file.write_text(str(os.getpid()), encoding="utf-8")
    monkeypatch.setattr("gateway.status._get_pid_path", lambda: pid_file)
    monkeypatch.setattr(cet, "_gateway_probe_cache", None)

    probe_calls = {"n": 0}
    cfg_calls = {"n": 0}
    real_run_bounded = __import__("agent.deadline", fromlist=["run_bounded_sync"]).run_bounded_sync
    bounded_calls = {"n": 0}

    def _probe():
        probe_calls["n"] += 1
        return False

    def _cfg():
        cfg_calls["n"] += 1
        return {"mode": "strict", "timeout": 30, "max_tool_calls": 5}

    def _counting_bounded(fn, timeout, **kw):
        bounded_calls["n"] += 1
        return real_run_bounded(fn, timeout, **kw)

    monkeypatch.setattr("gateway.systemd_scope._is_supervised_gateway_process", _probe)
    monkeypatch.setattr(cet, "_load_config", _cfg)
    monkeypatch.setattr("agent.deadline.run_bounded_sync", _counting_bounded)
    monkeypatch.setattr("approval.gate.check_execute_code_guard", lambda *a, **kw: {"approved": True})
    monkeypatch.setattr("tools.terminal_tool._get_env_config", lambda: {"env_type": "local", "cwd": "/"})
    monkeypatch.setattr("tools.terminal_tool.resolve_task_overrides", lambda _t: {})
    monkeypatch.setattr("terminal_backends.hosted_scope.hosted_scope", lambda: None)
    monkeypatch.setattr("tools.code_kernel.execute_in_session_kernel", lambda *a, **kw: '{"status":"success","output":"ok"}')

    assert json.loads(cet.execute_code("print(1)", task_id="cache-test"))["status"] == "success"
    assert bounded_calls["n"] == 1
    assert cfg_calls["n"] == 1

    # Warm repeat: cached verdict, no run_bounded_sync thread spawn, still 1 _load_config() call.
    assert json.loads(cet.execute_code("print(2)", task_id="cache-test"))["status"] == "success"
    assert bounded_calls["n"] == 1
    assert cfg_calls["n"] == 2

    # Bump PID file mtime -> must re-probe.
    st = os.stat(pid_file)
    os.utime(pid_file, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    assert json.loads(cet.execute_code("print(3)", task_id="cache-test"))["status"] == "success"
    assert bounded_calls["n"] == 2
    assert cfg_calls["n"] == 3


def test_lifecycle_guard_fast_and_blocks_commands():
    script_200 = "\n".join(f"def fn_{i}(x):\n    return x + {i}\n" for i in range(200))
    assert lifecycle_guard_rejection(script_200) is None
    t0 = time.perf_counter()
    for _ in range(20):
        assert lifecycle_guard_rejection(script_200) is None
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
    assert avg_ms < 6.0, f"expected < 6ms avg on 200-def script, got {avg_ms:.2f}ms"

    # Still blocks every lifecycle command class.
    assert lifecycle_guard_rejection('import os; os.system("hermes gateway restart")') is not None
    assert lifecycle_guard_rejection('import subprocess; subprocess.run(["systemctl", "restart", "hermes-gateway.service"])') is not None
    assert lifecycle_guard_rejection('import subprocess; subprocess.run(["launchctl", "bootout", "gui/501/ai.hermes.gateway"])') is not None
    assert lifecycle_guard_rejection('import subprocess; subprocess.run(["pkill", "-9", "python3"])') is not None

    # _executable_name matches Path(token).name edge cases.
    assert lg._executable_name(".") == "."
    assert lg._executable_name("..") == ".."
    assert lg._executable_name("/") == "/"
    assert lg._executable_name("/usr/bin/launchctl/") == "launchctl"
    assert lg._executable_name("./helper.sh") == "helper.sh"
    assert lg._executable_name(r"C:\Windows\System32\cmd.exe") == "cmd.exe"
    assert lg._executable_name("launchctl") == "launchctl"
    assert stat.S_ISDIR(os.stat("/").st_mode)
