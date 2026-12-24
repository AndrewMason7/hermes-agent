"""Regression tests for execute_code hardening fixes."""

from __future__ import annotations

import json
import os
import threading
import time
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import pytest

from tools import code_execution_env as cenv
from tools import code_execution_rpc as rpc
from tools import code_execution_tool as cet
from tools import code_kernel as ck
from tools import code_kernel_remote as ckr
from tools.arg_coercion import coerce_tool_args


class _RemoteCellEnv:
    def __init__(self, body: str):
        self._body = body

    def execute(self, cmd: str, timeout=None, cwd=None, stdin_data=None):
        if "command -v python3" in cmd:
            return {"output": "OK", "returncode": 0}
        if "cat " in cmd and "cell_res_" in cmd:
            return {"output": self._body, "returncode": 0}
        return {"output": "", "returncode": 0}


@pytest.mark.parametrize("body,expected_status", [
    ("[]", "error"),
    ('"just-a-string"', "error"),
    ('{"status":"ok","execution_count":"nope"}', "success"),
    ('{"status":"ok","execution_count":true}', "success"),
])
def test_remote_post_exec_parse_failure_does_not_double_execute(body, expected_status):
    """Post-execution malformed cell responses must not trigger _run_remote_per_call."""
    fake_env = _RemoteCellEnv(body)
    fake_kernel = ckr.RemoteKernel(
        env=fake_env, env_type="ssh", kernel_dir="/tmp/fake-k", pid="12345",
        rpc_token="tok", owner="test", execution_count=3, cell_seq=0,
    )
    per_call = []
    with patch.object(cet, "_get_or_create_env", return_value=(fake_env, "ssh")), \
         patch.object(cet, "_load_config", return_value={"timeout": 5, "max_tool_calls": 5}), \
         patch.object(cet, "_run_remote_per_call", side_effect=lambda *a, **kw: per_call.append(1) or "{}"), \
         patch.object(ckr, "_acquire_remote_kernel", return_value=(fake_kernel, True, False, "")), \
         patch.object(ckr, "_remote_write", return_value=True):
        out = json.loads(cet._execute_remote("print('once')", task_id="t1", enabled_tools=[], reset=False))
    assert per_call == []
    assert out["status"] == expected_status
    assert "exit_code" in out


def test_remote_kernel_lock_serializes_concurrent_cells():
    """Two concurrent execute_in_remote_kernel calls on one kernel must never overlap."""
    fake_env = _RemoteCellEnv('{"status":"ok","execution_count":1}')
    kernel = ckr.RemoteKernel(
        env=fake_env, env_type="ssh", kernel_dir="/tmp/fake-k", pid="12345",
        rpc_token="tok", owner="test",
    )
    in_flight = 0
    max_in_flight = 0
    state_lock = threading.Lock()
    first_entered = threading.Event()
    release_first = threading.Event()

    def _gated_cell(k, key, code, **kw):
        nonlocal in_flight, max_in_flight
        with state_lock:
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            is_first = code == "cell-0"
        if is_first:
            first_entered.set()
            release_first.wait(timeout=2.0)
        with state_lock:
            in_flight -= 1
        return {"status": "success", "stdout": code, "stderr": "", "traceback": "",
                "tool_calls_made": 0, "kernel": {"remote": True}}

    with patch.object(ckr, "_acquire_remote_kernel", return_value=(kernel, True, False, "")), \
         patch.object(ckr, "_run_attached_cell", side_effect=_gated_cell):
        t0 = threading.Thread(
            target=ckr.execute_in_remote_kernel,
            args=("cell-0",),
            kwargs=dict(env=fake_env, env_type="ssh", task_env_id="t1",
                        sandbox_tools=frozenset(), timeout=5, max_tool_calls=5, reset=False),
        )
        t1 = threading.Thread(
            target=ckr.execute_in_remote_kernel,
            args=("cell-1",),
            kwargs=dict(env=fake_env, env_type="ssh", task_env_id="t1",
                        sandbox_tools=frozenset(), timeout=5, max_tool_calls=5, reset=False),
        )
        t0.start()
        assert first_entered.wait(timeout=2.0)
        t1.start()
        # Give t1 a chance to attempt acquiring kernel.lock while t0 holds it.
        t1.join(timeout=0.05)
        assert t1.is_alive()
        release_first.set()
        t0.join(timeout=5)
        t1.join(timeout=5)
    assert max_in_flight == 1


def test_rpc_poll_loop_consumes_request_before_dispatch_preventing_replay():
    """If _remote_write fails after dispatch, the request must already be gone."""
    stop_ev = threading.Event()
    state = {"req_present": True, "dispatches": 0, "writes": 0}

    class _ReplayEnv:
        def execute(self, cmd: str, cwd=None, timeout=None):
            if cmd.startswith("ls "):
                if not state["req_present"]:
                    stop_ev.set()
                    return {"output": "", "returncode": 0}
                return {"output": "/tmp/rpc/req_000001\n", "returncode": 0}
            if cmd.startswith(("cat ", "test -f ")):
                return {"output": json.dumps({"tool": "read_file", "args": {"path": "x"}, "seq": 1, "token": "tok"}),
                        "returncode": 0}
            if cmd.startswith("rm -f "):
                state["req_present"] = False
                return {"output": "", "returncode": 0}
            return {"output": "", "returncode": 0}

    def _dispatch(name, args):
        state["dispatches"] += 1
        assert state["req_present"] is False
        return json.dumps({"ok": True})

    def _fail_write(*a, **kw):
        state["writes"] += 1
        raise RuntimeError("write failed")

    with patch.object(rpc, "_remote_write", side_effect=_fail_write), \
         patch.object(rpc, "_default_dispatch", return_value=_dispatch):
        rpc._rpc_poll_loop(_ReplayEnv(), "/tmp/rpc", "t1", [], [0], 5, frozenset(["read_file"]), stop_ev, "tok")

    assert state["dispatches"] == 1
    assert state["writes"] == 1
    assert state["req_present"] is False


@pytest.mark.parametrize("bad_req", [[], "hi", 123, None])
def test_rpc_token_ok_and_handle_request_reject_non_dict_json(bad_req):
    assert rpc._rpc_token_ok(bad_req, "tok") is False
    out = json.loads(rpc._handle_rpc_request(
        bad_req, allowed_tools=frozenset(["read_file"]), tool_call_counter=[0],
        max_tool_calls=5, dispatch=lambda n, a: "{}", tool_call_log=[], call_start=0.0, where="test",
    ))
    assert "error" in out


def test_rpc_handle_request_rejects_unhashable_tool_name():
    out = json.loads(rpc._handle_rpc_request(
        {"tool": ["read_file"], "args": {}, "token": "tok"},
        allowed_tools=frozenset(["read_file"]), tool_call_counter=[0],
        max_tool_calls=5, dispatch=lambda n, a: "{}", tool_call_log=[], call_start=0.0, where="test",
    ))
    assert "error" in out


@pytest.mark.parametrize("seq,should_dispatch", [
    (0, True),
    (42, True),
    (True, False),
    (False, False),
    (-1, False),
    (1_000_000, False),
    (10**20, False),
])
def test_rpc_poll_loop_seq_validation(seq, should_dispatch):
    stop_ev = threading.Event()
    state = {"req": True, "dispatched": 0}

    class _SeqEnv:
        def execute(self, cmd, cwd=None, timeout=None):
            if cmd.startswith("ls "):
                if not state["req"]:
                    stop_ev.set()
                    return {"output": "", "returncode": 0}
                return {"output": "/tmp/rpc/req_000001\n", "returncode": 0}
            if cmd.startswith(("cat ", "test -f ")):
                return {"output": json.dumps({"tool": "read_file", "args": {}, "seq": seq, "token": "tok"}),
                        "returncode": 0}
            if cmd.startswith("rm -f "):
                state["req"] = False
                return {"output": "", "returncode": 0}
            return {"output": "", "returncode": 0}

    def _d(n, a):
        state["dispatched"] += 1
        return "{}"

    with patch.object(rpc, "_remote_write", return_value=None), \
         patch.object(rpc, "_default_dispatch", return_value=_d):
        rpc._rpc_poll_loop(_SeqEnv(), "/tmp/rpc", "t1", [], [0], 5, frozenset(["read_file"]), stop_ev, "tok")

    assert state["dispatched"] == (1 if should_dispatch else 0)
    assert state["req"] is False


def test_scrub_child_env_blocks_overmatched_prefixes_while_preserving_safe_names():
    source = {
        "PATH": "/usr/bin", "PATHEXT": ".EXE", "HOME": "/home/u", "USER": "u",
        "USERPROFILE": r"C:\Users\u", "CONDA_PREFIX": "/opt/conda",
        "LC_ALL": "C.UTF-8", "XDG_CACHE_HOME": "/tmp/xdg",
        "USER_EMAIL": "u@example.com", "HOME_ASSISTANT_URL": "http://ha.local",
        "PATH_CUSTOM_FLAG": "1", "TERMINAL_EXTRA": "x", "CONDA_PRIVATE": "y",
    }
    scrubbed = cenv._scrub_child_env(source, is_passthrough=lambda _: False, is_windows=False)
    for expected in ("PATH", "PATHEXT", "HOME", "USER", "USERPROFILE", "CONDA_PREFIX", "LC_ALL", "XDG_CACHE_HOME"):
        assert expected in scrubbed
    for blocked in ("USER_EMAIL", "HOME_ASSISTANT_URL", "PATH_CUSTOM_FLAG", "TERMINAL_EXTRA", "CONDA_PRIVATE"):
        assert blocked not in scrubbed


@pytest.mark.parametrize("raw,expected", [
    (False, False), (True, True),
    ("false", False), ("0", False), ("no", False), ("off", False),
    ("true", True), ("1", True), ("yes", True), ("on", True),
])
def test_execute_code_handler_parses_reset_strictly(raw, expected):
    captured = {}
    coerced = coerce_tool_args("execute_code", {"code": "print(1)", "reset": raw})
    with patch.object(cet, "execute_code", side_effect=lambda **kw: (captured.update(kw), '{"status":"ok"}')[1]):
        cet._execute_code_handler(coerced)
    assert captured["reset"] is expected


@pytest.mark.parametrize("raw", ["nope", 2, []])
def test_execute_code_handler_rejects_unrecognized_reset(raw):
    called = []
    with patch.object(cet, "execute_code", side_effect=lambda **kw: called.append(kw) or '{"status":"ok"}'):
        out = json.loads(cet._execute_code_handler({"code": "print(1)", "reset": raw}))
    assert "error" in out
    assert called == []


@pytest.mark.parametrize("cfg", [
    {"timeout": None}, {"timeout": "60"}, {"timeout": 0}, {"timeout": False},
    {"max_tool_calls": None}, {"max_tool_calls": 0}, {"max_tool_calls": True},
])
def test_execute_code_normalizes_invalid_limits(cfg):
    captured = {}
    with patch.object(cet, "_load_config", return_value=cfg), \
         patch("approval.gate.check_execute_code_guard", return_value={"approved": True}), \
         patch("terminal_backends.terminal_scope.enforce_no_refusal", return_value=None), \
         patch("gateway.systemd_scope._is_supervised_gateway_process", return_value=False), \
         patch("tools.terminal_tool._get_env_config", return_value={"env_type": "local"}), \
         patch.object(ck, "execute_in_session_kernel",
                      side_effect=lambda code, **kw: (captured.update(kw), '{"status":"ok"}')[1]):
        cet.execute_code("print(1)")
    assert captured["timeout"] == cet.DEFAULT_TIMEOUT
    assert captured["max_tool_calls"] == cet.DEFAULT_MAX_TOOL_CALLS


def test_clean_output_redacts_once_and_labels_char_cap(tmp_path):
    calls = []
    orig_san = cet._sanitize_output_text

    def _counting(t):
        calls.append(1)
        return orig_san(t)

    big = "a" * (cet.MAX_STDOUT_BYTES + 1000)
    with patch.object(cet, "_sanitize_output_text", side_effect=_counting), \
         patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}):
        _, meta = cet._clean_output(big)
    assert len(calls) == 1
    assert meta["stdout_truncated"] is True

    with patch.object(cet, "MAX_SPILLED_STDOUT_BYTES", 100), \
         patch.dict(os.environ, {"HERMES_HOME": str(tmp_path)}):
        spill = cet._spill_full_stdout("x" * 250)
    assert spill is not None
    assert "100 chars" in Path(spill).read_text(encoding="utf-8-sig")


def test_kernel_runner_pops_sentinel_and_stdout_reader_guards_frames():
    assert 'os.environ.pop("HERMES_KERNEL_SENTINEL")' in ck.KERNEL_RUNNER_SOURCE
    sentinel = "__M__"
    marker = ("\n" + sentinel + " ").encode("utf-8")
    stream = BytesIO(
        marker + b"-1\n" + marker + b"2\n[]rest"
    )

    class _Proc:
        stdout = stream

    k = ck.SessionKernel(("test",))
    k.proc = _Proc()
    k.sentinel = sentinel
    ck._stdout_reader(k)
    assert k.response_q.get(timeout=1) == {"status": "protocol-error"}
    assert "rest" in k.raw.drain()


@pytest.mark.parametrize("status,expected_exit", [("success", 0), ("error", 1), ("timeout", -1)])
def test_finish_remote_kernel_result_includes_exit_code(status, expected_exit):
    with patch.object(cet, "_clean_output", side_effect=lambda t, env=None: (t, {})):
        out = json.loads(cet._finish_remote_kernel_result(
            {"status": status, "stdout": "", "stderr": "", "traceback": "",
             "tool_calls_made": 0, "kernel": {"remote": True}},
            timeout=30, exec_start=time.monotonic(),
        ))
    assert out["exit_code"] == expected_exit
