"""Regression and performance tests for process_registry and process_identity optimizations."""

import io
import json
import shlex
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from tests.waiting import wait_until
from hermes_cli import process_identity
import terminal_backends.process_registry as pr_mod
from terminal_backends.process_registry import ProcessRegistry, ProcessSession
import terminal_backends.process_registry_checkpoint as ckpt_mod
import terminal_backends.process_registry_termination as term_mod


def _session(sid: str, command: str = "echo ok", **kwargs) -> ProcessSession:
    return ProcessSession(id=sid, command=command, task_id="task", started_at=time.time(), **kwargs)


# ---------------------------------------------------------------------------
# 1. Single _spawn_env() per spawn_local()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("restore_login_path", [False, True])
def test_spawn_local_calls_spawn_env_once_pipe(tmp_path, monkeypatch, restore_login_path):
    registry = ProcessRegistry()
    calls = 0
    real_spawn_env = registry._spawn_env

    def counting_spawn_env(env_vars):
        nonlocal calls
        calls += 1
        return real_spawn_env(env_vars)

    monkeypatch.setattr(registry, "_spawn_env", counting_spawn_env)
    monkeypatch.setattr(registry, "_write_checkpoint", lambda *_a, **_k: None)

    session = registry.spawn_local(
        shlex.join([sys.executable, "-c", "print('ok')"]),
        cwd=str(tmp_path),
        restore_login_path=restore_login_path,
    )
    try:
        assert session._completion_event.wait(10)
        assert calls == 1, f"expected 1 _spawn_env call (restore_login_path={restore_login_path}), got {calls}"
    finally:
        registry.kill_all(source="test")


def test_spawn_local_pty_fallback_calls_spawn_env_once_without_mutation(tmp_path, monkeypatch):
    registry = ProcessRegistry()
    calls = 0
    real_spawn_env = registry._spawn_env
    captured_env = {}

    def counting_spawn_env(env_vars):
        nonlocal calls
        calls += 1
        env = real_spawn_env(env_vars)
        env.pop("GIT_PAGER", None)
        env.pop("PAGER", None)
        captured_env["ref"] = env
        return env

    class _FailingPty:
        @staticmethod
        def spawn(_argv, *, cwd, env, dimensions):
            assert env is not captured_env["ref"], "PTY path must copy spawn_env before mutating"
            env["GIT_PAGER"] = "cat"
            raise RuntimeError("pty unavailable")

    monkeypatch.setattr(registry, "_spawn_env", counting_spawn_env)
    monkeypatch.setattr(registry, "_write_checkpoint", lambda *_a, **_k: None)
    monkeypatch.setattr(pr_mod, "_IS_WINDOWS", False)
    monkeypatch.setitem(sys.modules, "ptyprocess", SimpleNamespace(PtyProcess=_FailingPty))

    session = registry.spawn_local(
        shlex.join([sys.executable, "-c", "print('fallback')"]),
        cwd=str(tmp_path),
        use_pty=True,
        restore_login_path=True,
    )
    try:
        assert session._completion_event.wait(10)
        assert calls == 1
        assert "GIT_PAGER" not in captured_env["ref"]
        assert session.pty_fallback
    finally:
        registry.kill_all(source="test")


# ---------------------------------------------------------------------------
# 2. Adaptive backoff and duplicate checkpoint / receipt elimination
# ---------------------------------------------------------------------------


def test_sleep_backoff_uses_short_adaptive_steps_capped_at_deadline(monkeypatch):
    sleeps = []
    now = [100.0]
    monkeypatch.setattr(term_mod.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(term_mod.time, "sleep", lambda dt: (sleeps.append(dt), now.__setitem__(0, now[0] + dt)))

    deadline = 100.2
    for attempt in range(8):
        assert term_mod._sleep_backoff(attempt, deadline) is True
    assert sleeps[:5] == [0.002, 0.005, 0.01, 0.02, 0.05]
    assert sleeps[5] == 0.05
    assert sleeps[6] == 0.05
    assert pytest.approx(sleeps[7], abs=1e-9) == 0.013
    assert term_mod._sleep_backoff(8, deadline) is False


def test_post_kill_survivors_polls_with_adaptive_backoff(monkeypatch):
    registry = ProcessRegistry()
    session = _session("proc_backoff", pid=12345)
    probes = iter([[12345], [12345], []])
    sleeps = []
    monkeypatch.setattr(registry, "_probe_survivors", lambda _s: next(probes))
    monkeypatch.setattr(term_mod.time, "sleep", lambda dt: sleeps.append(dt))

    assert registry._post_kill_survivors(session) == []
    assert sleeps == [0.002, 0.005]


@pytest.mark.platforms("posix")
def test_kill_process_fast_exit_and_no_duplicate_checkpoint(tmp_path, monkeypatch):
    registry = ProcessRegistry()
    ckpt_calls = []
    monkeypatch.setattr(registry, "_write_checkpoint", lambda *_a, **_k: ckpt_calls.append(1))
    monkeypatch.setattr(pr_mod, "save_completed_result", lambda _s: None)

    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    session = _session("proc_fast_kill", pid=proc.pid, process=proc, host_start_time=registry._safe_host_start_time(proc.pid))
    registry._running[session.id] = session

    try:
        t0 = time.monotonic()
        result = registry.kill_process(session.id)
        elapsed = time.monotonic() - t0
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=5)

    assert result["status"] == "killed"
    assert len(ckpt_calls) == 1, f"expected 1 checkpoint on kill, got {len(ckpt_calls)}"
    assert elapsed < 0.25, f"kill took unexpectedly long: {elapsed * 1000:.1f}ms"


def test_kill_process_skips_duplicate_checkpoint_and_identical_receipt(monkeypatch):
    registry = ProcessRegistry()
    session = _session("proc_dedup", pid=4242, exit_code=-15, completion_reason="killed", termination_source="process.kill")
    registry._running[session.id] = session
    ckpt_calls = []
    save_calls = []

    monkeypatch.setattr(registry, "_signal_kill", lambda *_a: None)
    monkeypatch.setattr(registry, "_post_kill_survivors", lambda _s: [])
    monkeypatch.setattr(registry, "_write_checkpoint", lambda *_a, **_k: ckpt_calls.append(1))
    monkeypatch.setattr(pr_mod, "save_completed_result", lambda s: save_calls.append((s.completion_reason, s.termination_source, s.exit_code)))

    result = registry.kill_process(session.id)
    assert result["status"] == "killed"
    assert len(ckpt_calls) == 1
    assert len(save_calls) == 1

    # Simulate a duplicate caller invoking _move_to_finished after completion.
    assert registry._move_to_finished(session) is False
    assert len(ckpt_calls) == 1


def test_kill_process_rewrites_receipt_when_reader_won_with_exited(monkeypatch):
    registry = ProcessRegistry()
    session = _session("proc_reader_race", pid=4242)
    registry._running[session.id] = session
    ckpt_calls = []
    save_calls = []

    def reader_wins(_s, _consume):
        registry._finish_exited(session, 0)

    monkeypatch.setattr(registry, "_signal_kill", reader_wins)
    monkeypatch.setattr(registry, "_write_checkpoint", lambda *_a, **_k: ckpt_calls.append(1))
    monkeypatch.setattr(pr_mod, "save_completed_result", lambda s: save_calls.append((s.completion_reason, s.termination_source, s.exit_code)))

    result = registry.kill_process(session.id)
    assert result["status"] == "killed"
    assert len(ckpt_calls) == 1, "reader wrote checkpoint; kill must not write a duplicate"
    assert save_calls == [("exited", "", 0), ("killed", "process.kill", -15)]


# ---------------------------------------------------------------------------
# 3. Lock-free slow I/O and cached redaction
# ---------------------------------------------------------------------------


def test_move_to_finished_releases_registry_lock_during_save_completed_result(monkeypatch):
    registry = ProcessRegistry()
    session = _session("proc_nonblocking_save", exited=True, exit_code=0)
    registry._running[session.id] = session
    entered = threading.Event()
    release = threading.Event()
    monkeypatch.setattr(registry, "_write_checkpoint", lambda *_a, **_k: None)

    def slow_save(_sess):
        entered.set()
        release.wait(timeout=5)

    monkeypatch.setattr(pr_mod, "save_completed_result", slow_save)
    finisher = threading.Thread(target=registry._move_to_finished, args=(session,), daemon=True)
    finisher.start()
    try:
        assert entered.wait(timeout=5)
        # Registry lock must NOT be held while save_completed_result runs.
        assert registry._lock.acquire(blocking=False), "_lock held across save_completed_result"
        registry._lock.release()
        assert registry.get(session.id) is session
        # Finite-parent invariant: session remains tracked in _running and completion
        # event remains unset until the durable receipt write returns.
        assert session.id in registry._running
        assert not session._completion_event.is_set()
    finally:
        release.set()
        finisher.join(timeout=5)

    assert session.id not in registry._running
    assert session.id in registry._finished
    assert session._completion_event.is_set()


def test_write_checkpoint_caches_redacted_command_outside_lock(tmp_path, monkeypatch):
    registry = ProcessRegistry()
    checkpoint = tmp_path / "processes.json"
    redact_calls = []
    lock_held_during_redact = []
    real_redact = ckpt_mod.redact_sensitive_text

    def tracking_redact(text, **kwargs):
        redact_calls.append(text)
        locked = not registry._lock.acquire(blocking=False)
        if not locked:
            registry._lock.release()
        lock_held_during_redact.append(locked)
        return real_redact(text, **kwargs)

    monkeypatch.setattr(pr_mod, "_checkpoint_path", lambda: checkpoint)
    monkeypatch.setattr(ckpt_mod, "redact_sensitive_text", tracking_redact)

    secret = "sk-" + "aB2cD3eF4gH5iJ6kL7mN8pQ9rS0tU1vW2xY3zA4bC5dE6fG7"
    session = _session("proc_ckpt_cache", command=f"curl -H 'Authorization: Bearer {secret}' http://example.test", pid=9999)
    session.host_start_time = 123456
    registry._running[session.id] = session

    registry._write_checkpoint()
    registry._write_checkpoint()
    assert len(redact_calls) == 1, "expected redaction to be cached across checkpoint writes"
    assert lock_held_during_redact == [False], "redaction must run outside registry._lock"
    data = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert secret not in data[0]["command"]

    # Mutating command invalidates the cache.
    session.command = "echo refreshed"
    registry._write_checkpoint()
    assert len(redact_calls) == 2
    data = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert data[0]["command"] == "echo refreshed"


# ---------------------------------------------------------------------------
# 4. Reusable idle-release thread in process_identity
# ---------------------------------------------------------------------------


@pytest.mark.platforms("posix")
def test_process_identity_reuses_single_idle_release_thread(monkeypatch):
    class _FakeSup:
        pid = 99999

        def __init__(self):
            self.stdin = io.StringIO()
            self.stdin.close = lambda: None

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

    started = []
    real_start = threading.Thread.start

    def counting_start(self):
        started.append(self.name)
        return real_start(self)

    saved_state = (
        process_identity._SUPERVISOR_IDLE_EXIT_S,
        process_identity._supervisor,
        set(process_identity._supervised_pgids),
    )
    monkeypatch.setattr(process_identity, "_SUPERVISOR_IDLE_EXIT_S", 30.0)
    monkeypatch.setattr(process_identity, "_spawn_supervisor", _FakeSup)
    monkeypatch.setattr(process_identity.os, "killpg", lambda _pgid, _sig: None)
    monkeypatch.setattr(threading.Thread, "start", counting_start)
    process_identity._supervisor = None
    process_identity._supervised_pgids.clear()
    try:
        for i in range(25):
            process_identity.own_process_groups([20000 + i])
            process_identity.release_process_groups([20000 + i])
        idle_threads = [name for name in started if name == "owner-death-supervisor-idle"]
        assert len(idle_threads) <= 1, f"expected <=1 idle-release thread, started {len(idle_threads)}: {started}"
    finally:
        with process_identity._supervisor_lock:
            process_identity._cancel_idle_release_locked()
            process_identity._supervisor = saved_state[1]
            process_identity._supervised_pgids.clear()
            process_identity._supervised_pgids.update(saved_state[2])
        process_identity._SUPERVISOR_IDLE_EXIT_S = saved_state[0]


@pytest.mark.platforms("posix")
def test_process_identity_idle_release_closes_after_deadline(monkeypatch):
    class _FakeSup:
        pid = 88888

        def __init__(self):
            self.stdin = io.StringIO()
            self.closed = False
            orig_close = self.stdin.close

            def _close():
                self.closed = True
                orig_close()

            self.stdin.close = _close

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

    fake = _FakeSup()
    monkeypatch.setattr(process_identity, "_SUPERVISOR_IDLE_EXIT_S", 0.1)
    monkeypatch.setattr(process_identity, "_spawn_supervisor", lambda: fake)
    monkeypatch.setattr(process_identity.os, "killpg", lambda _pgid, _sig: None)
    process_identity._supervisor = None
    process_identity._supervised_pgids.clear()
    try:
        process_identity.own_process_groups([30001])
        process_identity.release_process_groups([30001])
        assert not fake.closed
        wait_until(lambda: process_identity._supervisor is None and fake.closed, timeout=5.0,
                   what="reusable idle-release thread to close idle supervisor")
        wait_until(lambda: process_identity._idle_release_thread is None, timeout=5.0,
                   what="idle-release thread to exit once idle work clears")
    finally:
        with process_identity._supervisor_lock:
            process_identity._cancel_idle_release_locked()
            process_identity._supervisor = None
            process_identity._supervised_pgids.clear()
