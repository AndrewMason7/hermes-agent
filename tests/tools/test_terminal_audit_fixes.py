"""Regression tests for terminal & process-execution audit fixes."""

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from terminal_backends import environment as env_mod
from terminal_backends import terminal_scope as ts
from terminal_backends.environment_session_env import (
    _DROP_CONFIRMATION_ALIASES,
    _snapshot_bootstrap_script,
    _wrap_command_script,
)
from terminal_backends.local import LocalEnvironment
from terminal_backends.local_secret_handoff import SecretHandoff
from tools import clean_truncation, results as results_mod
import tools.user_device.machines as machines_mod


@pytest.mark.platforms("linux", "macos")
def test_set_a_allexport_does_not_leak_secrets_into_snapshot_on_disk(tmp_path, monkeypatch):
    """P0: `set -a` under skip_unchanged_env=True must not export __hermes_exp_post or leak secrets to disk."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("ANTIGRAVITY_SOURCE_METADATA", raising=False)
    env = LocalEnvironment(cwd=str(tmp_path), timeout=15)
    try:
        secret = "zQ8" + "_audit_secret_" + "918273"
        r1 = env.execute(f"export MY_API_TOKEN={secret}")
        assert r1["returncode"] == 0
        # Stabilize _last_dump_state so skip_unchanged_env=True on the next call.
        r_noop = env.execute("true")
        assert r_noop["returncode"] == 0

        r2 = env.execute("set -a; AUDIT_FOO=bar; (exit 7)")
        assert r2["returncode"] == 7

        snap = Path(env._snapshot_path).read_text(encoding="utf-8")
        assert secret not in snap
        assert "__hermes_exp_post" not in snap
        assert "__hermes_exp_pre" not in snap
        assert "__hermes_ec" not in snap
        assert "AUDIT_FOO" in snap

        # Secret must still reach the next command via in-memory handoff.
        r3 = env.execute('printf "%s:%s" "$MY_API_TOKEN" "$AUDIT_FOO"')
        assert r3["output"].strip() == f"{secret}:bar"
    finally:
        env.cleanup()


def test_resolve_idle_timeout_reads_terminal_scope(monkeypatch):
    """P1: _resolve_idle_timeout must honor terminal_scope over process os.environ."""
    monkeypatch.setenv("TERMINAL_IDLE_TIMEOUT", "99")
    tok = ts.set_terminal_scope({"TERMINAL_IDLE_TIMEOUT": "12.5"})
    try:
        assert env_mod._resolve_idle_timeout(None) == 12.5
        assert env_mod._resolve_idle_timeout(3.0) == 3.0
    finally:
        ts.reset_terminal_scope(tok)


def test_drop_confirmation_aliases_pure_sh_and_grouped_secret_fd_close():
    """P1/Perf: _DROP_CONFIRMATION_ALIASES avoids grep, runs in bootstrap, and shares secret FD closes."""
    assert "grep" not in _DROP_CONFIRMATION_ALIASES

    bootstrap = _snapshot_bootstrap_script(
        quoted_cwd="'/tmp'",
        quoted_snap="'/tmp/snap.sh'",
        snap_tmp_template="'/tmp/snap.sh.tmp.XXXXXXXXXX'",
        excluded_names=(),
        cwd_marker="__CWD__",
        snap_tmp_path="'/tmp/snap.sh.tmp.1234'",
    )
    assert _DROP_CONFIRMATION_ALIASES in bootstrap
    assert bootstrap.index(_DROP_CONFIRMATION_ALIASES) < bootstrap.index("alias -p")

    wrapped = _wrap_command_script(
        "echo hi",
        quoted_cwd="'/tmp'",
        quoted_snap="'/tmp/snap.sh'",
        snap_tmp_template="'/tmp/snap.sh.tmp.XXXXXXXXXX'",
        passthrough_names=(),
        snapshot_ready=True,
        cwd_marker="__CWD__",
        secret_fd="__SFD__",
        secret_src="__SSRC__",
        secret_restore="__SRST__",
    )
    # Entire { _DROP_CONFIRMATION_ALIASES; eval ...; } group must have secret FDs closed.
    assert f"{{ {_DROP_CONFIRMATION_ALIASES}; eval 'echo hi'; }} __SFD__>&- __SSRC__>&- __SRST__<&-" in wrapped


@pytest.mark.platforms("linux", "macos")
def test_secret_handoff_no_pipe_when_empty_and_closes_fds_on_error(tmp_path):
    """P2/Perf: open_source uses /dev/null when no secrets exist and closes fds on error."""
    handoff = SecretHandoff()
    snap = tmp_path / "snap.sh"
    snap.write_text("__hermes_sgen=gen1\nexport FOO=1\n", encoding="utf-8")

    src_fd, rst_fd = handoff.open_source([str(snap)])
    try:
        # /dev/null is a char device, not a FIFO/pipe.
        assert stat.S_ISCHR(os.fstat(rst_fd).st_mode)
    finally:
        os.close(src_fd)
        os.close(rst_fd)

    # Error path in open_source closes src_fd when _pipe_with fails.
    handoff._by_snapshot[str(snap)] = {"gen1": {"MY_TOKEN": 'declare -x MY_TOKEN="v"'}}  # type: ignore[assignment]
    closed: list[int] = []
    real_close = os.close

    def track_close(fd: int) -> None:
        closed.append(fd)
        real_close(fd)

    with patch("terminal_backends.local_secret_handoff._pipe_with", side_effect=OSError("EMFILE")), \
         patch("terminal_backends.local_secret_handoff.os.close", side_effect=track_close):
        with pytest.raises(OSError, match="EMFILE"):
            handoff.open_source([str(snap)])
    assert len(closed) == 1

    # Error path in start_reader closes both pipe fds when Thread.start fails.
    closed.clear()
    with patch("terminal_backends.local_secret_handoff.threading.Thread.start", side_effect=RuntimeError("no threads")), \
         patch("terminal_backends.local_secret_handoff.os.close", side_effect=track_close):
        with pytest.raises(RuntimeError, match="no threads"):
            handoff.start_reader(str(snap), "gen2")
    assert len(closed) == 2


@pytest.mark.platforms("linux", "macos")
def test_non_persistent_local_env_skips_secret_reader_thread(tmp_path, monkeypatch):
    """Perf #7: LocalEnvironment(persistent=False) does not spawn a handoff reader per command."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    env = LocalEnvironment(cwd=str(tmp_path), timeout=15, persistent=False)
    try:
        with patch.object(env._secret_handoff, "start_reader", wraps=env._secret_handoff.start_reader) as spy:
            res = env.execute("echo ok")
            assert res["returncode"] == 0
            assert res["output"].strip() == "ok"
            assert spy.call_count == 0
    finally:
        env.cleanup()


def test_spawn_local_applies_prepare_background_command_unconditionally(tmp_path):
    """P2: spawn_local applies _prepare_background_command even when restore_login_path=False."""
    from terminal_backends.process_registry import ProcessRegistry

    reg = ProcessRegistry()
    captured: dict = {}

    def fake_spawn_job(session, argv, persist, **kwargs):
        captured["argv"] = argv
        raise RuntimeError("stop-before-spawn")

    with patch.object(reg, "_spawn_job", side_effect=fake_spawn_job), \
         patch("terminal_backends.process_registry._find_shell", return_value="/bin/bash") as shell_spy:
        with pytest.raises(RuntimeError, match="stop-before-spawn"):
            reg.spawn_local("rm foo", cwd=str(tmp_path), restore_login_path=False)

    assert shell_spy.call_count == 1
    assert any("unalias" in arg for arg in captured["argv"])


def test_machines_cache_deep_copies_nested_facts(tmp_path):
    """P2: mutating facts on a returned machine dict must not poison _machines_cache."""
    machines_mod._machines_cache.clear()
    store = tmp_path / "gateway-connections.json"
    store.write_text("{}", encoding="utf-8")
    fake_registry = {
        "connections": [
            {
                "id": "box1",
                "kind": "ssh",
                "agentExec": True,
                "host": "10.0.0.1",
                "user": "alice",
                "port": 22,
                "facts": {"os": "linux", "arch": "arm64"},
            }
        ]
    }
    with patch.object(machines_mod, "store_path", return_value=store), \
         patch.object(machines_mod, "read_registry", return_value=fake_registry):
        first = machines_mod.list_agent_machines()
        assert len(first) == 1
        assert first[0]["facts"]["os"] == "linux"
        first[0]["facts"]["os"] = "CORRUPTED"

        second = machines_mod.list_agent_machines()
        assert second[0]["facts"]["os"] == "linux"
    machines_mod._machines_cache.clear()


def test_clean_truncation_reexports_match_results():
    """Perf #2: head_tail_split & truncation_notice live in clean_truncation and are re-exported by results."""
    assert results_mod.HEAD_RATIO == clean_truncation.HEAD_RATIO
    assert results_mod.head_tail_split is clean_truncation.head_tail_split
    assert results_mod.truncation_notice is clean_truncation.truncation_notice
