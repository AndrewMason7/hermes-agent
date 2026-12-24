"""Tests for foreground idle/silence timeout and exit-124 hint differentiation."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

from hermes_cli.config_defaults import DEFAULT_CONFIG
from hermes_cli.terminal_env import TERMINAL_CONFIG_ENV_MAP, resolve_terminal_env
from terminal_backends.environment import _resolve_idle_timeout
from terminal_backends.local import LocalEnvironment
from tools.terminal_hints import annotate_failure


class TestResolveIdleTimeout:
    def test_defaults_and_invalid_values_disable(self, monkeypatch):
        monkeypatch.delenv("TERMINAL_IDLE_TIMEOUT", raising=False)
        assert _resolve_idle_timeout() == 0.0
        assert _resolve_idle_timeout(0) == 0.0
        assert _resolve_idle_timeout(-5) == 0.0
        assert _resolve_idle_timeout("not-a-number") == 0.0
        monkeypatch.setenv("TERMINAL_IDLE_TIMEOUT", "bad")
        assert _resolve_idle_timeout() == 0.0
        monkeypatch.setenv("TERMINAL_IDLE_TIMEOUT", "0")
        assert _resolve_idle_timeout() == 0.0
        monkeypatch.setenv("TERMINAL_IDLE_TIMEOUT", "12.5")
        assert _resolve_idle_timeout() == 12.5

    def test_explicit_value_overrides_env(self, monkeypatch):
        monkeypatch.setenv("TERMINAL_IDLE_TIMEOUT", "30")
        assert _resolve_idle_timeout(1.5) == 1.5
        assert _resolve_idle_timeout(0) == 0.0


class TestIdleTimeoutConfigBridge:
    def test_default_is_zero_and_mapped(self):
        assert DEFAULT_CONFIG["terminal"]["idle_timeout"] == 0
        assert TERMINAL_CONFIG_ENV_MAP["idle_timeout"] == "TERMINAL_IDLE_TIMEOUT"

    def test_resolve_terminal_env_bridges_config(self, monkeypatch):
        monkeypatch.delenv("TERMINAL_IDLE_TIMEOUT", raising=False)
        res = resolve_terminal_env(
            raw_terminal={"idle_timeout": 25},
            default_terminal={"idle_timeout": 0},
            base_env={},
        )
        assert res.values["TERMINAL_IDLE_TIMEOUT"] == "25"
        assert res.sources["TERMINAL_IDLE_TIMEOUT"] == "config"


class TestWaitForProcessIdleTimeout:
    def _env(self, tmp_path: Path) -> LocalEnvironment:
        return LocalEnvironment(cwd=str(tmp_path), timeout=10, persistent=False)

    @staticmethod
    def _spawn(code: str) -> subprocess.Popen:
        return subprocess.Popen(
            [sys.executable, "-c", code],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )

    def test_silent_hang_killed_before_hard_timeout(self, tmp_path: Path):
        env = self._env(tmp_path)
        proc = self._spawn("import time; time.sleep(10)")
        t0 = time.monotonic()
        res = env._wait_for_process(proc, timeout=10, bounded_capture=True, idle_timeout=0.4)
        elapsed = time.monotonic() - t0
        assert res["returncode"] == 124
        assert res["hermes_timed_out"] is True
        assert res["hermes_idle_timed_out"] is True
        assert "produced no output for 0.4s and was killed" in res["output"]
        assert elapsed < 3.0

    def test_stall_after_output_killed_with_partial_output(self, tmp_path: Path):
        env = self._env(tmp_path)
        proc = self._spawn("import time; print('started', flush=True); time.sleep(10)")
        t0 = time.monotonic()
        res = env._wait_for_process(proc, timeout=10, bounded_capture=True, idle_timeout=0.5)
        elapsed = time.monotonic() - t0
        assert res["returncode"] == 124
        assert res["hermes_timed_out"] is True
        assert res["hermes_idle_timed_out"] is True
        assert "started" in res["output"]
        assert "stalled (no new output for 0.5s) and was killed" in res["output"]
        assert elapsed < 3.0

    def test_active_output_resets_idle_timer(self, tmp_path: Path):
        env = self._env(tmp_path)
        proc = self._spawn(
            "import time\n"
            "for i in range(5):\n"
            "    print(f'tick-{i}', flush=True)\n"
            "    time.sleep(0.18)\n"
        )
        res = env._wait_for_process(proc, timeout=10, bounded_capture=True, idle_timeout=0.55)
        assert res["returncode"] == 0
        assert "hermes_idle_timed_out" not in res
        assert "tick-0" in res["output"] and "tick-4" in res["output"]

    def test_env_var_applies_only_to_bounded_capture(self, tmp_path: Path, monkeypatch):
        monkeypatch.setenv("TERMINAL_IDLE_TIMEOUT", "0.35")
        env = self._env(tmp_path)

        proc_bounded = self._spawn("import time; time.sleep(10)")
        res_bounded = env._wait_for_process(proc_bounded, timeout=10, bounded_capture=True)
        assert res_bounded["returncode"] == 124
        assert res_bounded.get("hermes_idle_timed_out") is True

        proc_internal = self._spawn("import time; time.sleep(0.7); print('ok')")
        res_internal = env._wait_for_process(proc_internal, timeout=10, bounded_capture=False)
        assert res_internal["returncode"] == 0
        assert "ok" in res_internal["output"]


class TestExit124Hints:
    @pytest.mark.parametrize(
        "output",
        [
            "[Command produced no output for 20s and was killed]",
            "started\n[Command stalled (no new output for 20s) and was killed]",
            "",
            "[Command timed out after 90s]",
        ],
    )
    def test_silent_or_stalled_124_warns_against_raising_timeout(self, output: str):
        hint = annotate_failure("curl https://example.com", 124, output)
        assert hint is not None
        assert "timeout" in hint.lower()
        assert "do not simply raise timeout=" in hint.lower()

    def test_active_progress_124_suggests_background_or_higher_timeout(self):
        hint = annotate_failure("pytest tests/", 124, "..... [ 48%]\n[Command timed out after 90s]")
        assert hint is not None
        assert "background=true" in hint
        assert "raise `timeout=`" in hint
