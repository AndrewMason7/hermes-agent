"""Regression and caching tests for PM and local terminal execution optimizations."""

from __future__ import annotations

import json
import os
import stat
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import config as cfg_mod
from pm import environments as pm_env
from pm import install as pm_install
from pm import paths as pm_paths
from pm import registry as pm_registry
from pm import shell as pm_shell
from pm import store as pm_store
from pm.lock import Facts, Lockfile
from terminal_backends import env_passthrough
from terminal_backends import environment as base_env_mod
from terminal_backends import environment_output as env_out
from terminal_backends import environment_session_env as session_env
from terminal_backends import local as local_mod
from terminal_backends.local import LocalEnvironment


def _write_stamp(project: Path, runtime_dir: Path) -> Path:
    stamp = project / "install-stamp.json"
    stamp.write_text(json.dumps({"runtimeDir": str(runtime_dir)}), encoding="utf-8")
    return stamp


def test_store_root_cache_invalidates_on_stamp_change(tmp_path, monkeypatch):
    pm_env.clear_environment_caches()
    monkeypatch.delenv("HERMES_RUNTIME_DIR", raising=False)
    monkeypatch.delenv("HERMES_INSTALL_ROOT", raising=False)
    project = tmp_path / "proj"
    project.mkdir()
    store_a = tmp_path / "store-a"
    store_b = tmp_path / "store-b"
    store_a.mkdir()
    store_b.mkdir()

    stamp = _write_stamp(project, store_a)
    assert pm_env.store_root(project) == store_a.resolve()

    # Overwrite with a different runtimeDir; stat signature must invalidate immediately.
    stamp.write_text(json.dumps({"runtimeDir": str(store_b)}), encoding="utf-8")
    assert pm_env.store_root(project) == store_b.resolve()
    pm_env.clear_environment_caches()


def test_pm_install_caches_invalidate_on_facts_change(tmp_path, monkeypatch):
    pm_install.clear_install_caches()
    runtime = tmp_path / "runtime"
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(runtime))
    lock_dir = tmp_path / "lock"
    lock_dir.mkdir()
    lock_path = lock_dir / "lock.json"
    monkeypatch.setattr(pm_paths, "lockfile_path", lambda: lock_path)

    target = pm_store.current_target()
    lock = Lockfile(lock_path)
    lock.set_pin("node", "1", {"any": {"url": "x", "sha256": "0" * 64}})
    lock.save()

    store_dir = pm_paths.store_root()
    facts_file = pm_paths.facts_path()
    facts_file.parent.mkdir(parents=True, exist_ok=True)
    facts_file.write_text(json.dumps({"schema": 1, "packages": {}}), encoding="utf-8")

    # Initially nothing is installed.
    assert pm_install._store_path_dirs() == []
    assert pm_install.env_for("node", base_env={"PATH": ""}).get("PATH", "") == ""

    # Install node entry and update facts.json; cache must invalidate immediately.
    entry_dir = store_dir / "node-1"
    entry_dir.mkdir(parents=True, exist_ok=True)
    binary = pm_registry.get_package("node").binary(entry_dir, target)
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_bytes(b"node-bin")
    Facts(facts_file).record(
        "node", "1", "node-1", {"PATH": ["{store}/node-1"]},
        store_root=store_dir, target=target, artifacts=["0" * 64],
    )

    dirs = pm_install._store_path_dirs()
    assert any(d.endswith("node-1") for d in dirs), dirs
    env_path = pm_install.env_for("node", base_env={"PATH": ""}).get("PATH", "")
    assert "node-1" in env_path
    pm_install.clear_install_caches()


def test_elf_loader_cache_avoids_reread_and_invalidates_on_rewrite(tmp_path, monkeypatch):
    pm_store._ELF_LOADER_CACHE.clear()
    binary = tmp_path / "bin"
    binary.write_bytes(b"not-an-elf-1")
    reads = 0
    real_reader = pm_store._read_elf_loader_is_musl

    def counting_reader(path: Path):
        nonlocal reads
        reads += 1
        return real_reader(path)

    monkeypatch.setattr(pm_store, "_read_elf_loader_is_musl", counting_reader)
    assert pm_store._elf_loader_is_musl(binary) is None
    assert pm_store._elf_loader_is_musl(binary) is None
    assert reads == 1

    binary.write_bytes(b"different-bytes-longer")
    assert pm_store._elf_loader_is_musl(binary) is None
    assert reads == 2
    pm_store._ELF_LOADER_CACHE.clear()


@pytest.mark.platforms("posix")
def test_pm_shell_bash_cache_keys_on_path(tmp_path, monkeypatch):
    pm_shell._BASH_PATH_CACHE.clear()
    bin_a = tmp_path / "a"
    bin_b = tmp_path / "b"
    bin_a.mkdir()
    bin_b.mkdir()
    bash_a = bin_a / "bash"
    bash_b = bin_b / "bash"
    for p in (bash_a, bash_b):
        p.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        p.chmod(0o755)

    monkeypatch.setenv("PATH", str(bin_a))
    first = pm_shell.bash()
    assert first == str(bash_a)

    # Same PATH hits cache without re-invoking _resolve_bash_uncached.
    calls = 0
    real_resolve = pm_shell._resolve_bash_uncached

    def counting_resolve():
        nonlocal calls
        calls += 1
        return real_resolve()

    monkeypatch.setattr(pm_shell, "_resolve_bash_uncached", counting_resolve)
    assert pm_shell.bash() == str(bash_a)
    assert calls == 0

    # Changing PATH misses cache and returns the new binary.
    monkeypatch.setenv("PATH", str(bin_b))
    assert pm_shell.bash() == str(bash_b)
    assert calls == 1

    # Removing exec bit forces re-resolution even on the same PATH.
    bash_b.chmod(0o644)
    assert pm_shell.bash() != str(bash_b)
    pm_shell._BASH_PATH_CACHE.clear()


def test_bootstrap_uses_pure_bash_function_filter_and_no_mktemp():
    script = session_env._snapshot_bootstrap_script(
        quoted_cwd="/tmp",
        quoted_snap="/tmp/snap.sh",
        snap_tmp_template="/tmp/snap.sh.tmp.XXXXXXXXXX",
        excluded_names=(),
        cwd_marker="__M__",
        snap_tmp_path="/tmp/snap.sh.tmp.deadbeef01234567",
    )
    assert "mktemp " not in script
    assert "builtin set -C" in script
    assert "| awk " not in script
    assert "| grep " not in script
    assert "while read -r _ _ __hermes_f" in script


@pytest.mark.platforms("posix")
def test_local_env_skips_unchanged_redump_and_preserves_exports_and_secrets(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    (home / ".env").write_text("PERF_DOTENV_SECRET=SYNTH-dotenv-val\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("TMPDIR", str(tmp_path))

    env = LocalEnvironment(cwd=str(tmp_path), timeout=30)
    try:
        wrapped = env._wrap_command("echo hi", str(tmp_path))
        assert "mktemp " not in wrapped
        assert "builtin set -C" in wrapped

        # First command publishes the non-login snapshot and arms skip state.
        r1 = env.execute("echo one", bounded_capture=True)
        assert r1["returncode"] == 0 and r1["output"].strip() == "one"
        assert env._last_dump_state is not None

        snap = Path(env._snapshot_path)
        st_before = snap.stat()

        # Unchanged command must skip the re-dump and leave the snapshot inode untouched.
        r2 = env.execute("echo hi", bounded_capture=True)
        assert r2["returncode"] == 0 and r2["output"].strip() == "hi"
        st_after = snap.stat()
        assert (st_before.st_ino, st_before.st_mtime_ns) == (st_after.st_ino, st_after.st_mtime_ns)

        # Ordinary export persists and updates the snapshot.
        r3 = env.execute("export PERF_TEST_VAR=persisted", bounded_capture=True)
        assert r3["returncode"] == 0
        st_export = snap.stat()
        assert st_export.st_ino != st_before.st_ino or st_export.st_mtime_ns != st_before.st_mtime_ns
        assert env.execute('echo "$PERF_TEST_VAR"', bounded_capture=True)["output"].strip() == "persisted"

        # Secret export survives unchanged commands in memory and never touches disk.
        r4 = env.execute("export PERF_API_TOKEN=SYNTH-secret-99", bounded_capture=True)
        assert r4["returncode"] == 0
        assert env.execute("echo noop", bounded_capture=True)["output"].strip() == "noop"
        assert "SYNTH-secret-99" not in snap.read_text(encoding="utf-8")
        assert "SYNTH-dotenv-val" not in snap.read_text(encoding="utf-8")
        assert env.execute('echo "[$PERF_API_TOKEN]"', bounded_capture=True)["output"].strip() == "[SYNTH-secret-99]"

        # Unset propagates cleanly.
        env.execute("unset PERF_TEST_VAR PERF_API_TOKEN", bounded_capture=True)
        out = env.execute('echo "${PERF_TEST_VAR:-gone}|${PERF_API_TOKEN:-gone}"', bounded_capture=True)
        assert out["output"].strip() == "gone|gone"
        assert stat.S_IMODE(snap.stat().st_mode) == 0o600
    finally:
        env.cleanup()


def test_filter_secret_env_single_allowlist_snapshot_and_scrubs_secrets(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    env_passthrough.clear_env_passthrough()
    env_passthrough._config_passthrough.clear()
    env_passthrough.register_env_passthrough(["CUSTOM_PERF_PASS"])

    snap_calls = 0
    real_snap = env_passthrough._snapshot_passthrough_candidates

    def counting_snap():
        nonlocal snap_calls
        snap_calls += 1
        return real_snap()

    monkeypatch.setattr(env_passthrough, "_snapshot_passthrough_candidates", counting_snap)

    items = {f"SAFE_VAR_{i}": str(i) for i in range(150)}
    items.update({
        "OPENAI_API_KEY": "sk-secret",
        "GITHUB_TOKEN": "ghp-secret",
        "AUXILIARY_TEST_API_KEY": "aux-secret",
        "CUSTOM_PERF_PASS": "allowed-value",
    })
    out: dict[str, str] = {}
    local_mod._filter_secret_env(items, out, unwrap_force=False)

    assert snap_calls == 1
    assert out["CUSTOM_PERF_PASS"] == "allowed-value"
    assert "OPENAI_API_KEY" not in out
    assert "GITHUB_TOKEN" not in out
    assert "AUXILIARY_TEST_API_KEY" not in out
    assert out["SAFE_VAR_42"] == "42"
    env_passthrough.clear_env_passthrough()


def test_policy_bundle_reads_raw_config_once(monkeypatch):
    reads = 0
    real_read = cfg_mod.read_raw_config_readonly

    def counting_read():
        nonlocal reads
        reads += 1
        return real_read()

    monkeypatch.setattr(cfg_mod, "read_raw_config_readonly", counting_read)
    monkeypatch.setattr(local_mod, "read_raw_config_readonly", counting_read)
    bundle = local_mod._build_command_policy_bundle()
    assert reads == 1
    assert isinstance(bundle.per_call_secrets, frozenset)


def test_spill_prune_is_throttled(tmp_path, monkeypatch):
    env_out._spill_last_pruned.clear()
    spill_dir = tmp_path / "spill"
    spill_dir.mkdir()
    calls = 0

    def fake_unlink(directory, pattern, max_age):
        nonlocal calls
        calls += 1
        return 0

    clock = SimpleNamespace(t=1000.0)
    monkeypatch.setattr(env_out, "unlink_files_older_than", fake_unlink)
    monkeypatch.setattr(env_out.time, "monotonic", lambda: clock.t)

    env_out._maybe_prune_spill_dir(spill_dir)
    assert calls == 1

    clock.t = 1050.0
    env_out._maybe_prune_spill_dir(spill_dir)
    assert calls == 1

    clock.t = 1000.0 + env_out._SPILL_PRUNE_INTERVAL_S + 1.0
    env_out._maybe_prune_spill_dir(spill_dir)
    assert calls == 2
    env_out._spill_last_pruned.clear()


def test_drain_thread_signals_done_event():
    r_fd, w_fd = os.pipe()
    stream = os.fdopen(r_fd, "rb", buffering=0)
    proc = SimpleNamespace(stdout=stream, poll=lambda: 0)
    collector = env_out._BoundedOutputCollector(1024)
    done = threading.Event()
    thread = env_out._start_drain_thread(proc, collector, None, done)
    os.write(w_fd, b"hello")
    os.close(w_fd)
    assert done.wait(timeout=2.0)
    thread.join(timeout=2.0)
    stream.close()
    assert collector.render() == "hello"


def test_accepts_cwd_fallback_is_cached(monkeypatch):
    base_env_mod._CWD_FALLBACK_ACCEPTS_CACHE.clear()
    sig_calls = 0
    real_sig = base_env_mod.inspect.signature

    def counting_sig(fn):
        nonlocal sig_calls
        sig_calls += 1
        return real_sig(fn)

    monkeypatch.setattr(base_env_mod.inspect, "signature", counting_sig)

    def with_fb(cmd, cwd, *, cwd_fallback=False):
        return cmd

    def without_fb(cmd, cwd):
        return cmd

    assert base_env_mod._accepts_cwd_fallback(with_fb) is True
    assert base_env_mod._accepts_cwd_fallback(with_fb) is True
    assert base_env_mod._accepts_cwd_fallback(without_fb) is False
    assert base_env_mod._accepts_cwd_fallback(without_fb) is False
    assert sig_calls == 2
    base_env_mod._CWD_FALLBACK_ACCEPTS_CACHE.clear()
