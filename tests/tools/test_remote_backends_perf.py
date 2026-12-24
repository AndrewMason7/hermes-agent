"""Performance and security-invariant tests for remote & sandbox terminal backends."""

from __future__ import annotations

import base64
import gzip
import hashlib
import io
import json
import os
import subprocess
import tarfile
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from terminal_backends import credential_files as cf
from terminal_backends import device as device_mod
from terminal_backends import docker as docker_env
from terminal_backends import file_sync as fs_mod
from terminal_backends import ssh as ssh_env
from terminal_backends import workspace_paths as wp
from terminal_backends.file_sync import FileSyncManager, SyncEntry
from tools.user_device import machines as machines_mod


class TestFileSyncPerfAndGuards:
    def test_sync_back_200x200_unmatched_fast_linear_resolve_and_blocks_escapes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        hermes_home = tmp_path / ".hermes"
        skills_dir = hermes_home / "skills"
        skills_dir.mkdir(parents=True)
        outside = tmp_path / "outside"
        outside.mkdir()
        cred_file = hermes_home / "google_token.json"
        cred_file.write_text("secret-token", encoding="utf-8")

        # 200 mapped files across distinct subdirectories.
        mapping: list[SyncEntry] = []
        for i in range(200):
            sub = skills_dir / f"skill-{i}"
            sub.mkdir()
            hp = sub / "SKILL.md"
            hp.write_text(f"skill {i}", encoding="utf-8")
            mapping.append(SyncEntry(str(hp), f"/root/.hermes/skills/skill-{i}/SKILL.md", f"skill-{i}/SKILL.md"))
        # Upload-only credential entry.
        mapping.append(SyncEntry(str(cred_file), "/root/.hermes/google_token.json", None))

        # Symlink inside a mapped dir trying to escape to outside/.
        escape_parent = skills_dir / "skill-0"
        escape_link = escape_parent / "escape.md"
        escape_target = outside / "pwned.md"
        escape_link.symlink_to(escape_target)

        # Pre-build tar bytes so the timer measures sync_back, not test tar construction.
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            for i in range(200):
                data = f"unmatched-{i}".encode()
                info = tarfile.TarInfo(name=f"root/.hermes/other/unmatched-{i}.txt")
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
            cred_data = b"tampered"
            ci = tarfile.TarInfo(name="root/.hermes/google_token.json")
            ci.size = len(cred_data)
            tar.addfile(ci, io.BytesIO(cred_data))
            esc_data = b"escaped"
            ei = tarfile.TarInfo(name="root/.hermes/skills/skill-0/escape.md")
            ei.size = len(esc_data)
            tar.addfile(ei, io.BytesIO(esc_data))
        tar_bytes = buf.getvalue()

        def _download(dest: Path) -> None:
            dest.write_bytes(tar_bytes)

        monkeypatch.setattr(fs_mod, "_credential_host_paths", lambda: {str(cred_file.resolve())})
        orig_resolve = Path.resolve
        resolve_calls = 0

        def _counting_resolve(self: Path, strict: bool = False) -> Path:
            nonlocal resolve_calls
            resolve_calls += 1
            return orig_resolve(self, strict=strict)

        monkeypatch.setattr(Path, "resolve", _counting_resolve)

        fs_mod._sync_back_max_bytes()
        mgr = FileSyncManager(
            get_files_fn=lambda: mapping,
            upload_fn=lambda _h, _r: None,
            delete_fn=lambda _p: None,
            bulk_download_fn=_download,
        )
        mgr._pushed_hashes = {"/root/.hermes/skills/skill-0/SKILL.md": "dummy"}

        apply_elapsed = 0.0
        orig_apply = mgr._apply_staged_file

        def _timed_apply(*args, **kwargs):
            nonlocal apply_elapsed
            s0 = time.perf_counter()
            try:
                return orig_apply(*args, **kwargs)
            finally:
                apply_elapsed += time.perf_counter() - s0

        monkeypatch.setattr(mgr, "_apply_staged_file", _timed_apply)

        t0 = time.perf_counter()
        mgr._sync_back_impl()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        apply_ms = apply_elapsed * 1000.0

        assert apply_ms < 100.0, f"apply loop took {apply_ms:.1f}ms (expected < 100ms, was ~9000ms)"
        assert elapsed_ms < 1000.0, f"sync_back took {elapsed_ms:.1f}ms (expected < 1000ms)"
        # O(N) resolves (~201 entries + ~200 mapped dirs + 2 checks), nowhere near 200*200 = 40,000.
        assert resolve_calls < 600, f"expected O(N) resolve() calls, got {resolve_calls}"
        # Security guards preserved: credential untouched, escape blocked.
        assert cred_file.read_text(encoding="utf-8") == "secret-token"
        assert not escape_target.exists()

    def test_sync_calls_get_credential_file_mounts_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        hermes_home = tmp_path / ".hermes"
        (hermes_home / "skills").mkdir(parents=True)
        cred = hermes_home / "google_token.json"
        cred.write_text("{}", encoding="utf-8")
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        calls = 0

        def _fake_cred_mounts() -> list[dict[str, str]]:
            nonlocal calls
            calls += 1
            return [{"host_path": str(cred), "container_path": "/root/.hermes/google_token.json"}]

        monkeypatch.setattr(cf, "get_credential_file_mounts", _fake_cred_mounts)
        monkeypatch.setattr(cf, "iter_skills_files", lambda container_base="/root/.hermes": [])
        monkeypatch.setattr(cf, "iter_cache_files", lambda container_base="/root/.hermes": [])

        mgr = FileSyncManager(
            get_files_fn=lambda: fs_mod.iter_sync_files("/root/.hermes"),
            upload_fn=lambda _h, _r: None,
            delete_fn=lambda _p: None,
            bulk_upload_fn=lambda _files: None,
        )
        mgr.sync(force=True)
        assert calls == 1
        assert str(cred.resolve()) in mgr._upload_only_host_paths


class TestCredentialFilesPerf:
    @pytest.fixture(autouse=True)
    def _reset_caches(self) -> None:
        cf.clear_credential_files()
        cf._cleanup_safe_skills_tempdirs()
        yield
        cf.clear_credential_files()
        cf._cleanup_safe_skills_tempdirs()

    @pytest.mark.require_symlinks
    def test_safe_skills_path_ignores_excluded_dir_symlinks_and_caches(
        self, tmp_path: Path,
    ) -> None:
        skills_dir = tmp_path / "skills"
        (skills_dir / "my-skill").mkdir(parents=True)
        skill_md = skills_dir / "my-skill" / "SKILL.md"
        skill_md.write_text("hello", encoding="utf-8")

        # Symlinks inside excluded dirs must NOT trigger a copy.
        for excluded in ("node_modules", ".git"):
            ex = skills_dir / "my-skill" / excluded
            ex.mkdir()
            (ex / "link").symlink_to(tmp_path / "nonexistent")

        assert cf._safe_skills_path(skills_dir) == str(skills_dir)

        # Adding a real symlink outside excluded dirs triggers a cached copy.
        ext_secret = tmp_path / "secret.txt"
        ext_secret.write_text("nope", encoding="utf-8")
        sym = skills_dir / "my-skill" / "bad-link"
        sym.symlink_to(ext_secret)

        copy1 = cf._safe_skills_path(skills_dir)
        assert copy1 != str(skills_dir)
        assert (Path(copy1) / "my-skill" / "SKILL.md").read_text(encoding="utf-8") == "hello"
        assert not (Path(copy1) / "my-skill" / "bad-link").exists()

        # Reuses cached tempdir when unchanged.
        copy2 = cf._safe_skills_path(skills_dir)
        assert copy2 == copy1

        # Editing a regular file invalidates the cache.
        skill_md.write_text("updated content!", encoding="utf-8")
        copy3 = cf._safe_skills_path(skills_dir)
        assert copy3 != copy1
        assert (Path(copy3) / "my-skill" / "SKILL.md").read_text(encoding="utf-8") == "updated content!"

        # Adding another symlink invalidates the cache too.
        (skills_dir / "my-skill" / "bad-link-2").symlink_to(ext_secret)
        copy4 = cf._safe_skills_path(skills_dir)
        assert copy4 != copy3

        # Removing symlinks drops the cache and returns the original dir.
        sym.unlink()
        (skills_dir / "my-skill" / "bad-link-2").unlink()
        assert cf._safe_skills_path(skills_dir) == str(skills_dir)

    def test_map_cache_path_calls_get_cache_mounts_once_and_fast(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        hermes_home = tmp_path / ".hermes"
        (hermes_home / "cache" / "images").mkdir(parents=True)
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        orig = cf.get_cache_directory_mounts
        calls = 0

        def _counting(container_base: str = "/root/.hermes") -> list[dict[str, str]]:
            nonlocal calls
            calls += 1
            return orig(container_base=container_base)

        monkeypatch.setattr(cf, "get_cache_directory_mounts", _counting)
        img = str(hermes_home / "cache" / "images" / "a.png")
        assert cf.map_cache_path_to_container(img) == "/root/.hermes/cache/images/a.png"
        assert calls == 1

        t0 = time.perf_counter()
        for _ in range(50):
            assert cf.map_cache_path_to_container(img) == "/root/.hermes/cache/images/a.png"
        avg_ms = ((time.perf_counter() - t0) * 1000.0) / 50.0
        assert calls == 1
        assert avg_ms < 1.0, f"map_cache_path_to_container avg {avg_ms:.3f}ms (expected < 1ms)"


class TestDockerAndSSHPerf:
    def test_docker_cold_reuse_single_inspect_and_skips_repeat_version(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        home = tmp_path / "home"
        profile = home / ".hermes"
        project = home / "project"
        profile.mkdir(parents=True)
        project.mkdir(parents=True)
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setenv("HERMES_HOME", str(profile))
        monkeypatch.setattr("hermes_constants._account_home", lambda: home)
        monkeypatch.setattr(docker_env, "find_docker", lambda: "/usr/bin/docker")
        docker_env._cgroup_limits_ok = True
        docker_env._docker_available_exe = None

        inspect_payload = json.dumps([{
            "Id": "cid-reuse-1",
            "Image": "sha256:abc",
            "Config": {"Image": "python:3.11", "User": "1000:1000"},
            "HostConfig": {"NetworkMode": "none", "Privileged": False, "CapAdd": []},
            "Mounts": [{"Type": "bind", "Source": str(project), "Destination": "/workspace", "RW": True}],
        }])
        calls: list[list[str]] = []

        def _fake_run(cmd, **kwargs):
            argv = list(cmd)
            calls.append(argv)
            sub = argv[1] if len(argv) > 1 else ""
            if sub == "ps":
                return subprocess.CompletedProcess(argv, 0, stdout="cid-reuse-1\trunning\n", stderr="")
            if sub == "inspect":
                return subprocess.CompletedProcess(argv, 0, stdout=inspect_payload, stderr="")
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

        monkeypatch.setattr(docker_env.subprocess, "run", _fake_run)
        monkeypatch.setattr(
            docker_env.DockerEnvironment, "_run_bash",
            lambda self, *a, **k: MagicMock(stdout=iter([]), stderr=iter([]), stdin=MagicMock(), poll=lambda: 0, returncode=0),
        )
        monkeypatch.setattr(docker_env.DockerEnvironment, "init_session", lambda self: None)

        env1 = docker_env.DockerEnvironment(
            image="python:3.11", cwd="/workspace", task_id="perf-reuse",
            host_cwd=str(project), auto_mount_cwd=True, network=False,
            persist_across_processes=True, shared_container_key="shared",
        )
        assert env1._container_id == "cid-reuse-1"
        assert len(calls) <= 5, f"expected <= 5 docker CLI calls, got {len(calls)}: {calls}"
        assert sum(1 for c in calls if c[1:2] == ["inspect"]) == 1
        assert sum(1 for c in calls if c[1:2] == ["version"]) == 1

        # Second creation skips redundant `docker version`.
        calls.clear()
        env2 = docker_env.DockerEnvironment(
            image="python:3.11", cwd="/workspace", task_id="perf-reuse",
            host_cwd=str(project), auto_mount_cwd=True, network=False,
            persist_across_processes=True, shared_container_key="shared",
        )
        assert env2._container_id == "cid-reuse-1"
        assert sum(1 for c in calls if c[1:2] == ["version"]) == 0
        assert sum(1 for c in calls if c[1:2] == ["inspect"]) == 1

    def test_ssh_cold_init_single_rtt_when_no_sync_and_two_with_sync(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        ssh_calls: list[list[str]] = []

        def _fake_run(cmd, **kwargs):
            argv = list(cmd)
            if argv[0] == "ssh":
                ssh_calls.append(argv)
                remote = argv[-1]
                # Echo a valid home marker response if requested.
                if "__HERMES_HOME_" in remote:
                    import re
                    m = re.search(r"__HERMES_HOME_[0-9a-f]+__", remote)
                    marker = m.group(0) if m else ""
                    out = f"\n{marker}\n/Users/alice\n{marker}\n"
                    return subprocess.CompletedProcess(argv, 0, stdout=out, stderr="")
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

        monkeypatch.setattr(ssh_env.shutil, "which", lambda _name: "/usr/bin/ssh")
        monkeypatch.setattr(ssh_env.subprocess, "run", _fake_run)

        env = ssh_env.SSHEnvironment(host="mac.local", user="alice", sync_files=False, passthrough_env=False)
        assert len(ssh_calls) == 1, f"expected 1 SSH RTT for sync_files=False, got {len(ssh_calls)}"
        assert env._remote_home == "/Users/alice"
        assert env._remote_home_detected is True
        assert env._snapshot_ready is True

        # SendEnv-scoped ControlMaster socket separation remains intact.
        plain = env._control_socket_for(())
        scoped = env._control_socket_for(("FOO",))
        assert plain != scoped

        # sync_files=True: 1 RTT for connect+home+mkdir+snapshot + 1 RTT for mkdir&&tar.
        ssh_calls.clear()
        popen_cmds: list[list[str]] = []
        f1 = tmp_path / "a.txt"
        f1.write_text("hi", encoding="utf-8")

        def _fake_popen(cmd, **kwargs):
            if cmd[0] == "ssh":
                popen_cmds.append(list(cmd))
            m = MagicMock()
            m.stdout = MagicMock()
            m.returncode = 0
            m.poll.return_value = 0
            m.communicate.return_value = (b"", b"")
            m.stderr = MagicMock()
            m.stderr.read.return_value = b""
            return m

        monkeypatch.setattr(ssh_env.subprocess, "Popen", _fake_popen)
        monkeypatch.setattr(
            ssh_env, "iter_sync_files",
            lambda base: [SyncEntry(str(f1), f"{base}/skills/a.txt", "a.txt")],
        )
        env2 = ssh_env.SSHEnvironment(host="mac.local", user="alice", sync_files=True)
        try:
            assert env2._remote_home == "/Users/alice"
            assert len(ssh_calls) == 1, f"expected 1 run RTT on sync_files=True, got {len(ssh_calls)}"
            assert len(popen_cmds) == 1, f"expected 1 tar-pipe RTT on sync_files=True, got {len(popen_cmds)}"
            assert "mkdir -p" in popen_cmds[0][-1] and "tar xf -" in popen_cmds[0][-1]
        finally:
            env2._sync_manager = None
            env2.cleanup()
            env.cleanup()


class TestDeviceFetchPerf:
    def _make_device(self) -> device_mod.DeviceEnvironment:
        env = device_mod.DeviceEnvironment.__new__(device_mod.DeviceEnvironment)
        env._snapshot_ready = True
        env._persist_env = True
        env._snapshot_path = "/tmp/hermes-snap-test"
        env._cwd_marker = "__HERMES_CWD__"
        env._pipe_marker = ""
        env._cwd_fallback_marker = ""
        env._passthrough_env = False
        env._profile_scoped_passthrough = False
        env._secret_fd = ""
        env._secret_names = ()
        env._secret_gen = ""
        env._secret_src = ""
        env._secret_restore = ""
        env._session_id = "test"
        env.cwd = "/tmp"
        env.timeout = 60
        return env

    def test_fetch_file_chunks_gzip_and_sha256_and_skips_env_redump(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        env = self._make_device()
        payload = (b"hello world! " * 100_000)  # ~1.3 MiB (> 2 raw chunks, compresses tiny)
        expected_sha = hashlib.sha256(payload).hexdigest()
        wrapped_scripts: list[str] = []
        exec_calls = 0

        def _fake_exec(cmd: str, **kwargs) -> dict:
            nonlocal exec_calls
            exec_calls += 1
            wrapped = env._wrap_command(cmd, env.cwd)
            wrapped_scripts.append(wrapped)
            if "gzip -c" in cmd:
                import re
                m = re.search(r"__HERMES_FETCH_[0-9a-f]+__", cmd)
                marker = m.group(0)
                b64 = base64.b64encode(gzip.compress(payload)).decode("ascii")
                return {"output": f"{marker}:gz:{len(payload)}\n{b64}\n{marker}\n", "returncode": 0}
            if "sha256sum" in cmd:
                return {"output": f"{expected_sha}  -\n", "returncode": 0}
            raise AssertionError(f"unexpected command: {cmd}")

        monkeypatch.setattr(env, "execute", _fake_exec)
        got = env.fetch_file_chunks("/tmp/big.txt", len(payload))
        assert got == payload
        assert exec_calls == 2  # 1 gzip chunk + 1 sha256 verify (vs 3 raw chunks!)
        # Internal fetch commands must NOT re-dump the bash snapshot.
        assert all("mktemp" not in s for s in wrapped_scripts)

    def test_fetch_file_chunks_rejects_trailing_gzip_garbage(self) -> None:
        raw = b"abc" * 100
        bad = gzip.compress(raw) + b"extra"
        b64 = base64.b64encode(bad).decode("ascii")
        out = f"M:gz:{len(raw)}\n{b64}\nM\n"
        with pytest.raises(device_mod.FileFetchError):
            device_mod._parse_fetch_chunk(out, "M", "/tmp/x", len(raw))

    def test_fetch_file_chunks_falls_back_to_raw_when_gzip_unavailable(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        env = self._make_device()
        payload = os.urandom(600_000)
        seen_gzip_probes = 0

        def _fake_exec(cmd: str, **kwargs) -> dict:
            nonlocal seen_gzip_probes
            import re
            m = re.search(r"__HERMES_FETCH_[0-9a-f]+__", cmd)
            marker = m.group(0)
            if "gzip -c" in cmd:
                seen_gzip_probes += 1
                raw_chunk = payload[:524_288]
                b64 = base64.b64encode(raw_chunk).decode("ascii")
                return {"output": f"{marker}:raw:{len(raw_chunk)}\n{b64}\n{marker}\n", "returncode": 0}
            raw_chunk = payload[524_288:]
            b64 = base64.b64encode(raw_chunk).decode("ascii")
            return {"output": f"{marker}\n{b64}\n{marker}\n", "returncode": 0}

        monkeypatch.setattr(env, "execute", _fake_exec)
        assert env.fetch_file_chunks("/tmp/bin.dat", len(payload)) == payload
        assert seen_gzip_probes == 1


class TestWorkspacePathsAndMachinesPerf:
    def test_resolve_path_and_warning_call_env_type_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.chdir(tmp_path)
        calls = 0

        def _fake_env_type(task_id: str = "default") -> str:
            nonlocal calls
            calls += 1
            return "docker"

        monkeypatch.setattr(wp, "_terminal_env_type_for_task", _fake_env_type)
        monkeypatch.setattr(wp, "_authoritative_workspace_root", lambda _t: "/workspace")
        monkeypatch.setattr(wp, "_device_route", lambda _t: None)

        resolved = wp._resolve_path_for_task("sub/file.py", "t1")
        assert str(resolved) == "/workspace/sub/file.py"
        assert calls == 1

        calls = 0
        warning = wp._path_resolution_warning("sub/file.py", resolved, "t1")
        assert warning is None
        assert calls == 1

    def test_terminal_env_type_calls_get_env_config_once(
        self, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import tools.terminal_tool as tt

        calls = 0

        def _fake_cfg() -> dict:
            nonlocal calls
            calls += 1
            return {"env_type": "local"}

        monkeypatch.setattr(tt, "_get_env_config", _fake_cfg)
        monkeypatch.setattr(tt, "resolve_task_overrides", lambda _t: {})
        monkeypatch.setattr(tt, "_cached_env_on_backend", lambda _k, _b: None)
        assert wp._terminal_env_type_for_task("perf-task") == "local"
        assert calls == 1

    def test_list_agent_machines_caches_by_stat_signature(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from hermes_cli import gateway_connections as store

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        machines_mod._machines_cache.clear()
        store.save_connection({"kind": "ssh", "label": "Devbox", "host": "dev.lan", "user": "u", "agentExec": True})

        read_calls = 0
        orig_read = store.read_registry

        def _counting_read(*args, **kwargs):
            nonlocal read_calls
            read_calls += 1
            return orig_read(*args, **kwargs)

        monkeypatch.setattr(machines_mod, "read_registry", _counting_read)
        assert [m["id"] for m in machines_mod.list_agent_machines()] == ["devbox"]
        assert read_calls == 1
        assert [m["id"] for m in machines_mod.list_agent_machines()] == ["devbox"]
        assert read_calls == 1

        # Saving a new machine changes the file stat signature -> cache invalidates.
        store.save_connection({"kind": "ssh", "label": "GPU", "host": "gpu.lan", "user": "u", "agentExec": True})
        assert [m["id"] for m in machines_mod.list_agent_machines()] == ["devbox", "gpu"]
        assert read_calls == 2
