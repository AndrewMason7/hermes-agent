"""Regression tests for Round 3 security audit fixes (terminal_backends, pm, approval)."""

import base64
import gzip
import io
import os
import tarfile
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from approval.floors import _has_allowlist_shell_operator
from pm.store import _extract_zip
from terminal_backends import device as device_env
from terminal_backends import docker as docker_env
from terminal_backends import docker_ownership
from terminal_backends.environment_session_env import _passthrough_save_restore
from terminal_backends.file_sync import FileSyncManager, _is_pruned_skill_path
from terminal_backends.ssh import SSHEnvironment


def test_docker_recreate_rejects_networked_container_under_airgap(monkeypatch):
    """_recreate_container must enforce docker_network=false and strip privileges on reuse."""
    env = docker_env.DockerEnvironment.__new__(docker_env.DockerEnvironment)
    env._container_id = "old"
    env._docker_exe = "docker"
    env._labels = {"hermes-task-id": "t1", "hermes-profile": "p1"}
    env._image = "python:3.12"
    env._image_pinned = True
    env._network = False
    env._image_uses_s6_init = False
    env._snap_compat = False
    env._sandbox_mounts = []
    env._all_run_args = []
    env._run_env_values = {}
    env.cwd = "/workspace"
    removed = []

    monkeypatch.setattr(docker_env.DockerEnvironment, "_find_reusable_container", lambda self, *a: ("bridgecid", "running"))
    monkeypatch.setattr(docker_env.DockerEnvironment, "_container_image", lambda self, cid, info=None: "python:3.12")
    monkeypatch.setattr(docker_env.DockerEnvironment, "_container_network_mode", lambda self, cid, info=None: "bridge")
    monkeypatch.setattr(
        docker_env,
        "run_capture",
        lambda cmd, **kw: removed.append(cmd) or SimpleNamespace(returncode=0, stdout="freshcid\n", stderr=""),
    )
    monkeypatch.setattr(docker_env.DockerEnvironment, "init_session", lambda self: None)

    assert env._recreate_container() is True
    assert any("rm" in cmd and "bridgecid" in cmd for cmd in removed)
    assert env._container_id == "freshcid"


def test_docker_volatile_mount_spec_only_matches_safe_skills_prefix(tmp_path, monkeypatch):
    """Arbitrary /tmp binds must not share the volatile skills placeholder."""
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(docker_env.tempfile, "tempdir", str(tmp_path))
    safe_skills = tmp_path / "hermes-skills-safe-abc123"
    arbitrary_a = tmp_path / "project-a"
    arbitrary_b = tmp_path / "project-b"
    assert docker_env._is_volatile_mount_spec(f"{safe_skills}:/root/.hermes/skills:ro") is True
    assert docker_env._is_volatile_mount_spec(f"{arbitrary_a}:/data:ro") is False
    assert docker_env._is_volatile_mount_spec(f"{arbitrary_b}:/data:ro") is False


def test_docker_ownership_handback_normalizes_dotdot_against_nested_mount(tmp_path, monkeypatch):
    """Lexical .. inside host_path must not bypass the nested-mount exclusion check."""
    ws = tmp_path / "ws"
    ws.mkdir()
    other = tmp_path / "host_data"
    other.mkdir()
    secret = other / "secret.bin"
    secret.write_bytes(b"x")
    docker_calls = []
    info = {
        "Config": {"User": "0:0"},
        "Mounts": [
            {"Type": "bind", "Source": str(ws), "Destination": "/workspace"},
            {"Type": "bind", "Source": str(other), "Destination": "/host_data"},
        ],
    }
    monkeypatch.setattr(docker_ownership, "_handback_ids", lambda exe: (1000, 1000))
    monkeypatch.setattr(
        docker_ownership,
        "run_capture",
        lambda cmd, **kw: SimpleNamespace(returncode=0, stdout="cid1\n", stderr=""),
    )
    monkeypatch.setattr(docker_ownership, "_inspect", lambda exe, cid: info)
    monkeypatch.setattr(docker_ownership, "_sandbox_binds", lambda inf: [(str(ws), "/workspace")])
    monkeypatch.setattr(
        docker_ownership,
        "_docker",
        lambda *a, **kw: docker_calls.append(a) or SimpleNamespace(returncode=0, stdout=b"/x\0", stderr=b""),
    )

    non_canonical = f"{ws}/../host_data/secret.bin"
    assert docker_ownership._hand_back_media_file("docker", non_canonical) is None
    assert docker_calls == []


@pytest.mark.parametrize("header_suffix", [":gz:-1", ":gz:abc", ":gz:999999999", ":raw:-1", ":raw:abc", ":raw:999999999"])
def test_device_parse_fetch_chunk_rejects_bad_lengths(header_suffix):
    """_parse_fetch_chunk must raise FileFetchError before decompressing on invalid/unbounded lengths."""
    marker = "M123456"
    payload = base64.b64encode(gzip.compress(b"A" * 1024)).decode()
    with pytest.raises(device_env.FileFetchError):
        device_env._parse_fetch_chunk(
            f"{marker}{header_suffix}\n{payload}\n{marker}",
            marker,
            "/tmp/x",
            1024,
            max_expected=4096,
        )


def test_file_sync_rejects_backslash_git_and_compressed_tar(tmp_path):
    """file_sync must prune .git\\config and reject compressed tar bombs."""
    assert _is_pruned_skill_path(".git/config") is True
    assert _is_pruned_skill_path(r".git\config") is True

    skills_dir = tmp_path / "skills" / "demo"
    skills_dir.mkdir(parents=True)
    host_file = skills_dir / "SKILL.md"
    host_file.write_text("orig", encoding="utf-8")

    def _write_gzip_tar(dest: Path):
        with tarfile.open(dest, "w:gz") as tf:
            data = b"modified"
            info = tarfile.TarInfo("root/.hermes/skills/demo/SKILL.md")
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))

    from terminal_backends.file_sync import SyncEntry

    mgr = FileSyncManager(
        get_files_fn=lambda: [SyncEntry(str(host_file), "/root/.hermes/skills/demo/SKILL.md", "demo/SKILL.md")],
        upload_fn=lambda *a: None,
        delete_fn=lambda *a: None,
        bulk_download_fn=_write_gzip_tar,
    )
    with pytest.raises(tarfile.ReadError):
        mgr._sync_back_impl()
    assert host_file.read_text(encoding="utf-8") == "orig"


def test_pm_extract_zip_never_overwrites_existing_file_with_symlink_target(tmp_path):
    """A duplicate symlink entry in a zip must never overwrite an extracted regular file."""
    zpath = tmp_path / "dup.zip"
    dest = tmp_path / "out"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("existing.txt", "real-content")
        zi = zipfile.ZipInfo("existing.txt")
        zi.external_attr = 0o120777 << 16
        zf.writestr(zi, "evil-target")
    _extract_zip(zpath, dest)
    assert (dest / "existing.txt").read_text(encoding="utf-8") == "real-content"


def test_pm_extract_zip_rejects_oversized_symlink_target(tmp_path):
    zpath = tmp_path / "biglink.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zi = zipfile.ZipInfo("lnk")
        zi.external_attr = 0o120777 << 16
        zf.writestr(zi, "a" * 5000)
    with pytest.raises(ValueError, match="4096"):
        _extract_zip(zpath, tmp_path / "out")


def test_ssh_scp_and_tar_include_option_terminators(monkeypatch, tmp_path):
    env = SSHEnvironment.__new__(SSHEnvironment)
    env.host = "example.com"
    env.user = "alice"
    env.port = 22
    env.key_path = ""
    env.control_socket = "/tmp/ctrl.sock"
    env._remote_home = "/home/alice"
    env._build_ssh_command = lambda: ["ssh", "--", "alice@example.com"]
    env._run_ssh = lambda *a, **kw: None

    captured = []
    monkeypatch.setattr(
        "terminal_backends.ssh.run_capture",
        lambda cmd, **kw: captured.append(cmd) or SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    env._scp_upload("-dash.txt", "/home/alice/.hermes/skills/f.txt")
    assert "--" in captured[0]
    assert captured[0].index("--") < captured[0].index("-dash.txt")

    import io

    tar_cmds = []

    class _FakePopen:
        def __init__(self, cmd, **kw):
            tar_cmds.append(cmd)
            self.stdout = io.BytesIO(b"")

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

    monkeypatch.setattr("terminal_backends.ssh.subprocess.Popen", _FakePopen)
    env._ssh_bulk_download(tmp_path / "out.tar")
    assert " -C / -- " in tar_cmds[0][-1]


def test_allowlist_blocks_unquoted_parens():
    assert _has_allowlist_shell_operator("(id)") is True
    assert _has_allowlist_shell_operator("echo (id)") is True
    assert _has_allowlist_shell_operator("echo *(foo)") is True
    assert _has_allowlist_shell_operator("a=(1 2)") is True


def test_passthrough_save_restore_skips_invalid_names():
    save, restore = _passthrough_save_restore(["GOOD_VAR", "BAD;id #"])
    joined = "\n".join(save + restore)
    assert "GOOD_VAR" in joined
    assert "BAD;id" not in joined
