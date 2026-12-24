import json
import pytest

from hermes_cli import ssh_workspace_fs, web_server
from hermes_cli.web_routers import files as file_routes

pytest.importorskip("starlette.testclient")
from starlette.testclient import TestClient


@pytest.fixture
def client():
    previous_auth_required = getattr(web_server.app.state, "auth_required", None)
    web_server.app.state.auth_required = False
    test_client = TestClient(web_server.app)
    test_client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    try:
        yield test_client
    finally:
        if previous_auth_required is None:
            try:
                delattr(web_server.app.state, "auth_required")
            except AttributeError:
                pass
        else:
            web_server.app.state.auth_required = previous_auth_required


class FakeDeviceSshFs:
    cwd = "/Users/andrew"

    def __init__(self, files=None, links=None):
        self.files = files or {"/Users/andrew/archive/reorg-manifest-mac-2026-12-20.json": b'{"ok":true}'}
        self.links = links or {}
        self.read_calls = []

    def normalize(self, path):
        return path.strip()

    def inspect_file(self, path):
        norm = self.normalize(path)
        resolved = self.links.get(norm, norm)
        if resolved not in self.files:
            raise ssh_workspace_fs.SshWorkspaceFsError("ENOENT", "missing")
        return resolved, len(self.files[resolved])

    def stat_file(self, path):
        resolved, size = self.inspect_file(path)
        return resolved, size, "1700000000:123"

    def read_bytes(self, path, *, max_bytes, read_limit=None):
        self.read_calls.append(path)
        resolved, _size = self.inspect_file(path)
        data = self.files[resolved]
        clipped = data[:read_limit] if read_limit is not None else data[:max_bytes]
        return clipped, len(data), resolved

    def stream_file(self, path):
        self.read_calls.append(path)
        resolved, _size = self.inspect_file(path)
        yield self.files[resolved]

    def read_range(self, path, start, length):
        self.read_calls.append(path)
        resolved, _size = self.inspect_file(path)
        return self.files[resolved][start : start + length]

    def list_dir(self, path, hidden):
        if path.endswith("/ssh_link"):
            return {
                "resolvedPath": "/Users/andrew/.ssh",
                "entries": [
                    {"name": "id_ed25519", "path": f"{path}/id_ed25519", "isDirectory": False},
                    {"name": "config", "path": f"{path}/config", "isDirectory": False},
                ],
            }
        return {
            "resolvedPath": path.rstrip("/"),
            "entries": [
                {"name": "notes.txt", "path": f"{path.rstrip('/')}/notes.txt", "isDirectory": False},
                {"name": ".env", "path": f"{path.rstrip('/')}/.env", "isDirectory": False},
                {
                    "name": "innocent.txt",
                    "path": f"{path.rstrip('/')}/innocent.txt",
                    "resolvedPath": "/Users/andrew/.env",
                    "isDirectory": False,
                },
                {
                    "name": "ssh_link",
                    "path": f"{path.rstrip('/')}/ssh_link",
                    "resolvedPath": "/Users/andrew/.ssh",
                    "isDirectory": True,
                },
            ],
        }

    def git_root(self, path):
        return "/Users/andrew/GitHub/hermes-agent"

    def git_branch(self, cwd):
        return "main"


def _mac_machine(user="andrew"):
    return {
        "id": "mac",
        "label": "Mac",
        "host": "100.69.249.98",
        "user": user,
        "port": 22,
        "key_path": "",
    }


def test_device_param_routes_reads_through_saved_ssh_machine(client, monkeypatch):
    fake = FakeDeviceSshFs()
    captured = {}

    monkeypatch.setattr("tools.user_device.machines.find_agent_machine", lambda did: _mac_machine() if did == "mac" else None)

    def fake_factory(cache_key, terminal):
        captured["cache_key"] = cache_key
        captured["terminal"] = terminal
        return fake

    monkeypatch.setattr(ssh_workspace_fs, "get_ssh_workspace_fs", fake_factory)

    path = "/Users/andrew/archive/reorg-manifest-mac-2026-12-20.json"
    read_resp = client.get("/api/fs/read-text", params={"path": path, "device": "mac"})
    assert read_resp.status_code == 200
    body = read_resp.json()
    assert json.loads(body["text"]) == {"ok": True}
    assert body["path"] == path
    assert body["byteSize"] == len(b'{"ok":true}')
    assert captured["cache_key"] == "device:mac"
    assert captured["terminal"]["backend"] == "ssh"
    assert captured["terminal"]["ssh_host"] == "100.69.249.98"
    assert captured["terminal"]["ssh_user"] == "andrew"

    data_url_resp = client.get("/api/fs/read-data-url", params={"path": path, "device": "mac"})
    assert data_url_resp.status_code == 200
    assert data_url_resp.json()["dataUrl"].startswith("data:application/json;base64,")

    stat_resp = client.get("/api/fs/stat", params={"path": path, "device": "mac"})
    assert stat_resp.status_code == 200
    assert stat_resp.json()["path"] == path
    assert stat_resp.json()["size"] == len(b'{"ok":true}')

    dl_resp = client.get("/api/fs/download", params={"path": path, "device": "mac"})
    assert dl_resp.status_code == 200
    assert dl_resp.content == b'{"ok":true}'

    list_resp = client.get("/api/fs/list", params={"path": "/Users/andrew/archive", "device": "mac"})
    assert list_resp.status_code == 200
    assert [e["name"] for e in list_resp.json()["entries"]] == ["notes.txt"]

    git_root_resp = client.get("/api/fs/git-root", params={"path": "/Users/andrew/GitHub/hermes-agent", "device": "mac"})
    assert git_root_resp.status_code == 200
    assert git_root_resp.json()["root"] == "/Users/andrew/GitHub/hermes-agent"

    cwd_resp = client.get("/api/fs/default-cwd", params={"device": "mac"})
    assert cwd_resp.status_code == 200
    assert cwd_resp.json() == {"cwd": "/Users/andrew", "branch": "main"}


def test_device_param_skips_local_host_file_shortcut(client, monkeypatch):
    fake = FakeDeviceSshFs(files={"/home/claw/.hermes/images/shot.png": b"remote-png"})
    host_checks = []
    monkeypatch.setattr(file_routes, "_is_host_file", lambda p, prof: host_checks.append((p, prof)) or True)
    monkeypatch.setattr("tools.user_device.machines.find_agent_machine", lambda did: _mac_machine() if did == "mac" else None)
    monkeypatch.setattr(ssh_workspace_fs, "get_ssh_workspace_fs", lambda _k, _t: fake)

    resp = client.get("/api/fs/read-data-url", params={"path": "/home/claw/.hermes/images/shot.png", "device": "mac"})
    assert resp.status_code == 200
    assert host_checks == []
    assert fake.read_calls == ["/home/claw/.hermes/images/shot.png"]


def test_device_param_rejects_unknown_invalid_and_userless_machines(client, monkeypatch):
    monkeypatch.setattr("tools.user_device.machines.find_agent_machine", lambda did: _mac_machine(user="") if did == "nouser" else None)

    for bad in ("../etc", "mac/sub", "mac\\sub", "mac\0x"):
        resp = client.get("/api/fs/read-text", params={"path": "/tmp/a.txt", "device": bad})
        assert resp.status_code == 400, (bad, resp.status_code)

    missing = client.get("/api/fs/read-text", params={"path": "/tmp/a.txt", "device": "unknown"})
    assert missing.status_code == 404

    no_user = client.get("/api/fs/read-text", params={"path": "/tmp/a.txt", "device": "nouser"})
    assert no_user.status_code == 503


def test_device_param_blocks_sensitive_paths_before_reading(client, monkeypatch):
    fake = FakeDeviceSshFs(
        files={"/Users/andrew/keys/secret": b"top-secret", "/Users/andrew/.env": b"TOKEN=1"},
        links={
            "/Users/andrew/.ssh/id_ed25519": "/Users/andrew/keys/secret",
            "/Users/andrew/safe-link.txt": "/Users/andrew/.env",
        },
    )
    monkeypatch.setattr("tools.user_device.machines.find_agent_machine", lambda did: _mac_machine() if did == "mac" else None)
    monkeypatch.setattr(ssh_workspace_fs, "get_ssh_workspace_fs", lambda _k, _t: fake)

    for path in ("/Users/andrew/.ssh/id_ed25519", "/Users/andrew/safe-link.txt"):
        for endpoint in ("/api/fs/read-text", "/api/fs/read-data-url", "/api/fs/download", "/api/fs/stat"):
            resp = client.get(endpoint, params={"path": path, "device": "mac"})
            assert resp.status_code == 403, (endpoint, path, resp.status_code)
    assert fake.read_calls == []


def test_device_ticket_is_bound_to_device_and_streams_download(client, tmp_path, monkeypatch):
    monkeypatch.setattr(web_server.app.state, "ui_surface", "webapp", raising=False)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    fake = FakeDeviceSshFs()
    monkeypatch.setattr("tools.user_device.machines.find_agent_machine", lambda did: _mac_machine() if did == "mac" else None)
    monkeypatch.setattr(ssh_workspace_fs, "get_ssh_workspace_fs", lambda _k, _t: fake)

    path = "/Users/andrew/archive/reorg-manifest-mac-2026-12-20.json"
    ticket_resp = client.post(
        "/api/files/ticket",
        json={"route": "download", "path": path, "device": "mac"},
    )
    assert ticket_resp.status_code == 200, ticket_resp.text
    ticket = ticket_resp.json()["ticket"]

    # Wrong or omitted device must NOT redeem a device-bound ticket.
    bare_client = TestClient(web_server.app)
    assert bare_client.get("/api/fs/download", params={"path": path, "ticket": ticket}).status_code == 401
    assert bare_client.get("/api/fs/download", params={"path": path, "device": "other", "ticket": ticket}).status_code == 401

    ok_resp = bare_client.get("/api/fs/download", params={"path": path, "device": "mac", "ticket": ticket})
    assert ok_resp.status_code == 200
    assert ok_resp.content == b'{"ok":true}'


def test_fs_list_blocks_symlinked_sensitive_dirs_and_entries(client, monkeypatch):
    fake = FakeDeviceSshFs()
    monkeypatch.setattr("tools.user_device.machines.find_agent_machine", lambda did: _mac_machine() if did == "mac" else None)
    monkeypatch.setattr(ssh_workspace_fs, "get_ssh_workspace_fs", lambda _k, _t: fake)

    direct_link = client.get("/api/fs/list", params={"path": "/tmp/x/ssh_link", "device": "mac"})
    assert direct_link.status_code == 200
    assert direct_link.json() == {"entries": []}

    parent = client.get("/api/fs/list", params={"path": "/tmp/x", "device": "mac"})
    assert parent.status_code == 200
    body = parent.json()
    assert "resolvedPath" not in body
    assert [e["name"] for e in body["entries"]] == ["notes.txt"]
    assert "resolvedPath" not in body["entries"][0]


def test_device_ticket_revokes_and_evicts_on_deny_or_retarget(client, tmp_path, monkeypatch):
    monkeypatch.setattr(web_server.app.state, "ui_surface", "webapp", raising=False)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    fake = FakeDeviceSshFs()
    state = {"machine": _mac_machine()}
    evicted = []

    monkeypatch.setattr("tools.user_device.machines.find_agent_machine", lambda did: state["machine"] if did == "mac" else None)
    monkeypatch.setattr(ssh_workspace_fs, "get_ssh_workspace_fs", lambda _k, _t: fake)
    monkeypatch.setattr(ssh_workspace_fs, "evict_ssh_workspace_fs", lambda key: evicted.append(key))

    path = "/Users/andrew/archive/reorg-manifest-mac-2026-12-20.json"
    bare_client = TestClient(web_server.app)

    # 1) Retargeting host kills an existing ticket and evicts the cached SSH adapter.
    t1 = client.post("/api/files/ticket", json={"route": "download", "path": path, "device": "mac"}).json()["ticket"]
    state["machine"] = {**_mac_machine(), "host": "100.69.249.99"}
    r1 = bare_client.get("/api/fs/download", params={"path": path, "device": "mac", "ticket": t1})
    assert r1.status_code == 404
    assert "device:mac" in evicted

    # 2) Denying/removing the machine kills an existing ticket and evicts the cached SSH adapter.
    evicted.clear()
    t2 = client.post("/api/files/ticket", json={"route": "download", "path": path, "device": "mac"}).json()["ticket"]
    state["machine"] = None
    r2 = bare_client.get("/api/fs/download", params={"path": path, "device": "mac", "ticket": t2})
    assert r2.status_code == 404
    assert "device:mac" in evicted

    # 3) Direct reads after removal also evict stale cache and return 404.
    evicted.clear()
    r3 = client.get("/api/fs/read-text", params={"path": path, "device": "mac"})
    assert r3.status_code == 404
    assert evicted == ["device:mac"]


def test_evict_unknown_device_does_not_leak_dial_locks():
    before = set(ssh_workspace_fs._DIAL_LOCKS.keys())
    for i in range(500):
        ssh_workspace_fs.evict_ssh_workspace_fs(f"device:nonexistent-{i}")
    after = set(ssh_workspace_fs._DIAL_LOCKS.keys())
    assert after == before


def test_ssh_list_dir_python_fast_path_parses_json_and_truncation():
    class FakeEnv:
        _remote_home = "/Users/andrew"
        cwd = "/Users/andrew"
        timeout = 30

        def execute(self, command, cwd=None, stdin_data=None, timeout=None):
            assert "python3 -c" in command
            return {
                "returncode": 0,
                "output": (
                    '__HERMES_FS_JSON__:{"resolvedPath":"/Users/andrew/archive",'
                    '"entries":[["b.txt","/Users/andrew/archive/b.txt",false,""],'
                    '["sub","/Users/andrew/archive/sub",true,""],'
                    '["lnk","/Users/andrew/archive/lnk",false,"/Users/andrew/.env"],'
                    '[".git","/Users/andrew/archive/.git",true,""]],'
                    '"truncated":true}\n'
                ),
            }

    fs = ssh_workspace_fs.SshWorkspaceFs(FakeEnv())
    res = fs.list_dir("/Users/andrew/archive", {".git"}, max_entries=4)
    assert res["resolvedPath"] == "/Users/andrew/archive"
    assert res["truncated"] is True
    assert [e["name"] for e in res["entries"]] == ["sub", "b.txt", "lnk"]
    assert res["entries"][2]["resolvedPath"] == "/Users/andrew/.env"


def test_macos_users_path_fallback_routes_without_device_param(client, monkeypatch):
    fake = FakeDeviceSshFs(
        files={
            "/Users/andrew/archive/reorg-manifest-mac-2026-12-20.json": b'{"host":"mac"}',
            "/Users/andrew/.ssh/id_ed25519": b"secret",
        }
    )
    monkeypatch.setattr("tools.user_device.machines.list_agent_machines", lambda: (_mac_machine(),))
    monkeypatch.setattr("tools.user_device.machines.find_agent_machine", lambda did: _mac_machine() if did == "mac" else None)
    monkeypatch.setattr(ssh_workspace_fs, "get_ssh_workspace_fs", lambda _k, _t: fake)

    path = "/Users/andrew/archive/reorg-manifest-mac-2026-12-20.json"
    r_read = client.get("/api/fs/read-text", params={"path": path})
    assert r_read.status_code == 200
    assert json.loads(r_read.json()["text"]) == {"host": "mac"}

    r_stat = client.get("/api/fs/stat", params={"path": path})
    assert r_stat.status_code == 200
    assert r_stat.json()["size"] == len(b'{"host":"mac"}')

    r_list = client.get("/api/fs/list", params={"path": "/Users/andrew/archive"})
    assert r_list.status_code == 200
    assert [e["name"] for e in r_list.json()["entries"]] == ["notes.txt"]

    r_ssh = client.get("/api/fs/read-text", params={"path": "/Users/andrew/.ssh/id_ed25519"})
    assert r_ssh.status_code == 403

    # Path traversal out of /Users/<user> must never fall back to the Mac.
    assert file_routes._fallback_macos_device_for_path("/Users/andrew/../../etc/passwd") is None
    assert file_routes._fallback_macos_device_for_path("/Users/andrew_other/file.txt") is None
    assert file_routes._fallback_macos_device_for_path("/home/claw/file.txt") is None


def test_macos_fallback_refuses_ambiguous_user_and_revokes_ticket(client, tmp_path, monkeypatch):
    monkeypatch.setattr(web_server.app.state, "ui_surface", "webapp", raising=False)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    second_mac = {**_mac_machine(), "id": "mac2", "host": "100.69.249.99"}
    monkeypatch.setattr("tools.user_device.machines.list_agent_machines", lambda: (_mac_machine(), second_mac))
    assert file_routes._fallback_macos_device_for_path("/Users/andrew/archive/x.json") is None

    # Ticket minted without explicit device still binds fallback device_id="mac" and revokes cleanly.
    fake = FakeDeviceSshFs()
    state = {"machine": _mac_machine()}
    evicted = []
    monkeypatch.setattr(
        "tools.user_device.machines.list_agent_machines",
        lambda: (state["machine"],) if state["machine"] else (),
    )
    monkeypatch.setattr(
        "tools.user_device.machines.find_agent_machine",
        lambda did: state["machine"] if did == "mac" else None,
    )
    monkeypatch.setattr(
        ssh_workspace_fs,
        "get_ssh_workspace_fs",
        lambda _k, terminal: fake if terminal.get("backend") == "ssh" else None,
    )
    monkeypatch.setattr(ssh_workspace_fs, "evict_ssh_workspace_fs", lambda key: evicted.append(key))

    path = "/Users/andrew/archive/reorg-manifest-mac-2026-12-20.json"
    t = client.post("/api/files/ticket", json={"route": "download", "path": path}).json()["ticket"]
    bare_client = TestClient(web_server.app)
    assert bare_client.get("/api/fs/download", params={"path": path, "ticket": t}).status_code == 200
    state["machine"] = None
    assert bare_client.get("/api/fs/download", params={"path": path, "ticket": t}).status_code == 404
    assert "device:mac" in evicted


def test_sensitive_filename_blocks_key_and_cert_extensions_generically():
    for path in (
        "/tmp/cert.pem",
        "/tmp/CERT.PEM",
        "/tmp/private.key",
        "/tmp/signing.p12",
        "/tmp/SIGNING.P12",
        "/tmp/bundle.pfx",
    ):
        assert file_routes._is_sensitive_path(file_routes.PurePosixPath(path)), path
    for safe in ("/tmp/notes.txt", "/tmp/report.json", "/tmp/pem_notes.md", "/tmp/keyframe.png"):
        assert not file_routes._is_sensitive_path(file_routes.PurePosixPath(safe)), safe
