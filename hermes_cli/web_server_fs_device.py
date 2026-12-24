"""Saved SSH machine resolution and remote listing guards for dashboard file routes."""
from __future__ import annotations

import asyncio
import contextlib
import logging
import posixpath
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Optional

from fastapi import HTTPException

from hermes_cli import web_server_file_tickets as file_tickets

logger = logging.getLogger(__name__)


def normalize_device_id(device: Optional[str]) -> Optional[str]:
    """Validate and normalize an optional saved SSH machine identifier."""
    if device is None:
        return None
    text = str(device).strip()
    if not text:
        return None
    if "\0" in text or "/" in text or "\\" in text or ".." in text:
        raise HTTPException(status_code=400, detail="Invalid device identifier")
    return text


def device_endpoint_fingerprint(machine: dict) -> tuple[str, str, int, str]:
    """Endpoint identity tuple bound into file tickets for revocation on retarget."""
    return (
        str(machine["host"]),
        str(machine.get("user") or "").strip(),
        int(machine.get("port") or 22),
        str(machine.get("key_path") or ""),
    )


def device_fs_backend(
    device: str,
    profile: Optional[str],
    *,
    profile_home_fn: Callable[[Optional[str]], Path | None],
    raise_backend_error: Callable[[Exception], None],
):
    """Return an SSH workspace adapter for a saved ``agentExec: true`` SSH machine."""
    from hermes_cli.ssh_workspace_fs import (
        SshWorkspaceFsError,
        evict_ssh_workspace_fs,
        get_ssh_workspace_fs,
    )
    from tools.user_device.machines import find_agent_machine

    device_id = normalize_device_id(device)
    if device_id is None:
        return None
    profile_home_fn(profile)
    cache_key = f"device:{device_id}"
    machine = find_agent_machine(device_id)
    if machine is None:
        evict_ssh_workspace_fs(cache_key)
        raise HTTPException(
            status_code=404,
            detail="Saved SSH machine not found or not enabled for agent access",
        )
    ssh_user = str(machine.get("user") or "").strip()
    if not ssh_user:
        evict_ssh_workspace_fs(cache_key)
        raise HTTPException(
            status_code=503,
            detail="Saved SSH machine requires an explicit user for file access",
        )
    terminal = {
        "backend": "ssh",
        "ssh_host": str(machine["host"]),
        "ssh_user": ssh_user,
        "ssh_port": int(machine.get("port") or 22),
        "ssh_key": str(machine.get("key_path") or ""),
        "cwd": "~",
        "timeout": 60,
    }
    try:
        return get_ssh_workspace_fs(cache_key, terminal)
    except SshWorkspaceFsError as exc:
        logger.warning("SSH machine %s is unavailable: %s", device_id, exc.__cause__ or exc)
        raise_backend_error(exc)


def fallback_macos_device_for_path(path: str) -> Optional[str]:
    """Map a non-local ``/Users/<user>/...`` path to the unique saved ``agentExec: true`` SSH
    machine with that exact ``user`` so unmodified mobile/desktop clients can open Mac paths."""
    raw = str(path or "").strip()
    if not raw or "\0" in raw or not raw.startswith("/Users/"):
        return None
    norm = posixpath.normpath(raw)
    if not norm.startswith("/Users/"):
        return None
    user_segment = norm[len("/Users/"):].split("/", 1)[0].strip()
    if not user_segment or user_segment in {".", ".."}:
        return None
    local_candidate = Path(norm)
    try:
        if local_candidate.exists() or local_candidate.is_symlink():
            return None
    except OSError:
        return None
    from tools.user_device.machines import list_agent_machines

    matches = [
        machine["id"]
        for machine in list_agent_machines()
        if str(machine.get("user") or "").strip() == user_segment
    ]
    return matches[0] if len(matches) == 1 else None


def filter_remote_listing(
    backend: Any,
    path: str,
    listing: dict[str, Any],
    *,
    is_sensitive_path: Callable[[PurePosixPath], bool],
) -> dict[str, Any]:
    """Hide sensitive directories/entries even when reached through a symlink, and drop internal
    ``resolvedPath`` metadata before returning the listing to the client."""
    resolved_dir = listing.pop("resolvedPath", None)
    dir_candidates = [path]
    if resolved_dir:
        dir_candidates.append(resolved_dir)
    with contextlib.suppress(Exception):
        dir_candidates.append(backend.normalize(path))
    if any(is_sensitive_path(PurePosixPath(c)) for c in dir_candidates if c):
        return {"entries": []}
    safe_entries = []
    for entry in listing["entries"]:
        entry_resolved = entry.pop("resolvedPath", None)
        checks = [PurePosixPath(entry["path"])]
        if resolved_dir:
            checks.append(PurePosixPath(resolved_dir) / entry["name"])
        if entry_resolved:
            checks.append(PurePosixPath(entry_resolved))
        if any(is_sensitive_path(c) for c in checks):
            continue
        safe_entries.append(entry)
    listing["entries"] = safe_entries
    return listing


async def build_remote_file_authority(
    path: str,
    profile: Optional[str],
    owner: Path,
    inspect: Callable[[Any, str], tuple[str, int]],
    *,
    device: Optional[str],
    remote_fs_backend: Callable[[str, Optional[str]], Any],
    resolve_fs_backend: Callable[[str, Optional[str], Optional[str]], Any],
) -> Optional[file_tickets.FileAuthority]:
    """Capture a ticket's authority for a profile SSH workspace or saved SSH ``device``."""
    device_id = normalize_device_id(device)
    effective_device_id = device_id
    if effective_device_id is None:
        if await asyncio.to_thread(remote_fs_backend, path, profile) is None:
            effective_device_id = await asyncio.to_thread(fallback_macos_device_for_path, path)
    backend = await asyncio.to_thread(resolve_fs_backend, path, profile, effective_device_id)
    if backend is None:
        return None
    device_fingerprint = None
    if effective_device_id is not None:
        device_id = effective_device_id
        from tools.user_device.machines import find_agent_machine

        machine = await asyncio.to_thread(find_agent_machine, device_id)
        if machine is None:
            raise HTTPException(
                status_code=404,
                detail="Saved SSH machine not found or not enabled for agent access",
            )
        device_fingerprint = device_endpoint_fingerprint(machine)
    target, _size = await asyncio.to_thread(inspect, backend, path)
    authority = file_tickets.FileAuthority(
        PurePosixPath(target),
        (owner,),
        workspace=backend,
        device_id=device_id,
        device_fingerprint=device_fingerprint,
    )
    await asyncio.to_thread(authority.check_live)
    return authority


def remote_download_target(
    backend: Any,
    path: str,
    *,
    raise_backend_error: Callable[[Exception], None],
    guard_target: Callable[[Any, str, str], None],
) -> tuple[str, int]:
    """Resolve *path* on an SSH workspace to a guarded regular file and its size."""
    from hermes_cli.ssh_workspace_fs import SshWorkspaceFsError

    try:
        target, size = backend.inspect_file(path)
    except SshWorkspaceFsError as exc:
        raise_backend_error(exc)
    guard_target(backend, path, target)
    return target, size


def remote_read_bytes(
    backend: Any,
    path: str,
    *,
    raise_backend_error: Callable[[Exception], None],
    guard_target: Callable[[Any, str, str], None],
    **limits: Any,
) -> tuple[bytes, int, str]:
    target, _size = remote_download_target(
        backend, path, raise_backend_error=raise_backend_error, guard_target=guard_target,
    )
    return backend.read_bytes(target, **limits)


def remote_stream_target(
    backend: Any,
    path: str,
    *,
    raise_backend_error: Callable[[Exception], None],
    guard_target: Callable[[Any, str, str], None],
    media_extensions: frozenset[str] | set[str],
) -> tuple[str, int]:
    target, size = remote_download_target(
        backend, path, raise_backend_error=raise_backend_error, guard_target=guard_target,
    )
    if PurePosixPath(target).suffix.lower() not in media_extensions:
        raise HTTPException(status_code=415, detail="Unsupported media type")
    return target, size


async def ticketed_remote_target(
    authority: file_tickets.FileAuthority,
    inspect: Callable[[Any, str], tuple[str, int]],
) -> tuple[str, int]:
    """Re-verify a ticketed SSH file while its profile and saved device remain live."""
    try:
        await asyncio.to_thread(authority.check_live)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="File ticket profile or resource is unavailable") from exc
    target, size = await asyncio.to_thread(inspect, authority.workspace, str(authority.target))
    if target != str(authority.target):
        raise HTTPException(status_code=403, detail="File ticket target changed")
    return target, size
