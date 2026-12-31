"""Session-persistent kernels for REMOTE terminal backends (docker/ssh/modal).

Remote backends offer one primitive — ``env.execute(cmd)``, run-to-completion
— so the three things the local kernel gets from owning a child are rebuilt:
a detached runner (``nohup ... &``, PID recorded, ``kill -0`` probed per cell);
a file-based CELL protocol in the kernel dir (``cell_req_NNNNNN.json`` /
``cell_res_NNNNNN.json``), sibling to the unchanged file-based TOOL-RPC protocol
(req_/res_) whose host-side ``_rpc_poll_loop`` starts per cell with the calling
thread's context (= per-cell tool authority); and death detection — a failed
liveness probe reads as *kernel died: state lost* and the next call respawns,
never a hung poll (every wait is bounded by the cell timeout).

Same invariants as local: owner = approval session key with the ``::child::``
qualifier (one resolver in tools.code_kernel), same generated tool stubs, same
output post-processing in the caller. ``reset=true`` kills and respawns. Spawn
failure fails OPEN to the per-call path with a note.
"""
from __future__ import annotations

import atexit
import base64
import contextlib
import json
import logging
import secrets
import shlex
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from agent.delegation_context import is_delegated_child_context
from hermes_constants import get_hermes_home_override, hermes_home_key
from hermes_time import get_timezone_name
from terminal_backends import hosted_scope as _hosted_scope
from terminal_backends.backends import is_retired_env
from tools import context as _tools_context
from tools.clean_truncation import captured_stream
from tools.code_execution_rpc import (
    RpcLog, _execute_checked, _private_dirs_cmd, _remote_write, in_flight_fields, tool_errors_since,
)
from tools.code_kernel import (
    _LIVE_OUTPUT_CHARS, _LIVE_OUTPUT_NAME, RUNNER_CELL_SOURCE, KernelRegistry, _resolve_owner,
    live_output_payload, lost_state_note, stale_modules_warning,
)

_REAL_REMOTE_WRITE = _remote_write

logger = logging.getLogger(__name__)

# Adaptive poll intervals for cells exceeding the inline shell wait (~1.5s).
_CELL_POLL_BACKOFF = (0.05, 0.1, 0.2, 0.5)
_CELL_INLINE_WAIT_ITERS = 75  # 75 * 0.02s = 1.5s
_CELL_INLINE_WAIT_STEP = 0.02
_CELL_DEAD_BEFORE_SEND = "__KERNEL_DEAD_BEFORE_SEND__"
_CELL_DEAD_MARKER = "__KERNEL_DEAD__"
_CELL_PENDING_MARKER = "__CELL_PENDING__"

# The remote runner: a forever-loop that polls for cell request files, execs them in one
# persistent namespace, writes response files. Pure files + stdlib only (transport-agnostic);
# cells and tool-RPC share the kernel dir under distinct prefixes.
REMOTE_KERNEL_RUNNER_SOURCE = '''\
"""Auto-generated Hermes REMOTE session-kernel runner (file cell protocol)."""
import contextlib
import io
import json
import os
import sys
import time

KDIR = os.environ["HERMES_KERNEL_DIR"]
CELLS = os.path.join(KDIR, "cells")
_CAPTURE_LIMIT = {capture_limit}
_LIVE_PATH = os.path.join(CELLS, "{live_name}")
IDLE_EXIT_SECONDS = {idle_exit}

# Become our own process group leader on POSIX (including macOS, which lacks the
# ``setsid`` CLI) so ``kill -TERM/-KILL -- "-$pid"`` reaps the entire tree.
if hasattr(os, "setsid"):
    try:
        os.setsid()
    except OSError:
        pass

{cell_source}

def _write_cell_result(res_name, payload):
    """Write cell result owner-only without following symlinks, then replace atomically."""
    dst = os.path.join(CELLS, res_name)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    tmp = ""
    fd = -1
    for attempt in range(16):
        candidate = os.path.join(CELLS, "%s.%d.%d.%d.tmp" % (res_name, os.getpid(), time.monotonic_ns(), attempt))
        try:
            fd = os.open(candidate, flags, 0o600)
            tmp = candidate
            break
        except FileExistsError:
            continue
    if fd < 0:
        raise OSError("Could not allocate exclusive temp file for " + res_name)
    try:
        try:
            f = os.fdopen(fd, "w", encoding="utf-8", errors="replace")
        except Exception:
            os.close(fd)
            raise
        with f:
            json.dump(payload, f, ensure_ascii=False)
        os.replace(tmp, dst)
        tmp = ""
    finally:
        if tmp:
            try:
                os.unlink(tmp)
            except OSError:
                pass


def _quarantine_or_remove(path):
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    except OSError:
        try:
            os.replace(path, path + ".bad")
        except OSError:
            pass


def main():
    execution_count = 0
    last_activity = time.time()
    bad_seen = {{}}
    corrupt_grace = min(1.0, max(0.2, IDLE_EXIT_SECONDS * 0.5))
    idle_backoff = (0.01, 0.02, 0.05, 0.1, 0.2)
    idle_idx = 0
    while True:
        try:
            pending = sorted(
                f for f in os.listdir(CELLS)
                if f.startswith("cell_req_") and f.endswith(".json")
            )
        except FileNotFoundError:
            return
        pending_set = set(pending)
        for stale in list(bad_seen):
            if stale not in pending_set:
                del bad_seen[stale]
        progressed = False
        for name in pending:
            req_path = os.path.join(CELLS, name)
            try:
                st = os.lstat(req_path)
                sig = (st.st_size, st.st_mtime_ns)
            except FileNotFoundError:
                bad_seen.pop(name, None)
                continue
            except OSError:
                _quarantine_or_remove(req_path)
                bad_seen.pop(name, None)
                continue
            try:
                with open(req_path, "r", encoding="utf-8", errors="replace") as f:
                    request = json.load(f)
            except FileNotFoundError:
                bad_seen.pop(name, None)
                continue
            except (ValueError, UnicodeError, OSError):
                # Give a non-atomic ship at most one brief retry; then drop the
                # corrupt file so we never busy-spin or bypass IDLE_EXIT_SECONDS.
                seen = bad_seen.get(name)
                now = time.time()
                if seen is None or seen[0] != sig:
                    bad_seen[name] = (sig, now)
                elif now - seen[1] >= corrupt_grace:
                    _quarantine_or_remove(req_path)
                    bad_seen.pop(name, None)
                continue
            bad_seen.pop(name, None)
            try:
                os.remove(req_path)
            except FileNotFoundError:
                continue
            if not isinstance(request, dict):
                continue
            progressed = True
            last_activity = time.time()
            execution_count += 1
            payload, _ = run_cell(request, execution_count)
            res_name = name.replace("cell_req_", "cell_res_")
            _write_cell_result(res_name, payload)
            if payload["status"] == "exit":
                return
        if not progressed:
            if time.time() - last_activity > IDLE_EXIT_SECONDS:
                return  # self-reap: nobody is talking to us anymore
            time.sleep(idle_backoff[idle_idx])
            if idle_idx < len(idle_backoff) - 1:
                idle_idx += 1
        else:
            idle_idx = 0


if __name__ == "__main__":
    main()
'''


def _sh_result(env, cmd: str, timeout: int = 15) -> tuple[int, str]:
    """Run *cmd* on the remote from ``/`` and return ``(returncode, output)``."""
    result = env.execute(cmd, cwd="/", timeout=timeout)
    if not isinstance(result, dict):
        return -1, ""
    raw_rc = result.get("returncode")
    rc = raw_rc if type(raw_rc) is int else -1
    return rc, result.get("output", "") or ""


def _sh(env, cmd: str, timeout: int = 15) -> str:
    """Run *cmd* on the remote from ``/`` and return its output text."""
    return _sh_result(env, cmd, timeout)[1]


@dataclass
class RemoteKernel:
    """Host-side record of one detached remote kernel process."""

    env: Any
    env_type: str
    kernel_dir: str
    pid: str
    rpc_token: str
    owner: str
    last_used: float = field(default_factory=time.monotonic)
    execution_count: int = 0
    cell_seq: int = 0
    # Cells currently running on this kernel. Reap/evict skip attached
    # kernels: killing one mid-cell tears the runner out from under a live
    # poll loop (same guard as tools.code_kernel, hermes-agent#101861).
    attached: int = 0
    # Owned by a live delegate_task child: exempt from LRU eviction (the child's teardown disposes it).
    pinned: bool = False
    # The bound hosted scope at spawn (None outside a hosted scope): kernel maintenance (reap,
    # eviction kill, session-boundary shutdown) may run on another agent's thread or none at all,
    # and its commands reach the sandbox only under the scope that owns it.
    owner_scope: Any = None
    # Why the kernel this one replaces lost its state; reported by the cell that spawns it.
    lost_why: str = ""
    # True if the initial cold spawn failed (so queued waiters fail open instead of re-spawning).
    spawn_failed: bool = False
    # True once placed in _REMOTE_KERNELS by _acquire_remote_kernel (lets mocked tests pass
    # standalone RemoteKernel instances while real callers detect discarded/replaced entries).
    _registered: bool = field(default=False, repr=False, compare=False)
    discarded: bool = field(default=False, repr=False, compare=False)
    # Serializes cell execution (and cold spawn) on this kernel so parallel calls for the same owner
    # cannot race on cell_seq, delete each other's rpc/req_* files, or cross-dispatch tool calls.
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)
    _kill_lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)
    _killed: bool = field(default=False, repr=False, compare=False)

    def sh_result(self, cmd: str, timeout: int = 15) -> tuple[int, str]:
        with self._owning_scope():
            return _sh_result(self.env, cmd, timeout)

    def sh(self, cmd: str, timeout: int = 15) -> str:
        with self._owning_scope():
            return _sh(self.env, cmd, timeout)

    @contextlib.contextmanager
    def _owning_scope(self):
        """Bind the captured owning scope for trusted teardown: the kernel record itself is the
        authority for whose sandbox its commands may reach, never a caller's bound scope. With the
        owning sandbox already bound (a later turn of it: its own, newer fence) or never hosted
        this is the identity."""
        from terminal_backends.hosted_scope import hosted_scope, sandbox_identity
        scope, bound = self.owner_scope, hosted_scope()
        if scope is None or (bound is not None and sandbox_identity(bound) == sandbox_identity(scope)):
            yield
            return
        from hermes_scope import push_state
        token = push_state(scope=scope, home=None, secrets=None, terminal=None)
        try:
            yield
        finally:
            token.reset()

    def is_alive(self) -> bool:
        """Bounded liveness probe: kill -0 through the transport. Any transport
        failure counts as dead — a dropped ssh connection and a dead runner are
        indistinguishable from here, and both have the same correct answer (respawn)."""
        if not self.pid or not self.pid.isdigit():
            return False
        try:
            rc, out = self.sh_result(f"kill -0 {shlex.quote(self.pid)} 2>/dev/null && echo ALIVE")
            return rc == 0 and "ALIVE" in out
        except Exception:
            return False

    def stop_and_read_output(self) -> dict[str, Any]:
        """Kill a cell at its time limit, then return what it had printed, as its reply would have."""
        live = shlex.quote(f"{self.kernel_dir}/cells/{_LIVE_OUTPUT_NAME}")
        try:
            with self._owning_scope():
                done = self.env.execute(f"{self._kill_cmd()}; head -c {4 * (_LIVE_OUTPUT_CHARS + 8192)} {live} 2>/dev/null",
                                        cwd="/", timeout=20)
            return live_output_payload(done.get("output") or "") if done.get("returncode") == 0 else {}
        except Exception:
            # The timeout itself must still be reported when the sandbox cannot be read any more.
            logger.warning("remote kernel: could not read the timed-out cell's output", exc_info=True)
            return {}

    def _kill_cmd(self) -> str:
        """Best-effort kill of the runner and its subprocesses (with PID-reuse guard
        and SIGTERM -> grace -> SIGKILL escalation)."""
        if not self.pid or not self.pid.isdigit():
            return "true"
        q_pid = shlex.quote(self.pid)
        q_dir = shlex.quote(self.kernel_dir) if self.kernel_dir else "''"
        return (
            f"pid={q_pid}; "
            "owned=1; "
            'if [ -r "/proc/$pid/cmdline" ]; then '
            '  if ! tr "\\0" " " < "/proc/$pid/cmdline" 2>/dev/null | grep -q "kernel_runner.py"; then '
            "    owned=0; "
            f"  elif [ -n {q_dir} ] && [ -r \"/proc/$pid/environ\" ]; then "
            f'    if ! tr "\\0" "\\n" < "/proc/$pid/environ" 2>/dev/null | grep -Fqx "HERMES_KERNEL_DIR="{q_dir}; then '
            "      owned=0; "
            "    fi; "
            "  fi; "
            'elif command -v ps >/dev/null 2>&1; then '
            '  _args=$(ps -p "$pid" -o args= 2>/dev/null); '
            '  if ! printf "%s\\n" "$_args" | grep -q "kernel_runner.py"; then '
            "    owned=0; "
            f'  elif [ -n {q_dir} ] && printf "%s\\n" "$_args" | grep -q "/kernel_runner.py" && ! printf "%s\\n" "$_args" | grep -Fq -- {q_dir}; then '
            "    owned=0; "
            "  fi; "
            "fi; "
            'if [ "$owned" = 1 ]; then '
            '  kill -TERM -- "-$pid" 2>/dev/null || { pkill -TERM -P "$pid" 2>/dev/null; kill -TERM "$pid" 2>/dev/null; }; '
            '  i=0; while [ "$i" -lt 10 ] && { kill -0 -- "-$pid" 2>/dev/null || kill -0 "$pid" 2>/dev/null; }; do sleep 0.1; i=$((i+1)); done; '
            '  if kill -0 -- "-$pid" 2>/dev/null || kill -0 "$pid" 2>/dev/null; then '
            '    kill -KILL -- "-$pid" 2>/dev/null || { pkill -KILL -P "$pid" 2>/dev/null; kill -KILL "$pid" 2>/dev/null; }; '
            "  fi; "
            "fi; true"
        )

    def kill(self) -> None:
        """Best-effort kill of the runner and its subprocesses (with PID-reuse guard
        and SIGTERM -> grace -> SIGKILL escalation), then rm -rf."""
        with self._kill_lock:
            if self._killed:
                return
            self._killed = True
        if self.pid and self.pid.isdigit():
            try:
                self.sh(self._kill_cmd(), timeout=15)
            except Exception:
                logger.debug("remote kernel kill failed (transport?)", exc_info=True)
        if self.kernel_dir:
            try:
                self.sh(f"rm -rf {shlex.quote(self.kernel_dir)}", timeout=15)
            except Exception:
                logger.debug("remote kernel dir cleanup failed", exc_info=True)


def _kernel_key(owner: str, env_type: str, task_env_id: str, sandbox_tools: frozenset) -> tuple:
    """The hermes_tools stub module is generated from ``sandbox_tools`` once, at spawn, so a kernel
    is only reusable by calls with the SAME tool set; a different set gets its own kernel. So does
    another profile that holds the same session id, as for local kernels."""
    return (owner, hermes_home_key(), "remote", env_type, task_env_id, tuple(sorted(sandbox_tools)))


# Registry + lock shared-shape with code_kernel; teardown runs outside the lock.
_REGISTRY = KernelRegistry(lambda kernel: kernel.kill())
_REMOTE_KERNELS: dict[tuple, RemoteKernel] = _REGISTRY.kernels


def shutdown_all_remote_kernels() -> None:
    _REGISTRY.shutdown()


def shutdown_remote_kernels_for_owner(owner: str) -> None:
    """Session-boundary disposal — wired to the same clear_session hook as
    local kernels, so /new and session close reap both kinds. When called under
    a routed profile override, scoped to ``hermes_home_key()`` so one profile's
    session close does not kill another profile's remote kernel."""
    if owner:
        from tools.code_kernel import session_close_owner
        home_key = hermes_home_key() if get_hermes_home_override() else None
        _REGISTRY.shutdown(session_close_owner(owner), home_key=home_key)


def shutdown_remote_kernels_where(owner_matches: Callable[[str], bool]) -> None:
    """Dispose every remote kernel whose owner satisfies the predicate (a finished child's kernels)."""
    _REGISTRY.shutdown(owner_matches=owner_matches)


def stop_idle_kernels_in(env: Any) -> None:
    """Drop the kernels that live in *env*, a retired one; their owners' next call reports the loss. One that runs
    a cell is stopped when that ends (``execute_in_remote_kernel``)."""
    with _REGISTRY.lock:
        dropped = [_REGISTRY.pop_lost(key, "gone") for key, kernel in list(_REMOTE_KERNELS.items()) if kernel.env is env]
        doomed = [kernel for kernel in dropped if not kernel.attached]
    for kernel in doomed:
        kernel.kill()


def _reap_unlocked(idle_timeout: int) -> list[RemoteKernel]:
    """Pop idle-expired, unattached remote kernels; caller tears them down outside the lock. The
    runner self-exits after the same idle window, so this clears the HOST-side entry — without it
    the map grew one entry per never-revisited (owner, env_type, task_env_id) for the gateway's life."""
    now = time.monotonic()
    doomed = [key for key, kernel in _REMOTE_KERNELS.items()
              if kernel.attached == 0 and now - kernel.last_used > idle_timeout]
    return [_REGISTRY.pop_lost(key, "idle") for key in doomed]


def _evict_over_cap_unlocked(keep: tuple) -> list[RemoteKernel]:
    """Pop least-recently-used unattached remote kernels beyond the process-wide cap (the same
    ``max_session_kernels`` bound as local kernels, applied independently to this map)."""
    from tools.code_kernel import _lifecycle_limits
    cap, _ = _lifecycle_limits()
    unpinned = [key for key in _REMOTE_KERNELS if not _REMOTE_KERNELS[key].pinned]
    if len(unpinned) <= cap:
        return []
    by_age = sorted((key for key in unpinned if key != keep and _REMOTE_KERNELS[key].attached == 0),
                    key=lambda key: _REMOTE_KERNELS[key].last_used)
    return [_REGISTRY.pop_lost(key, "evicted") for key in by_age[: len(unpinned) - cap]]


atexit.register(shutdown_all_remote_kernels)


def _use_coalesced_remote() -> bool:
    """True on normal execution; False when a test monkeypatched ``_remote_write``."""
    return _remote_write is _REAL_REMOTE_WRITE


def has_remote_kernel(task_env_id: str, env_type: str, sandbox_tools: frozenset) -> bool:
    """True when a live, spawned remote kernel is already registered for *task_env_id*."""
    key = _kernel_key(_resolve_owner(task_env_id), env_type, task_env_id, sandbox_tools)
    with _REGISTRY.lock:
        kernel = _REMOTE_KERNELS.get(key)
        return bool(kernel is not None and kernel.pid and not kernel.discarded and not kernel._killed)


def _build_remote_spawn_cmd(kernel_dir: str, runner_src: str, tools_src: str,
                            rpc_token: str) -> tuple[str, str]:
    """Build a single-RTT spawn command and base64 stdin bundle.

    ``kernel.env``, ``kernel_runner.py``, and ``hermes_tools.py`` travel strictly
    in ``stdin_data`` (never argv) and are extracted owner-only (0600, O_NOFOLLOW)
    inside a subshell so neither cwd nor env vars leak into the outer shell wrapper.
    """
    env_map = {
        "HERMES_RPC_DIR": f"{kernel_dir}/rpc",
        "HERMES_RPC_TOKEN": rpc_token,
        "PYTHONDONTWRITEBYTECODE": "1",
        "HERMES_KERNEL_DIR": kernel_dir,
        "PYTHONPATH": kernel_dir,
    }
    tz = get_timezone_name()
    if tz:
        env_map["TZ"] = tz
    env_lines = "".join(f"{k}={shlex.quote(v)}\n" for k, v in env_map.items())
    marker = f"__HERMES_BUNDLE_{secrets.token_hex(12)}__"
    bundle_text = (
        f"{env_lines}"
        f"\n{marker}:kernel_runner.py\n{runner_src}"
        f"\n{marker}:hermes_tools.py\n{tools_src}"
    )
    encoded = base64.b64encode(bundle_text.encode("utf-8", errors="replace")).decode("ascii")
    unpacker = (
        "import os,sys;"
        "d=sys.stdin.buffer.read().decode('utf-8');"
        f"p=d.split('\\n{marker}:');"
        "assert len(p)==3;"
        "fl=os.O_WRONLY|os.O_CREAT|os.O_TRUNC|getattr(os,'O_NOFOLLOW',0);"
        "\nfor n,b in (('kernel.env',p[0]),('kernel_runner.py',p[1].split('\\n',1)[1]),"
        "('hermes_tools.py',p[2].split('\\n',1)[1])):\n"
        " with os.fdopen(os.open(n,fl,0o600),'w',encoding='utf-8') as f: f.write(b)\n"  # windows-footgun: ok
    )
    q_dir = shlex.quote(kernel_dir)
    q_runner = shlex.quote(f"{kernel_dir}/kernel_runner.py")
    cmd = (
        f"umask 077 && ( cd {q_dir} && "
        f"base64 -d | python3 -c {shlex.quote(unpacker)} && "
        "set -a && . ./kernel.env && set +a && rm -f ./kernel.env && "
        "touch runner.log && chmod 600 runner.log && "
        "{ if command -v setsid >/dev/null 2>&1; then "
        f"nohup setsid python3 {q_runner} </dev/null >runner.log 2>&1 & "
        f"else nohup python3 {q_runner} </dev/null >runner.log 2>&1 & fi; "
        'pid=$!; echo "PID:$pid"; sleep 0.02; kill -s 0 "$pid" 2>/dev/null && echo ALIVE; } )'
    )
    return cmd, encoded


def _spawn_remote_kernel(env, env_type: str, owner: str, task_env_id: str,
                         sandbox_tools: frozenset, *, idle_exit: int) -> Optional[RemoteKernel]:
    """Start a detached kernel runner on the remote. None on failure (dir removed)."""
    from tools.code_execution_tool import (
        MAX_STDOUT_BYTES, _env_temp_dir,
        _ship_env_file_and_launch, generate_hermes_tools_module,
    )
    kernel_dir = f"{_env_temp_dir(env)}/hermes_rkernel_{uuid.uuid4().hex[:12]}"
    q_dir = shlex.quote(kernel_dir)
    kernel = None
    try:
        # Private dirs: the kernel dir lives under a shared temp dir and carries
        # the RPC token (in req files), tool results, and cell code/output.
        # Fail closed on setup failure rather than ship secrets into a dir that
        # stayed permissive.
        _execute_checked(env, _private_dirs_cmd(kernel_dir, f"{kernel_dir}/cells",
                                                f"{kernel_dir}/rpc"),
                         "remote kernel dir setup", timeout=15)
        rpc_token = secrets.token_urlsafe(32)
        runner_src = REMOTE_KERNEL_RUNNER_SOURCE.format(
            cell_source=RUNNER_CELL_SOURCE, live_name=_LIVE_OUTPUT_NAME,
            capture_limit=MAX_STDOUT_BYTES, idle_exit=idle_exit)
        tools_src = generate_hermes_tools_module(list(sandbox_tools), transport="file")
        if _use_coalesced_remote():
            launch_cmd, bundle_b64 = _build_remote_spawn_cmd(kernel_dir, runner_src, tools_src, rpc_token)
            res = env.execute(launch_cmd, cwd="/", timeout=20, stdin_data=bundle_b64)
            rc = res.get("returncode", -1) if isinstance(res, dict) and type(res.get("returncode")) is int else -1
            started = (res.get("output", "") or "") if isinstance(res, dict) else ""
        else:
            _remote_write(env, f"{kernel_dir}/kernel_runner.py", runner_src, check=True)
            _remote_write(env, f"{kernel_dir}/hermes_tools.py", tools_src, check=True)
            q_runner = shlex.quote(f"{kernel_dir}/kernel_runner.py")
            launch_cmd = _ship_env_file_and_launch(
                env, kernel_dir, "kernel.env",
                "rm -f ./kernel.env && touch runner.log && chmod 600 runner.log && "
                "{ if command -v setsid >/dev/null 2>&1; then "
                f"nohup setsid python3 {q_runner} </dev/null >runner.log 2>&1 & "
                f"else nohup python3 {q_runner} </dev/null >runner.log 2>&1 & fi; "
                'echo "PID:$!"; }',
                rpc_dir=f"{kernel_dir}/rpc", rpc_token=rpc_token,
                HERMES_KERNEL_DIR=kernel_dir, PYTHONPATH=kernel_dir)
            rc, started = _sh_result(env, launch_cmd, timeout=20)
        lines = [line.strip() for line in started.splitlines()]
        pid = (
            next((line[4:].strip() for line in lines if line.startswith("PID:")), "")
            if rc == 0 else ""
        )
        if not pid.isdigit():
            logger.warning("remote kernel spawn returned no PID (rc=%s): %r", rc, started)
        else:
            candidate = RemoteKernel(env=env, env_type=env_type, kernel_dir=kernel_dir,
                                     pid=pid, rpc_token=rpc_token, owner=owner)
            if "ALIVE" in lines or candidate.is_alive():
                kernel = candidate
            else:
                # Died instantly (missing python3 was pre-checked by the caller,
                # so this is unexpected) — surface the runner log.
                try:
                    logger.warning("remote kernel died at spawn: %s",
                                   _sh(env, f"cat {q_dir}/runner.log", timeout=10)[:500])
                except Exception:
                    pass
    except Exception:
        logger.warning("remote kernel spawn failed", exc_info=True)
    if kernel is None:
        try:
            _sh(env, f"rm -rf {q_dir}")
        except Exception:
            pass
    return kernel


def _acquire_remote_kernel(env, env_type: str, owner: str, task_env_id: str,
                           sandbox_tools: frozenset, *, reset: bool,
                           idle_exit: int) -> tuple[RemoteKernel, bool, bool, str]:
    """Find or register a pending kernel placeholder for *key* and atomically bump
    ``attached`` under ``_REGISTRY.lock`` (matching local ``code_kernel``): returns
    ``(kernel, reused, state_reset, lost_why)``. Reaps idle-expired unattached entries
    on entry; callers hold ``attached >= 1`` until their ``finally:`` block."""
    owner_scope = _hosted_scope.hosted_scope()
    key = _kernel_key(owner, env_type, task_env_id, sandbox_tools)
    with _REGISTRY.lock:
        expired = _reap_unlocked(idle_exit)
        kernel = _REMOTE_KERNELS.get(key)
        lost_why = _REGISTRY.take_lost(key)
        state_reset = kernel is not None and reset
        if kernel is not None and reset:
            dropped = _REMOTE_KERNELS.pop(key)
            dropped.discarded = True
            if dropped.attached == 0:
                expired.append(dropped)
            kernel = None
            lost_why = ""
        if reset:
            lost_why = ""
        reused = kernel is not None
        if kernel is None:
            kernel = RemoteKernel(
                env=env, env_type=env_type, kernel_dir="", pid="", rpc_token="", owner=owner,
                pinned=is_delegated_child_context(), owner_scope=owner_scope, lost_why=lost_why,
                _registered=True,
            )
            _REMOTE_KERNELS[key] = kernel
        else:
            lost_why = ""
        kernel.last_used = time.monotonic()
        kernel.attached += 1
    for doomed in expired:
        doomed.kill()
    return kernel, reused, state_reset, lost_why


def _parse_and_cleanup_result(kernel: RemoteKernel, q_cells: str, q_res: str,
                              body: str, *, cleanup: bool = True) -> tuple[str, dict[str, Any]]:
    try:
        payload = json.loads(body)
        if not isinstance(payload, dict):
            payload, status = {}, "protocol-error"
        else:
            status = str(payload.get("status", "error"))
    except ValueError:
        payload, status = {}, "protocol-error"
    if cleanup:
        try:
            kernel.sh(f"rm -f {q_cells}/{q_res}", timeout=10)
        except Exception:
            # Best-effort: the cell already ran, so raising here would send
            # the caller to its per-call fallback and run the code twice.
            # A leftover result file is harmless (seq is monotonic).
            logger.debug("remote kernel: cell result cleanup failed", exc_info=True)
    return status, payload


def _poll_result_file(kernel: RemoteKernel, q_cells: str, q_res: str) -> tuple[int, str]:
    try:
        return kernel.sh_result(
            f"test -f {q_cells}/{q_res} && {{ cat {q_cells}/{q_res}; rm -f {q_cells}/{q_res} 2>/dev/null || true; }}",
            timeout=20)
    except Exception:
        # One flaky round-trip is not kernel death; liveness decides.
        logger.debug("remote kernel: result poll failed", exc_info=True)
        return -1, ""


def _ship_and_wait_cell(kernel: RemoteKernel, req_path: str, res_path: str,
                        payload_json: str, timeout: int) -> tuple[int, str]:
    """Single-RTT clean stale RPC files + atomic cell request ship + short inline wait loop."""
    encoded = base64.b64encode(payload_json.encode("utf-8", errors="replace")).decode("ascii")
    q_rpc = shlex.quote(f"{kernel.kernel_dir}/rpc")
    q_req = shlex.quote(req_path)
    q_res = shlex.quote(res_path)
    q_pid = shlex.quote(kernel.pid) if (kernel.pid and kernel.pid.isdigit()) else "''"
    iters = min(_CELL_INLINE_WAIT_ITERS, max(1, int(timeout / _CELL_INLINE_WAIT_STEP))) if timeout else _CELL_INLINE_WAIT_ITERS
    cmd = (
        f"_p={q_pid}; _r={q_res}; "
        f'if [ -n "$_p" ] && ! kill -s 0 "$_p" 2>/dev/null; then '
        f"echo {_CELL_DEAD_BEFORE_SEND}; exit 0; fi; "
        f"umask 077 && rm -f {q_rpc}/req_* {q_rpc}/res_* && "
        f"base64 -d > {q_req}.tmp && mv -f {q_req}.tmp {q_req} || exit 42; "
        f"_i=0; while [ \"$_i\" -lt {iters} ]; do "
        'if test -f "$_r"; then cat "$_r"; rm -f "$_r" 2>/dev/null || true; exit 0; fi; '
        'if [ -n "$_p" ] && ! kill -s 0 "$_p" 2>/dev/null; then '
        'if test -f "$_r"; then cat "$_r"; rm -f "$_r" 2>/dev/null || true; exit 0; fi; '
        f"echo {_CELL_DEAD_MARKER}; exit 0; fi; "
        f"sleep {_CELL_INLINE_WAIT_STEP}; _i=$((_i+1)); done; "
        f"echo {_CELL_PENDING_MARKER}"
    )
    with kernel._owning_scope():
        res = kernel.env.execute(cmd, cwd="/", timeout=max(20, min(timeout, 30) if timeout else 20),
                                 stdin_data=encoded)
    if not isinstance(res, dict):
        raise RuntimeError(f"remote file ship for {req_path!r} failed: {res!r}")
    rc = res.get("returncode", 1)
    out = res.get("output", "") or ""
    if rc != 0:
        raise RuntimeError(f"remote file ship for {req_path!r} failed: {out!r}")
    return rc, out


def _poll_until_cell_done(
    kernel: RemoteKernel, q_cells: str, q_res: str, deadline: float,
    alive_interval: float, interrupted_fn: Callable[[], bool],
) -> tuple[str, dict[str, Any]]:
    last_alive_check = time.monotonic()
    backoff_idx = 0
    while time.monotonic() < deadline:
        if interrupted_fn():
            return "interrupted", {}
        rc, raw_body = _poll_result_file(kernel, q_cells, q_res)
        if rc == 0:
            body = raw_body.strip()
            if body:
                return _parse_and_cleanup_result(kernel, q_cells, q_res, body, cleanup=False)
        if interrupted_fn():
            return "interrupted", {}
        now = time.monotonic()
        if now - last_alive_check >= alive_interval:
            last_alive_check = now
            if not kernel.is_alive():
                # Check once more in case the runner wrote the result right before exiting (e.g. sys.exit).
                rc2, raw_body2 = _poll_result_file(kernel, q_cells, q_res)
                if rc2 == 0 and raw_body2.strip():
                    return _parse_and_cleanup_result(kernel, q_cells, q_res, raw_body2.strip(), cleanup=False)
                return "dead", {}
        time.sleep(_CELL_POLL_BACKOFF[backoff_idx])
        if backoff_idx < len(_CELL_POLL_BACKOFF) - 1:
            backoff_idx += 1
    return "timeout", {}


def _run_remote_cell(kernel: RemoteKernel, code: str, timeout: int,
                     is_interrupted: Optional[Callable[[], bool]] = None) -> tuple[str, dict[str, Any]]:
    """Ship one cell request and poll for its result: (cell status, payload)."""
    kernel.cell_seq += 1
    seq = f"{kernel.cell_seq:06d}"
    req_path = f"{kernel.kernel_dir}/cells/cell_req_{seq}.json"
    res_path = f"{kernel.kernel_dir}/cells/cell_res_{seq}.json"
    q_cells, q_res = shlex.quote(f"{kernel.kernel_dir}/cells"), shlex.quote(f"cell_res_{seq}.json")
    # ensure_ascii=True keeps lone UTF-16 surrogates (e.g. surrogateescape filenames)
    # representable as pure ASCII JSON so UTF-8 shipping never crashes.
    payload_json = json.dumps({"id": seq, "code": code}, ensure_ascii=True)
    interrupted_fn = is_interrupted if is_interrupted is not None else (lambda: False)
    deadline = time.monotonic() + timeout
    alive_interval = min(2.0, max(0.5, timeout / 4.0)) if timeout else 2.0
    if _use_coalesced_remote():
        if interrupted_fn():
            return "interrupted", {}
        _rc, raw_out = _ship_and_wait_cell(kernel, req_path, res_path, payload_json, timeout)
        body = raw_out.strip()
        if body == _CELL_DEAD_BEFORE_SEND:
            return "dead-before-send", {}
        if body == _CELL_DEAD_MARKER:
            return "dead", {}
        if body and body != _CELL_PENDING_MARKER:
            return _parse_and_cleanup_result(kernel, q_cells, q_res, body, cleanup=False)
        return _poll_until_cell_done(kernel, q_cells, q_res, deadline, alive_interval, interrupted_fn)
    _remote_write(kernel.env, req_path, payload_json, atomic=True, check=True)
    return _poll_until_cell_done(kernel, q_cells, q_res, deadline, alive_interval, interrupted_fn)


def _prepare_remote_kernel_locked(
    kernel: RemoteKernel,
    key: tuple,
    *,
    env,
    env_type: str,
    owner: str,
    task_env_id: str,
    sandbox_tools: frozenset,
    idle_exit: int,
    reused: bool,
    lost_why: str,
) -> tuple[str, bool, str]:
    """Ensure *kernel* (caller holds ``kernel.lock``) is spawned and alive.

    Returns ``(state, reused, lost_why)`` where ``state`` is ``"ready"``, ``"retry"``, or ``"failed"``.
    """
    if kernel._registered:
        with _REGISTRY.lock:
            still_registered = _REMOTE_KERNELS.get(key) is kernel
    else:
        still_registered = not (kernel.discarded or kernel._killed)
    if kernel.spawn_failed:
        return "failed", reused, lost_why
    if not still_registered or kernel.discarded or kernel._killed:
        return "retry", reused, lost_why
    if not kernel.pid:
        # Cold spawn serialized under kernel.lock so concurrent callers share one daemon.
        reused = False
        lost_why = kernel.lost_why
        kernel.lost_why = ""
        spawned = _spawn_remote_kernel(
            env, env_type, owner, task_env_id, sandbox_tools, idle_exit=idle_exit)
        if spawned is None:
            kernel.spawn_failed = True
            with _REGISTRY.lock:
                if _REMOTE_KERNELS.get(key) is kernel:
                    _REMOTE_KERNELS.pop(key, None)
                    if lost_why:
                        _REGISTRY.mark_lost(key, lost_why)
            return "failed", reused, lost_why
        kernel.env = spawned.env
        kernel.env_type = spawned.env_type
        kernel.kernel_dir = spawned.kernel_dir
        kernel.pid = spawned.pid
        kernel.rpc_token = spawned.rpc_token
        with _REGISTRY.lock:
            evicted = _evict_over_cap_unlocked(keep=key)
        for doomed in evicted:
            doomed.kill()
        return "ready", reused, lost_why
    if kernel.pid and is_retired_env(kernel.env):
        stop_idle_kernels_in(kernel.env)
        return "retry", reused, "gone"
    if not _use_coalesced_remote() and kernel._registered and not kernel.is_alive():
        # Transport drop, container restart, self-reaped on idle, OOM — report loss and respawn.
        _REGISTRY.discard(key, kernel, lost="gone")
        return "retry", reused, lost_why
    return "ready", reused, ""


def execute_in_remote_kernel(
    code: str, *, env, env_type: str, task_env_id: str, sandbox_tools: frozenset,
    timeout: int, max_tool_calls: int, reset: bool, idle_exit: int = 1800,
    session_id: str | None = None, turn_id: str | None = None, conversation_id: str | None = None,
    is_interrupted: Optional[Callable[[], bool]] = None,
) -> Optional[dict[str, Any]]:
    """Run one cell in the owner's remote kernel. Returns the raw cell result dict (caller
    post-processes output), or ``None`` when no kernel could be spawned (caller falls open to
    per-call). ``state_lost``/``state_reset``/``reused`` ride in the ``kernel`` sub-dict."""
    from tools.code_kernel import _resolve_owner
    if is_interrupted is None:
        is_interrupted = _tools_context.is_interrupted
    owner = _resolve_owner(task_env_id)
    key = _kernel_key(owner, env_type, task_env_id, sandbox_tools)
    current_reset = reset
    prior_state_reset = False
    for _attempt in range(3):
        kernel, reused, state_reset, lost_why = _acquire_remote_kernel(
            env, env_type, owner, task_env_id, sandbox_tools, reset=current_reset, idle_exit=idle_exit)
        if state_reset:
            prior_state_reset = True
        current_reset = False
        try:
            with kernel.lock:
                state, reused, lost_why = _prepare_remote_kernel_locked(
                    kernel, key, env=env, env_type=env_type, owner=owner,
                    task_env_id=task_env_id, sandbox_tools=sandbox_tools,
                    idle_exit=idle_exit, reused=reused, lost_why=lost_why,
                )
                if state == "failed":
                    return None
                if state == "ready":
                    outcome = _run_attached_cell(
                        kernel, key, code, env=env, task_env_id=task_env_id,
                        sandbox_tools=sandbox_tools, timeout=timeout, max_tool_calls=max_tool_calls,
                        reused=reused, state_reset=prior_state_reset, lost_why=lost_why,
                        session_id=session_id, turn_id=turn_id, conversation_id=conversation_id,
                        is_interrupted=is_interrupted)
                    if outcome is not None:
                        return outcome
        finally:
            with _REGISTRY.lock:
                kernel.attached -= 1
                kernel.last_used = time.monotonic()
                orphaned = kernel._registered and kernel.attached == 0 and _REMOTE_KERNELS.get(key) is not kernel
                detached = kernel.attached == 0
            if detached and is_retired_env(kernel.env):
                _REGISTRY.discard(key, kernel, lost="gone")
            elif orphaned and kernel.pid:
                kernel.kill()
    return None


def _start_cell_rpc_thread(
    kernel: RemoteKernel, env, task_env_id: str, sandbox_tools: frozenset,
    tool_call_log: RpcLog, tool_call_counter: list[int], max_tool_calls: int,
    stop_event: threading.Event, session_id: str | None, turn_id: str | None,
    conversation_id: str | None,
) -> Optional[threading.Thread]:
    """Start the per-cell RPC poll thread carrying this call's context, or None if no tools can run."""
    if not sandbox_tools or max_tool_calls <= 0:
        return None
    from tools.code_execution_tool import _rpc_poll_loop  # health: allow PLC0415 -- code_execution_tool lazily imports this module
    from tools.context import propagate_context_to_thread  # health: allow PLC0415 -- keep cold remote import surface lean
    poll_kwargs = {"initial_delay": 0.05} if _use_coalesced_remote() else {}
    rpc_thread = threading.Thread(
        target=propagate_context_to_thread(_rpc_poll_loop), daemon=True,
        args=(env, f"{kernel.kernel_dir}/rpc", task_env_id, tool_call_log, tool_call_counter,
              max_tool_calls, sandbox_tools, stop_event, kernel.rpc_token, session_id, turn_id,
              conversation_id),
        kwargs=poll_kwargs)
    rpc_thread.start()
    return rpc_thread


def _run_attached_cell(kernel: RemoteKernel, key: tuple, code: str, *, env, task_env_id: str,
                       sandbox_tools: frozenset, timeout: int, max_tool_calls: int,
                       reused: bool, state_reset: bool, lost_why: str,
                       session_id: str | None = None, turn_id: str | None = None,
                       conversation_id: str | None = None,
                       is_interrupted: Optional[Callable[[], bool]] = None) -> Optional[dict[str, Any]]:
    if not _use_coalesced_remote():
        # Clean stale tool-RPC requests from a previous cell before arming this cell's poll loop, so
        # a background thread the last cell leaked cannot smuggle a call into this authority window.
        q_rpc = shlex.quote(kernel.kernel_dir + '/rpc')
        try:
            kernel.sh(f"rm -f {q_rpc}/req_* {q_rpc}/res_*", timeout=10)
        except Exception:
            pass
    tool_call_counter, tool_call_log, stop_event = [0], RpcLog(), threading.Event()
    rpc_thread = _start_cell_rpc_thread(
        kernel, env, task_env_id, sandbox_tools, tool_call_log, tool_call_counter,
        max_tool_calls, stop_event, session_id, turn_id, conversation_id,
    )
    cell_status, cell_payload = "no-result", {}
    try:
        cell_status, cell_payload = _run_remote_cell(kernel, code, timeout, is_interrupted=is_interrupted)
    except Exception:
        # The atomic ship is the only remote call here that can raise (the poll
        # and result cleanup are best-effort), so the request never reached the runner and the
        # caller's per-call fallback runs the code exactly once. Kill the
        # kernel as the timeout path does: leaving it registered would let the
        # next call reuse a kernel whose state silently missed this cell.
        _REGISTRY.discard(key, kernel, lost=(lost_why or "failed") if (lost_why or reused) else "")
        raise
    finally:
        in_flight = in_flight_fields(tool_call_log)
        stop_event.set()
        if cell_status == "timeout":  # first: nothing may run past the limit while its output is read
            cell_payload = kernel.stop_and_read_output()
        if rpc_thread is not None:
            rpc_thread.join(timeout=5)
    if cell_status == "dead-before-send":
        _REGISTRY.discard(key, kernel, lost="gone")
        return None
    traceback_val = str(cell_payload.get("traceback") or "")
    kernel_info: dict[str, Any] = {"reused": reused, "remote": True}
    result: dict[str, Any] = {
        "status": "error",
        "stdout": captured_stream({**cell_payload, "stdout": cell_payload.get("stdout") or ""}, "stdout"),
        "stderr": captured_stream({**cell_payload, "stderr": cell_payload.get("stderr") or ""}, "stderr"),
        "traceback": traceback_val, "tool_calls_made": tool_call_counter[0], "kernel": kernel_info,
        "tool_errors": tool_errors_since(tool_call_log),
        "stdout_clipped": bool(cell_payload.get("stdout_clipped")),
    }
    if cell_status not in ("ok", "exit"):
        result["in_flight"] = in_flight or in_flight_fields(tool_call_log)
    if cell_status in ("timeout", "protocol-error", "no-result", "interrupted", "dead"):
        # No safe way to interrupt one cell in place (same contract as local): kill, report, respawn.
        _REGISTRY.discard(key, kernel)
        result["exit_code"] = -1
        if cell_status == "timeout":
            result["status"] = "timeout"
            note = ("Cell timed out; the remote session kernel was killed and its state was lost. "
                    "The next call starts a fresh kernel.")
        elif cell_status == "interrupted":
            result["status"] = "interrupted"
            note = ("Interrupted; the remote session kernel was killed and its state was lost. "
                    "The next call starts a fresh kernel.")
        elif cell_status == "dead":
            note = ("Remote session kernel died while running the cell; state was lost. "
                    "The next call starts a fresh kernel.")
        else:
            note = "Remote kernel protocol failure; kernel killed, state lost."
        kernel_info.update(ended=True, state_lost=True, note=note)
        return result
    if cell_status == "exit":
        _REGISTRY.discard(key, kernel)
        kernel_info["ended"] = True
    raw_count = cell_payload.get("execution_count", 0)
    try:
        parsed_count = int(raw_count) if type(raw_count) is not bool and raw_count is not None else 0
    except (TypeError, ValueError, OverflowError):
        parsed_count = kernel.execution_count
    kernel.execution_count = kernel_info["execution_count"] = parsed_count
    if cell_status == "ok":
        result["status"] = "success"
        result["exit_code"] = 0
    elif cell_status == "exit":
        raw_exit = cell_payload.get("exit_code", 0)
        exit_code = raw_exit if type(raw_exit) is int else (1 if raw_exit else 0)
        result["exit_code"] = exit_code
        if exit_code == 0:
            result["status"] = "success"
        else:
            result["status"] = "error"
            lines = traceback_val.strip().splitlines()
            result["error"] = lines[-1] if lines else f"SystemExit: {exit_code}"
    else:
        result["exit_code"] = 1
    result["stderr_clipped"] = bool(cell_payload.get("stderr_clipped"))
    if state_reset:
        kernel_info["state_reset"] = True
    if lost_why:
        kernel_info.update(state_lost=True, note=(
            "The previous remote kernel was gone (transport drop, container "
            "restart, or idle self-exit); state from earlier calls was lost and a fresh kernel was started."
            if lost_why == "gone" else lost_state_note(lost_why)))
    if cell_status == "error" and traceback_val:
        lines = traceback_val.strip().splitlines()
        if lines:
            result["error"] = lines[-1]
    stale_warning = stale_modules_warning(cell_payload)
    if stale_warning:
        kernel_info["warning"] = stale_warning  # the caller rebuilds the result but keeps `kernel`
    return result
