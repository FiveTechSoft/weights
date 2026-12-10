"""Managed single-arm llama-server lifecycle for WSP-Lang evaluate_candidate.

Allows running dev and sealed evaluation sequentially on a single GPU/port without
manually starting and stopping 3-4 server processes. Always tears down the server
process in __exit__ so VRAM and ports are released on both success and failure.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable


class ServerError(RuntimeError):
    """Managed inference server failed to start, respond, or match model identity."""


def resolve_server_binary(binary: str | Path | None = None) -> Path:
    """Resolve llama-server binary from explicit arg, WSP_LLAMA_SERVER env, or PATH."""
    candidates: list[Path] = []
    if binary:
        candidates.append(Path(binary))
    env_bin = os.environ.get("WSP_LLAMA_SERVER")
    if env_bin:
        candidates.append(Path(env_bin))
    for name in ("llama-server", "llama-server.exe"):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    raise ServerError(
        "llama-server binary not found; pass server_binary=<path> or set WSP_LLAMA_SERVER"
    )


_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _health_ok(host: str, port: int) -> bool:
    for endpoint in ("/health", "/props"):
        url = f"http://{host}:{int(port)}{endpoint}"
        try:
            with _NO_PROXY_OPENER.open(url, timeout=1.5) as resp:
                if 200 <= getattr(resp, "status", 200) < 300:
                    return True
        except (urllib.error.URLError, OSError, TimeoutError):
            continue
    return False


def wait_for_server(host: str, port: int, proc: Any, *, timeout: float = 120.0,
                    poll_interval: float = 0.2) -> None:
    """Poll /health or /props until ready, failing fast if the subprocess exits."""
    deadline = time.monotonic() + float(timeout)
    while time.monotonic() < deadline:
        if proc is not None and hasattr(proc, "poll") and proc.poll() is not None:
            stderr_tail = ""
            if getattr(proc, "stderr", None) is not None:
                try:
                    stderr_tail = proc.stderr.read().decode("utf-8", errors="replace")[-400:]
                except Exception:
                    pass
            raise ServerError(
                f"managed server exited prematurely (code {proc.returncode}): {stderr_tail.strip()}"
            )
        if _health_ok(host, port):
            return
        time.sleep(poll_interval)
    raise ServerError(f"managed server on {host}:{port} did not become ready within {timeout:.1f}s")


class ManagedLlamaServer:
    """Context manager that starts one llama-server for `model_path` and stops it on exit."""

    def __init__(
        self,
        model_path: str | Path,
        port: int,
        *,
        binary: str | Path | None = None,
        extra_args: list[str] | None = None,
        ready_timeout: float = 120.0,
        host: str = "127.0.0.1",
        launcher: Callable[[Path, int], Any] | None = None,
    ):
        self.model_path = Path(model_path).resolve()
        self.port = int(port)
        self.binary = binary
        self.extra_args = list(extra_args or [])
        self.ready_timeout = float(ready_timeout)
        self.host = str(host)
        self.launcher = launcher
        self._proc: Any = None
        self._custom_cm: Any = None

    def __enter__(self) -> "ManagedLlamaServer":
        if not self.model_path.is_file():
            raise ServerError(f"managed server model file does not exist: {self.model_path}")
        if self.launcher is not None:
            handle = self.launcher(self.model_path, self.port)
            if hasattr(handle, "poll") and hasattr(handle, "terminate"):
                self._proc = handle
                try:
                    wait_for_server(self.host, self.port, self._proc, timeout=self.ready_timeout)
                except Exception:
                    self._stop_proc()
                    raise
                return self
            if hasattr(handle, "__enter__") and hasattr(handle, "__exit__"):
                self._custom_cm = handle
                self._custom_cm.__enter__()
                return self
            self._proc = handle
            return self

        bin_path = resolve_server_binary(self.binary)
        cmd = [str(bin_path), "-m", str(self.model_path), "--host", self.host, "--port", str(self.port),
               *self.extra_args]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        try:
            wait_for_server(self.host, self.port, self._proc, timeout=self.ready_timeout)
        except Exception:
            self._stop_proc()
            raise
        return self

    def _stop_proc(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if hasattr(proc, "poll") and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except Exception:
                    proc.kill()
                    proc.wait(timeout=5.0)
            elif hasattr(proc, "close"):
                proc.close()
        finally:
            stderr = getattr(proc, "stderr", None)
            if stderr is not None:
                try:
                    stderr.close()
                except Exception:
                    pass

    def __exit__(self, exc_type, exc, tb) -> bool:
        if self._custom_cm is not None:
            cm = self._custom_cm
            self._custom_cm = None
            cm.__exit__(exc_type, exc, tb)
            return False
        self._stop_proc()
        return False
