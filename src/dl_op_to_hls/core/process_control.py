"""Own subprocess trees and propagate cancellation across tool boundaries.

Windows children are assigned to a kill-on-close Job Object *before* they run.
POSIX children get a private process group. Never kill by executable name.
"""
from __future__ import annotations

import atexit
import contextvars
import os
import signal
import subprocess
import threading
import time
from contextlib import contextmanager


_token = contextvars.ContextVar("process_cancellation", default=None)
_owners: dict[int, "ProcessTree"] = {}
_lock = threading.RLock()


class LocalCancellation:
    """Thread-safe cancellation with an optional parent scope."""
    def __init__(self, parent=None):
        """Initialize the owned state without changing unrelated process scopes."""
        self.parent = parent
        self._event = threading.Event()
        self._reason = "Operation cancelled"

    def cancel(self, reason="Operation cancelled"):
        """Latch a cancellation request and its diagnostic reason."""
        self._reason = reason
        self._event.set()

    @property
    def cancelled(self):
        """Report whether this scope or its parent has requested termination."""
        return self._event.is_set() or bool(self.parent and self.parent.cancelled)

    @property
    def reason(self):
        """Return the reason attached to the active cancellation request."""
        return self._reason if self._event.is_set() else str(getattr(self.parent, "reason", self._reason))


class DeadlineCancellation(LocalCancellation):
    """Combine caller cancellation with a monotonic execution deadline."""
    def __init__(self, parent, seconds):
        """Initialize the owned state without changing unrelated process scopes."""
        super().__init__(parent)
        self.deadline = time.monotonic() + seconds

    @property
    def expired(self):
        """Check the monotonic deadline without extending it."""
        return time.monotonic() >= self.deadline

    @property
    def cancelled(self):
        """Report whether this scope or its parent has requested termination."""
        return super().cancelled or self.expired

    @property
    def reason(self):
        """Return the reason attached to the active cancellation request."""
        return "Tool execution deadline exceeded" if self.expired else super().reason


class ProcessCleanupError(RuntimeError):
    """Process termination was requested but exit could not be confirmed."""


@contextmanager
def cancellation_scope(token):
    """Propagate a cancellation token across synchronous tool calls."""
    previous = _token.set(token if token is not None else _token.get())
    try:
        yield
    finally:
        _token.reset(previous)


def current_cancellation():
    """Read the token attached to the current execution context."""
    return _token.get()


def check_cancelled(token=None):
    """Raise interruption or deadline expiry before further work."""
    token = token if token is not None else current_cancellation()
    if token is not None and token.cancelled:
        if getattr(token, "expired", False) and not (token.parent and token.parent.cancelled):
            raise TimeoutError(token.reason)
        raise InterruptedError(token.reason)


class _WindowsJob:
    """Own a Windows kernel Job Object and confirm descendant termination."""
    def __init__(self):
        """Initialize the owned state without changing unrelated process scopes."""
        import ctypes
        from ctypes import wintypes as w

        class BasicLimits(ctypes.Structure):
            """Native JOBOBJECT_BASIC_LIMIT_INFORMATION layout."""
            _fields_ = [("process_time", ctypes.c_longlong), ("job_time", ctypes.c_longlong),
                        ("flags", w.DWORD), ("min_working_set", ctypes.c_size_t),
                        ("max_working_set", ctypes.c_size_t), ("active_processes", w.DWORD),
                        ("affinity", ctypes.c_size_t), ("priority", w.DWORD), ("scheduling", w.DWORD)]

        class IO(ctypes.Structure):
            """Native IO_COUNTERS layout."""
            _fields_ = [(name, ctypes.c_ulonglong) for name in
                        ("read_ops", "write_ops", "other_ops", "read_bytes", "write_bytes", "other_bytes")]

        class ExtendedLimits(ctypes.Structure):
            """Native JOBOBJECT_EXTENDED_LIMIT_INFORMATION layout."""
            _fields_ = [("basic", BasicLimits), ("io", IO), ("process_memory", ctypes.c_size_t),
                        ("job_memory", ctypes.c_size_t), ("peak_process", ctypes.c_size_t),
                        ("peak_job", ctypes.c_size_t)]

        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, w.LPCWSTR]
        self.kernel.CreateJobObjectW.restype = w.HANDLE
        self.kernel.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
        self.kernel.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
        self.kernel.TerminateJobObject.argtypes = [w.HANDLE, w.UINT]
        self.kernel.QueryInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD, ctypes.c_void_p]
        self.kernel.CloseHandle.argtypes = [w.HANDLE]
        self.kernel.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
        self.kernel.OpenProcess.restype = w.HANDLE
        self.kernel.WaitForSingleObject.argtypes = [w.HANDLE, w.DWORD]
        self.handle = self.kernel.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = ExtendedLimits()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not self.kernel.SetInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            self.close()
            raise ctypes.WinError(ctypes.get_last_error())

    def attach_and_resume(self, process):
        """Assign the suspended process to its job before executing user code."""
        import ctypes
        from ctypes import wintypes as w
        if not self.kernel.AssignProcessToJobObject(self.handle, int(process._handle)):
            raise ctypes.WinError(ctypes.get_last_error())
        resume = ctypes.WinDLL("ntdll").NtResumeProcess
        resume.argtypes = [w.HANDLE]
        resume.restype = ctypes.c_long
        status = resume(int(process._handle))
        if status != 0:
            raise OSError(f"Cannot resume contained subprocess: NTSTATUS {status:#x}")

    def close(self):
        """Terminate owned processes and wait for their exit acknowledgement."""
        if self.handle:
            import ctypes
            # Retain process handles: ActiveProcesses can reach zero just before
            # the process objects become signalled. PIDs alone can be recycled.
            class ProcessIds(ctypes.Structure):
                """Bounded storage for the Windows job member PID snapshot."""
                _fields_ = [("assigned", ctypes.c_ulong), ("listed", ctypes.c_ulong),
                            ("ids", ctypes.c_size_t * 65536)]
            ids = ProcessIds()
            handles = []
            if self.kernel.QueryInformationJobObject(self.handle, 3, ctypes.byref(ids), ctypes.sizeof(ids), None):
                handles = [self.kernel.OpenProcess(0x100000, False, pid) for pid in ids.ids[:ids.listed]]
            class Accounting(ctypes.Structure):
                """Native job accounting fields used to confirm zero active processes."""
                _fields_ = [("user", ctypes.c_longlong), ("kernel", ctypes.c_longlong),
                            ("period_user", ctypes.c_longlong), ("period_kernel", ctypes.c_longlong),
                            ("faults", ctypes.c_ulong), ("total", ctypes.c_ulong),
                            ("active", ctypes.c_ulong), ("terminated", ctypes.c_ulong)]
            try:
                if not self.kernel.TerminateJobObject(self.handle, 1):
                    raise ctypes.WinError(ctypes.get_last_error())
                deadline = time.monotonic() + 5
                while True:
                    info = Accounting()
                    if not self.kernel.QueryInformationJobObject(self.handle, 1, ctypes.byref(info), ctypes.sizeof(info), None):
                        raise ctypes.WinError(ctypes.get_last_error())
                    if info.active == 0:
                        break
                    if time.monotonic() >= deadline:
                        raise RuntimeError("Owned process tree did not stop within 5 seconds")
                    time.sleep(.02)
                for handle in filter(None, handles):
                    remaining = max(0, int((deadline - time.monotonic()) * 1000))
                    if self.kernel.WaitForSingleObject(handle, remaining) != 0:
                        raise RuntimeError("Owned child process exit was not confirmed")
            finally:
                for handle in filter(None, handles):
                    self.kernel.CloseHandle(handle)
                self.kernel.CloseHandle(self.handle)
                self.handle = None


class ProcessTree:
    """A running process and all descendants; close is idempotent."""
    def __init__(self, command, **kwargs):
        """Initialize the owned state without changing unrelated process scopes."""
        check_cancelled()
        self.token = current_cancellation()
        self.job = None
        self.process = None
        self._closed = False
        self._cleanup_error = None
        self._close_lock = threading.RLock()
        try:
            if os.name == "nt":
                self.job = _WindowsJob()
                # Suspended launch closes the spawn/assignment race.
                kwargs["creationflags"] = kwargs.get("creationflags", 0) | 0x4 | subprocess.CREATE_NO_WINDOW
            else:
                kwargs["start_new_session"] = True
            self.process = subprocess.Popen(command, **kwargs)
            if self.job:
                self.job.attach_and_resume(self.process)
            with _lock:
                _owners[id(self)] = self
        except BaseException:
            if self.process and self.process.poll() is None:
                self.process.kill()
                self.process.wait(timeout=5)
            if self.job:
                self.job.close()
            raise

    def close(self):
        """Terminate owned processes and wait for their exit acknowledgement."""
        with self._close_lock:
            if self._closed:
                return
            if self._cleanup_error is not None:
                raise self._cleanup_error
            try:
                if self.job:
                    self.job.close()
                elif self.process:
                    try:
                        os.killpg(self.process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                if self.process:
                    self.process.wait(timeout=5)
            except Exception as exc:
                self._cleanup_error = ProcessCleanupError(str(exc))
                raise self._cleanup_error from exc
            else:
                self._closed = True
                with _lock:
                    _owners.pop(id(self), None)


def close_all_processes():
    """Attempt cleanup for every owned tree, retaining cleanup errors."""
    with _lock:
        owners = list(_owners.values())
    errors = []
    for owner in owners:
        try:
            owner.close()
        except Exception as exc:
            errors.append(str(exc))
    if errors:
        raise ProcessCleanupError("; ".join(errors))


def close_owned_processes(token):
    """Clean up trees belonging to a token and its child scopes."""
    def belongs(owner):
        """Match a process owner against the cancellation ancestry."""
        current = owner.token
        if current is token:
            return True
        while current is not None:
            current = getattr(current, "parent", None)
            if token is not None and current is token:
                return True
        return False
    with _lock:
        owners = [owner for owner in _owners.values() if belongs(owner)]
    errors = []
    for owner in owners:
        try:
            owner.close()
        except ProcessCleanupError as exc:
            errors.append(str(exc))
    if errors:
        raise ProcessCleanupError("; ".join(errors))


atexit.register(close_all_processes)


def run_process(command, *, timeout=None, cancellation_token=None, **kwargs):
    """subprocess.run-compatible subset with live cancellation and tree cleanup."""
    token = cancellation_token if cancellation_token is not None else current_cancellation()
    check_cancelled(token)
    capture_output = kwargs.pop("capture_output", False)
    check = kwargs.pop("check", False)
    if capture_output:
        kwargs.update(stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    with cancellation_scope(token):
        owner = ProcessTree(command, **kwargs)
    process = owner.process
    started = time.monotonic()
    try:
        while True:
            check_cancelled(token)
            remaining = None if timeout is None else timeout - (time.monotonic() - started)
            if remaining is not None and remaining <= 0:
                raise subprocess.TimeoutExpired(command, timeout)
            try:
                stdout, stderr = process.communicate(timeout=min(0.1, remaining) if remaining is not None else 0.1)
                check_cancelled(token)
                result = subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
                if check:
                    result.check_returncode()
                return result
            except subprocess.TimeoutExpired:
                continue
    except BaseException as exc:
        owner.close()
        stdout, stderr = process.communicate(timeout=5)
        if isinstance(exc, (subprocess.TimeoutExpired, InterruptedError, TimeoutError, KeyboardInterrupt)):
            exc.output, exc.stderr = stdout, stderr
        raise
    finally:
        # Also collect descendants left behind by an already-exited parent.
        owner.close()
