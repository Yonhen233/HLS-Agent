"""Bridge durable HLS workers to the project scheduler without model polling."""
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from contextlib import contextmanager
from contextvars import ContextVar

from .process_control import LocalCancellation
from .errors import AgentRuntimeError, build_error

_admission = ContextVar("hls_tool_admission", default=None)
_dispatch = ContextVar("hls_wait_dispatch", default=None)


@contextmanager
def tool_admission(name, args_hash, context):
    """Bind the reserved call identity to any HLS job it submits."""
    descriptor = {"tool": name, "arguments_hash": args_hash, "todo_id": context.get("todo_id"),
                  "parent_call_id": context.get("parent_call_id")}
    token = _admission.set(descriptor)
    try:
        yield
    finally:
        _admission.reset(token)


def already_admitted(name, args_hash, context):
    """Recognize exactly the outstanding tool call in a restored waiting checkpoint."""
    waiting = (context.get("project_work_state") or {}).get("waiting") or {}
    return waiting.get("admission") == {"tool": name, "arguments_hash": args_hash, "todo_id": context.get("todo_id"),
                                        "parent_call_id": context.get("parent_call_id")}


@contextmanager
def scheduled_hls(on_wait, run_independent, on_ready, on_progress=None):
    """Install callbacks for persisting waits and dispatching independent ready work."""
    def dispatch(store, job_id, token):
        """Wait on a completion future while allowing independent scheduler work."""
        descriptor = {"job_id": job_id, "store": str(store.root), "admission": _admission.get()}
        try:
            on_wait(descriptor)
            store.launch(job_id)
        except (RuntimeError, ValueError) as error:
            raise AgentRuntimeError(build_error("HLSJobIdentityError", str(error), recoverable=False,
                                               source="scheduled_hls", details=descriptor)) from error
        cancellation = LocalCancellation(token)
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="hls-completion") as pool:
            done = pool.submit(store.wait, job_id, cancellation_token=cancellation)
            try:
                while True:
                    while not done.done() and run_independent():
                        pass
                    try:
                        result = done.result(timeout=2)
                        break
                    except FutureTimeout:
                        if on_progress:
                            on_progress(descriptor, store.inspect(job_id)['progress'])
            except RuntimeError as error:
                cancellation.cancel("HLS completion could not be confirmed")
                raise AgentRuntimeError(build_error("HLSJobRecoveryError", str(error), recoverable=False,
                                                   source="scheduled_hls", details=descriptor)) from error
            except BaseException:
                cancellation.cancel("Scheduler interrupted during HLS wait")
                raise
        on_ready(descriptor, result["state"])
        return result

    saved = _dispatch.set(dispatch)
    try:
        yield
    finally:
        _dispatch.reset(saved)


def await_job(store, job_id, cancellation_token):
    """Select the synchronous adapter or the active scheduler for this execution context."""
    dispatch = _dispatch.get()
    if dispatch is None:
        store.launch(job_id)
        return store.wait(job_id, cancellation_token=cancellation_token)
    return dispatch(store, job_id, cancellation_token)
