"""One planner owns a project run; the OS releases the lease on controller exit."""
from contextlib import contextmanager
import os
from pathlib import Path


@contextmanager
def project_lease(run_dir):
    """Reject concurrent controllers before they can change checkpoints or decisions."""
    path = Path(run_dir) / "todo_planner.lock"
    with path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            if not path.stat().st_size:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError("This project already has an active TodoPlan controller") from error
        else:
            import fcntl
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError("This project already has an active TodoPlan controller") from error
        yield
