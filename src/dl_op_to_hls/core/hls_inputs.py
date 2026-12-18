"""Collect nested HLS inputs without hashing generated project build trees."""
from pathlib import Path
import os


def collect_hls_inputs(root):
    root = Path(root).resolve()
    suffixes = {".cpp", ".cc", ".c", ".h", ".hpp", ".tcl", ".inc", ".dat", ".bin"}
    result = []
    for current, directories, files in os.walk(root, followlinks=False):
        current = Path(current)
        directories[:] = sorted(d for d in directories if d not in {".git", ".durable_jobs", "__pycache__", ".Xil"}
                                 and not (current / d / "hls.app").exists()
                                 and not (current / d / ".autopilot").exists())
        for name in sorted(files):
            path = current / name
            if path.suffix.lower() not in suffixes:
                continue
            if path.is_symlink() or not path.resolve().is_relative_to(root):
                raise ValueError("HLS inputs must not escape the task directory through symlinks")
            result.append(path)
    return result
