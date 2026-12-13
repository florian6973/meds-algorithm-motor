"""Stage markers and periodic stack dumps written to the job's own log, past a runner that captures output.

MEDS-DEV runs each step with ``subprocess.run(capture_output=True)`` and prints what it captured only when the step
fails with an error. A step killed at its time limit, or one that hangs, therefore leaves nothing of its own log: on
Zigong, ``preprocess_data`` ran 17 h 45 at 6.9 GB with no trace of which stage it was in.

``start(step)`` looks up the process tree for the nearest ancestor whose stderr is a regular file (the SLURM job
log, when the runner's own stderr is one) and, if it finds one, appends to it:

- ``mark(text)``: one timestamped ``[motor]`` line, for stage starts and ends;
- every ``MOTOR_STACK_DUMP_SECONDS`` (default 0: off), the Python stack of every thread of this process,
  through ``faulthandler``, which keeps working while the main thread is blocked.

The periodic dump is opt-in since 0.1.9. It reads the other threads' frames while they run, which CPython does not
make crash-safe: on MIMIC-IV, ``pretrain`` died with a segmentation fault 1808 s into the step, at the first
1800 s dump, half an hour into a healthy training loop.

``enable_crash_stacks()`` (always on, independent of the above) has a fatal signal (SIGSEGV, SIGABRT, SIGBUS, ...)
print the Python stack of every thread to stderr before the process dies. MEDS-DEV prints a failed step's stderr,
so a native crash names the Python call it happened under instead of a bare "Segmentation fault".

Only stage names, timings and code locations are written, never data. ``MOTOR_DIAGNOSTIC_LOG`` names the file
directly; ``MOTOR_DIAGNOSTICS=0`` turns everything off. Nothing is written when no such file is found (an
interactive terminal, or a runner that does not capture output: its stderr already carries the logging records).
"""

from __future__ import annotations

import faulthandler
import logging
import os
import stat
import time
from typing import IO

logger = logging.getLogger(__name__)

_stream: IO[str] | None = None
_started = 0.0
_step = ""


def _regular_file(path: str) -> bool:
    try:
        return stat.S_ISREG(os.stat(path).st_mode)
    except OSError:
        return False


def _ancestor_log(max_depth: int = 12) -> str | None:
    """``/proc/<pid>/fd/2`` of this process or its nearest ancestor whose stderr is a regular file (Linux only).

    The /proc link, not the file's path: inside a container the job log's path is usually not mounted, but opening
    the link reopens the same file.
    """
    pid = os.getpid()
    for _ in range(max_depth):
        link = f"/proc/{pid}/fd/2"
        if _regular_file(link):
            return link
        try:
            with open(f"/proc/{pid}/stat") as handle:
                # The command name (field 2) is parenthesised and may contain spaces: split after it.
                parent = int(handle.read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            return None
        if parent <= 1:
            return None
        pid = parent
    return None


def enable_crash_stacks() -> None:
    """On a fatal signal, print every thread's Python stack to stderr (``faulthandler.enable``).

    Nothing runs until the process is already dying, so it cannot cause a crash the way the periodic dump can.
    ``MOTOR_DIAGNOSTICS=0`` turns it off with the rest.
    """
    if os.environ.get("MOTOR_DIAGNOSTICS", "1") == "0":
        return
    try:
        faulthandler.enable(all_threads=True)
    except (RuntimeError, ValueError, OSError) as error:  # no usable stderr (closed, or not a real file)
        logger.debug("crash stacks not enabled: %s", error)


def start(step: str) -> str | None:
    """Open the job log and arm the periodic stack dump. Returns the file used, or None."""
    global _stream, _started, _step
    if os.environ.get("MOTOR_DIAGNOSTICS", "1") == "0" or _stream is not None:
        return None
    path = os.environ.get("MOTOR_DIAGNOSTIC_LOG") or _ancestor_log()
    if not path:
        return None
    try:
        _stream = open(path, "a", buffering=1)
    except OSError as error:
        logger.debug("diagnostic log %s not writable: %s", path, error)
        return None
    _started, _step = time.monotonic(), step
    interval = float(os.environ.get("MOTOR_STACK_DUMP_SECONDS", "0"))
    mark(f"step {step} started (pid {os.getpid()}; " + (f"stack dump every {interval:.0f}s)" if interval > 0 else "no periodic stack dump)"))
    if interval > 0:
        faulthandler.dump_traceback_later(interval, repeat=True, file=_stream)
    return path


def mark(text: str) -> None:
    """One timestamped line in the job log (no-op when start() found none). Never pass data here."""
    if _stream is None:
        return
    elapsed = time.monotonic() - _started
    try:
        _stream.write(f"[motor] {time.strftime('%Y-%m-%dT%H:%M:%S')} +{elapsed:.0f}s {_step}: {text}\n")
    except (OSError, ValueError):
        pass


def stop() -> None:
    global _stream
    if _stream is None:
        return
    faulthandler.cancel_dump_traceback_later()
    mark("step finished")
    try:
        _stream.close()
    except OSError:
        pass
    _stream = None
