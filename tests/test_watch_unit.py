"""Stage markers and stack dumps reach the job log even when the runner captures the step's output (as MEDS-DEV does)."""

import os
import subprocess
import sys
import textwrap

import pytest

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="looks up the process tree in /proc")

STEP = textwrap.dedent(
    """
    import time
    from motor import _watch
    _watch.start("preprocess_data")
    _watch.mark("tokenizer fit")
    time.sleep(SLEEP)
    _watch.stop()
    """
)

# The runner: its own stderr is the job log; it captures the step's output and drops it, like a step that never
# fails with an error (killed at the time limit, or hung).
RUNNER = textwrap.dedent(
    """
    import subprocess, sys
    subprocess.run([sys.executable, "-c", sys.argv[1]], capture_output=True, check=True)
    """
)


def _run(tmp_path, *, sleep=0.0, env=None):
    job_log = tmp_path / "job.err"
    with open(job_log, "w") as handle:
        subprocess.run(
            [sys.executable, "-c", RUNNER, STEP.replace("SLEEP", repr(sleep))],
            stderr=handle,
            check=True,
            env={**os.environ, **(env or {})},
        )
    return job_log.read_text()


def test_marks_reach_the_job_log_past_captured_output(tmp_path):
    log = _run(tmp_path)
    assert "preprocess_data: step preprocess_data started" in log
    assert "preprocess_data: tokenizer fit" in log
    assert "preprocess_data: step finished" in log


def test_periodic_stack_dump_shows_where_the_step_is(tmp_path):
    log = _run(tmp_path, sleep=2.5, env={"MOTOR_STACK_DUMP_SECONDS": "1"})
    assert "most recent call first" in log
    assert 'File "<string>"' in log  # the step's own frame, blocked in time.sleep


def test_no_periodic_stack_dump_by_default(tmp_path):
    """Opt-in since 0.1.9: reading running threads' frames is not crash-safe (MIMIC-IV pretrain segfaulted at 1800 s)."""
    log = _run(tmp_path, sleep=2.5)
    assert "no periodic stack dump" in log
    assert "most recent call first" not in log


CRASH = textwrap.dedent(
    """
    import faulthandler
    from motor import _watch
    def inner_step():
        faulthandler._sigsegv()
    _watch.enable_crash_stacks()
    inner_step()
    """
)


def test_a_native_crash_prints_the_python_stack_on_stderr():
    result = subprocess.run([sys.executable, "-c", CRASH], capture_output=True, text=True)
    assert result.returncode != 0
    assert "Fatal Python error: Segmentation fault" in result.stderr
    assert "inner_step" in result.stderr


def test_crash_stacks_follow_the_diagnostics_switch():
    result = subprocess.run(
        [sys.executable, "-c", CRASH], capture_output=True, text=True, env={**os.environ, "MOTOR_DIAGNOSTICS": "0"}
    )
    assert result.returncode != 0
    assert "inner_step" not in result.stderr


def test_disabled(tmp_path):
    assert _run(tmp_path, env={"MOTOR_DIAGNOSTICS": "0"}) == ""


def test_explicit_log_file(tmp_path, monkeypatch):
    from motor import _watch

    target = tmp_path / "explicit.log"
    monkeypatch.setenv("MOTOR_DIAGNOSTIC_LOG", str(target))
    monkeypatch.setenv("MOTOR_STACK_DUMP_SECONDS", "0")
    assert _watch.start("pretrain") == str(target)
    _watch.mark("training")
    _watch.stop()
    _watch.mark("ignored after stop")
    text = target.read_text()
    assert "pretrain: training" in text and "ignored" not in text
