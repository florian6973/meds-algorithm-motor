"""Make meds_reader worker failures fail the step, and find the subjects ORA cannot process (no birth event).

**Worker failures.** ``meds_reader.SubjectDatabase`` runs ``map`` in worker processes that put each part's result on
a ``SimpleQueue``; the parent reads them with ``get()``, which has no timeout [read, meds_reader 0.1.13,
``_runner`` / ``_map_fast``]. If the mapped function raises, the worker process dies without putting anything, and
the parent waits forever. Its traceback goes to the worker's stderr, which MEDS-DEV captures and discards when the
step is killed. On Zigong, ``preprocess_data`` hung this way twice (17 h 45, then 3 h until cancelled), in
``HierarchicalTokenizer.train``.

``guard_meds_reader()`` wraps every mapped function so an exception is caught in the worker and sent back as a
``WorkerFailure``, which the parent raises as ``RuntimeError``. The report carries the exception type and the code
locations, not the message: ORA's messages can embed events (``get_subject_birthdate`` prints a subject's first five),
and the job log must not carry data.

**Subjects without a birth event.** ORA reads each subject's birth date (``pat_utils.get_subject_birthdate``) in the
tokenizer, the MOTOR task and the batch processor, and raises ``ValueError`` when the subject has no
``MEDS_BIRTH`` event. ``subjects_with_birth()`` lists the subjects that have one, so callers can leave the rest out
(Zigong: about 0.07% of subjects).
"""

from __future__ import annotations

import traceback
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator

_PATCHED = False


@dataclass(frozen=True)
class WorkerFailure:
    exception_type: str
    frames: tuple[str, ...]

    def describe(self) -> str:
        return f"{self.exception_type} in a meds_reader worker, at:\n" + "\n".join(self.frames)


class _Guarded:
    """Picklable wrapper: run the mapped function, and return a WorkerFailure instead of letting the worker die."""

    def __init__(self, func: Callable[[Iterator[Any]], Any]):
        self.func = func

    def __call__(self, subjects):
        try:
            return self.func(subjects)
        except BaseException as error:  # noqa: BLE001 - anything that would kill the worker
            frames = tuple(
                f"  {frame.filename}:{frame.lineno} in {frame.name}"
                for frame in traceback.extract_tb(error.__traceback__)
            )
            return WorkerFailure(type(error).__name__, frames)


def _checked(results: Iterable[Any]) -> Iterator[Any]:
    for result in results:
        if isinstance(result, WorkerFailure):
            raise RuntimeError(result.describe() + "\n(message withheld: it can contain event data)")
        yield result


def guard_meds_reader() -> bool:
    """Patch meds_reader.SubjectDatabase's parallel map once. Returns whether this call patched it."""
    global _PATCHED
    if _PATCHED:
        return False
    import meds_reader

    cls = meds_reader.SubjectDatabase
    original_fast, original_with_data = cls._map_fast, cls.map_with_data

    def _map_fast(self, map_func, subject_ids):
        return _checked(original_fast(self, _Guarded(map_func), subject_ids))

    def map_with_data(self, map_func, data, assume_sorted=False):
        return _checked(original_with_data(self, _Guarded(map_func), data, assume_sorted))

    cls._map_fast, cls.map_with_data = _map_fast, map_with_data
    _PATCHED = True
    return True


def _birth_ids(subjects) -> list[int]:
    import meds

    return [subject.subject_id for subject in subjects if any(e.code == meds.birth_code for e in subject.events)]


def subjects_with_birth(database) -> set[int]:
    """Subject ids of ``database`` that have a MEDS_BIRTH event, the ones ORA can process."""
    return {int(subject_id) for part in database.map(_birth_ids) for subject_id in part}
