"""Test-only helpers that keep log files from outliving the temporary folders that contain them.

Why: ``src.utils.logging_utils.setup_logging`` (called by ``train.main`` and ``run_experiments.main``) attaches a
``RotatingFileHandler`` to the ROOT logger once per process (guarded by the module flag ``_configured``) and never removes it.
When a test points ``config.LOGS_DIR`` at a temporary folder, that handler keeps ``train.log`` open after the test returns.
POSIX lets you delete an open file, but Windows raises ``PermissionError: [WinError 32]`` when the temporary folder is cleaned up.

Production code is deliberately left unchanged (a real process should keep its log handler for its whole life); only the tests
restore the logging state they changed.
"""
from __future__ import annotations

import logging
from contextlib import contextmanager
from pathlib import Path

from src.utils import logging_utils


def _all_loggers():
    yield logging.getLogger()
    for obj in list(logging.root.manager.loggerDict.values()):
        if isinstance(obj, logging.Logger):
            yield obj


def open_file_handlers_under(path) -> list[tuple[logging.Logger, logging.FileHandler]]:
    """``(logger, handler)`` pairs for every FileHandler (any logger) whose file lies inside ``path``."""
    base = Path(path).resolve()
    found = []
    for lg in _all_loggers():
        for h in list(lg.handlers):
            if isinstance(h, logging.FileHandler):
                try:
                    f = Path(h.baseFilename).resolve()
                except OSError:
                    continue
                if f == base or base in f.parents:
                    found.append((lg, h))
    return found


def release_log_files(path) -> int:
    """Detach, flush and close every file handler whose file lies inside ``path``; returns how many were released."""
    n = 0
    for lg, h in open_file_handlers_under(path):
        lg.removeHandler(h)
        try:
            h.flush()
        finally:
            h.close()                                   # releases the OS file handle (required before deleting on Windows)
        n += 1
    return n


@contextmanager
def isolated_logging(reset_configured: bool = True):
    """Run code that calls ``setup_logging`` and restore the global logging state afterwards.

    Handlers added to the root logger inside the block are flushed, closed and removed; the root level and the
    ``logging_utils._configured`` flag are restored. ``reset_configured`` makes ``setup_logging`` act as in a fresh process
    (it would otherwise be a no-op if an earlier test already configured logging), so the behaviour does not depend on test order.
    """
    root = logging.getLogger()
    handlers_before, level_before, flag_before = list(root.handlers), root.level, logging_utils._configured
    if reset_configured:
        logging_utils._configured = False
    try:
        yield
    finally:
        for h in list(root.handlers):
            if h not in handlers_before:
                root.removeHandler(h)
                try:
                    h.flush()
                finally:
                    h.close()
        root.setLevel(level_before)
        logging_utils._configured = flag_before
