"""Regression tests: a log file must not outlive the temporary folder that contains it (Windows: WinError 32 on cleanup).

Scenario that failed: a test patches ``config.LOGS_DIR`` to a temporary folder and calls ``train.main``; ``setup_logging`` attaches a
``RotatingFileHandler`` for ``train.log`` to the root logger; the handler stays open, so ``TemporaryDirectory.cleanup()`` fails on Windows.
These tests work on every OS: the handler/file-descriptor checks prove the root cause on POSIX, and ``rmtree``/``cleanup``/``os.remove``
are the real Windows proof (they raise PermissionError while the file is still held open).
"""
import logging
import os
import shutil
import tempfile
import unittest
from logging.handlers import RotatingFileHandler
from pathlib import Path
from unittest import mock

from tests import helpers  # noqa: F401  (puts the project root on sys.path)
from tests.logging_isolation import isolated_logging, open_file_handlers_under, release_log_files
import config
import train
from src.utils import logging_utils


def open_fds_under(path):
    """OS-level open files below ``path`` (Linux only: /proc); ``None`` where that cannot be inspected."""
    fd_dir = Path("/proc/self/fd")
    if not fd_dir.is_dir():
        return None
    base, out = str(Path(path).resolve()), []
    for fd in os.listdir(fd_dir):
        try:
            target = os.readlink(fd_dir / fd)
        except OSError:
            continue
        if target.startswith(base):
            out.append(target)
    return out


def patched_dirs(root: Path):
    return (mock.patch.object(config, "MODELS_DIR", root / "models"), mock.patch.object(config, "PROCESSED_DIR", root / "proc"),
            mock.patch.object(config, "LOGS_DIR", root / "logs"))


class TestLogFileLifecycle(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        release_log_files(self.root)                      # safety net so a failing test cannot cascade into a cleanup error
        self.tmp.cleanup()

    def run_main_under_patched_dirs(self, argv):
        a, b, c = patched_dirs(self.root)
        with a, b, c:
            return train.main(argv)

    def test_root_cause_main_attaches_a_file_handler_that_stays_open(self):
        with isolated_logging():
            self.assertEqual(self.run_main_under_patched_dirs([]), 2)                      # missing --data-path: returns right after setup_logging
            held = open_file_handlers_under(self.root)
            self.assertEqual(len(held), 1)                                                  # the reproduction of the original problem
            logger, handler = held[0]
            self.assertIs(logger, logging.getLogger())                                      # attached to the ROOT logger
            self.assertIsInstance(handler, RotatingFileHandler)
            expected = self.root / "logs" / "train.log"
            self.assertTrue(expected.exists())                                              # the handler opened it, so samefile is valid
            self.assertTrue(os.path.samefile(handler.baseFilename, expected))               # Windows-safe: 8.3 short (VANISH~1) and long names are the same file
            fds = open_fds_under(self.root)
            if fds is not None:                                                             # Linux: the OS really holds the file open
                self.assertEqual([Path(f).name for f in fds], ["train.log"])

    def test_isolated_logging_closes_the_handler_so_the_folder_can_be_deleted(self):
        with isolated_logging():
            self.assertEqual(self.run_main_under_patched_dirs([]), 2)
        self.assertEqual(open_file_handlers_under(self.root), [])                          # no handler left on any logger
        fds = open_fds_under(self.root)
        if fds is not None:
            self.assertEqual(fds, [])
        log_file = self.root / "logs" / "train.log"
        self.assertTrue(log_file.exists())
        os.remove(log_file)                                                                 # Windows: PermissionError (WinError 32) if still open
        self.tmp.cleanup()                                                                  # the exact call that failed in tearDownClass
        self.assertFalse(self.root.exists())

    def test_handler_is_flushed_before_it_is_closed(self):
        with isolated_logging():
            self.assertEqual(self.run_main_under_patched_dirs([]), 2)
            logging.getLogger("regression.flush").error("flush-marker-12345")
        text = (self.root / "logs" / "train.log").read_text(encoding="utf-8")
        self.assertIn("flush-marker-12345", text)                                            # nothing lost by closing

    def test_release_log_files_handles_any_logger_and_leaves_other_handlers_alone(self):
        a, b = self.root / "a", self.root / "b"; a.mkdir(); b.mkdir()
        with tempfile.TemporaryDirectory() as outside:
            ha, hb, ho = (logging.FileHandler(a / "x.log"), logging.FileHandler(b / "y.log"), logging.FileHandler(Path(outside) / "z.log"))
            lg_named, lg_root = logging.getLogger("regression.named"), logging.getLogger()
            lg_named.addHandler(ha); lg_root.addHandler(hb); lg_root.addHandler(ho)
            try:
                self.assertEqual(release_log_files(a), 1)                                    # only the handler under a/, on a NAMED logger
                self.assertIsNone(ha.stream); self.assertNotIn(ha, lg_named.handlers)
                self.assertIn(hb, lg_root.handlers); self.assertIsNotNone(hb.stream)         # b/ and the outside handler stay open
                self.assertIn(ho, lg_root.handlers); self.assertIsNotNone(ho.stream)
                self.assertEqual(release_log_files(self.root), 1)                           # now b/
                self.assertIsNone(hb.stream)
                self.assertIsNotNone(ho.stream)
                self.assertEqual(release_log_files(self.root), 0)                           # idempotent
                shutil.rmtree(a); shutil.rmtree(b)                                           # deletable on Windows
            finally:
                for lg, h in ((lg_named, ha), (lg_root, hb), (lg_root, ho)):
                    lg.removeHandler(h); h.close()

    def test_isolated_logging_restores_global_state_even_when_the_block_raises(self):
        root = logging.getLogger()
        before = (list(root.handlers), root.level, logging_utils._configured)
        with self.assertRaises(RuntimeError):
            with isolated_logging():
                self.run_main_under_patched_dirs([])
                self.assertNotEqual(list(root.handlers), before[0])                          # handlers really were added inside the block
                raise RuntimeError("boom")
        self.assertEqual((list(root.handlers), root.level, logging_utils._configured), before)
        self.assertEqual(open_file_handlers_under(self.root), [])

    def test_behaviour_does_not_depend_on_whether_logging_was_already_configured(self):
        for already_configured in (True, False):
            with self.subTest(already_configured=already_configured):
                with isolated_logging(reset_configured=False):
                    logging_utils._configured = already_configured
                    self.run_main_under_patched_dirs([])
                    expected = 0 if already_configured else 1                                # setup_logging is a no-op once configured
                    self.assertEqual(len(open_file_handlers_under(self.root)), expected)
                self.assertEqual(open_file_handlers_under(self.root), [])
                shutil.rmtree(self.root / "logs", ignore_errors=False) if (self.root / "logs").exists() else None

    def test_unrelated_pre_existing_handlers_are_never_closed(self):
        """Only handlers created inside the block (or whose files lie in the temp folder) may be closed: application handlers stay untouched."""
        root = logging.getLogger()
        with tempfile.TemporaryDirectory() as app_dir:
            app_file = logging.FileHandler(Path(app_dir) / "app.log")                       # stands in for the real application log
            console = logging.StreamHandler()
            root.addHandler(app_file); root.addHandler(console)
            try:
                with isolated_logging():
                    self.run_main_under_patched_dirs([])
                    self.assertEqual(len(open_file_handlers_under(self.root)), 1)
                self.assertIn(app_file, root.handlers); self.assertIn(console, root.handlers)   # still attached ...
                self.assertIsNotNone(app_file.stream); self.assertFalse(app_file.stream.closed)  # ... and still open
                release_log_files(self.root)                                                     # path-filtered: the application log is not under it
                self.assertIsNotNone(app_file.stream); self.assertFalse(app_file.stream.closed)
                logging.getLogger("regression.app").error("still-logging")
                app_file.flush()
                self.assertIn("still-logging", (Path(app_dir) / "app.log").read_text(encoding="utf-8"))
            finally:
                for h in (app_file, console):
                    root.removeHandler(h); h.close()

    def test_repeated_setup_logging_calls_stay_idempotent(self):
        """Production behaviour (Streamlit reruns call setup_logging on every rerun) must not change: handlers are added exactly once."""
        root = logging.getLogger()
        a, b, c = patched_dirs(self.root)
        with a, b, c, isolated_logging():
            n_before = len(root.handlers)
            for _ in range(3):
                logging_utils.setup_logging(log_file="app.log")
            self.assertEqual(len(root.handlers) - n_before, 2)                                 # one console + one file handler, once
            self.assertEqual(len(open_file_handlers_under(self.root)), 1)
            logging_utils.setup_logging(log_file="other.log")                                   # a later call with another file is still a no-op
            self.assertEqual([Path(h.baseFilename).name for _l, h in open_file_handlers_under(self.root)], ["app.log"])
        self.assertEqual(open_file_handlers_under(self.root), [])


class TestExperimentFlowScenarioCleanup(unittest.TestCase):
    """Mirrors tests.test_experiments.TestExperimentFlow: class-level temp folder, guard call through train.main, cleanup in tearDownClass."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.wes = Path(cls.tmp.name) / "WESAD"; cls.wes.mkdir()

    @classmethod
    def tearDownClass(cls):
        release_log_files(cls.tmp.name)
        cls.tmp.cleanup()                                                                    # raised PermissionError on Windows before the fix

    def test_guard_call_leaves_no_open_log_file(self):
        iso = Path(self.tmp.name) / "iso"
        with mock.patch.object(config, "MODELS_DIR", iso / "models"), mock.patch.object(config, "PROCESSED_DIR", iso / "proc"), \
                mock.patch.object(config, "LOGS_DIR", iso / "logs"), isolated_logging():
            self.assertEqual(train.main(["--data-path", str(self.wes), "--subjects", "S9", "S14"]), 1)
        self.assertEqual(open_file_handlers_under(self.tmp.name), [])
        fds = open_fds_under(self.tmp.name)
        if fds is not None:
            self.assertEqual(fds, [])


if __name__ == "__main__":
    unittest.main()
