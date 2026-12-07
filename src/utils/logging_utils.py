"""Logging helpers (console + rotating file)."""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

import config

_FMT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_configured = False


def setup_logging(level: int = logging.INFO, log_file: str | Path | None = "app.log") -> None:
    """Configure the root logger once. Safe to call repeatedly (Streamlit reruns)."""
    global _configured
    if _configured:
        return
    root = logging.getLogger()
    root.setLevel(level)
    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter(_FMT))
    root.addHandler(console)
    if log_file:
        try:
            config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
            fh = RotatingFileHandler(config.LOGS_DIR / log_file, maxBytes=2_000_000, backupCount=3)
            fh.setFormatter(logging.Formatter(_FMT))
            root.addHandler(fh)
        except OSError:  # read-only file system etc.
            root.warning("File logging disabled (cannot write to %s)", config.LOGS_DIR)
    _configured = True


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
