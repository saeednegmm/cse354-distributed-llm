"""Project-wide logger setup."""

from __future__ import annotations

import logging
import sys
import threading

from common.config import CONFIG


_LEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
}

_LOCK = threading.Lock()
_CONFIGURED = False


def _configure_root() -> None:
    global _CONFIGURED
    with _LOCK:
        if _CONFIGURED:
            return
        root = logging.getLogger()
        root.handlers.clear()
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                              datefmt="%H:%M:%S")
        )
        root.addHandler(handler)
        root.setLevel(_LEVELS.get(CONFIG.LOG_LEVEL, logging.INFO))
        _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    _configure_root()
    log = logging.getLogger(name)
    if CONFIG.QUIET_WORKERS and name.startswith("worker"):
        log.setLevel(logging.WARNING)
    return log
