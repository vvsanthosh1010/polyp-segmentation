"""Console + file logging. Named `log.py` so it doesn't shadow the stdlib `logging`."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def get_logger(name: str = "polyp", log_file: Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Return a logger that prints to stdout and, optionally, appends to a file.

    Calling it again with the same name doesn't add duplicate handlers, so a
    resumed training run keeps appending to the same log file cleanly.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    formatter = logging.Formatter(_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")

    if not any(type(h) is logging.StreamHandler for h in logger.handlers):
        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(formatter)
        logger.addHandler(console)

    if log_file is not None:
        log_file = Path(log_file).resolve()
        known = {Path(h.baseFilename) for h in logger.handlers if isinstance(h, logging.FileHandler)}
        if log_file not in known:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            handler = logging.FileHandler(log_file, mode="a")
            handler.setFormatter(formatter)
            logger.addHandler(handler)
    return logger
