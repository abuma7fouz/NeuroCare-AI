"""Logging and utilities module."""
import logging
import sys
from typing import Optional

def setup_logger(name: str = "rag_evaluation", level: int = logging.INFO) -> logging.Logger:
    """Configures and returns a formatted console and file logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(level)
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(level)
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    return logger

logger = setup_logger()
