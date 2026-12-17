"""Shared logging configuration for project scripts."""

import logging


def configure_logging() -> None:
    """Configure concise timestamped logs for command-line runs."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
