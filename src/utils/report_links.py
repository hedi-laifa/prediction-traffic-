"""Portable links between generated Markdown reports and their figures."""

import os
from pathlib import Path


def relative_figures_path(figures_dir: Path, report_path: Path) -> str:
    """Link figures from the report's own folder; fall back to a full path."""
    try:
        return Path(os.path.relpath(figures_dir, report_path.parent)).as_posix()
    except ValueError:  # Different Windows drives have no relative path.
        return figures_dir.as_posix()


def project_path(path: Path) -> str:
    """Write a path relative to the project, so results do not name a computer."""
    project_root = Path(__file__).resolve().parents[2]
    try:
        return path.resolve().relative_to(project_root).as_posix()
    except ValueError:  # Outside the project.
        return str(path)
