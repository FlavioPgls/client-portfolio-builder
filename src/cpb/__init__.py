"""Client Portfolio Builder — core package (profiling, portfolios, backtest, Monte Carlo)."""

from pathlib import Path as _Path

__version__ = "1.0.0"


def code_signature(directory: _Path | None = None) -> str:
    """Name, size and modification time of the package's Python files.

    Compared with ``LOADED_CODE`` to find out whether the code on disk changed after the
    modules were imported (see ``cpb.ui.reload_if_code_changed``).
    """
    folder = directory if directory is not None else _Path(__file__).resolve().parent
    parts = []
    for path in sorted(folder.glob("*.py")):
        stat = path.stat()
        parts.append(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}")
    return "|".join(parts)


# signature of the code when the package was imported (before any submodule)
LOADED_CODE = code_signature()
