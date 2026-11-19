"""ProteoForge exceptions and warnings."""

from __future__ import annotations

import os
import warnings
from pathlib import Path

# Every module of the package is under this folder.
_PACKAGE_DIR = f"{Path(__file__).parent}{os.sep}"


class ProteoForgeError(Exception):
    """Base exception for ProteoForge errors."""


class ProteoForgeValidationError(ProteoForgeError):
    """Raised when input data or configuration violates the package contract."""


class ProteoForgeIOError(ProteoForgeError):
    """Raised when a file cannot be read, parsed, or written."""


class ProteoForgeMissingExtraError(ProteoForgeError, ImportError):
    """Raised when a feature needs an optional extra that is not installed."""


class ProteoForgeParallelFallbackWarning(UserWarning):
    """Parallel discordance fitting fell back to the serial path."""


class ProteoForgeScopeWarning(UserWarning):
    """Samples, proteins, or input columns were left out of a run."""


class ProteoForgeInputWarning(UserWarning):
    """The input table looks inconsistent with the configuration."""


def warn_at_caller(message: str, category: type[Warning]) -> None:
    """
    Issue a warning that names the line of the calling code.

    The warning is attributed to the nearest frame outside this package, so
    it names the same line whichever public function was called and however
    deep inside it the warning is raised.

    Parameters
    ----------
    message
        Warning text.
    category
        Warning class.
    """
    warnings.warn(message, category, skip_file_prefixes=(_PACKAGE_DIR,))
