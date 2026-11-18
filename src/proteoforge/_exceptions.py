"""ProteoForge exception hierarchy."""

from __future__ import annotations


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
