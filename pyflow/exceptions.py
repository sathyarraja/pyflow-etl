"""
exceptions.py — Q2: Custom Exception Hierarchy
-----------------------------------------------
All PyFlow-specific exceptions live here.
We build a hierarchy so callers can catch broadly (PyFlowError)
or specifically (ValidationError).
"""


# ── Base ────────────────────────────────────────────────────────────────────
class PyFlowError(Exception):
    """Root exception for the entire PyFlow framework."""

    def __init__(self, message: str, details: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        # 'details' lets callers attach extra context (file name, row number…)
        self.details = details or {}

    def __str__(self) -> str:
        base = f"[{self.__class__.__name__}] {self.message}"
        if self.details:
            base += f" | Details: {self.details}"
        return base


# ── ETL Stage Exceptions ─────────────────────────────────────────────────────
class DataSourceError(PyFlowError):
    """Raised when a source file cannot be found, opened, or parsed."""
    pass


class ValidationError(PyFlowError):
    """Raised when data fails business-rule validation (e.g. bad email)."""
    pass


class TransformationError(PyFlowError):
    """Raised when a transformation step fails (e.g. type conversion error)."""
    pass


class LoadError(PyFlowError):
    """Raised when writing to a database or output file fails."""
    pass


# ── Connection / Retry Exceptions ────────────────────────────────────────────
class DatabaseConnectionError(PyFlowError):
    """Raised when a DB connection cannot be established after retries."""
    pass


class ConfigurationError(PyFlowError):
    """Raised when the YAML/JSON config file is missing or malformed."""
    pass
