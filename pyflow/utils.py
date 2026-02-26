"""
utils.py — Q1, Q3, Q6, Q7, Q37
---------------------------------
Utility functions shared across all modules:
  • Config parser          (Q1)
  • Timing decorator       (Q3)
  • DB context manager     (Q6)
  • Retry with backoff     (Q37)
  • Logger setup           (Q36)
"""

import time
import yaml
import json
import logging
import functools
import contextlib
from logging.handlers import RotatingFileHandler
from typing import Any, Callable, Generator
from pathlib import Path

from pyflow.exceptions import ConfigurationError, DatabaseConnectionError


# ─────────────────────────────────────────────────────────────────────────────
# Q1 — Config Parser
# Reads a YAML or JSON config file and returns it as a plain Python dict.
# ─────────────────────────────────────────────────────────────────────────────
def load_config(config_path: str) -> dict[str, Any]:
    """
    Parse a YAML or JSON config file.

    Args:
        config_path: Path to the .yaml / .json file.

    Returns:
        Dictionary with all configuration settings.

    Raises:
        ConfigurationError: If the file is missing or cannot be parsed.
    """
    path = Path(config_path)

    if not path.exists():
        raise ConfigurationError(
            f"Config file not found: {config_path}",
            details={"path": str(path.resolve())}
        )

    try:
        with open(path, "r", encoding="utf-8") as f:
            if path.suffix in (".yaml", ".yml"):
                config = yaml.safe_load(f)        # safe_load prevents code injection
            elif path.suffix == ".json":
                config = json.load(f)
            else:
                raise ConfigurationError(
                    f"Unsupported config format: {path.suffix}. Use .yaml or .json"
                )

        if not isinstance(config, dict):
            raise ConfigurationError("Config file must contain a top-level mapping.")

        return config

    except (yaml.YAMLError, json.JSONDecodeError) as exc:
        raise ConfigurationError(
            f"Failed to parse config file: {exc}",
            details={"file": config_path}
        ) from exc


# ─────────────────────────────────────────────────────────────────────────────
# Q3 — Timing Decorator
# Wraps any function and logs how long it took to run.
# ─────────────────────────────────────────────────────────────────────────────
def timing_decorator(func: Callable) -> Callable:
    """
    Decorator that measures and logs wall-clock execution time.

    Usage:
        @timing_decorator
        def my_function(): ...
    """
    @functools.wraps(func)       # preserves original function name & docstring
    def wrapper(*args, **kwargs):
        logger = logging.getLogger(func.__module__)
        start = time.perf_counter()

        logger.info(f"▶ Starting '{func.__name__}'...")
        try:
            result = func(*args, **kwargs)
            elapsed = time.perf_counter() - start
            logger.info(f"✔ '{func.__name__}' finished in {elapsed:.3f}s")
            return result
        except Exception as exc:
            elapsed = time.perf_counter() - start
            logger.error(f"✖ '{func.__name__}' FAILED after {elapsed:.3f}s — {exc}")
            raise   # re-raise so the caller still sees the error

    return wrapper


# ─────────────────────────────────────────────────────────────────────────────
# Q6 — Database Context Manager
# Guarantees commit on success and rollback on failure.
# ─────────────────────────────────────────────────────────────────────────────
@contextlib.contextmanager
def database_connection(connection_string: str) -> Generator:
    """
    Context manager that provides a SQLAlchemy connection with
    automatic commit/rollback.

    Usage:
        with database_connection("postgresql://...") as conn:
            conn.execute(...)
    """
    try:
        from sqlalchemy import create_engine, text
    except ImportError:
        raise LoadError("sqlalchemy not installed. Run: pip install sqlalchemy")

    engine = create_engine(connection_string)
    connection = engine.connect()
    logger = logging.getLogger(__name__)

    try:
        logger.debug("DB connection opened.")
        yield connection          # hand the connection to the 'with' block
        connection.commit()       # only reached if no exception was raised
        logger.debug("Transaction committed.")
    except Exception as exc:
        connection.rollback()     # undo any partial writes
        logger.error(f"Transaction rolled back due to: {exc}")
        raise
    finally:
        connection.close()        # always close, even on error
        engine.dispose()
        logger.debug("DB connection closed.")


# ─────────────────────────────────────────────────────────────────────────────
# Q37 — Retry with Exponential Backoff
# Retries a function up to `max_retries` times, doubling the wait each time.
# ─────────────────────────────────────────────────────────────────────────────
def retry_with_backoff(
    max_retries: int = 3,
    base_delay: float = 1.0,
    exceptions: tuple = (Exception,)
) -> Callable:
    """
    Decorator factory for retry logic with exponential backoff.

    Args:
        max_retries:  Maximum number of retry attempts.
        base_delay:   Initial wait in seconds (doubles each retry).
        exceptions:   Tuple of exception types that trigger a retry.

    Usage:
        @retry_with_backoff(max_retries=3, base_delay=2.0)
        def connect_to_db(): ...
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            logger = logging.getLogger(func.__module__)
            delay = base_delay

            for attempt in range(1, max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as exc:
                    if attempt == max_retries:
                        logger.error(
                            f"'{func.__name__}' failed after {max_retries} attempts."
                        )
                        raise DatabaseConnectionError(
                            f"Max retries reached for '{func.__name__}'",
                            details={"last_error": str(exc)}
                        ) from exc

                    logger.warning(
                        f"Attempt {attempt}/{max_retries} failed: {exc}. "
                        f"Retrying in {delay:.1f}s..."
                    )
                    time.sleep(delay)
                    delay *= 2      # exponential backoff: 1s → 2s → 4s → …

        return wrapper
    return decorator


# ─────────────────────────────────────────────────────────────────────────────
# Q36 — Logger Setup with Rotating File Handler
# ─────────────────────────────────────────────────────────────────────────────
def setup_logger(
    name: str,
    log_file: str = "logs/pyflow.log",
    level: str = "INFO",
    max_bytes: int = 10_485_760,   # 10 MB
    backup_count: int = 5,
) -> logging.Logger:
    """
    Create (or retrieve) a logger with:
      - Console handler  → shows INFO+ messages
      - Rotating file handler → writes ALL levels, rotates at max_bytes

    Args:
        name:          Logger name (usually __name__).
        log_file:      Path to the log file.
        level:         Minimum log level string ("DEBUG", "INFO", etc.).
        max_bytes:     File size before rotation.
        backup_count:  How many rotated files to keep.
    """
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(logging.DEBUG)   # capture everything; handlers filter

    # Shared formatter
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # ── Console handler (INFO and above) ─────────────────────────────────────
    if not logger.handlers:          # avoid duplicate handlers on re-import
        console_handler = logging.StreamHandler()
        console_handler.setLevel(numeric_level)
        console_handler.setFormatter(fmt)
        logger.addHandler(console_handler)

        # ── Rotating file handler (DEBUG and above) ───────────────────────────
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8"
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    return logger
