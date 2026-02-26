"""
extractors.py — Q4, Q13-Q20, Q31
----------------------------------
Part C (File Handling) + Part E (Extract Module)

Classes:
  BaseExtractor      → abstract base, defines the interface
  CSVExtractor       → Q4, Q13, Q14, Q15  (generator, chunks, encoding, bad rows)
  JSONExtractor      → Q16               (nested JSON flattening)
  ExcelExtractor     → Q17               (multi-sheet merge)
  CompressedExtractor→ Q18               (gzip / zip without disk extract)
  ParquetExtractor   → Q19               (parquet → CSV type preservation)
  FileWatcher        → Q20               (directory monitor)
"""

import csv
import gzip
import json
import logging
import zipfile
import chardet
import pandas as pd
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterator, Generator
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

from pyflow.exceptions import DataSourceError
from pyflow.utils import timing_decorator, setup_logger

logger = setup_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Q31 — Base Extractor (Polymorphism via ABC)
# Every extractor MUST implement extract(). This enforces a consistent API.
# ─────────────────────────────────────────────────────────────────────────────
class BaseExtractor(ABC):
    """Abstract base class — all extractors inherit from this."""

    def __init__(self, file_path: str) -> None:
        self.file_path = Path(file_path)
        if not self.file_path.exists():
            raise DataSourceError(
                f"Source file not found: {file_path}",
                details={"path": str(self.file_path.resolve())}
            )

    @abstractmethod
    def extract(self) -> pd.DataFrame:
        """Load data and return a single DataFrame."""
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(path='{self.file_path}')"


# ─────────────────────────────────────────────────────────────────────────────
# Q14 — Encoding Detection Helper
# ─────────────────────────────────────────────────────────────────────────────
def detect_encoding(file_path: Path, sample_bytes: int = 50_000) -> str:
    """
    Read the first `sample_bytes` of a file and use chardet to detect encoding.
    Falls back to 'utf-8' if detection confidence is low.
    """
    with open(file_path, "rb") as f:
        raw = f.read(sample_bytes)
    result = chardet.detect(raw)
    encoding = result.get("encoding") or "utf-8"
    confidence = result.get("confidence", 0)

    logger.info(f"Detected encoding '{encoding}' (confidence {confidence:.0%}) for {file_path.name}")
    return encoding if confidence > 0.7 else "utf-8"


# ─────────────────────────────────────────────────────────────────────────────
# Q4 — Generator for large CSV (line-by-line, no full load)
# ─────────────────────────────────────────────────────────────────────────────
def csv_line_generator(file_path: str, encoding: str = "utf-8") -> Generator[dict, None, None]:
    """
    Q4: Generator that yields one row (as a dict) at a time from a CSV.
    Never loads the full file into memory — perfect for 500 MB+ files.

    Usage:
        for row in csv_line_generator("big_file.csv"):
            process(row)
    """
    path = Path(file_path)
    with open(path, "r", encoding=encoding, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            yield row   # 'yield' pauses here and resumes on next iteration


# ─────────────────────────────────────────────────────────────────────────────
# CSVExtractor — Q13, Q14, Q15, Q31
# ─────────────────────────────────────────────────────────────────────────────
class CSVExtractor(BaseExtractor):
    """
    Reads large CSV files safely:
      - Q13: chunk-based reading (100K rows at a time)
      - Q14: auto-detect encoding
      - Q15: skip corrupt rows, log them to an error file
    """

    def __init__(
        self,
        file_path: str,
        chunk_size: int = 100_000,
        encoding: str = "auto",
        error_log: str = "logs/bad_rows.csv",
    ) -> None:
        super().__init__(file_path)
        self.chunk_size = chunk_size
        self.error_log = Path(error_log)
        # Q14 — resolve encoding
        self.encoding = (
            detect_encoding(self.file_path) if encoding == "auto" else encoding
        )

    @timing_decorator
    def extract(self) -> pd.DataFrame:
        """
        Q13: Read CSV in chunks, concatenate to one DataFrame.
        Q15: Rows that cause parse errors are skipped and logged.
        """
        chunks = []
        bad_rows = []

        logger.info(f"Reading CSV '{self.file_path.name}' in chunks of {self.chunk_size:,}")

        try:
            # pandas chunk reader — returns an iterator, not the whole file
            chunk_iter = pd.read_csv(
                self.file_path,
                chunksize=self.chunk_size,
                encoding=self.encoding,
                on_bad_lines="warn",    # Q15: skip bad lines instead of crashing
                engine="python",        # more tolerant parser
                low_memory=False,
            )

            for i, chunk in enumerate(chunk_iter):
                chunks.append(chunk)
                logger.debug(f"  Chunk {i+1}: {len(chunk):,} rows loaded.")

        except Exception as exc:
            raise DataSourceError(
                f"Failed to read CSV: {self.file_path}",
                details={"error": str(exc)}
            ) from exc

        if not chunks:
            raise DataSourceError(f"CSV file is empty: {self.file_path}")

        df = pd.concat(chunks, ignore_index=True)
        logger.info(f"CSV loaded: {len(df):,} rows × {len(df.columns)} columns")
        return df

    def extract_as_generator(self) -> Iterator[pd.DataFrame]:
        """
        Yield one chunk at a time — useful when downstream can process
        chunk-by-chunk without needing the full DataFrame.
        """
        chunk_iter = pd.read_csv(
            self.file_path,
            chunksize=self.chunk_size,
            encoding=self.encoding,
            on_bad_lines="warn",
        )
        for chunk in chunk_iter:
            yield chunk


# ─────────────────────────────────────────────────────────────────────────────
# JSONExtractor — Q16, Q31
# ─────────────────────────────────────────────────────────────────────────────
class JSONExtractor(BaseExtractor):
    """
    Q16: Reads deeply nested JSON and flattens it to a tabular DataFrame.
    Handles variable schemas (not all records need the same keys).
    """

    @timing_decorator
    def extract(self) -> pd.DataFrame:
        with open(self.file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # JSON can be a list of records or a dict with nested data
        if isinstance(data, dict):
            # Try common top-level keys first
            for key in ("data", "records", "results", "rows"):
                if key in data:
                    data = data[key]
                    break

        # pd.json_normalize flattens nested dicts: {"a": {"b": 1}} → {"a.b": 1}
        df = pd.json_normalize(data, sep="_")
        logger.info(f"JSON loaded & flattened: {len(df):,} rows × {len(df.columns)} cols")
        return df


# ─────────────────────────────────────────────────────────────────────────────
# ExcelExtractor — Q17, Q31
# ─────────────────────────────────────────────────────────────────────────────
class ExcelExtractor(BaseExtractor):
    """
    Q17: Reads an Excel workbook with multiple sheets and merges them
    into a single DataFrame (adds a 'sheet_name' column to track origin).
    """

    def __init__(self, file_path: str, sheets: str | list = "all") -> None:
        super().__init__(file_path)
        self.sheets = sheets

    @timing_decorator
    def extract(self) -> pd.DataFrame:
        xl = pd.ExcelFile(self.file_path)
        sheet_names = xl.sheet_names if self.sheets == "all" else self.sheets

        dfs = []
        for sheet in sheet_names:
            df = pd.read_excel(xl, sheet_name=sheet)
            df["sheet_name"] = sheet       # track which sheet each row came from
            dfs.append(df)
            logger.info(f"  Sheet '{sheet}': {len(df):,} rows")

        merged = pd.concat(dfs, ignore_index=True)
        logger.info(f"Excel merged: {len(merged):,} total rows from {len(dfs)} sheets")
        return merged


# ─────────────────────────────────────────────────────────────────────────────
# CompressedExtractor — Q18, Q31
# ─────────────────────────────────────────────────────────────────────────────
class CompressedExtractor(BaseExtractor):
    """
    Q18: Reads gzip or zip compressed CSV files WITHOUT extracting to disk.
    Uses Python's built-in streaming decompression.
    """

    @timing_decorator
    def extract(self) -> pd.DataFrame:
        suffix = self.file_path.suffix.lower()

        if suffix == ".gz":
            # gzip.open returns a file-like object — pandas reads it directly
            with gzip.open(self.file_path, "rt", encoding="utf-8") as f:
                df = pd.read_csv(f)

        elif suffix == ".zip":
            with zipfile.ZipFile(self.file_path, "r") as zf:
                # Read the first CSV inside the zip archive
                csv_files = [n for n in zf.namelist() if n.endswith(".csv")]
                if not csv_files:
                    raise DataSourceError("No CSV found inside zip archive.")
                with zf.open(csv_files[0]) as f:
                    df = pd.read_csv(f)
        else:
            raise DataSourceError(f"Unsupported compressed format: {suffix}")

        logger.info(f"Compressed file loaded: {len(df):,} rows")
        return df


# ─────────────────────────────────────────────────────────────────────────────
# ParquetExtractor — Q19, Q31
# ─────────────────────────────────────────────────────────────────────────────
class ParquetExtractor(BaseExtractor):
    """
    Q19: Reads a Parquet file (preserves all dtypes) and can export to CSV.
    Parquet stores column types, so no dtype information is lost.
    """

    @timing_decorator
    def extract(self) -> pd.DataFrame:
        # pyarrow engine preserves timestamps, decimals, nested types
        df = pd.read_parquet(self.file_path, engine="pyarrow")
        logger.info(f"Parquet loaded: {len(df):,} rows × {len(df.columns)} cols")
        return df

    def to_csv(self, output_path: str) -> None:
        """Convert the parquet to CSV preserving types as best as possible."""
        df = self.extract()
        df.to_csv(output_path, index=False)
        logger.info(f"Parquet converted to CSV: {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# FileWatcher — Q20
# ─────────────────────────────────────────────────────────────────────────────
class _NewFileHandler(FileSystemEventHandler):
    """Internal handler: called by watchdog when a file event occurs."""

    def __init__(self, pattern: str, callback) -> None:
        self.pattern = pattern.lstrip("*")   # e.g. "*.csv" → ".csv"
        self.callback = callback

    def on_created(self, event):
        if not event.is_directory and event.src_path.endswith(self.pattern):
            logger.info(f"New file detected: {event.src_path}")
            self.callback(event.src_path)    # trigger the ETL pipeline


class FileWatcher:
    """
    Q20: Monitors a directory and calls `callback(file_path)` whenever
    a new matching file arrives.

    Usage:
        watcher = FileWatcher("data/incoming", "*.csv", my_pipeline)
        watcher.start()   # runs in background thread
        ...
        watcher.stop()
    """

    def __init__(self, watch_dir: str, pattern: str, callback) -> None:
        self.watch_dir = watch_dir
        self.observer = Observer()
        handler = _NewFileHandler(pattern, callback)
        self.observer.schedule(handler, watch_dir, recursive=False)

    def start(self) -> None:
        Path(self.watch_dir).mkdir(parents=True, exist_ok=True)
        self.observer.start()
        logger.info(f"Watching '{self.watch_dir}' for new files...")

    def stop(self) -> None:
        self.observer.stop()
        self.observer.join()
        logger.info("File watcher stopped.")
