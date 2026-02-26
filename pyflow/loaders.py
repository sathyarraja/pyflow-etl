"""
loaders.py — Q30, Q33, Q34
----------------------------
Q30: Export to CSV / JSON / Parquet / Excel with compression
Q33: PostgreSQL / MySQL batch insert (1000 rows/batch)
"""

import logging
import pandas as pd
from pathlib import Path
try:
    from sqlalchemy import create_engine, text
    SQLALCHEMY_AVAILABLE = True
except ImportError:
    SQLALCHEMY_AVAILABLE = False
from typing import Optional

from pyflow.exceptions import LoadError
from pyflow.utils import timing_decorator, database_connection, retry_with_backoff, setup_logger

logger = setup_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Q30 — Multi-Format Exporter
# ─────────────────────────────────────────────────────────────────────────────
class FileExporter:
    """
    Q30: Export a DataFrame to multiple file formats with compression.
    """

    def __init__(self, output_dir: str = "data/output") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @timing_decorator
    def to_csv(self, df: pd.DataFrame, filename: str, compression: str = "gzip") -> str:
        """Export to CSV. compression='gzip' → adds .gz extension automatically."""
        ext = ".csv.gz" if compression == "gzip" else ".csv"
        path = self.output_dir / (filename + ext)
        df.to_csv(path, index=False, compression=compression)
        logger.info(f"Saved CSV: {path} ({path.stat().st_size / 1024:.1f} KB)")
        return str(path)

    @timing_decorator
    def to_json(self, df: pd.DataFrame, filename: str) -> str:
        """Export to JSON (records orientation — one object per row)."""
        path = self.output_dir / f"{filename}.json"
        df.to_json(path, orient="records", indent=2, date_format="iso")
        logger.info(f"Saved JSON: {path}")
        return str(path)

    @timing_decorator
    def to_parquet(self, df: pd.DataFrame, filename: str, compression: str = "snappy") -> str:
        """Export to Parquet. Snappy is fast; gzip gives smaller files."""
        path = self.output_dir / f"{filename}.parquet"
        df.to_parquet(path, index=False, compression=compression, engine="pyarrow")
        logger.info(f"Saved Parquet: {path}")
        return str(path)

    @timing_decorator
    def to_excel(self, df: pd.DataFrame, filename: str) -> str:
        """Export to Excel. Uses openpyxl engine (required for .xlsx)."""
        path = self.output_dir / f"{filename}.xlsx"
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="Data")
        logger.info(f"Saved Excel: {path}")
        return str(path)

    def export_all(self, df: pd.DataFrame, base_name: str) -> dict:
        """Convenience: export to all formats at once."""
        return {
            "csv":     self.to_csv(df, base_name),
            "json":    self.to_json(df, base_name),
            "parquet": self.to_parquet(df, base_name),
            "excel":   self.to_excel(df, base_name),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Q33 — Database Loader with Batch Inserts
# ─────────────────────────────────────────────────────────────────────────────
class DatabaseLoader:
    """
    Q33: Load DataFrame to PostgreSQL or MySQL using batch inserts.
    Processes `batch_size` rows at a time to avoid memory spikes.

    Q37: Uses @retry_with_backoff on the connection step.
    """

    def __init__(self, config: dict) -> None:
        db = config["database"]
        db_type = db.get("type", "postgresql")

        # Build the connection string based on DB type
        if db_type == "postgresql":
            driver = "psycopg2"
        else:
            driver = "pymysql"

        self.connection_string = (
            f"{db_type}+{driver}://{db['user']}:{db['password']}"
            f"@{db['host']}:{db['port']}/{db['name']}"
        )
        self.batch_size = db.get("batch_size", 1000)

    @retry_with_backoff(max_retries=3, base_delay=2.0)
    def _get_engine(self):
        """Create engine — wrapped with retry in case DB is temporarily unavailable."""
        return create_engine(self.connection_string, pool_pre_ping=True)

    @timing_decorator
    def load(self, df: pd.DataFrame, table_name: str, if_exists: str = "append") -> int:
        """
        Insert DataFrame into a DB table in batches of self.batch_size rows.

        Args:
            df:         DataFrame to load.
            table_name: Target table (created if it doesn't exist).
            if_exists:  'append' | 'replace' | 'fail'

        Returns:
            Total rows inserted.
        """
        engine = self._get_engine()
        total = 0

        try:
            # Split DataFrame into batches
            for start in range(0, len(df), self.batch_size):
                batch = df.iloc[start : start + self.batch_size]

                # to_sql with method='multi' sends all rows in one statement (faster)
                batch.to_sql(
                    table_name,
                    con=engine,
                    if_exists=if_exists if start == 0 else "append",
                    index=False,
                    method="multi",      # single INSERT with multiple VALUES rows
                )
                total += len(batch)
                logger.debug(f"  Inserted batch {start}–{start+len(batch)} ({total:,} total)")

            logger.info(f"Loaded {total:,} rows into '{table_name}'")
            return total

        except Exception as exc:
            raise LoadError(
                f"Failed to load data into '{table_name}'",
                details={"error": str(exc)}
            ) from exc
        finally:
            engine.dispose()
