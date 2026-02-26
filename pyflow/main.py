"""
main.py — Q35, Q41 (Bonus CLI)
--------------------------------
The orchestrator that ties every module together.
Supports CLI flags: --config and --mode (full / incremental)

Usage:
    python main.py --config config/config.yaml --mode full
"""

import sys
import argparse
import logging
from pathlib import Path

from pyflow.utils import load_config, setup_logger
from pyflow.exceptions import PyFlowError
from pyflow.extractors import CSVExtractor, JSONExtractor, ParquetExtractor, ExcelExtractor, FileWatcher
from pyflow.transformers import (
    optimise_dtypes, handle_missing_values, remove_outliers_iqr,
    deduplicate, engineer_datetime_features, filter_rush_hour_trips
)
from pyflow.validators import validate_dataframe
from pyflow.loaders import FileExporter, DatabaseLoader


def run_pipeline(config: dict, mode: str = "full") -> None:
    """
    Execute the full ETL pipeline:
      Extract → Transform → Validate → Load
    """
    log_cfg = config.get("logging", {})
    logger = setup_logger(
        name="pyflow.main",
        log_file=log_cfg.get("log_file", "logs/pyflow.log"),
        level=log_cfg.get("level", "INFO"),
        max_bytes=log_cfg.get("max_bytes", 10_485_760),
        backup_count=log_cfg.get("backup_count", 5),
    )

    logger.info(f"{'='*60}")
    logger.info(f"  PyFlow ETL Pipeline — mode={mode.upper()}")
    logger.info(f"{'='*60}")

    sources = config.get("sources", {})
    transformations = config.get("transformations", [])

    # ── EXTRACT ───────────────────────────────────────────────────────────────
    logger.info("STEP 1: EXTRACT")
    df = None

    for source_name, source_cfg in sources.items():
        src_type = source_cfg.get("type")
        src_path = source_cfg.get("path")

        if not Path(src_path).exists():
            logger.warning(f"  [{source_name}] File not found: {src_path}. Skipping.")
            continue

        try:
            logger.info(f"  Extracting [{source_name}] ({src_type.upper()})...")

            if src_type == "csv":
                extractor = CSVExtractor(
                    src_path,
                    chunk_size=source_cfg.get("chunk_size", 100_000),
                    encoding=source_cfg.get("encoding", "auto"),
                )
            elif src_type == "json":
                extractor = JSONExtractor(src_path)
            elif src_type == "parquet":
                extractor = ParquetExtractor(src_path)
            elif src_type == "excel":
                extractor = ExcelExtractor(src_path, sheets=source_cfg.get("sheets", "all"))
            else:
                logger.warning(f"  Unknown source type: {src_type}")
                continue

            df = extractor.extract()
            break   # use first successfully extracted source

        except PyFlowError as exc:
            logger.error(f"  Extract failed for [{source_name}]: {exc}")

    if df is None or df.empty:
        logger.error("No data extracted. Aborting pipeline.")
        sys.exit(1)

    logger.info(f"  Extracted: {len(df):,} rows × {len(df.columns)} columns")

    # ── TRANSFORM ─────────────────────────────────────────────────────────────
    logger.info("STEP 2: TRANSFORM")

    if "optimise_memory" in transformations:
        df = optimise_dtypes(df)

    if "parse_datetime" in transformations:
        dt_col = next((c for c in df.columns if "datetime" in c.lower() or "time" in c.lower()), None)
        if dt_col:
            df = engineer_datetime_features(df, datetime_col=dt_col)

    if "handle_missing_values" in transformations:
        df = handle_missing_values(df)

    if "remove_outliers" in transformations:
        fare_col = next((c for c in df.columns if "fare" in c.lower()), None)
        if fare_col:
            df = remove_outliers_iqr(df, column=fare_col)

    if "drop_duplicates" in transformations:
        df = deduplicate(df)

    logger.info(f"  After transforms: {len(df):,} rows")

    # ── VALIDATE ──────────────────────────────────────────────────────────────
    logger.info("STEP 3: VALIDATE")
    # Define validation rules based on available columns
    rules = {}
    if "email" in df.columns:
        rules["email"] = "email"
    if any("phone" in c.lower() for c in df.columns):
        rules[next(c for c in df.columns if "phone" in c.lower())] = "phone"

    if rules and "validate_data" in transformations:
        invalid = validate_dataframe(df, rules)
        if not invalid.empty:
            logger.warning(f"  {len(invalid):,} invalid rows found (not loaded).")
            df = df.drop(invalid.index)

    # ── LOAD ──────────────────────────────────────────────────────────────────
    logger.info("STEP 4: LOAD")
    output_cfg = config.get("output", {})
    exporter = FileExporter()

    if output_cfg.get("csv"):
        exporter.to_csv(df, "pyflow_output")

    if output_cfg.get("parquet"):
        exporter.to_parquet(df, "pyflow_output")

    if output_cfg.get("json"):
        exporter.to_json(df, "pyflow_output")

    if output_cfg.get("excel"):
        exporter.to_excel(df, "pyflow_output")

    logger.info(f"{'='*60}")
    logger.info("  Pipeline complete!")
    logger.info(f"{'='*60}")


def main() -> None:
    # Q41 — CLI argument parsing
    parser = argparse.ArgumentParser(
        description="PyFlow ETL — Production-Grade Data Pipeline"
    )
    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Path to YAML/JSON config file (default: config/config.yaml)"
    )
    parser.add_argument(
        "--mode",
        choices=["full", "incremental"],
        default="full",
        help="Pipeline mode: 'full' reloads everything; 'incremental' processes only new data"
    )
    args = parser.parse_args()

    # Load config and run
    try:
        config = load_config(args.config)
        run_pipeline(config, mode=args.mode)
    except PyFlowError as exc:
        logging.critical(f"Pipeline failed: {exc}")
        sys.exit(1)
    except KeyboardInterrupt:
        logging.info("Pipeline interrupted by user.")
        sys.exit(0)


if __name__ == "__main__":
    main()
