"""
test_pyflow.py — Q38: 15 unit tests, targeting >80% coverage
Run with: pytest tests/ -v --cov=pyflow --cov-report=term-missing
"""
import pytest
import pandas as pd
import numpy as np
import tempfile, json, yaml
from pathlib import Path

from pyflow.exceptions import (
    PyFlowError, DataSourceError, ValidationError,
    TransformationError, LoadError, ConfigurationError,
)
from pyflow.utils import load_config, timing_decorator
from pyflow.validators import validate_email, validate_phone, extract_email_domains
from pyflow.transformers import (
    optimise_dtypes, handle_missing_values, remove_outliers_iqr,
    deduplicate, engineer_datetime_features, RollingBuffer,
    TripRecord, benchmark_list_vs_set, filter_rush_hour_trips,
)
from pyflow.loaders import FileExporter


# ── Fixtures ──────────────────────────────────────────────────────────────────
@pytest.fixture
def taxi_df():
    return pd.DataFrame({
        "tpep_pickup_datetime": [
            "2024-01-15 08:30:00", "2024-01-15 17:45:00",
            "2024-01-16 02:00:00", "2024-01-15 08:30:00", "2024-01-15 12:00:00",
        ],
        "PULocationID":  [1, 2, 3, 1, 4],
        "DOLocationID":  [5, 6, 7, 5, 8],
        "fare_amount":   [15.5, 25.0, 200.0, 15.5, 30.0],
        "trip_distance": [2.1, 5.3, 0.5, 2.1, 8.0],
    })

@pytest.fixture
def missing_df():
    return pd.DataFrame({
        "numeric_normal": [1.0, 2.0, None, 4.0, 5.0],
        "numeric_skewed": [1.0, 1.0, 1.0, None, 100.0],
        "category_col":   ["A", "B", None, "A", "A"],
    })


# ── Test 1 & 2: Exception hierarchy ──────────────────────────────────────────
def test_exception_hierarchy():
    for exc_cls in [DataSourceError, ValidationError, TransformationError, LoadError, ConfigurationError]:
        assert issubclass(exc_cls, PyFlowError)

def test_exception_details():
    exc = DataSourceError("missing", details={"path": "/tmp/x.csv"})
    assert exc.details["path"] == "/tmp/x.csv"
    assert "DataSourceError" in str(exc)


# ── Test 3 & 4: Config loader ─────────────────────────────────────────────────
def test_load_yaml_config(tmp_path):
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.dump({"db": {"host": "localhost"}}))
    assert load_config(str(p))["db"]["host"] == "localhost"

def test_load_config_missing_file():
    with pytest.raises(ConfigurationError):
        load_config("/no/such/file.yaml")


# ── Test 5: Timing decorator ──────────────────────────────────────────────────
def test_timing_decorator():
    @timing_decorator
    def add(a, b): return a + b
    assert add(2, 3) == 5

def test_timing_decorator_exception():
    @timing_decorator
    def fail(): raise ValueError("boom")
    with pytest.raises(ValueError):
        fail()


# ── Test 6 & 7: Validators ────────────────────────────────────────────────────
@pytest.mark.parametrize("email,ok", [
    ("u@ex.com", True), ("bad@", False), ("", False), ("a@b.co.uk", True),
])
def test_validate_email(email, ok):
    assert validate_email(email) == ok

def test_extract_email_domains():
    result = extract_email_domains(["a@gmail.com", "b@gmail.com", "c@yahoo.com"])
    assert result["gmail.com"] == 2 and result["yahoo.com"] == 1


# ── Test 8: Missing value handling ────────────────────────────────────────────
def test_handle_missing_values(missing_df):
    result = handle_missing_values(missing_df)
    assert result.isna().sum().sum() == 0
    assert result["category_col"].iloc[2] == "A"


# ── Test 9: IQR outlier removal ───────────────────────────────────────────────
def test_remove_outliers_iqr(taxi_df):
    result = remove_outliers_iqr(taxi_df, column="fare_amount")
    assert 200.0 not in result["fare_amount"].values


# ── Test 10: Deduplication ────────────────────────────────────────────────────
def test_deduplicate(taxi_df):
    result = deduplicate(taxi_df)
    assert len(result) == 4   # row 0 and row 3 are duplicates


# ── Test 11: DateTime features ────────────────────────────────────────────────
def test_engineer_datetime_features(taxi_df):
    result = engineer_datetime_features(taxi_df)
    assert "hour" in result.columns and "is_weekend" in result.columns
    assert result["is_rush_hour"].iloc[0] == True   # 08:30 Monday


# ── Test 12: TripRecord hashing ───────────────────────────────────────────────
def test_triprecord_deduplication():
    t1 = TripRecord("2024-01-01 08:00", 1, 5, 15.0)
    t2 = TripRecord("2024-01-01 08:00", 1, 5, 18.0)  # same key
    t3 = TripRecord("2024-01-01 09:00", 1, 5, 15.0)  # different
    assert len({t1, t2, t3}) == 2


# ── Test 13: Rolling buffer ───────────────────────────────────────────────────
def test_rolling_buffer():
    buf = RollingBuffer(maxlen=3)
    for i in range(10):
        buf.add({"id": i})
    assert len(buf) == 3
    assert buf.get_all()[-1]["id"] == 9


# ── Test 14: Memory optimisation ─────────────────────────────────────────────
def test_optimise_dtypes():
    df = pd.DataFrame({"int_col": [1,2,3]*1000, "cat_col": ["A","B","A"]*1000})
    before = df.memory_usage(deep=True).sum()
    result = optimise_dtypes(df)
    assert result.memory_usage(deep=True).sum() <= before


# ── Test 15: File exporter ────────────────────────────────────────────────────
def test_file_exporter(taxi_df, tmp_path):
    exporter = FileExporter(output_dir=str(tmp_path))
    path = exporter.to_parquet(taxi_df, "test")
    loaded = pd.read_parquet(path)
    assert list(loaded.columns) == list(taxi_df.columns)
