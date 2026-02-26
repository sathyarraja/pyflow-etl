"""
transformers.py — Q8-Q12, Q21-Q29, Q32
-----------------------------------------
Part B (Data Structures) + Part D (Pandas Deep Dive) + Part E (Transform Module)

Key operations:
  Q8:  Counter  → top 10 pickup locations
  Q9:  defaultdict → avg fare by hour
  Q10: deque → rolling buffer
  Q11: list vs set benchmark
  Q12: TripRecord custom class
  Q21: Memory-optimised load (dtypes + categories)
  Q22: Smart missing-value handling
  Q23: IQR outlier removal
  Q24: Business-key deduplication
  Q25: Multi-DataFrame merge
  Q26: Multi-column groupby + custom aggregations
  Q27: DateTime parsing & feature engineering
  Q28: Rolling window functions
  Q29: Complex .query() filtering
"""

import time
import logging
import pandas as pd
import numpy as np
from collections import Counter, defaultdict, deque
from typing import Optional
from dataclasses import dataclass

from pyflow.exceptions import TransformationError
from pyflow.utils import timing_decorator, setup_logger

logger = setup_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Q8 — Counter: Top 10 Pickup Locations
# ─────────────────────────────────────────────────────────────────────────────
def top_pickup_locations(df: pd.DataFrame, column: str = "PULocationID", n: int = 10) -> list:
    """
    Q8: Use collections.Counter to find the N most common pickup locations.

    Counter is a dict subclass optimised for counting — much cleaner than
    manually grouping and sorting.
    """
    if column not in df.columns:
        logger.warning(f"Column '{column}' not found. Skipping top pickup locations.")
        return []

    counter = Counter(df[column].dropna().astype(str).tolist())
    top_n = counter.most_common(n)   # returns [(location, count), ...]
    logger.info(f"Top {n} pickup locations: {top_n}")
    return top_n


# ─────────────────────────────────────────────────────────────────────────────
# Q9 — defaultdict: Average Fare by Hour
# ─────────────────────────────────────────────────────────────────────────────
def avg_fare_by_hour(df: pd.DataFrame) -> dict:
    """
    Q9: Group trips by hour of day using defaultdict(list),
    then compute average fare for each hour (0–23).

    defaultdict(list) auto-creates an empty list for new keys,
    so no need for: if key not in d: d[key] = []
    """
    hour_fares: dict = defaultdict(list)

    # Assume pickup_datetime and fare_amount columns exist
    for _, row in df[["tpep_pickup_datetime", "fare_amount"]].dropna().iterrows():
        try:
            hour = pd.to_datetime(row["tpep_pickup_datetime"]).hour
            hour_fares[hour].append(float(row["fare_amount"]))
        except (ValueError, TypeError):
            continue

    # Compute averages
    avg_by_hour = {
        hour: round(sum(fares) / len(fares), 2)
        for hour, fares in sorted(hour_fares.items())
    }
    logger.info(f"Average fare computed for {len(avg_by_hour)} hours.")
    return avg_by_hour


# ─────────────────────────────────────────────────────────────────────────────
# Q10 — deque: Rolling Data Buffer
# ─────────────────────────────────────────────────────────────────────────────
class RollingBuffer:
    """
    Q10: Fixed-size rolling buffer backed by collections.deque.

    When the buffer is full and a new record arrives, the oldest record
    is automatically dropped (maxlen does this for us).
    """

    def __init__(self, maxlen: int = 1000) -> None:
        self._buffer: deque = deque(maxlen=maxlen)   # maxlen enforces fixed size

    def add(self, record: dict) -> None:
        self._buffer.append(record)

    def get_all(self) -> list:
        return list(self._buffer)

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.get_all())

    def __len__(self) -> int:
        return len(self._buffer)

    def __repr__(self) -> str:
        return f"RollingBuffer(size={len(self)}, maxlen={self._buffer.maxlen})"


# ─────────────────────────────────────────────────────────────────────────────
# Q11 — List vs Set Benchmark for Membership Checking
# ─────────────────────────────────────────────────────────────────────────────
def benchmark_list_vs_set(size: int = 1_000_000) -> dict:
    """
    Q11: Compare how long list vs set takes for 'x in collection' checks.

    Why sets win: lists use O(n) linear scan; sets use O(1) hash lookup.
    """
    data = list(range(size))
    data_set = set(data)
    queries = [size // 2, size - 1, size + 1]   # mix of hits and misses

    # ── List benchmark ────────────────────────────────────────────────────────
    start = time.perf_counter()
    for q in queries * 100:
        _ = q in data
    list_time = time.perf_counter() - start

    # ── Set benchmark ─────────────────────────────────────────────────────────
    start = time.perf_counter()
    for q in queries * 100:
        _ = q in data_set
    set_time = time.perf_counter() - start

    result = {
        "list_seconds": round(list_time, 4),
        "set_seconds": round(set_time, 6),
        "speedup_factor": round(list_time / set_time, 1),
    }
    logger.info(f"Benchmark — List: {list_time:.4f}s | Set: {set_time:.6f}s | "
                f"Set is {result['speedup_factor']}x faster")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Q12 — Custom TripRecord Class
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class TripRecord:
    """
    Q12: Custom class for taxi trip deduplication.

    __eq__  → two trips are equal if they share the same business key
    __hash__ → allows TripRecord to be stored in a set (enables deduplication)
    __repr__ → readable string representation for logging/debugging
    """
    pickup_datetime: str
    pickup_location: int
    dropoff_location: int
    fare_amount: float

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TripRecord):
            return NotImplemented
        # Business key: same start time + same origin + same destination
        return (
            self.pickup_datetime == other.pickup_datetime
            and self.pickup_location == other.pickup_location
            and self.dropoff_location == other.dropoff_location
        )

    def __hash__(self) -> int:
        # Must hash the same fields used in __eq__
        return hash((self.pickup_datetime, self.pickup_location, self.dropoff_location))

    def __repr__(self) -> str:
        return (
            f"TripRecord(at={self.pickup_datetime}, "
            f"from={self.pickup_location}, to={self.dropoff_location}, "
            f"fare=${self.fare_amount:.2f})"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Q21 — Memory-Optimised DataFrame Load
# ─────────────────────────────────────────────────────────────────────────────
def optimise_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Q21: Reduce memory footprint by:
      - Downcasting int64 → int32/int16 where values fit
      - Downcasting float64 → float32
      - Converting low-cardinality string columns to 'category'

    A 3M-row CSV can drop from ~1.5 GB to ~300 MB with these changes.
    """
    original_mb = df.memory_usage(deep=True).sum() / 1_048_576

    for col in df.select_dtypes(include=["int64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="integer")

    for col in df.select_dtypes(include=["float64"]).columns:
        df[col] = pd.to_numeric(df[col], downcast="float")

    for col in df.select_dtypes(include=["object"]).columns:
        n_unique = df[col].nunique()
        if n_unique / len(df) < 0.05:        # < 5% unique → category is efficient
            df[col] = df[col].astype("category")

    optimised_mb = df.memory_usage(deep=True).sum() / 1_048_576
    logger.info(
        f"Memory optimised: {original_mb:.1f} MB → {optimised_mb:.1f} MB "
        f"({(1 - optimised_mb/original_mb)*100:.0f}% reduction)"
    )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Q22 — Intelligent Missing Value Handling
# ─────────────────────────────────────────────────────────────────────────────
def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Q22: Fill missing values using different strategies per column type:
      - Numeric (normal distribution)   → mean
      - Numeric (skewed distribution)   → median
      - Categorical / object            → mode (most frequent value)
      - Datetime columns                → forward-fill (carries last known value)
    """
    df = df.copy()

    for col in df.columns:
        missing = df[col].isna().sum()
        if missing == 0:
            continue

        if pd.api.types.is_datetime64_any_dtype(df[col]):
            # Time series: forward-fill, then back-fill for leading NaTs
            df[col] = df[col].ffill().bfill()
            strategy = "forward-fill"

        elif pd.api.types.is_numeric_dtype(df[col]):
            series = df[col].dropna()
            skewness = series.skew()
            if abs(skewness) > 1:       # skewed → median is more robust
                df[col] = df[col].fillna(series.median())
                strategy = f"median ({series.median():.2f})"
            else:
                df[col] = df[col].fillna(series.mean())
                strategy = f"mean ({series.mean():.2f})"

        else:
            mode_val = df[col].mode()
            fill_val = mode_val[0] if not mode_val.empty else "Unknown"
            df[col] = df[col].fillna(fill_val)
            strategy = f"mode ('{fill_val}')"

        logger.debug(f"  '{col}': filled {missing} NaNs using {strategy}")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# Q23 — IQR Outlier Detection & Removal
# ─────────────────────────────────────────────────────────────────────────────
def remove_outliers_iqr(
    df: pd.DataFrame,
    column: str = "fare_amount",
    multiplier: float = 1.5,
) -> pd.DataFrame:
    """
    Q23: Remove outliers using the IQR (Interquartile Range) method.

    IQR = Q3 - Q1
    Lower fence = Q1 - 1.5 × IQR
    Upper fence = Q3 + 1.5 × IQR
    Rows outside the fence are considered outliers and dropped.
    """
    if column not in df.columns:
        logger.warning(f"Column '{column}' not found. Skipping outlier removal.")
        return df

    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - multiplier * IQR
    upper = Q3 + multiplier * IQR

    before = len(df)
    df = df[(df[column] >= lower) & (df[column] <= upper)]
    removed = before - len(df)

    logger.info(
        f"Outlier removal on '{column}': "
        f"bounds=[{lower:.2f}, {upper:.2f}], removed {removed:,} rows"
    )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Q24 — Deduplication on Business Keys
# ─────────────────────────────────────────────────────────────────────────────
def deduplicate(
    df: pd.DataFrame,
    keys: list[str] | None = None,
) -> pd.DataFrame:
    """
    Q24: Remove duplicate rows based on business-key columns.
    Keeps the first occurrence and drops subsequent duplicates.
    """
    if keys is None:
        keys = ["tpep_pickup_datetime", "PULocationID", "DOLocationID"]

    existing_keys = [k for k in keys if k in df.columns]
    if not existing_keys:
        logger.warning("No business key columns found. Skipping deduplication.")
        return df

    before = len(df)
    df = df.drop_duplicates(subset=existing_keys, keep="first")
    removed = before - len(df)
    logger.info(f"Deduplication: removed {removed:,} duplicates using keys {existing_keys}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Q25 — Multi-DataFrame Merge with Quality Check
# ─────────────────────────────────────────────────────────────────────────────
def merge_dataframes(
    trips: pd.DataFrame,
    weather: pd.DataFrame,
    holidays: pd.DataFrame,
) -> pd.DataFrame:
    """
    Q25: Merge three DataFrames with different join types, then log merge quality.

    trips    ← inner join → weather    (only rows with matching weather)
    result   ← left join  → holidays   (keep all trip rows, NaN if no holiday)
    """
    original_rows = len(trips)

    # Step 1: inner join trips ↔ weather (both must have a matching date)
    merged = pd.merge(trips, weather, on="date", how="inner", suffixes=("", "_weather"))

    inner_rows = len(merged)
    logger.info(
        f"Inner join (trips × weather): {original_rows:,} → {inner_rows:,} rows "
        f"({(1 - inner_rows/original_rows)*100:.1f}% lost)"
    )

    # Step 2: left join with holidays (NaN means it's not a holiday)
    merged = pd.merge(merged, holidays, on="date", how="left")
    merged["is_holiday"] = merged["holiday_name"].notna()

    logger.info(f"Left join (× holidays): {len(merged):,} rows. "
                f"{merged['is_holiday'].sum():,} holiday trips.")
    return merged


# ─────────────────────────────────────────────────────────────────────────────
# Q26 — Multi-Column GroupBy with Custom Aggregations
# ─────────────────────────────────────────────────────────────────────────────
def group_and_aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """
    Q26: Group by date + hour + borough and compute custom aggregations.
    """
    required = {"date", "hour", "borough", "fare_amount", "trip_distance"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        logger.warning(f"Missing columns for groupby: {missing_cols}")
        return df

    result = (
        df.groupby(["date", "hour", "borough"])
        .agg(
            trip_count=("fare_amount", "count"),
            avg_fare=("fare_amount", "mean"),
            median_fare=("fare_amount", "median"),
            total_revenue=("fare_amount", "sum"),
            avg_distance=("trip_distance", "mean"),
            # Custom: revenue per mile
            revenue_per_mile=("fare_amount", lambda x: x.sum() / df.loc[x.index, "trip_distance"].sum())
        )
        .reset_index()
        .round(2)
    )
    logger.info(f"GroupBy result: {len(result):,} groups")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Q27 — DateTime Parsing & Feature Engineering
# ─────────────────────────────────────────────────────────────────────────────
def engineer_datetime_features(
    df: pd.DataFrame,
    datetime_col: str = "tpep_pickup_datetime",
) -> pd.DataFrame:
    """
    Q27: Parse multiple datetime formats and extract useful features:
      hour, day_of_week, is_weekend, is_rush_hour, month, quarter
    """
    if datetime_col not in df.columns:
        logger.warning(f"DateTime column '{datetime_col}' not found.")
        return df

    df = df.copy()
    # infer_datetime_format=True speeds up parsing by detecting format automatically
    df[datetime_col] = pd.to_datetime(df[datetime_col], errors="coerce")

    dt = df[datetime_col].dt
    df["hour"]         = dt.hour
    df["day_of_week"]  = dt.day_name()          # "Monday", "Tuesday", …
    df["is_weekend"]   = dt.dayofweek >= 5       # 5=Saturday, 6=Sunday
    df["month"]        = dt.month
    df["quarter"]      = dt.quarter
    df["date"]         = dt.date                 # date part only (for joins)

    # Rush hours: 7–9 AM or 4–7 PM on weekdays
    df["is_rush_hour"] = (
        ~df["is_weekend"] & (
            df["hour"].between(7, 9) | df["hour"].between(16, 19)
        )
    )

    logger.info(f"DateTime features engineered from '{datetime_col}'.")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Q28 — Rolling Window: 7-Day Average Trip Count by Location
# ─────────────────────────────────────────────────────────────────────────────
def rolling_trip_count(
    df: pd.DataFrame,
    location_col: str = "PULocationID",
    date_col: str = "date",
    window: int = 7,
) -> pd.DataFrame:
    """
    Q28: Compute a 7-day rolling average of trip count per pickup location.
    """
    if not {location_col, date_col}.issubset(df.columns):
        logger.warning("Required columns for rolling window not found.")
        return df

    daily = (
        df.groupby([date_col, location_col])
        .size()
        .reset_index(name="trip_count")
    )

    # Sort by date within each location group before rolling
    daily = daily.sort_values([location_col, date_col])

    daily["rolling_7d_avg"] = (
        daily.groupby(location_col)["trip_count"]
        .transform(lambda x: x.rolling(window=window, min_periods=1).mean())
        .round(2)
    )

    logger.info(f"{window}-day rolling average computed for {daily[location_col].nunique()} locations.")
    return daily


# ─────────────────────────────────────────────────────────────────────────────
# Q29 — Complex Filtering with .query()
# ─────────────────────────────────────────────────────────────────────────────
def filter_rush_hour_trips(df: pd.DataFrame, min_fare: float = 20.0) -> pd.DataFrame:
    """
    Q29: Use .query() to filter trips during rush hours on weekdays with fare > $20.

    .query() syntax is SQL-like and more readable than chained boolean masks.
    """
    if not {"hour", "is_weekend", "fare_amount"}.issubset(df.columns):
        logger.warning("Missing columns for rush hour filter. Run engineer_datetime_features first.")
        return df

    filtered = df.query(
        "(hour >= 7 and hour <= 9 or hour >= 16 and hour <= 19)"
        " and is_weekend == False"
        " and fare_amount > @min_fare"   # @ lets you reference a Python variable
    )

    logger.info(
        f"Rush hour filter: {len(filtered):,} / {len(df):,} rows kept "
        f"(fare > ${min_fare})"
    )
    return filtered
