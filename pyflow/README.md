# PyFlow — Production-Grade ETL Framework

A complete Python ETL (Extract, Transform, Load) framework built for the Data Engineering course assignment.

---

## Project Structure
```
pyflow/
├── pyflow/
│   ├── __init__.py        # Package exports
│   ├── extractors.py      # CSV, JSON, Excel, Parquet, Compressed, FileWatcher
│   ├── transformers.py    # Pandas operations, data structures
│   ├── loaders.py         # File export + DB batch insert
│   ├── validators.py      # Email, phone, date validation
│   └── utils.py           # Config parser, decorators, logging, retry
├── tests/
│   └── test_pyflow.py     # 15 unit tests (>80% coverage)
├── config/
│   └── config.yaml        # Full pipeline configuration
├── main.py                # CLI orchestrator
├── requirements.txt
└── README.md
```

---

## Setup

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the pipeline
python main.py --config config/config.yaml --mode full

# 4. Run tests
pytest tests/ -v --cov=pyflow --cov-report=term-missing
```

---

## Assignment Coverage

| Q#   | Topic                          | File                  |
|------|--------------------------------|-----------------------|
| Q1   | YAML/JSON config parser        | utils.py              |
| Q2   | Custom exception hierarchy     | exceptions.py         |
| Q3   | @timing_decorator              | utils.py              |
| Q4   | Generator for 500MB CSV        | extractors.py         |
| Q5   | Email domain comprehensions    | validators.py         |
| Q6   | DB context manager             | utils.py              |
| Q7   | Type hints (mypy)              | All files             |
| Q8   | Counter – top pickups          | transformers.py       |
| Q9   | defaultdict – fare by hour     | transformers.py       |
| Q10  | deque rolling buffer           | transformers.py       |
| Q11  | list vs set benchmark          | transformers.py       |
| Q12  | TripRecord __eq__/__hash__     | transformers.py       |
| Q13  | Chunked CSV read               | extractors.py         |
| Q14  | Auto-detect encoding           | extractors.py         |
| Q15  | Skip bad rows + log            | extractors.py         |
| Q16  | Flatten nested JSON            | extractors.py         |
| Q17  | Multi-sheet Excel merge        | extractors.py         |
| Q18  | gzip/zip without disk extract  | extractors.py         |
| Q19  | Parquet → CSV type-safe        | extractors.py         |
| Q20  | File watcher (watchdog)        | extractors.py         |
| Q21  | Memory dtype optimisation      | transformers.py       |
| Q22  | Smart missing value fill       | transformers.py       |
| Q23  | IQR outlier removal            | transformers.py       |
| Q24  | Business-key deduplication     | transformers.py       |
| Q25  | Multi-DF merge + quality check | transformers.py       |
| Q26  | GroupBy + custom aggregations  | transformers.py       |
| Q27  | DateTime parsing + features    | transformers.py       |
| Q28  | Rolling 7-day window           | transformers.py       |
| Q29  | .query() complex filter        | transformers.py       |
| Q30  | Export CSV/JSON/Parquet/Excel  | loaders.py            |
| Q31  | Extractor class hierarchy      | extractors.py         |
| Q32  | Transformer module             | transformers.py       |
| Q33  | DB batch insert (1000/batch)   | loaders.py            |
| Q34  | YAML config control            | config/config.yaml    |
| Q35  | main.py orchestrator           | main.py               |
| Q36  | Rotating file logger           | utils.py              |
| Q37  | Retry + exponential backoff    | utils.py              |
| Q38  | 15 pytest unit tests           | tests/test_pyflow.py  |
| Q40  | Data validation pre-load       | validators.py         |
| Q41  | CLI --config --mode            | main.py               |

---

## How to Use

```python
from pyflow import CSVExtractor, handle_missing_values, FileExporter

# Extract
df = CSVExtractor("data/yellow_tripdata.csv", chunk_size=100_000).extract()

# Transform
df = handle_missing_values(df)

# Load
FileExporter().export_all(df, "result")
```
