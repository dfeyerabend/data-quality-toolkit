# 📊 Data Quality Toolkit

Get a quick overview of how clean a table is, column by column:   
Missing values, outliers, unique values and, for messy CSV files - values of the wrong type.  
The results come as one table per column type: ID, numeric, text, date and other.  
The same check runs on pandas for small CSV files and on DuckDB for large Parquet files, and both return the same structure.

# **▶ [Try the live demo](https://data-quality-toolkit-production.up.railway.app)**:
#### Pick an example dataset and an engine in your browser, no installation needed.

## 🔍 What it does

- `inspect_data(data, engine=..., columns=None, custom_numeric_ranges=None)` returns `tables` and `report`.
  - `tables`: one DataFrame per column type, each with the metrics that fit it (one row per column).
  - `report`: the same values per column, with its `dtype`, `group` and `metrics`.
  - `columns` limits the check to some columns, `custom_numeric_ranges` replaces the automatic outlier limits, e.g. `{"Age": (18, 100)}`.

Two engines, one output:

- `engine="pandas"` for small, messy CSV (a DataFrame or a path to a .csv file). It infers each column type, so it also flags values that do not fit (a numeric column with a stray text value).
- `engine="duckdb"` for larger, typed data from Parquet. It runs the checks as SQL.

Definitions shared by both engines (missing value placeholders, ID name patterns, the IQR factor) live in `engines/engines_config.py`, so both engines stay in sync.

The report's `dtype` field means the declared type for DuckDB and the inferred type for pandas.


## 💾 Installation
```bash
python -m venv .venv
# activate it, then:
pip install -r requirements.txt
```

## ⚙️ Usage

```python
import pandas as pd
from engines.core import inspect_data
from utils.notebook_utils import show_struct

df = pd.read_csv("example_data/example-sales_data.csv")

tables, report = inspect_data(df, engine="pandas")  # or engine="duckdb" for Parquet
inspect_data(df, engine="pandas", columns=["Age"], custom_numeric_ranges={"Age": (18, 100)})

for group, table in tables.items():    # one table per column type
    print(group)
    display(table)

show_struct(report)    # collapsible per column detail in a notebook
```

- Run this snippet from the project root folder.
- For DuckDB, pass a Parquet file path instead of a DataFrame: `inspect_data("example_data/example-sales_data.parquet", engine="duckdb")`.


- Alternatively run the notebooks in `notebooks/`, they set up the import
path themselves, so they run as-is after cloning.
  - Run test_pandas_engine.ipynb to try the pandas example
  - Run test_duckdb_engine.ipynb to try the duckdb example


- To run the web app locally, start it from the project root and open http://localhost:7860:

```bash
python app.py
```

## 📁 Example data
- example_data/example-sales_data.csv: a small, synthetic, intentionally messy dataset.
- example_data/example-sales_data.parquet: the same data as typed Parquet for the DuckDB example.

## 🌳 Project structure


```
├─ engines/
│  ├─ core.py              ← engine dispatch (inspect_data)
│  ├─ pandas_engine.py     ← pandas check
│  ├─ duckdb_engine.py     ← DuckDB check
│  └─ engines_config.py    ← shared cross-engine definitions
├─ utils/
│  ├─ general_utils.py     ← builds the result tables, converts reports to plain values
│  └─ notebook_utils.py    ← collapsible report viewer for notebooks
├─ notebooks/              ← runnable examples (one per engine)
├─ example_data/           ← sample datasets
├─ app.py                  ← Gradio web app (the live demo)
├─ README.md
└─ requirements.txt
```
