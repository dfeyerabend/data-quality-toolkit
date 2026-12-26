"""pandas engine for the data-quality tool: column diagnostics on a DataFrame or CSV file.

Produces one table per column group and one report entry per column. CSV values
are untyped, so each column type is inferred from its cells. Cross-engine
definitions (missing tokens, IQR factor, ID name patterns) come from
``engines.engines_config``.
"""

import math
import re
import warnings
from datetime import datetime, date
from pathlib import Path
from typing import Any, Tuple

import numpy as np
import pandas as pd

from .engines_config import (
    MISSING_VALUE_TOKENS,
    ID_MISSING_TOKENS,
    ID_NAME_PATTERNS,
    MONEY_NAME_WORDS,
    IQR_FACTOR,
)
from utils.general_utils import tables_from_rows

# pandas warns when it has to guess whether a date starts with the day or the month.
# This engine only checks if a value is a date at all, so the warning can be ignored.
warnings.filterwarnings(
    "ignore",
    message=r"Parsing dates in .* format when dayfirst=False",
    category=UserWarning,
)

# Regex used only for per-cell type inference (numeric and ISO datetime forms).
_int_re = re.compile(r"^[+-]?\d+$")
_float_re = re.compile(r"^[+-]?((\d+\.\d+)|(\.\d+)|(\d+\.))$")
_thousands_re = re.compile(r"^[+-]?\d{1,3}(?:[,_]\d{3})+(?:\.\d+)?$")
_percent_re = re.compile(r"^[+-]?\d+(?:\.\d+)?%$")
_iso_dt_re = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}:\d{2})?$")

# Type names as returned by infer_scalar_type
_ID_TYPES = {"int", "string"}


# -------------------
# Helper Functions
# -------------------


def _is_id(dtype: str) -> bool:
    return dtype in _ID_TYPES


def _is_integer(dtype: str) -> bool:
    return dtype == "int"


def _is_float(dtype: str) -> bool:
    return dtype == "float"


def _is_string(dtype: str) -> bool:
    return dtype == "string"


def _is_missing(val: Any) -> bool:
    """
    Return True if a single cell counts as missing.

    A value is missing when it is None/NA/NaN, or a string that is empty,
    whitespace-only, or a known missing token (compared case-insensitively).

    Args:
        val: The raw cell value.

    Returns:
        True if the value is considered missing, else False.
    """
    if val is None or val is pd.NA:
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    if isinstance(val, str):
        s = val.strip()
        if s == "":                               # empty or whitespace-only
            return True
        return s.lower() in MISSING_VALUE_TOKENS   # named nulls, case-insensitive
    return False


def _try_datetime(s: str):
    """
    Parse a string to a datetime, or return None if it is not one.

    Args:
        s: The candidate date string.

    Returns:
        A parsed pandas Timestamp, or None if parsing fails.
    """
    if len(s) < 8:                  # too short for a full date: skip the costly parse
        return None
    try:
        return pd.to_datetime(s, errors="raise")
    except Exception:
        return None


def infer_scalar_type(val: object) -> str:
    """
    Infer the likely type of a single cell value.

    Why: a few bad cells must not retype a whole column, so the type is
    inferred per cell and the column type is taken as the majority of these.

    Args:
        val: The raw cell value.

    Returns:
        One of "missing", "bool", "datetime", "int", "float", "string", "other".
    """
    if _is_missing(val):
        return "missing"
    if isinstance(val, (bool, np.bool_)):   # before int: bool is a subclass of int
        return "bool"
    if isinstance(val, (pd.Timestamp, datetime, date)):
        return "datetime"
    if isinstance(val, (int, np.integer)) and not isinstance(val, (bool, np.bool_)):
        return "int"
    if isinstance(val, (float, np.floating)):
        return "int" if float(val).is_integer() else "float"  # pandas turns int columns with gaps into float
    if isinstance(val, str):
        s = val.strip()
        if _int_re.match(s):
            return "int"
        if _float_re.match(s) or _thousands_re.match(s) or _percent_re.match(s):
            return "float"
        if s.endswith("%"):
            core = s[:-1]
            if _int_re.match(core) or _float_re.match(core):
                return "float"
        try:
            num = pd.to_numeric(s)
            if not pd.isna(num):
                return "int" if float(num).is_integer() else "float"
        except Exception:
            pass
        if _iso_dt_re.match(s):
            dt = _try_datetime(s)
            if dt is not None:
                return "datetime"
        dt = _try_datetime(s)
        if dt is not None:
            return "datetime"
        return "string"
    return "other"


def _infer_column_type(series: pd.Series):
    """
    Infer the type of a column as the majority type of its non-missing cells.

    A money column often holds many whole amounts, so a mostly numeric column
    with a money word in its name is typed as float.

    Args:
        series: The column to classify.

    Returns:
        A type name as returned by ``infer_scalar_type``, or None if every cell
        is missing.
    """
    value_types = series.map(infer_scalar_type)
    present = value_types[value_types != "missing"]
    if present.empty:
        return None

    is_money = any(word in str(series.name).lower() for word in MONEY_NAME_WORDS)
    if is_money and present.isin(["int", "float"]).mean() > 0.5:   # share of numeric cells
        return "float"

    return present.value_counts().idxmax()


def iqr_bounds(series: pd.Series) -> Tuple[float, float]:
    """
    Compute IQR-based lower and upper outlier bounds for a numeric Series.

    Args:
        series: Non-missing numeric values to compute quartiles from.

    Returns:
        A (lower, upper) tuple: Q1 - IQR_FACTOR*IQR and Q3 + IQR_FACTOR*IQR.
    """
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - IQR_FACTOR * IQR
    upper = Q3 + IQR_FACTOR * IQR
    return lower, upper


def _load_input(data: Any) -> pd.DataFrame:
    """
    Return the input as a DataFrame, reading it from disk if it is a CSV path.

    Pipeline: first step of ``inspect_data_pandas``.

    Args:
        data: A pandas DataFrame, or a path (str or Path) to a .csv file.

    Returns:
        The DataFrame to inspect.

    Raises:
        TypeError: If ``data`` is neither a DataFrame nor a path to a .csv file.
    """
    if isinstance(data, pd.DataFrame):
        return data
    if isinstance(data, (str, Path)) and Path(data).suffix.lower() == ".csv":
        return pd.read_csv(data)   # default parsing: a path and a pre-loaded DataFrame give the same report
    raise TypeError(
        f"The pandas engine expects a DataFrame or a path to a .csv file, but got: {data!r}. "
        "For Parquet files use engine='duckdb'."
    )


def _select_columns(df, columns):
    """
    Pick the columns to inspect and infer their types.

    Pipeline: called by ``inspect_data_pandas`` before the per-column checks.

    Args:
        df: The DataFrame to inspect.
        columns: Column names to keep, in this order; all columns if None.

    Returns:
        A list of (column name, inferred type name) tuples.

    Raises:
        TypeError: If ``columns`` is not a list or tuple of column names.
        KeyError: If any name in ``columns`` is absent from the DataFrame.
    """
    if columns is None:
        columns = list(df.columns)
    if not isinstance(columns, (list, tuple)):   # a bare string would be split into characters
        raise TypeError("Columns must be a list of strings")
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"Columns {missing} not found in DataFrame")
    return [(c, _infer_column_type(df[c])) for c in columns]

# -------------------------
# Metrics per column group
# -------------------------

def _column_group(col: str, dtype: str) -> str:
    """
    Name the group that decides which metrics a column gets.

    Args:
        col: Column name.
        dtype: The column's inferred type name, or None if every cell is missing.

    Returns:
        "id", "numeric", "text", "date" or "other".
    """

    if any(re.search(pattern, str(col)) for pattern in ID_NAME_PATTERNS) and _is_id(dtype):
        return "id"
    if _is_integer(dtype) or _is_float(dtype):
        return "numeric"
    if _is_string(dtype):
        return "text"
    if dtype == "datetime":
        return "date"
    return "other"


def _pct(part, total):
    """
    Compute a share in percent.

    Args:
        part: Number of matching values.
        total: Number of all values.

    Returns:
        The share rounded to two decimals, or None if ``total`` is 0.
    """
    if total == 0:
        return None
    return round(100 * part / total, 2)


def _inspect_id(df, columns):
    """
    Compute the metrics for ID columns.

    Args:
        df: The DataFrame to inspect.
        columns: List of (column name, inferred type name) tuples.

    Returns:
        A dict {column: {metric: value}}.
    """

    metrics_by_column = {}
    for col, dtype in columns:
        raw = df[col].convert_dtypes().astype("string")  # avoids "1001.0" for int columns with gaps

        # cleaning
        missing_words = list(MISSING_VALUE_TOKENS) + ["", *ID_MISSING_TOKENS]
        is_missing = raw.isna() | raw.str.strip().str.lower().isin(missing_words)
        clean = raw[~is_missing] # only keep rows that do NOT contain missing values

        # intermediate results
        n_total = len(raw)
        n_valid = len(clean)
        counts = clean.value_counts()
        lengths = clean.str.len()
        digits = clean[clean.str.fullmatch("[0-9]+")]
        ids = digits.astype("int64")

        metrics_by_column[col] = {
            # completeness
            "n_valid_values": n_valid,
            "pct_valid_values": _pct(n_valid, n_total),
            "pct_missing_values": _pct(n_total - n_valid, n_total),
            "pct_NULL_values": _pct(raw.isna().sum(), n_total),
            # distinct values
            "n_unique_values": clean.nunique(),
            "n_unique_normalized": clean.str.strip().str.lower().nunique(),
            # most frequent value
            "top_value": counts.index[0] if n_valid else None,
            "pct_top_value": _pct(counts.iloc[0], n_valid) if n_valid else None,
            # length
            "min_length": lengths.min(),
            "max_length": lengths.max(),
            # id range
            "pct_digits_only": _pct(len(digits), n_valid),
            "min_id": ids.min(),
            "max_id": ids.max(),
        }
    return metrics_by_column


def _inspect_numeric(df, columns, custom_numeric_ranges):
    """
    Compute the metrics for numeric columns.

    Values that are present but not numbers, and fractions in int columns, are
    counted in ``n_wrong_dtype``.

    Args:
        df: The DataFrame to inspect.
        columns: List of (column name, inferred type name) tuples.
        custom_numeric_ranges: Optional {column: (lower, upper)} outlier bounds.

    Returns:
        A dict {column: {metric: value}}.
    """
    metrics_by_column = {}
    for col, dtype in columns:
        raw = df[col].astype("string").str.strip()

        # cleaning
        missing_words = list(MISSING_VALUE_TOKENS) + [""]
        is_missing = raw.isna() | raw.str.lower().isin(missing_words)
        text = raw[~is_missing]
        text = text.str.rstrip("%").str.replace(r",(?=\d{3})", "", regex=True)  # only thousands commas
        numbers = pd.to_numeric(text, errors="coerce").astype("float64")       # non-numbers become NaN
        clean = numbers.replace([np.inf, -np.inf], np.nan).dropna()

        # intermediate results
        n_total = len(raw)
        n_valid = len(clean)
        n_wrong = numbers.isna().sum()
        n_missing = n_total - n_valid - n_wrong
        if dtype == "int":
            n_wrong = n_wrong + (clean % 1 != 0).sum()

        lower, upper = iqr_bounds(clean)
        if custom_numeric_ranges and col in custom_numeric_ranges:
            lower, upper = custom_numeric_ranges[col]

        metrics_by_column[col] = {
            # completeness, wrong type and negative values
            "n_valid_values": n_valid,
            "pct_missing_values": _pct(n_missing, n_total),
            "n_wrong_dtype": n_wrong,
            "pct_negative_values": _pct((clean < 0).sum(), n_total),
            # mean and standard deviation
            "mean_value": round(clean.mean(), 2),
            "std_value": round(clean.std(), 2),
            # distribution
            "min_value": round(clean.min(), 2),
            "p01": round(clean.quantile(0.01), 2),
            "p25": round(clean.quantile(0.25), 2),
            "median_value": round(clean.quantile(0.50), 2),
            "p75": round(clean.quantile(0.75), 2),
            "p99": round(clean.quantile(0.99), 2),
            "max_value": round(clean.max(), 2),
            # outliers
            "n_outlier_low": (clean < lower).sum(),
            "n_outlier_high": (clean > upper).sum(),
        }
    return metrics_by_column


def _inspect_text(df, columns):
    """
    Compute the metrics for text columns.

    Args:
        df: The DataFrame to inspect.
        columns: List of (column name, inferred type name) tuples.

    Returns:
        A dict {column: {metric: value}}.
    """
    metrics_by_column = {}
    for col, dtype in columns:
        raw = df[col].astype("string")

        # cleaning
        missing_words = list(MISSING_VALUE_TOKENS) + [""]
        is_missing = raw.isna() | raw.str.strip().str.lower().isin(missing_words)
        clean = raw[~is_missing]

        # intermediate results
        n_total = len(raw)
        n_valid = len(clean)
        counts = clean.value_counts()
        lengths = clean.str.len()

        metrics_by_column[col] = {
            # completeness
            "n_valid_values": n_valid,
            "pct_valid_values": _pct(n_valid, n_total),
            "pct_missing_values": _pct(n_total - n_valid, n_total),
            "pct_NULL_values": _pct(raw.isna().sum(), n_total),
            # distinct values
            "n_unique_values": clean.nunique(),
            "n_unique_normalized": clean.str.strip().str.lower().nunique(),
            # most frequent value
            "top_value": counts.index[0] if n_valid else None,
            "pct_top_value": _pct(counts.iloc[0], n_valid) if n_valid else None,
            # length
            "min_length": lengths.min(),
            "max_length": lengths.max(),
        }
    return metrics_by_column


def _inspect_date(df, columns):
    """
    Compute the metrics for date and timestamp columns.

    Dates with the year last and ``/`` or ``.`` as separator are read day first.
    Values that are present but not dates are counted in ``n_wrong_dtype``.

    Args:
        df: The DataFrame to inspect.
        columns: List of (column name, inferred type name) tuples.

    Returns:
        A dict {column: {metric: value}}.
    """
    metrics_by_column = {}
    for col, dtype in columns:
        raw = df[col].astype("string").str.strip()

        # cleaning
        missing_words = list(MISSING_VALUE_TOKENS) + [""]
        is_missing = raw.isna() | raw.str.lower().isin(missing_words)
        text = raw[~is_missing]

        # parse the two date orders separately, then put them together again
        is_day_first = text.str.fullmatch(r"\d{1,2}[./]\d{1,2}[./]\d{4}")
        day_first = pd.to_datetime(text[is_day_first], format="mixed", dayfirst=True, errors="coerce")
        others = pd.to_datetime(text[~is_day_first], format="mixed", errors="coerce")
        dates = pd.concat([day_first, others])
        clean = dates.dropna()

        # intermediate results
        n_total = len(raw)
        n_valid = len(clean)
        n_wrong = dates.isna().sum()
        n_missing = n_total - n_valid - n_wrong
        n_days = clean.dt.date.nunique()
        n_months = clean.dt.strftime("%Y-%m").nunique()

        metrics_by_column[col] = {
            # completeness and wrong type
            "n_valid_values": n_valid,
            "pct_valid_values": _pct(n_valid, n_total),
            "pct_missing_values": _pct(n_missing, n_total),
            "n_wrong_dtype": n_wrong,
            # calendar coverage
            "n_days": n_days,
            "n_months": n_months,
            "n_years": clean.dt.year.nunique(),
            "avg_days_per_month": round(n_days / n_months, 1) if n_months else None,
            # range
            "min_value": clean.min(),
            "max_value": clean.max(),
        }
    return metrics_by_column


def _inspect_other(df, columns):
    """
    Compute the metrics for columns outside the other groups.

    Args:
        df: The DataFrame to inspect.
        columns: List of (column name, inferred type name) tuples.

    Returns:
        A dict {column: {metric: value}}.
    """
    metrics_by_column = {}
    for col, dtype in columns:
        raw = df[col].astype("string")   # text form, because lists and dicts cannot be counted directly

        # cleaning
        missing_words = list(MISSING_VALUE_TOKENS) + [""]
        is_missing = raw.isna() | raw.str.strip().str.lower().isin(missing_words)
        clean = raw[~is_missing]

        # intermediate results
        n_total = len(raw)
        n_valid = len(clean)
        counts = clean.value_counts()

        metrics_by_column[col] = {
            # completeness
            "n_valid_values": n_valid,
            "pct_missing_values": _pct(n_total - n_valid, n_total),
            # distinct values
            "n_unique_values": clean.nunique(),
            "top_value": counts.index[0] if n_valid else None,
        }
    return metrics_by_column

# -----------------------
# Main engine functions
# -----------------------

def inspect_data_pandas(data, columns=None, custom_numeric_ranges=None):
    """
    Run per-column diagnostics with pandas and return tables and a report.

    Pipeline: pandas engine's check entry point, called by ``core.inspect_data``
    when ``engine="pandas"``.

    Args:
        data: The DataFrame to inspect, or a path to a .csv file.
        columns: Optional subset of columns to inspect, in this order; all
            columns if None.
        custom_numeric_ranges: Optional {column: (lower, upper)} overriding the
            IQR outlier bounds for those columns.

    Returns:
        A (tables, report) tuple: one DataFrame per non-empty column group, and
        one report entry per column in the selected order.

    Raises:
        TypeError: If ``data`` is neither a DataFrame nor a path to a .csv file,
            or if ``columns`` is not a list of column names.
        KeyError: If any name in ``columns`` is absent from the DataFrame.
    """
    group_functions = {
        "id": _inspect_id,
        "numeric": lambda df, cols: _inspect_numeric(df, cols, custom_numeric_ranges),
        "text": _inspect_text,
        "date": _inspect_date,
        "other": _inspect_other,
    }

    df = _load_input(data)
    selected_columns = _select_columns(df, columns)

    columns_by_group = {}
    for col, dtype in selected_columns:
        group = _column_group(col, dtype)
        if group not in columns_by_group:
            columns_by_group[group] = []    # appends empty list to a new group
        columns_by_group[group].append((col, dtype))

    rows_by_group = {}
    entries = {}
    for group, group_columns in columns_by_group.items():
        try:
            metrics_by_column = group_functions[group](df, group_columns)
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            metrics_by_column = {col: {"error": message} for col, _ in group_columns}

        rows_by_group[group] = []
        for col, dtype in group_columns:
            metrics = metrics_by_column[col]
            entries[col] = {"dtype": dtype, "group": group, "metrics": metrics}
            rows_by_group[group].append({"column": col, "dtype": dtype, **metrics})

    report = {col: entries[col] for col, _ in selected_columns}  # original column order, not grouped

    return tables_from_rows(rows_by_group), report
