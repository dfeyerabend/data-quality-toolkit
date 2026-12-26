"""DuckDB engine for the data-quality tool: column diagnostics on a Parquet file.

Produces one table per column group and one report entry per column. The file is
queried with SQL and never loaded as a whole. Cross-engine definitions (missing
tokens, IQR factor, ID name patterns) come from ``engines.engines_config``.
"""

import re
from pathlib import Path

from .engines_config import (
    MISSING_VALUE_TOKENS,
    ID_MISSING_TOKENS,
    ID_NAME_PATTERNS,
    IQR_FACTOR,
)
from utils.general_utils import tables_from_rows

# Precomputed SQL IN-list of the shared missing tokens, e.g. "na', nan, ..."
_MISSING_TOKENS_SQL = ", ".join(f"'{t}'" for t in sorted(MISSING_VALUE_TOKENS))
_ID_MISSING_TOKENS_SQL = ", ".join(f"'{t}'" for t in ID_MISSING_TOKENS)

# DuckDB type names as returned by DESCRIBE
_INTEGER_TYPES = {"TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT",
                  "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT", "UHUGEINT"}
_FLOAT_TYPES = {"FLOAT", "DOUBLE"}
_ID_TYPES = _INTEGER_TYPES | {"VARCHAR"}


# -------------------
# Helper Functions
# -------------------


def _is_id(dtype: str) -> bool:
    return dtype in _ID_TYPES


def _is_integer(dtype: str) -> bool:
    return dtype in _INTEGER_TYPES


def _is_float(dtype: str) -> bool:
    return dtype in _FLOAT_TYPES or dtype.startswith("DECIMAL")


def _is_string(dtype: str) -> bool:
    return dtype == "VARCHAR"


def build_missing_condition(col: str, dtype: str) -> str:
    """
    Return a DuckDB boolean expression that is TRUE when a value is missing.

    Args:
        col: Column name.
        dtype: The column's DuckDB type name.

    Returns:
        A SQL expression string.
    """
    if _is_float(dtype):
        return f"{col} IS NULL OR NOT isfinite({col})"   # NaN and +/-inf both count as missing
    elif _is_string(dtype):
        return (
            f"{col} IS NULL "
            f"OR trim({col}) = '' "
            f"OR lower(trim({col})) IN ({_MISSING_TOKENS_SQL})"
        )
    return f"{col} IS NULL"


def _select_columns(schema, columns):
    """
    Pick the columns to inspect from the table schema.

    Pipeline: called by ``inspect_data_duckdb`` before the per-column checks.

    Args:
        schema: Rows returned by ``DESCRIBE``; the first two fields of each row
            are the column name and its DuckDB type name.
        columns: Column names to keep, in this order; all columns if None.

    Returns:
        A list of (column name, DuckDB type name) tuples.

    Raises:
        TypeError: If ``columns`` is not a list or tuple of column names.
        KeyError: If any name in ``columns`` is absent from the schema.
    """
    types = {row[0]: row[1] for row in schema}
    if columns is None:
        return list(types.items())
    if not isinstance(columns, (list, tuple)):   # a bare string would be split into characters
        raise TypeError("Columns must be a list of strings")
    missing = [c for c in columns if c not in types]
    if missing:
        raise KeyError(f"Columns {missing} not found in the Parquet file")
    return [(c, types[c]) for c in columns]


# -------------------------
# Metrics per column group
# -------------------------


def _column_group(col: str, dtype: str) -> str:
    """
    Name the group that decides which metrics a column gets.

    Args:
        col: Column name.
        dtype: The column's DuckDB type name.

    Returns:
        "id", "numeric", "text", "date" or "other".
    """

    if any(re.search(pattern, col) for pattern in ID_NAME_PATTERNS) and _is_id(dtype):
        return "id"
    if _is_integer(dtype) or _is_float(dtype):
        return "numeric"
    if _is_string(dtype):
        return "text"
    if dtype == "DATE" or dtype.startswith("TIMESTAMP"):
        return "date"
    return "other"


def _inspect_id(con, columns):
    """
    Compute the metrics for ID columns.

    Args:
        con: Open DuckDB connection with the data available as ``data_table``.
        columns: List of (column name, DuckDB type name) tuples.

    Returns:
        A dict {column: {metric: value}}.
    """
    metrics_by_column = {}
    for col, dtype in columns:
        quoted = '"' + col.replace('"', '""') + '"'

        metrics_by_column[col] = con.execute(f"""
            WITH raw AS (
                SELECT CAST({quoted} AS VARCHAR) AS raw_value
                FROM data_table
            ),
            cleaned AS (
                SELECT
                    raw_value,
                    IF(LOWER(TRIM(raw_value)) IN ('', {_ID_MISSING_TOKENS_SQL}, {_MISSING_TOKENS_SQL}), NULL, raw_value) AS clean_value
                FROM raw
            )
            SELECT
                -- completeness
                COUNT(clean_value) AS n_valid_values,
                ROUND(100.0 * COUNT(clean_value) / NULLIF(COUNT(*), 0), 2) AS pct_valid_values,
                ROUND(100.0 * count_if(clean_value IS NULL) / NULLIF(COUNT(*), 0), 2) AS pct_missing_values,
                ROUND(100.0 * count_if(raw_value IS NULL) / NULLIF(COUNT(*), 0), 2) AS pct_NULL_values,
                -- distinct values
                COUNT(DISTINCT clean_value) AS n_unique_values,
                COUNT(DISTINCT LOWER(TRIM(clean_value))) AS n_unique_normalized,
                -- most frequent value
                mode(clean_value) AS top_value,
                ROUND(100.0 * (
                    SELECT COUNT(*)
                    FROM cleaned
                    WHERE clean_value IS NOT NULL
                    GROUP BY clean_value
                    ORDER BY COUNT(*) DESC
                    LIMIT 1
                ) / NULLIF(COUNT(clean_value), 0), 2) AS pct_top_value,
                -- length
                MIN(LENGTH(clean_value)) AS min_length,
                MAX(LENGTH(clean_value)) AS max_length,
                -- id range
                ROUND(100.0 * count_if(regexp_full_match(clean_value, '[0-9]+')) / NULLIF(COUNT(clean_value), 0), 2) AS pct_digits_only,
                MIN(IF(regexp_full_match(clean_value, '[0-9]+'), TRY_CAST(clean_value AS BIGINT), NULL)) AS min_id,
                MAX(IF(regexp_full_match(clean_value, '[0-9]+'), TRY_CAST(clean_value AS BIGINT), NULL)) AS max_id
            FROM cleaned
        """
        ).fetchdf().to_dict("records")[0]

    return metrics_by_column


def _inspect_numeric(con, columns, custom_numeric_ranges):
    """
    Compute the metrics for numeric columns.

    Args:
        con: Open DuckDB connection with the data available as ``data_table``.
        columns: List of (column name, DuckDB type name) tuples.
        custom_numeric_ranges: Optional {column: (lower, upper)} outlier bounds.

    Returns:
        A dict {column: {metric: value}}.
    """
    metrics_by_column = {}
    for col, dtype in columns:
        quoted = '"' + col.replace('"', '""') + '"'
        lower = f"q1 - {IQR_FACTOR} * (q3 - q1)"
        upper = f"q3 + {IQR_FACTOR} * (q3 - q1)"
        if custom_numeric_ranges and col in custom_numeric_ranges:
            lower, upper = custom_numeric_ranges[col]

        metrics_by_column[col] = con.execute(f"""
            WITH cleaned AS (
                SELECT IF({build_missing_condition(quoted, dtype)}, NULL, {quoted}) AS clean_value
                FROM data_table
            ),
            quartiles AS (
                SELECT
                    quantile_cont(clean_value, 0.25) AS q1,
                    quantile_cont(clean_value, 0.75) AS q3
                FROM cleaned
            )
            SELECT
                -- completeness and negative values
                COUNT(clean_value) AS n_valid_values,
                ROUND(100.0 * count_if(clean_value IS NULL) / NULLIF(COUNT(*), 0), 2) AS pct_missing_values,
                ROUND(100.0 * count_if(clean_value < 0) / NULLIF(COUNT(*), 0), 2) AS pct_negative_values,
                -- mean and standard deviation
                ROUND(AVG(clean_value), 2) AS mean_value,
                ROUND(STDDEV(clean_value), 2) AS std_value,
                -- distribution
                ROUND(MIN(clean_value), 2) AS min_value,
                ROUND(quantile_cont(clean_value, 0.01), 2) AS p01,
                ROUND(quantile_cont(clean_value, 0.25), 2) AS p25,
                ROUND(quantile_cont(clean_value, 0.50), 2) AS median_value,
                ROUND(quantile_cont(clean_value, 0.75), 2) AS p75,
                ROUND(quantile_cont(clean_value, 0.99), 2) AS p99,
                ROUND(MAX(clean_value), 2) AS max_value,
                -- outliers
                CAST(count_if(clean_value < {lower}) AS BIGINT) AS n_outlier_low,
                CAST(count_if(clean_value > {upper}) AS BIGINT) AS n_outlier_high
            FROM cleaned, quartiles
        """
        ).fetchdf().to_dict("records")[0]

    return metrics_by_column


def _inspect_text(con, columns):
    """
    Compute the metrics for text columns.

    Args:
        con: Open DuckDB connection with the data available as ``data_table``.
        columns: List of (column name, DuckDB type name) tuples.

    Returns:
        A dict {column: {metric: value}}.
    """

    metrics_by_column = {}
    for col, dtype in columns:
        quoted = '"' + col.replace('"', '""') + '"'      # wrap the name in double quotes; a " inside the name is written twice
        metrics_by_column[col] = con.execute(f"""
            WITH cleaned AS (
                SELECT
                    {quoted} AS raw_value,
                    IF({build_missing_condition(quoted, dtype)}, NULL, {quoted}) AS clean_value
                FROM data_table
            )
            SELECT
                -- completeness
                COUNT(clean_value) AS n_valid_values,
                ROUND(100.0 * count_if(clean_value IS NOT NULL) / NULLIF(COUNT(*), 0), 2) AS pct_valid_values,
                ROUND(100.0 * count_if(clean_value IS NULL) / NULLIF(COUNT(*), 0), 2) AS pct_missing_values,
                ROUND(100.0 * count_if(raw_value IS NULL) / NULLIF(COUNT(*), 0), 2) AS pct_NULL_values,
                -- distinct values
                COUNT(DISTINCT clean_value) AS n_unique_values,
                COUNT(DISTINCT LOWER(TRIM(clean_value))) AS n_unique_normalized,
                -- most frequent value
                mode(clean_value) AS top_value,
                ROUND(100.0 * (
                    SELECT COUNT(*)
                    FROM cleaned
                    WHERE clean_value IS NOT NULL
                    GROUP BY clean_value
                    ORDER BY COUNT(*) DESC
                    LIMIT 1
                ) / NULLIF(COUNT(clean_value), 0), 2) AS pct_top_value,
                -- length
                MIN(LENGTH(clean_value)) AS min_length,
                MAX(LENGTH(clean_value)) AS max_length
            FROM cleaned
        """
        ).fetchdf().to_dict("records")[0] # create a dict with all metrics in one line, later needed for extraction

    return metrics_by_column


def _inspect_date(con, columns):
    """
    Compute the metrics for date and timestamp columns.

    Args:
        con: Open DuckDB connection with the data available as ``data_table``.
        columns: List of (column name, DuckDB type name) tuples.

    Returns:
        A dict {column: {metric: value}}.
    """
    metrics_by_column = {}
    for col, dtype in columns:
        quoted = '"' + col.replace('"', '""') + '"'

        metrics_by_column[col] = con.execute(f"""
            SELECT
                COUNT({quoted}) AS n_valid_values,
                ROUND(100.0 * COUNT({quoted}) / NULLIF(COUNT(*), 0), 2) AS pct_valid_values,
                ROUND(100.0 * count_if({quoted} IS NULL) / NULLIF(COUNT(*), 0), 2) AS pct_missing_values,
                COUNT(DISTINCT CAST({quoted} AS DATE)) AS n_days,
                COUNT(DISTINCT date_trunc('month', {quoted})) AS n_months,
                COUNT(DISTINCT EXTRACT(YEAR FROM {quoted})) AS n_years,
                ROUND(COUNT(DISTINCT CAST({quoted} AS DATE))
                      / NULLIF(COUNT(DISTINCT date_trunc('month', {quoted})), 0), 1) AS avg_days_per_month,
                MIN({quoted}) AS min_value,
                MAX({quoted}) AS max_value
            FROM data_table
        """
        ).fetchdf().to_dict("records")[0]

    return metrics_by_column


def _inspect_other(con, columns):
    """
    Compute the metrics for columns outside the other groups.

    Args:
        con: Open DuckDB connection with the data available as ``data_table``.
        columns: List of (column name, DuckDB type name) tuples.

    Returns:
        A dict {column: {metric: value}}.
    """
    metrics_by_column = {}
    for col, dtype in columns:
        quoted = '"' + col.replace('"', '""') + '"'

        metrics_by_column[col] = con.execute(f"""
            SELECT
                COUNT({quoted}) AS n_valid_values,
                ROUND(100.0 * count_if({quoted} IS NULL) / NULLIF(COUNT(*), 0), 2) AS pct_missing_values,
                COUNT(DISTINCT {quoted}) AS n_unique_values,
                mode({quoted}) AS top_value
            FROM data_table
        """
        ).fetchdf().to_dict("records")[0]

    return metrics_by_column


# -----------------------
# Main engine functions
# -----------------------


def inspect_data_duckdb(path, columns=None, custom_numeric_ranges=None):
    """
    Run per-column diagnostics with DuckDB and return tables and a report.

    Pipeline: DuckDB engine's check entry point, called by ``core.inspect_data``
    when ``engine="duckdb"``. The file is queried through a view and never
    loaded into memory as a whole.

    Args:
        path: Path to the .parquet file to inspect.
        columns: Optional subset of columns to inspect, in this order; all
            columns if None.
        custom_numeric_ranges: Optional {column: (lower, upper)} overriding the
            IQR outlier bounds for those columns.

    Returns:
        A (tables, report) tuple: one DataFrame per non-empty column group, and
        one report entry per column in the selected order.

    Raises:
        TypeError: If ``path`` is not a path to a .parquet file, or if
            ``columns`` is not a list of column names.
        KeyError: If any name in ``columns`` is absent from the file.
    """
    import duckdb

    if not (isinstance(path, (str, Path)) and Path(path).suffix.lower() == ".parquet"):
        raise TypeError(f"Expected a path to a .parquet file, got: {path!r}")

    group_functions = {
        "id": _inspect_id,
        "numeric": lambda con, cols: _inspect_numeric(con, cols, custom_numeric_ranges),
        "text": _inspect_text,
        "date": _inspect_date,
        "other": _inspect_other,
    }

    con = duckdb.connect()
    try:
        con.execute(f"CREATE VIEW data_table AS SELECT * FROM read_parquet('{path}')")
        schema = con.execute("DESCRIBE data_table").fetchall()
        selected_columns = _select_columns(schema, columns)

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
                metrics_by_column = group_functions[group](con, group_columns)
            except Exception as error:
                message = f"{type(error).__name__}: {error}"
                metrics_by_column = {col: {"error": message} for col, _ in group_columns}

            rows_by_group[group] = []
            for col, dtype in group_columns:
                metrics = metrics_by_column[col]
                entries[col] = {"dtype": dtype, "group": group, "metrics": metrics}
                rows_by_group[group].append({"column": col, "dtype": dtype, **metrics})

    finally:
        con.close()

    report = {col: entries[col] for col, _ in selected_columns}  # original column order, not grouped

    return tables_from_rows(rows_by_group), report