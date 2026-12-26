"""Shared, engine-agnostic definitions for the data-quality tool.

Every value that must behave identically across engines (DuckDB, pandas) is
defined here and nowhere else, so the engines cannot drift apart. Engines import
these definitions and apply them in their own idiom (SQL for DuckDB, pandas
operations for the pandas engine).
"""

# Tokens counted as missing after a cell's text is stripped and lowercased;
# empty or whitespace-only strings are also missing (handled by the strip check).
MISSING_VALUE_TOKENS = frozenset({
    "nan", "null", "none", "n/a", "na", "missing",
})

# Additionally counted as missing in ID columns, because 0 is not a meaningful ID.
ID_MISSING_TOKENS = ("0",)

# Column names matching one of these patterns are treated as IDs. Only the end of
# the name counts, so "paid" or "number_of_items" do not match.
# {pattern: name ending shown in the app}
ID_NAME_PATTERNS = {
    r"(?i)(^|[_\s-])id$": "_id",
    r"[a-z](ID|Id)$": "ID",
    r"(?i)(number|nummer)$": "number, nummer",
}

# A mostly numeric column whose name contains one of these words is considered to contain monetary values and typed as float.
MONEY_NAME_WORDS = (
    "price", "cost", "retail", "dollar", "amount", "revenue",
    "preis", "kosten", "betrag", "umsatz",
)

# Multiplier for the IQR outlier bounds: lower = Q1 - k*IQR, upper = Q3 + k*IQR.
IQR_FACTOR = 1.5

# A column gets a uniqueness check if it is text-typed or its name contains this
# substring (case-insensitive), to flag key-like columns such as IDs.
UNIQUENESS_NAME_SUBSTRING = "id"
