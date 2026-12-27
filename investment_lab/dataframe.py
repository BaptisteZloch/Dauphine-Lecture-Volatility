import logging
from typing import Optional, Sequence

import pandas as pd

from investment_lab.util import check_is_true, coerce_to_list


def expend_date_range_to_long(df: pd.DataFrame, from_date_col: str, to_date_col: str) -> pd.DataFrame:
    missing_cols = set([from_date_col, to_date_col]).difference(df.columns)
    check_is_true(len(missing_cols) == 0, f"Error, df is missing required columns: {missing_cols}")
    check_is_true("date" not in df.columns, "Error, the dataframe is already having a date column.")
    logging.info("Converting %s wide df to long: daily time series", len(df))
    df_cp = df.copy()
    df_cp["date"] = df_cp.apply(lambda r: pd.date_range(start=r[from_date_col], end=r[to_date_col], freq="B"), axis=1)
    return df_cp.explode("date").reset_index(drop=True)


def ffill_long_format(
    df: pd.DataFrame, id_col: str | Sequence[str], date_col: str, ffill_cols: Optional[str | Sequence[str]] = None
) -> pd.DataFrame:
    """Forward fill `ffill_cols` (all other columns by default) within each `id_col` group, ordered by `date_col`."""
    id_cols = coerce_to_list(id_col)
    ffill_cols = coerce_to_list(ffill_cols or [col for col in df.columns if col not in [*id_cols, date_col]])
    missing_cols = set([*id_cols, date_col, *ffill_cols]).difference(df.columns)
    check_is_true(len(missing_cols) == 0, f"Data is missing required columns: {missing_cols}")
    logging.info("Forward filling option data for df")
    df_sorted = df.sort_values(by=[*id_cols, date_col]).reset_index(drop=True)
    df_sorted[ffill_cols] = df_sorted.groupby(id_cols)[ffill_cols].ffill()
    return df_sorted
