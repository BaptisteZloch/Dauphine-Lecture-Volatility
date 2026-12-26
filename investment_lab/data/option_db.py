from datetime import datetime
import logging
from typing import Sequence

import pandas as pd

from investment_lab.constants import PATH_REGISTRY
from investment_lab.util import check_is_true, coerce_to_list

OUTPUT_COLS = [
    "date",
    "security_id",
    "underlying_security_id",
    "close",
    "implied_volatility",
    "delta",
    "gamma",
    "theta",
    "vega",
    "rho",
    "vanna",
    "volga",
    "volume",
    "expiration_date",
    "strike",
    "option_type",
    "exercise_style",
    "open_interest",
    "underlying_price",
    "forward",
    "discount",
    "rate",
    "dividend_yield",
]


def get_option_data(start_date: datetime, end_date: datetime, underlying_security_id: Sequence[str] | str) -> pd.DataFrame:
    check_is_true(start_date <= end_date, "start_date must be before end_date")
    df_list = []
    for undl in coerce_to_list(underlying_security_id):
        file_path = PATH_REGISTRY[undl]
        filters = [("date", ">=", start_date.strftime("%Y-%m-%d")), ("date", "<=", end_date.strftime("%Y-%m-%d"))]
        logging.info("Reading between %s %s from %s with filters=%s", start_date, end_date, file_path, filters)
        df_list.append(pd.read_parquet(file_path, columns=OUTPUT_COLS, filters=filters))

    df = pd.concat(df_list, axis=0, ignore_index=True).reset_index(drop=True)
    df["date"] = df["date"].astype("datetime64[ns]")
    df["day_to_expiration"] = (df["expiration_date"] - df["date"]).dt.days
    df["moneyness"] = df["strike"] / df["underlying_price"]
    df[["volume", "open_interest"]] = df[["volume", "open_interest"]].fillna(0)
    return df


def extract_spot_from_options(df_options: pd.DataFrame) -> pd.DataFrame:
    return df_options[["date", "underlying_price"]].drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
