import logging
from typing import Literal, Optional

import numpy as np
import pandas as pd

from investment_lab.util import check_is_true


def weight_options(
    df: pd.DataFrame, spot_notional: Optional[float] = None, vega_notional: Optional[float] = None, gamma_notional: Optional[float] = None
) -> pd.DataFrame:
    check_is_true(
        (spot_notional is not None) ^ (vega_notional is not None) ^ (gamma_notional is not None),
        "Error, only one of the notional weighting type should be defined.",
    )
    df_cp = df.copy()
    missing_cols = {"vega", "gamma", "underlying_price"} - set(df_cp.columns)
    check_is_true(
        len(missing_cols) == 0,
        f"Error, the following columns {missing_cols} are missing from the input dataframe",
    )
    underlying_price = df_cp["underlying_price"].where(df_cp["underlying_price"] != 0, np.nan)
    vega = df_cp["vega"].where(df_cp["vega"] != 0, np.nan)
    gamma = df_cp["gamma"].where(df_cp["gamma"] != 0, np.nan)
    if spot_notional is not None:
        logging.info(f"Sizing using spot notional {spot_notional} / S_t")
        df_cp["weight"] = (spot_notional / underlying_price).ffill()
    elif vega_notional is not None:
        logging.info(f"Sizing using vega notional {vega_notional} / (abs(vega) * 1 vol pt)")
        df_cp["weight"] = (vega_notional / ((vega).abs() * 0.01)).ffill()
    elif gamma_notional is not None:
        logging.info(f"Sizing using gamma notional {gamma_notional} / (abs(gamma) * S^2 * 1%)")
        df_cp["weight"] = (gamma_notional / (gamma.abs() * (underlying_price).pow(2) * 0.01)).ffill()

    return df_cp


def filter_rebal_dates(df: pd.DataFrame, rebal_freq: Literal["W", "M"], rebal_day: list[int]) -> pd.DataFrame:
    """Keep the rows of the rebalancing dates.

    Args:
        df: Dataframe with a `date` column.
        rebal_freq: "W" (weekly) or "M" (monthly).
        rebal_day: If "W", the weekdays (0 = Monday, ..., 4 = Friday). If "M", the days of the month (1 to 31): in each month the first
            available date on or after the day is kept (the day is capped to the last day of the month, so 31 is the month end).
    """
    check_is_true(rebal_freq in ("W", "M"), "Error, rebal_freq must be either 'W' or 'M'.")
    if rebal_freq == "W":
        check_is_true(all(0 <= day <= 4 for day in rebal_day), "Error, with rebal_freq 'W' provide rebal_day among {0,1,2,3,4}.")
        return df[df["date"].dt.day_of_week.isin(rebal_day)]
    check_is_true(all(1 <= day <= 31 for day in rebal_day), "Error, with rebal_freq 'M' provide rebal_day between 1 and 31.")
    dates = pd.Series(df["date"].unique())
    month = dates.dt.to_period("M")
    kept_dates = []
    for day in rebal_day:
        on_or_after = dates[dates.dt.day >= np.minimum(day, dates.dt.days_in_month)]
        kept_dates.extend(on_or_after.groupby(month[on_or_after.index]).min())
    return df[df["date"].isin(kept_dates)]


def select_options(
    df_options: pd.DataFrame,
    call_or_put: Literal["C", "P"],
    strike_col: Literal["delta", "strike", "moneyness"],
    strike_target: float,
    day_to_expiry_target: int,
    **kwargs,
) -> pd.DataFrame:
    """Find the closest strike and maturity to a target strike and target expiration (in days).
    THe selection is done by ticker and date.

    Args:
        df_options: cross section of daily options.
        call_or_put: Call or put flag (C or P) to filter the input dataset.
        strike_col: The name of the strike column among moneyness, delta, strike.
        strike_target (float): The target delta to select for each day and each ticker.
        day_to_expiry_target (int): The target expiration in days.

    Returns:
        pd.DataFrame: The selected options.
    """
    return select_closest_strike(
        select_closest_maturity(df_options, day_to_expiry_target=day_to_expiry_target), strike_col=strike_col, target=strike_target, call_put=call_or_put
    ).drop_duplicates(["date", "underlying_security_id"])


def select_closest_maturity(df_option: pd.DataFrame, day_to_expiry_target: int) -> pd.DataFrame:
    return _select_close_target(df_option, target_col="day_to_expiration", target=day_to_expiry_target, groupby_cols=["date", "underlying_security_id"])


def select_closest_strike(
    df_option: pd.DataFrame,
    strike_col: Literal["delta", "strike", "moneyness"],
    target: float,
    call_put: Literal["C", "P"] = "C",
) -> pd.DataFrame:
    check_is_true(call_put in ["C", "P"], "Error, call_put must be either P or C.")
    df_option_filtered = df_option[df_option["option_type"] == call_put].copy()
    return _select_close_target(
        df_option_filtered, target_col=strike_col, target=target, groupby_cols=["date", "underlying_security_id", "expiration_date"]
    )


def _select_close_target(df: pd.DataFrame, target_col: str, target: float | int, groupby_cols: list[str]) -> pd.DataFrame:
    """Find the set option defined by groupby_cols closest to the target in target_col.
    ie: minimize the absolute distance in each group.

    Args:
        df (pd.DataFrame): Cross-section of daily options.
        target_col (str): Name of the column to minimize the absolute distance to target.
        target (float | int): Target to minimize the distance to.
        groupby_cols (Sequence[str]): Set of column defining a group.

    Returns:
        pd.DataFrame: Subset of df with only the options closest to the target in each group.
    """
    df_cp = df.copy()
    missing_cols = set(groupby_cols + [target_col]) - set(df_cp.columns)
    check_is_true(
        len(missing_cols) == 0,
        f"Error, the following columns {missing_cols} are missing from the input dataframe",
    )
    df_cp["criterion"] = abs(df_cp[target_col] - target)
    df_minimum_dist = df_cp.groupby(groupby_cols)[["criterion"]].min().reset_index()
    return df_cp.merge(df_minimum_dist, on=[*groupby_cols, "criterion"], how="inner").drop(columns=["criterion"])
