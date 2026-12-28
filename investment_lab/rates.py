"""USD risk-free rate curves from the Federal Reserve (free, public data).

The Fed publishes daily Svensson parameters fitted on Treasury yields.
From these parameters we can compute a smooth zero rate for any maturity.
This is a USD risk-free proxy (not SOFR OIS).
"""

import datetime as dt
import functools
import io

import numpy as np
import pandas as pd
import requests

from investment_lab.constants import DAYS_PER_YEAR
from investment_lab.util import check_is_true

FED_YIELD_CURVE_URL = "https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv"
MAX_FFILL_DAYS = 14


@functools.lru_cache(maxsize=1)
def _fetch_fed_parameters() -> pd.DataFrame:
    """Download (once) the Fed's daily Svensson parameters."""
    response = requests.get(FED_YIELD_CURVE_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
    response.raise_for_status()
    df = pd.read_csv(io.BytesIO(response.content), skiprows=9)
    df["date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df.dropna(subset=["date"]).set_index("date").sort_index()


def get_rate_curves(start: dt.datetime, end: dt.datetime) -> pd.DataFrame:
    """Get the USD zero-rate curve for each day in [start, end].

    Rates are continuously compounded decimals (0.05 = 5%).

    Args:
        start: First date.
        end: Last date.

    Returns:
        DataFrame with columns: date, days, tenor, rate, discount_factor.
    """
    check_is_true(start <= end, "start must be on or before end")
    params = _fetch_fed_parameters()
    # Look back a few days so that weekends/holidays can be forward filled
    lookback_start = pd.Timestamp(start).normalize() - pd.Timedelta(days=MAX_FFILL_DAYS)
    params = params.loc[lookback_start : pd.Timestamp(end).normalize()]
    params = params.reindex(pd.date_range(lookback_start, pd.Timestamp(end).normalize(), freq="D")).ffill(limit=MAX_FFILL_DAYS)
    params = params.loc[pd.Timestamp(start).normalize() :].dropna(subset=["BETA0"])

    days = np.arange(1, int(30 * DAYS_PER_YEAR) + 1)
    t = days / DAYS_PER_YEAR
    tenors = [f"{d}D" if d <= 365 else f"{d / DAYS_PER_YEAR:.2f}Y" for d in days]

    frames = []
    for date, row in params.iterrows():
        x1, x2 = t / row["TAU1"], t / row["TAU2"]
        f1, f2 = -np.expm1(-x1) / x1, -np.expm1(-x2) / x2
        zero_percent = row["BETA0"] + row["BETA1"] * f1 + row["BETA2"] * (f1 - np.exp(-x1)) + row["BETA3"] * (f2 - np.exp(-x2))
        rate = zero_percent / 100.0
        frames.append(
            pd.DataFrame(
                {"date": date, "days": days, "tenor": tenors, "rate": rate, "discount_factor": np.exp(-rate * t)}
            )
        )
    if not frames:
        return pd.DataFrame(columns=["date", "days", "tenor", "rate", "discount_factor"])
    return pd.concat(frames, ignore_index=True)


def interpolate_rates(eval_tenor: float, tenors: pd.Series | np.ndarray, rate_curve: pd.Series | np.ndarray) -> float:
    """Interpolate rates linearly (flat outside the known tenors).

    Args:
        eval_tenor: The tenor (in years) to evaluate the rate at.
        tenors: The known tenors (in years).
        rate_curve: The known rates.

    Returns:
        The interpolated rate.
    """
    tenors = np.asarray(tenors)
    rate_curve = np.asarray(rate_curve)
    check_is_true(len(tenors) == len(rate_curve), "Tenors and rate curve must have the same length.")
    order = np.argsort(tenors)
    return float(np.interp(eval_tenor, tenors[order], rate_curve[order]))


def compute_forward(df_options: pd.DataFrame, rate_curves: pd.DataFrame) -> pd.DataFrame:
    """Add the risk free rate and forward price to daily options data.

    Args:
        df_options: Options data with columns 'date', 'underlying_price', 'day_to_expiration'.
        rate_curves: Output of get_rate_curves.

    Returns:
        Same as input with 2 additional columns: 'risk_free_rate' and 'forward'.
    """
    missing = {"date", "underlying_price", "day_to_expiration"}.difference(df_options.columns)
    check_is_true(len(missing) == 0, f"df_options is missing columns: {missing}")

    df = df_options.copy()
    df["_days"] = df["day_to_expiration"].round().astype(int)
    curve = rate_curves[["date", "days", "rate"]].rename(columns={"days": "_days", "rate": "risk_free_rate"})
    df = df.merge(curve, on=["date", "_days"], how="left")
    df["forward"] = df["underlying_price"] * np.exp(df["risk_free_rate"] * df["day_to_expiration"] / DAYS_PER_YEAR)
    return df.drop(columns="_days")
