import numpy as np
import pandas as pd


def compute_skew_adjusted_delta(
    delta: pd.Series,
    implied_volatilities: pd.Series,
    spot: pd.Series,
    vega: pd.Series,
    strike: pd.Series,
    date: pd.Series,
    expiration_date: pd.Series,
    option_type: pd.Series,
) -> pd.Series:
    """Skew adjusted delta = delta + vega * dSigma/dS, with dSigma/dS = -(K/S) * dSigma/dK (sticky moneyness).
    dSigma/dK is the finite difference of implied volatilities across strikes within each (date, expiration, option type) smile."""
    s = pd.DataFrame({"iv": implied_volatilities, "k": strike, "date": date, "exp": expiration_date, "type": option_type}).sort_values("k")
    g = s.groupby(["date", "exp", "type"])
    skew = (g["iv"].diff() / g["k"].diff()).replace([np.inf, -np.inf], np.nan)
    skew = skew.groupby([s["date"], s["exp"], s["type"]]).bfill().fillna(0.0)
    return delta + vega * (-strike / spot) * skew.reindex(delta.index)
