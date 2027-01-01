import numpy as np
import pandas as pd


def _skew_slope(implied_volatilities: pd.Series, strike: pd.Series, date: pd.Series, expiration_date: pd.Series, option_type: pd.Series) -> pd.Series:
    """dSigma/dK: finite difference of implied volatilities across strikes within each (date, expiration, option type) smile."""
    s = pd.DataFrame({"iv": implied_volatilities, "k": strike, "date": date, "exp": expiration_date, "type": option_type}).sort_values("k")
    g = s.groupby(["date", "exp", "type"])
    skew = (g["iv"].diff() / g["k"].diff()).replace([np.inf, -np.inf], np.nan)
    return skew.groupby([s["date"], s["exp"], s["type"]]).bfill().fillna(0.0).reindex(strike.index)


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
    return delta + vega * (-strike / spot) * _skew_slope(implied_volatilities, strike, date, expiration_date, option_type)


def compute_ssr_adjusted_delta(
    delta: pd.Series,
    implied_volatilities: pd.Series,
    spot: pd.Series,
    vega: pd.Series,
    strike: pd.Series,
    date: pd.Series,
    expiration_date: pd.Series,
    option_type: pd.Series,
    ssr: pd.Series,
) -> pd.Series:
    """SSR adjusted delta = delta + vega * dSigma/dS, with dSigma/dS = (SSR - 1) * (K/S) * dSigma/dK.
    The smile is a function of ln(K/S) and its ATM vol moves by SSR * skew * dln(S). SSR = 1 is sticky strike (no adjustment), SSR = 0 is sticky moneyness
    (same as compute_skew_adjusted_delta). `ssr` is the SSR of each option's own (expiration, date), e.g. df.join(ssr_df["ssr"], on=["expiration_date", "date"])."""
    return delta + vega * (ssr - 1) * (strike / spot) * _skew_slope(implied_volatilities, strike, date, expiration_date, option_type)
