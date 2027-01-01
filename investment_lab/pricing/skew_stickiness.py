import numpy as np
import pandas as pd

from investment_lab.surface.svi import SVISmoother

_SVI_INITIAL_PARAMS = (0.01, 0.1, -0.5, 0.0, 0.1)  # (a, b, rho, m, sigma)


def _fit_smiles(df_options: pd.DataFrame, initial_params: tuple = _SVI_INITIAL_PARAMS) -> pd.DataFrame:
    """Per (expiration, date), fit an SVI smile; ATM vol and ATM skew (d iv / d ln K at K = forward) are read from the fitted curve."""
    h = 1e-3

    def fit(g: pd.DataFrame) -> pd.Series:
        f, t = g["forward"].iloc[0], g["day_to_expiration"].iloc[0] / 365
        svi = SVISmoother(initial_params).fit(g["forward"], g["strike"], t, g["implied_volatility"])
        vol_dn, vol_atm, vol_up = svi.transform(f, f * np.exp([-h, 0.0, h]), t)
        return pd.Series([(vol_up - vol_dn) / (2 * h), vol_atm, g["underlying_price"].iloc[0], g["day_to_expiration"].iloc[0]], index=["skew", "atm_vol", "spot", "day_to_expiration"])

    return df_options.groupby(["expiration_date", "date"]).apply(fit)


def compute_realized_ssr(df_options: pd.DataFrame, window: int = 60, initial_params: tuple = _SVI_INITIAL_PARAMS) -> pd.DataFrame:
    """Realized skew stickiness ratio per expiration and date (0: sticky moneyness, 1: sticky strike, ~2: local vol).
    Per expiration, the daily change of atm_vol is regressed over the last `window` days on the move implied by the previous skew: skew(t-1) * dln(spot).
    SSR is the slope of that regression.
    Returns a DataFrame indexed by (expiration_date, date) with day_to_expiration and ssr; `.ssr.unstack(0)` gives the term structure of each day."""
    smile = _fit_smiles(df_options, initial_params)
    by_expiry = smile.groupby(level="expiration_date")
    y = by_expiry["atm_vol"].diff()
    x = by_expiry["skew"].shift(1) * np.log(smile["spot"]).groupby(level="expiration_date").diff()
    roll = lambda z: z.groupby(level="expiration_date").transform(lambda v: v.rolling(window).mean())
    smile["ssr"] = (roll(x * y) - roll(x) * roll(y)) / (roll(x * x) - roll(x) ** 2)
    return smile[["day_to_expiration", "ssr"]]


def compute_implied_ssr(df_options: pd.DataFrame, initial_params: tuple = _SVI_INITIAL_PARAMS) -> pd.DataFrame:
    """SSR implied by the ATM skew term structure of each day (Bergomi, Smile Dynamics IV: time-homogeneous stochastic vol model, flat variance curve, first order in vol of vol).
    In that setting SSR(T) = d ln(T^2 * skew(T)) / d ln(T) = 2 + d ln|skew| / d ln(T), the log-log slope of the ATM skew across expirations of the same date.
    Returns a DataFrame indexed by (expiration_date, date) with day_to_expiration and implied_ssr."""
    s = _fit_smiles(df_options, initial_params).reset_index().dropna(subset=["skew"])
    s = s[(s["day_to_expiration"] > 0) & (s["skew"] != 0)].sort_values(["date", "day_to_expiration"])
    s = s[s.groupby("date")["skew"].transform("size") >= 2].copy()
    s["log_skew"], s["log_t"] = np.log(s["skew"].abs()), np.log(s["day_to_expiration"])
    s["implied_ssr"] = 2 + pd.concat([pd.Series(np.gradient(g["log_skew"], g["log_t"]), index=g.index) for _, g in s.groupby("date")])
    return s.set_index(["expiration_date", "date"])[["day_to_expiration", "implied_ssr"]]
