import numpy as np
import pandas as pd


def compute_realized_ssr(df_options: pd.DataFrame, window: int = 60, max_log_moneyness: float = 0.1) -> pd.DataFrame:
    """Realized skew stickiness ratio per expiration and date (0: sticky moneyness, 1: sticky strike, ~2: local vol).
    Per (expiration, date), iv = atm_vol + skew * k is fitted on k = ln(strike / forward). Per expiration, the daily change of atm_vol is then
    regressed over the last `window` days on the move implied by the previous skew: skew(t-1) * dln(spot). SSR is the slope of that regression.
    Returns a DataFrame indexed by (expiration_date, date) with day_to_expiration and ssr; `.ssr.unstack(0)` gives the term structure of each day."""
    df = df_options.assign(k=np.log(df_options["strike"] / df_options["forward"]))
    df = df[df["k"].abs() <= max_log_moneyness]
    df = df[df.groupby(["expiration_date", "date"])["k"].transform("nunique") >= 2]
    smile = df.groupby(["expiration_date", "date"]).apply(
        lambda g: pd.Series([*np.polyfit(g["k"], g["implied_volatility"], 1), g["underlying_price"].iloc[0], g["day_to_expiration"].iloc[0]], index=["skew", "atm_vol", "spot", "day_to_expiration"])
    )
    by_expiry = smile.groupby(level="expiration_date")
    y = by_expiry["atm_vol"].diff()
    x = by_expiry["skew"].shift(1) * np.log(smile["spot"]).groupby(level="expiration_date").diff()
    roll = lambda z: z.groupby(level="expiration_date").transform(lambda v: v.rolling(window).mean())
    smile["ssr"] = (roll(x * y) - roll(x) * roll(y)) / (roll(x * x) - roll(x) ** 2)
    return smile[["day_to_expiration", "ssr"]]
