import logging
from copy import deepcopy
from typing import Literal, Optional

import numpy as np
import pandas as pd

from investment_lab.constants import DAYS_PER_YEAR
from investment_lab.dataclass import VarianceSwapLegSpec
from investment_lab.trading.option_selection import filter_rebal_dates, select_closest_maturity
from investment_lab.trading.option_trade import DeltaHedgedOptionTrade
from investment_lab.util import check_is_true, coerce_to_list

_STRIP_GROUP = ["date", "underlying_security_id", "expiration_date"]


def _build_variance_strip(
    df_options: pd.DataFrame, rebal_freq: Literal["W", "M"], rebal_day: list[int], price_col: Optional[str] = None, **maturity_kwargs
) -> pd.DataFrame:
    """Select the options of the variance swap strip, for each date, underlying and expiration.

    K0 is the first listed strike at or below the forward F (the spot is used when there is no `forward` column). Puts are kept for
    K <= K0 and calls for K >= K0, so that the put and the call are both held at K0 (half of the weight each). The relative weight of
    a strike is dK / K^2 with dK = (K_{i+1} - K_{i-1}) / 2 (one sided at the edges), computed on the unique strikes.

    Args:
        df_options: Option data.
        rebal_freq: "W" (weekly) or "M" (monthly), see `filter_rebal_dates`.
        rebal_day: Weekdays (0 = Monday) if rebal_freq is "W", days of the month if it is "M".
        price_col: If given, options whose price in this column is not strictly positive are dropped before the strip is built.
        **maturity_kwargs: Passed to `select_closest_maturity` (`day_to_expiry_target`).

    Returns:
        The selected options with the extra columns `_forward`, `_k0`, `strike_spacing` and `_relative_weight`.
    """
    df_selected = select_closest_maturity(df_options, **maturity_kwargs)
    df_selected = filter_rebal_dates(df_selected, rebal_freq, rebal_day).copy()
    if price_col is not None:
        df_selected = df_selected[df_selected[price_col] > 0]
    df_selected["leg_name"] = "VARIANCE SWAP"

    if "forward" in df_selected.columns:
        df_selected["_forward"] = df_selected["forward"]
    else:
        logging.warning("No 'forward' column in the option data, using the spot as the forward (zero rate approximation).")
        df_selected["_forward"] = df_selected["underlying_price"]
    strike_below_forward = df_selected["strike"].where(df_selected["strike"] <= df_selected["_forward"])
    df_selected["_k0"] = strike_below_forward.groupby([df_selected[col] for col in _STRIP_GROUP]).transform("max")
    df_selected = df_selected[
        ((df_selected["option_type"] == "P") & (df_selected["strike"] <= df_selected["_k0"]))
        | ((df_selected["option_type"] == "C") & (df_selected["strike"] >= df_selected["_k0"]))
    ].sort_values([*_STRIP_GROUP, "strike"])

    unique_strikes = df_selected[[*_STRIP_GROUP, "strike"]].drop_duplicates().sort_values([*_STRIP_GROUP, "strike"])
    strikes = unique_strikes.groupby(_STRIP_GROUP)["strike"]
    upper, lower = strikes.shift(-1), strikes.shift(1)
    unique_strikes["strike_spacing"] = np.where(
        upper.notna() & lower.notna(), (upper - lower) / 2, np.where(upper.notna(), upper - unique_strikes["strike"], unique_strikes["strike"] - lower)
    )
    df_selected = df_selected.merge(unique_strikes, on=[*_STRIP_GROUP, "strike"], how="left")

    n_options_at_strike = df_selected.groupby([*_STRIP_GROUP, "strike"])["security_id"].transform("count")
    df_selected["_relative_weight"] = df_selected["strike_spacing"].fillna(0.0) / df_selected["strike"] ** 2 / n_options_at_strike
    return df_selected


class VarianceSwap(DeltaHedgedOptionTrade):
    """Variance swap replicated with a static strip of OTM options plus a daily delta hedge.

    Strip: with K0 the first listed strike at or below the forward F, hold puts for K < K0, calls for K > K0, and at K0 the put and
    the call with half of the weight each. The quantity of the option at strike K_i is proportional to dK_i / K_i^2 with
    dK_i = (K_{i+1} - K_{i-1}) / 2 (one sided at the edges of the strip). The theoretical quantity is

        n_i = N_var * (2 / T) * dK_i / K_i^2

    and the leg `weight` is a SPOT NOTIONAL per unit of NAV (e.g. -1 = short, total exposure 1 for a NAV of 1, scaled later by the
    backtester): the quantities are normalised so that sum_i n_i * S = weight. The factor 2 / T is a constant of the strip and cancels
    in this normalisation, so the quantities do not depend on the day count convention. The implied variance notional is

        N_var = weight / (S * (2 / T) * sum_i dK_i / K_i^2),   T = day_to_expiration / DAYS_PER_YEAR

    and the vega notional is N_vega = 2 * sqrt(K_var) * N_var (see `fair_variance_strike` for K_var).

    The strip has a constant dollar gamma S^2 * Gamma = 2 N_var / T, so its delta hedged P&L is N_var * (realised variance - implied variance)
    whatever the path of the spot, with realised variance measured on the same calendar clock as the implied volatility, the greeks and
    the backtester (dt = calendar days / DAYS_PER_YEAR), see `realised_variance`. The delta hedge (the dynamic 1 / S_t position,
    -sum(n_i * delta_i) shares of the underlying, rebalanced daily) is required: without it the strip is not a variance swap, hence the
    inheritance from `DeltaHedgedOptionTrade`.

    The forward is read from the `forward` column of `df_options` when available (see `investment_lab.rates.compute_forward`),
    otherwise the spot is used (zero rate approximation).
    """

    @staticmethod
    def realised_variance(close: pd.Series) -> float:
        """Realised variance matching the P&L of the replication: sum of squared log returns divided by the life of the swap in
        calendar years (calendar days / DAYS_PER_YEAR). It is NOT the 252 trading days annualisation.

        Args:
            close: Underlying prices indexed by date, from the entry to the expiry of the swap.
        """
        log_returns = np.log(close).diff().dropna()
        maturity = (close.index[-1] - close.index[0]).days / DAYS_PER_YEAR
        return float((log_returns**2).sum() / maturity)

    @classmethod
    def _select_options(cls, df_options: pd.DataFrame, legs: list[VarianceSwapLegSpec], **kwargs) -> pd.DataFrame:
        check_is_true(len(legs) == 1, "Error a VarianceSwap class can only handle 1 leg.")
        leg = deepcopy(legs[0])
        weight = leg.pop("weight", np.nan)
        leg.pop("strike_spacing", None)
        rebal_freq = leg.pop("rebal_freq")
        rebal_day = coerce_to_list(leg.pop("rebal_day"))
        logging.info("Selecting options for leg: VARIANCE SWAP using the rules:\n%s", leg)
        df_selected = _build_variance_strip(df_options, rebal_freq, rebal_day, **leg)
        df_selected["weight"] = df_selected["_relative_weight"]

        # Normalize so that each date holds `weight` of spot notional in total: sum_i n_i * S = weight.
        by_date = df_selected.groupby(["date", "underlying_security_id"])
        strike_weight_sum = by_date["weight"].transform("sum")
        target_size = weight / by_date["underlying_price"].transform("first")
        df_selected["weight"] = np.where(strike_weight_sum > 0, df_selected["weight"] * target_size / strike_weight_sum, 0.0)
        df_selected = df_selected.rename(columns={"date": "entry_date"})
        return df_selected[["entry_date", "security_id", "expiration_date", "leg_name", "weight", "underlying_security_id"]]


def fair_variance_strike(
    df_options: pd.DataFrame,
    leg: VarianceSwapLegSpec,
    style: Literal["standard", "vix"] = "standard",
    price_col: str = "close",
) -> pd.DataFrame:
    """Daily implied fair variance strike of the variance swap defined by `leg`, from the same strip as `VarianceSwap`.

    With T = day_to_expiration / DAYS_PER_YEAR, F the forward, K0 the first strike at or below F, Q(K) the out of the money option
    price (put for K < K0, call for K > K0, average of the put and the call at K0), dK_i = (K_{i+1} - K_{i-1}) / 2:

        standard: K_var = 2 e^{rT} / T * sum_i dK_i / K_i^2 * Q(K_i)
        vix:      K_var = 2 e^{rT} / T * sum_i dK_i / K_i^2 * Q(K_i) - 1 / T * (F / K0 - 1)^2

    `standard` is the discretisation of the integral 2 e^{rT} / T * (int_0^F P / K^2 dK + int_F^inf C / K^2 dK). `vix` is the CBOE
    formula: the expansion is done around K0 instead of F, which adds the correction -(F / K0 - 1)^2 / T. e^{rT} is F / spot, so it is
    1 when no `forward` column is available (zero rate approximation, see `investment_lab.rates.compute_forward`).
    Differences with the CBOE white paper: the forward comes from the rate curve and not from the put call parity, T uses
    DAYS_PER_YEAR calendar days and not minutes, and options with a non positive price are dropped (not the two consecutive zero bid rule).

    Args:
        df_options: Option data (`date`, `underlying_security_id`, `expiration_date`, `day_to_expiration`, `strike`, `option_type`,
            `underlying_price`, `security_id`, the price column and optionally `forward`).
        leg: The variance swap leg, only `day_to_expiry_target` is used. `weight`, `strike_spacing`, `rebal_freq` and `rebal_day` are ignored,
            the strike is computed every day.
        style: `standard` or `vix`.
        price_col: Option price column, `close` by default.

    Returns:
        One row per date, underlying and expiration with `day_to_expiration`, `maturity`, `forward`, `k0`, `fair_variance`
        (annualised variance strike) and `sqrt_fair_variance` (its square root, floored at 0).
    """
    check_is_true(style in ("standard", "vix"), "Error, style must be 'standard' or 'vix'.")
    leg = deepcopy(leg)
    for key in ("weight", "strike_spacing", "rebal_freq", "rebal_day"):
        leg.pop(key, None)
    df_strip = _build_variance_strip(df_options, "W", [0, 1, 2, 3, 4], price_col=price_col, **leg)
    df_strip["_weighted_price"] = df_strip["_relative_weight"] * df_strip[price_col]
    df_strike = (
        df_strip.groupby(_STRIP_GROUP)
        .agg(
            day_to_expiration=("day_to_expiration", "first"),
            underlying_price=("underlying_price", "first"),
            forward=("_forward", "first"),
            k0=("_k0", "first"),
            weighted_price=("_weighted_price", "sum"),
        )
        .reset_index()
    )
    df_strike["maturity"] = df_strike["day_to_expiration"] / DAYS_PER_YEAR
    growth = df_strike["forward"] / df_strike["underlying_price"]
    variance = 2.0 * growth / df_strike["maturity"] * df_strike["weighted_price"]
    if style == "vix":
        variance = variance - (df_strike["forward"] / df_strike["k0"] - 1.0) ** 2 / df_strike["maturity"]

    df_strike["fair_variance"] = variance.replace([np.inf, -np.inf], np.nan)
    df_strike["sqrt_fair_variance"] = np.sqrt(df_strike["fair_variance"].clip(lower=0.0))
    return df_strike[[*_STRIP_GROUP, "day_to_expiration", "maturity", "forward", "k0", "fair_variance", "sqrt_fair_variance"]]
