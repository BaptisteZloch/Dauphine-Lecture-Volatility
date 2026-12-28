import logging
from abc import ABC
from copy import deepcopy
from datetime import datetime
from typing import Literal, Optional

import numpy as np
import pandas as pd

from investment_lab.constants import DAYS_PER_YEAR
from investment_lab.dataclass import OptionLegSpec, VarianceSwapLegSpec
from investment_lab.dataframe import expend_date_range_to_long, ffill_long_format
from investment_lab.option_selection import select_closest_maturity, select_options, weight_options
from investment_lab.util import check_is_true, coerce_to_list

_TRADE_COLS = ["date", "security_id", "entry_date", "leg_name", "weight", "underlying_security_id"]
_POSITION_KEYS = ["security_id", "entry_date", "leg_name"]
_HEDGE_GROUP = ["date", "underlying_security_id", "entry_date"]
_STRIP_GROUP = ["date", "underlying_security_id", "expiration_date"]


class OptionTradeABC(ABC):
    _REQUIRED_COLUMNS = [
        "date",
        "security_id",
        "expiration_date",
        "day_to_expiration",
        "close",
        "delta",
        "strike",
        "moneyness",
        "option_type",
        "underlying_price",
        "underlying_security_id",
    ]

    @classmethod
    def generate_trades(
        cls,
        start_date: datetime,
        end_date: datetime,
        df_options: pd.DataFrame,
        legs: list[OptionLegSpec],
        cost_neutral: bool = False,
        hedging_args: Optional[dict] = None,
    ) -> pd.DataFrame:
        """Generate the trade dataframe containing the information for each trade with daily positions.

        Each option is held in a constant quantity `spot_notional` (notional / underlying price on the selection date, per unit of NAV)
        during its whole life. The backtester scales this quantity by the NAV at entry to obtain clean compounding.

        Args:
            start_date (datetime): First selection date.
            end_date (datetime): Last observation date.
            df_options (pd.DataFrame): Option data, see `_REQUIRED_COLUMNS`.
            legs (list[OptionLegSpec]): List of leg definition
            cost_neutral (bool, optional): Whether to neutralize the cost between legs. Defaults to False.
            hedging_args (Optional[dict], optional): keyword arguments passed to `_hedge_trades`. Defaults to None.

        Returns:
            pd.DataFrame: Dataframe with trade information:
            ['date', 'security_id', 'entry_date', 'leg_name', 'weight', 'underlying_security_id']
            The result assume the observation date is the date. To correctly represent position one should add + 1 business day
            to the date and entry_date columns before adding the trade information (done in the backtester).
        """
        missing_cols = set(cls._REQUIRED_COLUMNS).difference(df_options.columns)
        check_is_true(len(missing_cols) == 0, f"Option data is missing required columns: {missing_cols}")
        min_date, max_date = df_options["date"].min(), df_options["date"].max()
        check_is_true(min_date <= start_date and max_date >= end_date, "Option data is missing some date coverage, adapt start and end.")
        df_trades_daily = cls._generate_trades(start_date, end_date, df_options=df_options, legs=legs, cost_neutral=cost_neutral)
        df_hedged = cls._hedge_trades(df_trades_daily, df_options=df_options, **(hedging_args or {}))
        return df_hedged[_TRADE_COLS].sort_values(["date", "security_id", "entry_date"]).reset_index(drop=True)

    @classmethod
    def _generate_trades(
        cls, start_date: datetime, end_date: datetime, df_options: pd.DataFrame, legs: list[OptionLegSpec], cost_neutral: bool = False
    ) -> pd.DataFrame:
        """Generate trade for main option selection, excluding delta hedging or gamma hedging.

        Returns:
            pd.DataFrame: one row per date, position (security_id, entry_date, leg_name), with the option market data attached.
        """
        df_trades = cls._select_options(df_options, legs, cost_neutral=cost_neutral)
        df_trades = df_trades[df_trades["entry_date"].between(start_date, end_date)]
        check_is_true(len(df_trades) > 0, "No option could be selected between start_date and end_date.")
        df_trades_daily = expend_date_range_to_long(df_trades, from_date_col="entry_date", to_date_col="expiration_date")[_TRADE_COLS]
        df_trades_daily = df_trades_daily.merge(df_options, on=["date", "security_id", "underlying_security_id"], how="left")
        df_trades_daily = df_trades_daily[df_trades_daily["date"].between(start_date, end_date)]
        df_trades_daily = df_trades_daily.drop_duplicates(subset=["date", "entry_date", "leg_name", "security_id"])
        return ffill_long_format(df_trades_daily, id_col=_POSITION_KEYS, date_col="date")

    @classmethod
    def _select_options(cls, df_options: pd.DataFrame, legs: list[OptionLegSpec], cost_neutral: bool = False) -> pd.DataFrame:
        df_list = []
        for leg in deepcopy(legs):
            leg_name = leg.pop("leg_name", "")

            spot_notional = leg.pop("spot_notional", None)
            vega_notional = leg.pop("vega_notional", None)
            gamma_notional = leg.pop("gamma_notional", None)
            underlying_sec_id = leg.pop("underlying_security_id")
            rebal_week_day = coerce_to_list(leg.pop("rebal_week_day", 1))
            check_is_true(all(0 <= rebal <= 4 for rebal in rebal_week_day), "Error, provide a rebalance week day among {0,1,2,3,4}")
            logging.info("Selecting options for leg: %s using the rules:\n%s", leg_name, leg)
            option_subset = df_options[df_options["underlying_security_id"] == underlying_sec_id]
            selected_option_df = select_options(option_subset, **leg).sort_values("date")
            selected_option_df["leg_name"] = leg_name
            selected_option_df = selected_option_df[selected_option_df["date"].dt.day_of_week.isin(rebal_week_day)]
            selected_option_df = weight_options(selected_option_df, spot_notional=spot_notional, vega_notional=vega_notional, gamma_notional=gamma_notional)
            df_list.append(selected_option_df.rename(columns={"date": "entry_date"}))

        df = pd.concat(df_list)
        if cost_neutral:
            df = cls._neutralize_cost(df)

        return df[["entry_date", "security_id", "expiration_date", "leg_name", "weight", "underlying_security_id"]].drop_duplicates(
            subset=["entry_date", "leg_name", "underlying_security_id"]
        )

    @classmethod
    def _neutralize_cost(cls, df_trades: pd.DataFrame) -> pd.DataFrame:
        """Scale the heavier side (long or short) so that the premium paid at entry is zero."""
        logging.info("Adjusting weights to make the strategy cost neutral.")
        df_trades_cp = df_trades.copy()
        df_trades_cp["premium"] = df_trades_cp["weight"] * df_trades_cp["close"]
        df_trades_cp["L/S"] = np.where(df_trades_cp["weight"] > 0, "Long", "Short")
        df_trade_pivot = df_trades_cp.pivot_table(index=["entry_date", "underlying_security_id"], columns="L/S", values="premium", aggfunc="sum")
        check_is_true({"Long", "Short"} <= set(df_trade_pivot.columns), "Cost neutrality requires at least one long and one short leg.")
        df_trade_pivot["missing_premium"] = -df_trade_pivot["Long"] - df_trade_pivot["Short"]
        df_trade_pivot["scaling_factor"] = np.where(
            df_trade_pivot["missing_premium"] < 0,
            (df_trade_pivot["Short"] + df_trade_pivot["missing_premium"]) / df_trade_pivot["Short"],
            (df_trade_pivot["Long"] + df_trade_pivot["missing_premium"]) / df_trade_pivot["Long"],
        )
        df_trades_cp = df_trades_cp.merge(
            df_trade_pivot.reset_index()[["entry_date", "underlying_security_id", "scaling_factor", "missing_premium"]],
            on=["entry_date", "underlying_security_id"],
            how="left",
        )
        df_trades_cp["weight"] = np.where(
            ((df_trades_cp["missing_premium"] < 0) & (df_trades_cp["weight"] < 0)) | ((df_trades_cp["missing_premium"] > 0) & (df_trades_cp["weight"] > 0)),
            df_trades_cp["weight"] * df_trades_cp["scaling_factor"],
            df_trades_cp["weight"],
        )
        return df_trades_cp

    @classmethod
    def _hedge_trades(cls, df_trades: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """Hook adding hedging positions to the trades previously generated. No hedge by default."""
        return df_trades


class OptionTrade(OptionTradeABC):
    pass


class DeltaHedgedOptionTrade(OptionTrade):
    @classmethod
    def _hedge_trades(cls, df_trades: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """Delta hedge the trades with the underlying, one hedge position per date, underlying and entry date.

        The hedge on observation date d offsets the delta of the positions that are still alive on the next trading day
        (d < expiration_date), it is applied from d + 1 business day by the backtester like any other position.

        Args:
            df_trades: Trade DataFrame from `_generate_trades`, with option greeks.

        Returns:
            Same as input with additional rows holding the delta hedge position (security_id is the underlying).
        """
        logging.info("Applying delta hedging to df_trades")
        df_live = df_trades[df_trades["date"] < df_trades["expiration_date"]]
        df_hedge = df_live.assign(delta_exposure=df_live["delta"] * df_live["weight"]).groupby(_HEDGE_GROUP, as_index=False)["delta_exposure"].sum()
        df_hedge["security_id"] = df_hedge["underlying_security_id"]
        df_hedge["leg_name"] = "DELTA_HEDGING"
        df_hedge["weight"] = -df_hedge.pop("delta_exposure")
        return pd.concat([df_trades, df_hedge], ignore_index=True).sort_values(["date", "security_id"]).reset_index(drop=True)


class DeltaGammaHedgedOptionTrade(DeltaHedgedOptionTrade):
    @classmethod
    def _hedge_trades(cls, df_trades: pd.DataFrame, *, df_options: pd.DataFrame, hedging_leg: OptionLegSpec, **kwargs) -> pd.DataFrame:
        """Gamma hedge the trades with an option, then delta hedge everything with the underlying.

        On each entry date, `hedging_leg` selects the hedging option (underlying, maturity, strike rules), which is then kept until it expires.
        Its quantity is re-computed every day to cancel the gamma of the positions entered the same day:
        quantity = - sum(weight_i * gamma_i) / gamma_hedge. The `weight` and `rebal_week_day` of `hedging_leg` are therefore ignored.
        The hedging option should expire after the hedged options, otherwise the trades are left unhedged once it expires.
        """
        logging.info("Applying gamma-delta hedging to df_trades")
        df_live = df_trades[
            (df_trades["date"] < df_trades["expiration_date"]) & (df_trades["underlying_security_id"] == hedging_leg["underlying_security_id"])
        ]
        df_book_gamma = df_live.assign(gamma_exposure=df_live["gamma"] * df_live["weight"]).groupby(_HEDGE_GROUP, as_index=False)["gamma_exposure"].sum()

        entry_weekdays = sorted(df_trades["entry_date"].dt.day_of_week.unique())
        leg = {**hedging_leg, "weight": 1.0, "leg_name": "GAMMA_HEDGING", "rebal_week_day": entry_weekdays}
        df_hedge = cls._generate_trades(df_trades["date"].min(), df_trades["date"].max(), df_options, [leg])
        df_hedge = df_hedge[(df_hedge["date"] < df_hedge["expiration_date"]) & (df_hedge["gamma"] > 0)].merge(df_book_gamma, on=_HEDGE_GROUP)
        df_hedge["weight"] = -df_hedge.pop("gamma_exposure") / df_hedge["gamma"]
        if len(df_hedge) < len(df_book_gamma):
            logging.warning(
                "Gamma hedge missing for %s of %s (date, entry date) books: no valid hedging option.",
                len(df_book_gamma) - len(df_hedge),
                len(df_book_gamma),
            )
        return super()._hedge_trades(pd.concat([df_trades, df_hedge], ignore_index=True))


def _build_variance_strip(df_options: pd.DataFrame, rebal_week_day: list[int], price_col: Optional[str] = None, **maturity_kwargs) -> pd.DataFrame:
    """Select the options of the variance swap strip, for each date, underlying and expiration.

    K0 is the first listed strike at or below the forward F (the spot is used when there is no `forward` column). Puts are kept for
    K <= K0 and calls for K >= K0, so that the put and the call are both held at K0 (half of the weight each). The relative weight of
    a strike is dK / K^2 with dK = (K_{i+1} - K_{i-1}) / 2 (one sided at the edges), computed on the unique strikes.

    Args:
        df_options: Option data.
        rebal_week_day: Weekdays (0 = Monday) kept.
        price_col: If given, options whose price in this column is not strictly positive are dropped before the strip is built.
        **maturity_kwargs: Passed to `select_closest_maturity` (`day_to_expiry_target`).

    Returns:
        The selected options with the extra columns `_forward`, `_k0`, `strike_spacing` and `_relative_weight`.
    """
    df_selected = select_closest_maturity(df_options, **maturity_kwargs)
    df_selected = df_selected[df_selected["date"].dt.day_of_week.isin(rebal_week_day)].copy()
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
        rebal_week_day = coerce_to_list(leg.pop("rebal_week_day", 1))
        check_is_true(all(0 <= rebal <= 4 for rebal in rebal_week_day), "Error, provide a rebalance week day among {0,1,2,3,4}")
        logging.info("Selecting options for leg: VARIANCE SWAP using the rules:\n%s", leg)
        df_selected = _build_variance_strip(df_options, rebal_week_day, **leg)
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
        leg: The variance swap leg, only `day_to_expiry_target` is used. `weight`, `strike_spacing` and `rebal_week_day` are ignored,
            the strike is computed every day.
        style: `standard` or `vix`.
        price_col: Option price column, `close` by default.

    Returns:
        One row per date, underlying and expiration with `day_to_expiration`, `maturity`, `forward`, `k0`, `fair_variance`
        (annualised variance strike) and `fair_volatility` (its square root, floored at 0).
    """
    check_is_true(style in ("standard", "vix"), "Error, style must be 'standard' or 'vix'.")
    leg = deepcopy(leg)
    for key in ("weight", "strike_spacing", "rebal_week_day"):
        leg.pop(key, None)
    df_strip = _build_variance_strip(df_options, [0, 1, 2, 3, 4], price_col=price_col, **leg)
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
    df_strike["fair_volatility"] = np.sqrt(df_strike["fair_variance"].clip(lower=0.0))
    return df_strike[[*_STRIP_GROUP, "day_to_expiration", "maturity", "forward", "k0", "fair_variance", "fair_volatility"]]
