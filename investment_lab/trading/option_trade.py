import logging
from abc import ABC
from copy import deepcopy
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd


from investment_lab.dataclass import OptionLegSpec
from investment_lab.dataframe import expend_date_range_to_long, ffill_long_format
from investment_lab.trading.option_selection import filter_rebal_dates, select_options, weight_options
from investment_lab.util import check_is_true, coerce_to_list

_TRADE_COLS = ["date", "security_id", "entry_date", "leg_name", "weight", "underlying_security_id"]
_POSITION_KEYS = ["security_id", "entry_date", "leg_name"]
_HEDGE_GROUP = ["date", "underlying_security_id", "entry_date"]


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
            rebal_freq = leg.pop("rebal_freq")
            rebal_day = coerce_to_list(leg.pop("rebal_day"))
            logging.info("Selecting options for leg: %s using the rules:\n%s", leg_name, leg)
            option_subset = df_options[df_options["underlying_security_id"] == underlying_sec_id]
            selected_option_df = select_options(option_subset, **leg).sort_values("date")
            selected_option_df["leg_name"] = leg_name
            selected_option_df = filter_rebal_dates(selected_option_df, rebal_freq, rebal_day)
            selected_option_df = weight_options(
                selected_option_df, spot_notional=spot_notional, vega_notional=vega_notional, gamma_notional=gamma_notional
            )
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
            ((df_trades_cp["missing_premium"] < 0) & (df_trades_cp["weight"] < 0))
            | ((df_trades_cp["missing_premium"] > 0) & (df_trades_cp["weight"] > 0)),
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
        quantity = - sum(weight_i * gamma_i) / gamma_hedge. The `weight`, `rebal_freq` and `rebal_day` of `hedging_leg` are therefore ignored.
        The hedging option should expire after the hedged options, otherwise the trades are left unhedged once it expires.
        """
        logging.info("Applying gamma-delta hedging to df_trades")
        df_live = df_trades[
            (df_trades["date"] < df_trades["expiration_date"]) & (df_trades["underlying_security_id"] == hedging_leg["underlying_security_id"])
        ]
        df_book_gamma = df_live.assign(gamma_exposure=df_live["gamma"] * df_live["weight"]).groupby(_HEDGE_GROUP, as_index=False)["gamma_exposure"].sum()

        # Hedge on the weekdays of the entry dates (works for weekly and monthly books): dates without a book are dropped by the merge below.
        entry_weekdays = sorted(df_trades["entry_date"].dt.day_of_week.unique())
        leg = {**hedging_leg, "weight": 1.0, "leg_name": "GAMMA_HEDGING", "rebal_freq": "W", "rebal_day": entry_weekdays}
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
