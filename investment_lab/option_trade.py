import logging
from abc import ABC, abstractmethod
from copy import deepcopy
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

from investment_lab.dataclass import OptionLegSpec, VarianceSwapLegSpec
from investment_lab.option_selection import select_options, select_closest_maturity
from investment_lab.util import check_is_true
from investment_lab.dataframe import expend_date_range_to_long, ffill_long_format


class OptionTradeABC(ABC):
    _REQUIRED_COLUMNS = [
        "date",
        "option_id",
        "expiration",
        "delta",
        "strike",
        "moneyness",
        "call_put",
        "spot",
        "ticker",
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

        Args:
            start_date (datetime): Start date
            end_date (datetime): Start date
            tickers (list[str] | str): Tickers of the underliers
            legs (list[OptionLegSpec]): List of leg definition
            cost_neutral (bool, optional): WHether to neutralize the cost between legs. Defaults to False.
            hedging_args (Optional[dict], optional): dictionnary if argument to be passed to the function `_hedge_trades`.
            Defaults to None.

        Returns:
            pd.DataFrame: Dataframe with trade information:
            ['date', 'option_id', 'entry_date', 'leg_name', 'weight', 'ticker']
            The result assume the observation date is the date. To correctly represent position one should add + 1 business day
            to the date column before adding the trade information.
        """
        missing_cols = set(cls._REQUIRED_COLUMNS).difference(df_options.columns)
        check_is_true(
            len(missing_cols) == 0,
            f"Option data is missing required columns: {missing_cols}",
        )
        min_date, max_date = df_options["date"].min(), df_options["date"].max()
        check_is_true(
            min_date <= start_date and max_date >= end_date,
            f"Option data is missing some date coverage, adapt start and end.",
        )
        df_trades_daily = cls._generate_trades(
            start_date,
            end_date,
            df_options=df_options,
            legs=legs,
            cost_neutral=cost_neutral,
        )
        hedging_args = hedging_args or {}
        return cls._hedge_trades(df_trades_daily, **hedging_args)[["date", "option_id", "entry_date", "leg_name", "weight", "ticker"]]

    @classmethod
    def _generate_trades(
        cls,
        start_date: datetime,
        end_date: datetime,
        df_options: pd.DataFrame,
        legs: list[OptionLegSpec],
        cost_neutral: bool = False,
    ) -> pd.DataFrame:
        """Generate trade for main option selection, excluding delta hedging or gamma hedging/overlay.

        Args:
            start_date (datetime): Start date
            end_date (datetime): Start date
            tickers (list[str] | str): Tickers of the underliers
            legs (list[OptionLegSpec]): List of leg definition
            cost_neutral (bool, optional): WHether to neutralize the cost between legs. Defaults to False.

        Returns:
            pd.DataFrame: _description_
        """
        df_trades = cls._select_options(df_options, legs, cost_neutral=cost_neutral)
        df_trades_daily = expend_date_range_to_long(df_trades, from_date_col="entry_date", to_date_col="expiration")
        df_trades_daily = df_trades_daily[["date", "option_id", "entry_date", "leg_name", "weight", "ticker"]]
        # merge back to get option data for the df_trades
        df_trades_daily = df_trades_daily.merge(df_options, on=["date", "option_id", "ticker"], how="left")
        df_trades_daily = df_trades_daily[df_trades_daily["date"].between(start_date, end_date)].copy()
        df_trades_daily = df_trades_daily.drop_duplicates(subset=["date", "leg_name", "option_id"])
        return ffill_long_format(df_trades_daily, date_col="date", id_col="option_id")

    @classmethod
    def _select_options(
        cls,
        df_options: pd.DataFrame,
        legs: list[OptionLegSpec],
        cost_neutral: bool = False,
    ) -> pd.DataFrame:
        df_list = []
        for leg in deepcopy(legs):
            leg_name = leg.pop("leg_name", "")
            weight = leg.pop("weight", np.nan)
            rebal_week_day = leg.pop("rebal_week_day", 1)
            check_is_true(
                np.all([0 <= rebal <= 4 for rebal in rebal_week_day]),
                "Error, provide a rebalance week day among {0,1,2,3,4}",
            )
            logging.info("Selecting options for leg: %s using the rules:\n%s", leg_name, leg)
            selected_option_df = select_options(df_options, **leg)
            selected_option_df["leg_name"] = leg_name
            selected_option_df["weight"] = (weight / selected_option_df["spot"].where(selected_option_df["spot"] != 0, np.nan)).ffill()
            selected_option_df = selected_option_df[selected_option_df["date"].dt.day_of_week.isin(rebal_week_day)]
            df_list.append(selected_option_df.rename(columns={"date": "entry_date"}))

        df = pd.concat(df_list)
        if cost_neutral:
            df = cls._neutralize_cost(df)

        return df[["entry_date", "option_id", "expiration", "leg_name", "weight", "ticker"]].drop_duplicates(subset=["entry_date", "leg_name", "ticker"])

    @classmethod
    def _neutralize_cost(cls, df_trades: pd.DataFrame) -> pd.DataFrame:
        logging.info("Adjusting weights to make the strategy cost neutral.")
        df_trades_cp = df_trades.copy()
        df_trades_cp["premium"] = df_trades_cp["weight"] * df_trades_cp["mid"]
        df_trades_cp["L/S"] = np.where(df_trades_cp["weight"] > 0, "Long", "Short")
        df_trade_pivot = df_trades_cp.pivot_table(
            index=["entry_date", "ticker"],
            columns="L/S",
            values="premium",
            aggfunc="sum",
        )
        df_trade_pivot["missing_premium"] = -df_trade_pivot["Long"] - df_trade_pivot["Short"]
        df_trade_pivot["scaling_factor"] = np.where(
            df_trade_pivot["missing_premium"] < 0,
            (df_trade_pivot["Short"] + df_trade_pivot["missing_premium"]) / df_trade_pivot["Short"],
            (df_trade_pivot["Long"] + df_trade_pivot["missing_premium"]) / df_trade_pivot["Long"],
        )
        df_trades_cp = df_trades_cp.merge(
            df_trade_pivot.reset_index()[["entry_date", "ticker", "scaling_factor", "missing_premium"]],
            on=["entry_date", "ticker"],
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
        """Delta hedge the trade previously generated.

        Args:
            df_trades: Trade DataFrame from `generate_trades`

        Returns:
            Same as input with additional row per date with the delta hedge position.
        """
        return df_trades


class OptionTrade(OptionTradeABC):
    pass


class DeltaHedgedOptionTrade(OptionTrade):
    @classmethod
    def _hedge_trades(cls, df_trades: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """Delta hedge the trade previously generated.

        Args:
            df_trades: Trade DataFrame from `generate_trades`

        Returns:
            Same as input with additional row per date with the delta hedge position.
        """
        logging.info("Applying delta hedging to df_trades")
        # When pandas groups by a column it removes that column from the
        # DataFrame passed to the apply function.  Pull the ticker out of the
        # group name tuple instead of trying to index the (now-missing) column.
        df_hedge = (
            df_trades.groupby(["date", "ticker", "entry_date"])
            .apply(
                lambda x: pd.Series(
                    {
                        # x.name is (date, ticker, entry_date)
                        "option_id": x.name[1],
                        "expiration": x["expiration"].iloc[0],
                        "leg_name": "DELTA_HEDGING",
                        "weight": -(x["delta"] * x["weight"]).sum(),
                    }
                )
            )
            .reset_index()
        )
        return pd.concat([df_trades, df_hedge], ignore_index=True).sort_values(by=["date", "option_id"]).reset_index(drop=True)


class DeltaGammaHedgedOptionTrade(DeltaHedgedOptionTrade):
    @classmethod
    def _hedge_trades(cls, df_trades: pd.DataFrame, *, hedging_leg: OptionLegSpec, **kwargs) -> pd.DataFrame:
        logging.info("Applying gamma-delta hedging to df_trades")
        start, end, tickers = (
            df_trades["date"].min(),
            df_trades["date"].max(),
            df_trades["ticker"].unique().tolist(),
        )
        df_gamma_hedge = cls._generate_trades(
            cost_neutral=False,
            end_date=end,
            start_date=start,
            tickers=tickers,
            legs=[hedging_leg],
        )
        df_gamma_hedged_trades = pd.concat([df_trades, df_gamma_hedge], ignore_index=True)
        return super()._hedge_trades(df_gamma_hedged_trades)


class VarianceSwap(OptionTrade):
    @classmethod
    def _select_options(cls, df_options: pd.DataFrame, legs: list[VarianceSwapLegSpec], **kwargs) -> pd.DataFrame:
        df_list = []
        check_is_true(len(legs) == 1, "Error a VarianceSwap class can only handle 1 leg.")
        for leg in deepcopy(legs):
            leg_name = "VARIANCE SWAP"
            weight = leg.pop("weight", np.nan)
            strike_spacing = leg.pop("strike_spacing", np.nan)
            rebal_week_day = leg.pop("rebal_week_day", 1)
            check_is_true(
                np.all([0 <= rebal <= 4 for rebal in rebal_week_day]),
                "Error, provide a rebalance week day among {0,1,2,3,4}",
            )
            logging.info("Selecting options for leg: %s using the rules:\n%s", leg_name, leg)
            selected_option_df = select_closest_maturity(df_options, **leg)
            selected_option_df: pd.DataFrame = selected_option_df.loc[
                ((selected_option_df["call_put"] == "P") & (selected_option_df["moneyness"] <= 1.0))
                | ((selected_option_df["call_put"] == "C") & (selected_option_df["moneyness"] >= 1.0))
            ]
            selected_option_df["leg_name"] = leg_name

            selected_option_df_pvt = (
                selected_option_df.pivot_table(
                    index=["date", "expiration", "strike", "option_id"],
                    columns="call_put",
                    values="mid",
                )
                .reset_index()
                .sort_values("strike")
            )

            selected_option_df_pvt["dK"] = selected_option_df_pvt["strike"].diff()
            selected_option_df_pvt["weight_C"] = ((selected_option_df_pvt["dK"] / 2)) / selected_option_df_pvt["strike"] ** 2
            selected_option_df_pvt["weight_P"] = ((selected_option_df_pvt["dK"] / 2)) / selected_option_df_pvt["strike"] ** 2
            selected_option_df_pvt["weight"] = selected_option_df_pvt["weight_P"].fillna(selected_option_df_pvt["weight_C"])
            selected_option_df_pvt = selected_option_df_pvt[["date", "option_id", "weight"]]
            selected_option_df = selected_option_df.merge(selected_option_df_pvt, on=["date", "option_id"])
            selected_option_df = selected_option_df.loc[selected_option_df["date"].dt.day_of_week.isin(rebal_week_day)]

            selected_option_df_norm = (
                selected_option_df.groupby("date")
                .apply(lambda df_group: cls._normalize_strike_weights(df_group, target_weight=weight))
                .reset_index(drop=False)
            )
            df_list.append(selected_option_df_norm.rename(columns={"date": "entry_date"}))

        df = pd.concat(df_list)
        return df[["entry_date", "option_id", "expiration", "leg_name", "weight", "ticker"]]

    @classmethod
    def _normalize_strike_weights(cls, df_group: pd.DataFrame, target_weight: float) -> pd.DataFrame:
        spot = df_group["spot"].iloc[0]
        strike_weight_sum = df_group["weight"].sum()
        target_size = target_weight / spot
        if strike_weight_sum > 0:
            normalization_factor = target_size / strike_weight_sum
            df_group["weight"] = df_group["weight"] * normalization_factor
        else:
            df_group["weight"] = 0

        return df_group
