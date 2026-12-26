import logging
from typing import Any, Optional, Self

import numpy as np
import pandas as pd
from tqdm import tqdm

from investment_lab.util import check_is_true
from investment_lab.dataframe import ffill_long_format


class StrategyBacktester:
    _BACKTEST_COLS = ["date", "security_id", "entry_date", "leg_name", "weight", "underlying_security_id"]
    _PNL_COLS = [
        "pnl",
        "delta_pnl",
        "gamma_pnl",
        "theta_pnl",
        "vega_pnl",
        "vanna_pnl",
        "volga_pnl",
        "residual_pnl",
        "leverage",
        "cashflow",
    ]

    def __init__(self, df_positions: pd.DataFrame) -> None:
        missing_cols = set(self._BACKTEST_COLS).difference(df_positions.columns)
        check_is_true(len(missing_cols) == 0, f"Positions data is missing required columns: {missing_cols}")
        check_is_true(len(df_positions) > 2, "Positions data is empty or too small to run backtest.")

        self._df_positions = df_positions[self._BACKTEST_COLS]
        self._is_backtested = False
        self._df_pnl = pd.DataFrame()
        self._df_nav = pd.DataFrame()
        self._df_metainfo = pd.DataFrame()
        self._df_drifted_positions = pd.DataFrame()

    def compute_backtest(self, df_options: pd.DataFrame, tcost_args: Optional[dict[str, Any]] = None) -> Self:
        df_positions_raw = self._preprocess_positions(self._df_positions[self._BACKTEST_COLS], df_options)

        tcost_args = tcost_args or {}
        df_positions = self.apply_tcost(df_positions_raw, **tcost_args).sort_values(["security_id", "date"])

        logging.info("Computing period to period difference, for P&L calculations.")
        df_positions["dv"] = df_positions.groupby(["security_id"])["close"].diff().fillna(0)
        df_positions["dsigma"] = df_positions.groupby(["security_id"])["implied_volatility"].diff().fillna(0)
        df_positions["dS"] = df_positions.groupby(["security_id"])["underlying_price"].diff().fillna(0)
        df_positions["dt"] = df_positions.groupby(["security_id"])["date"].diff().dt.days / 365.25
        logging.info("Append previous period greeks for P&L calculations.")
        df_positions["prev_theta"] = df_positions.groupby("security_id")["theta"].shift(1).ffill().bfill()
        df_positions["prev_gamma"] = df_positions.groupby("security_id")["gamma"].shift(1).ffill().bfill()
        df_positions["prev_delta"] = df_positions.groupby("security_id")["delta"].shift(1).ffill().bfill()
        df_positions["prev_vega"] = df_positions.groupby("security_id")["vega"].shift(1).ffill().bfill()
        df_positions["prev_volga"] = df_positions.groupby("security_id")["volga"].shift(1).ffill().bfill()
        df_positions["prev_vanna"] = df_positions.groupby("security_id")["vanna"].shift(1).ffill().bfill()
        df_positions["obs_date"] = df_positions["entry_date"].apply(lambda x: x - pd.Timedelta(days=1))
        df_pnl = pd.DataFrame([[0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], columns=self._PNL_COLS, index=[df_positions["date"].min() - pd.Timedelta(days=1)])
        df_nav = pd.DataFrame([[1]], columns=["NAV"], index=[df_positions["date"].min() - pd.Timedelta(days=1)])
        logging.info("Starting backtest computation over %s unique dates.", len(df_positions["date"].unique()))

        drifted_positions = []
        for d in tqdm(df_positions["date"].sort_values().unique()):
            df_day = df_positions[df_positions["date"] == d].copy()
            df_day = df_day.merge(df_nav, left_on="obs_date", right_index=True, how="left")
            df_day["scaled_weight"] = (df_day["weight"] * df_day["NAV"]).fillna(df_day["weight"])
            df_day["pnl"] = df_day["scaled_weight"] * df_day["dv"]
            df_day["delta_pnl"] = df_day["scaled_weight"] * df_day["dS"] * df_day["prev_delta"]
            # df_day["delta_hedging_position"] = -df_day["scaled_weight"] * df_day["prev_delta"]
            df_day["gamma_pnl"] = 0.5 * df_day["scaled_weight"] * df_day["dS"] ** 2 * df_day["prev_gamma"]
            df_day["theta_pnl"] = df_day["scaled_weight"] * df_day["dt"] * df_day["prev_theta"]
            df_day["vega_pnl"] = df_day["scaled_weight"] * df_day["dsigma"] * df_day["prev_vega"]
            df_day["vanna_pnl"] = df_day["scaled_weight"] * df_day["dS"] * df_day["dsigma"] * df_day["prev_vanna"]
            df_day["volga_pnl"] = 0 #df_day["scaled_weight"] * (df_day["dsigma"] ** 2) * df_day["prev_volga"]
            df_day["residual_pnl"] = (
                df_day["pnl"]
                - df_day["delta_pnl"]
                - df_day["gamma_pnl"]
                - df_day["theta_pnl"]
                - df_day["vega_pnl"]
                - df_day["volga_pnl"]
                - df_day["vanna_pnl"]
            )
            df_day["leverage"] = df_day["scaled_weight"] * df_day["underlying_price"]
            df_day["cashflow"] = 0.0
            df_day["cashflow"] = df_day["cashflow"].astype(float)
            filter_in = df_day["entry_date"] == df_day["date"]
            filter_out = df_day["expiration_date"] == df_day["date"]

            df_day.loc[filter_in, "cashflow"] = (-df_day.loc[filter_in, "scaled_weight"] * df_day.loc[filter_in, "close"]).astype(float)
            df_day.loc[filter_out, "cashflow"] = (df_day.loc[filter_out, "scaled_weight"] * df_day.loc[filter_out, "close"]).astype(float)

            df_pnl = pd.concat([df_pnl, df_day.groupby("date")[self._PNL_COLS].sum()])
            if d not in df_nav.index:
                # Find latest available.
                latest_nav = df_nav[df_nav.index == df_nav.index.max()].iloc[0]
            else:
                latest_nav = df_nav.loc[d]
            df_nav.loc[d] = latest_nav + df_pnl.loc[d, "pnl"]
            drifted_positions.append(df_day)

        logging.info("Backtest computation completed.")
        self._is_backtested = True
        self._df_pnl = df_pnl.drop(columns=["leverage", "cashflow"]).copy()
        self._df_nav = df_nav.copy()
        self._df_metainfo = df_pnl[["leverage", "cashflow"]].copy()
        self._df_drifted_positions = pd.concat(drifted_positions).reset_index(drop=True)
        return self

    @staticmethod
    def _preprocess_positions(df_positions: pd.DataFrame, df_options: pd.DataFrame) -> pd.DataFrame:
        """Extend the position dataframe with option info + date shifting"""
        logging.info("Shifting +1 business to ensure valid trading result.")
        df_positions_cp = df_positions.copy()
        df_positions_cp["date"] = df_positions_cp["date"].apply(lambda x: x + pd.offsets.BDay(1))
        start, end = df_positions_cp["date"].min(), df_positions_cp["date"].max()
        tickers = df_positions_cp["underlying_security_id"].unique().tolist()
        df_spot = (
            df_options.groupby(["date", "underlying_security_id"], group_keys=False)
            .apply(
                lambda x: pd.Series(
                    {
                        "underlying_price": x["underlying_price"].iloc[0],
                        "bid": x["underlying_price"].iloc[0],
                        "ask": x["underlying_price"].iloc[0],
                        "close": x["underlying_price"].iloc[0],
                        "delta": 1,
                    }
                )
            )
            .reset_index()
        )
        df_spot["security_id"] = df_spot["underlying_security_id"]
        df_options_spot = df_options.copy()
        # df_options_spot = pd.concat([df_options, df_spot])
        df_positions_extended = df_positions_cp.merge(df_options_spot, how="left", on=["underlying_security_id", "security_id", "date"])
        # To ensure not trade after expiration
        df_positions_extended = df_positions_extended[
            (df_positions_extended["date"] <= df_positions_extended["expiration_date"]) | df_positions_extended["expiration_date"].isna()
        ]
        return ffill_long_format(df_positions_extended, id_col="security_id", date_col="date")

    @classmethod
    def apply_tcost(cls, df_positions: pd.DataFrame, **kwargs) -> pd.DataFrame:
        logging.info("No transaction cost applied here.")
        return df_positions

    @property
    def pnl(self) -> pd.DataFrame:
        check_is_true(self._is_backtested, "Backtest has not been run yet. Call 'compute_backtest' method first.")
        return self._df_pnl

    @property
    def nav(self) -> pd.DataFrame:
        check_is_true(self._is_backtested, "Backtest has not been run yet. Call 'compute_backtest' method first.")
        return self._df_nav

    @property
    def metainfo(self) -> pd.DataFrame:
        check_is_true(self._is_backtested, "Backtest has not been run yet. Call 'compute_backtest' method first.")
        return self._df_metainfo

    @property
    def drifted_positions(self) -> pd.DataFrame:
        check_is_true(self._is_backtested, "Backtest has not been run yet. Call 'compute_backtest' method first.")
        return self._df_drifted_positions

    def __del__(self):
        logging.info("Deleting StrategyBacktest instance and freeing up memory.")
        self._df_positions = pd.DataFrame()
        self._df_pnl = pd.DataFrame()
        self._df_nav = pd.DataFrame()
        self._df_metainfo = pd.DataFrame()
        self._df_drifted_positions = pd.DataFrame()


class BacktesterBidAskFromData(StrategyBacktester):
    def __init__(self, df_positions: pd.DataFrame) -> None:
        super().__init__(df_positions)

    @classmethod
    def apply_tcost(cls, df_positions: pd.DataFrame, **kwargs) -> pd.DataFrame:
        logging.info("Assigning bid ask spread from data on transaction dates.")
        df_positions_cp = df_positions.copy()
        trade_in_filter = df_positions_cp["entry_date"] == df_positions_cp["date"]
        trade_out_filter = df_positions_cp["expiration_date"] == df_positions_cp["date"]
        short_position_filter = df_positions_cp["weight"] < 0
        long_position_filter = ~short_position_filter

        df_positions_cp["close"] = np.where(trade_in_filter & short_position_filter, df_positions_cp["bid"], df_positions_cp["close"])
        df_positions_cp["close"] = np.where(trade_out_filter & short_position_filter, df_positions_cp["ask"], df_positions_cp["close"])
        df_positions_cp["close"] = np.where(trade_in_filter & long_position_filter, df_positions_cp["ask"], df_positions_cp["close"])
        df_positions_cp["close"] = np.where(trade_out_filter & long_position_filter, df_positions_cp["bid"], df_positions_cp["close"])
        return df_positions_cp
