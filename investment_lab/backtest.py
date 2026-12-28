import logging
from enum import Enum
from typing import Any, Optional, Self, Union

import numpy as np
import pandas as pd
from tqdm import tqdm

from investment_lab.dataframe import ffill_long_format
from investment_lab.util import check_is_true

_POSITION_KEYS = ["security_id", "entry_date", "leg_name"]
_GREEKS = ["delta", "gamma", "theta", "vega", "vanna", "volga"]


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
        """Run the backtest.

        Each position (security_id, entry_date, leg_name) is entered at the close of its entry date (observation date + 1 business day)
        with a quantity `weight * NAV` where NAV is the NAV at that close, and earns the close-to-close P&L from the next day on.
        """
        df_positions_raw = self._preprocess_positions(self._df_positions[self._BACKTEST_COLS], df_options)
        df_positions = self.apply_tcost(df_positions_raw, **(tcost_args or {}))
        df_positions = self._add_period_changes(df_positions)

        logging.info("Starting backtest computation over %s unique dates.", df_positions["date"].nunique())
        first_date = df_positions["date"].min() - pd.Timedelta(days=1)
        nav = 1.0
        nav_at_entry: dict[pd.Timestamp, float] = {}
        pnl_rows, nav_rows, drifted_positions = [], [], []
        for d, df_day in tqdm(df_positions.groupby("date", sort=True)):
            df_day = df_day.copy()
            # Positions entered before today are already scaled, today's new positions have a zero P&L.
            known_scale = df_day["entry_date"].map(nav_at_entry)
            nav += float((known_scale.fillna(0.0) * df_day["weight"] * df_day["dv"]).sum())
            for entry_date in df_day.loc[known_scale.isna(), "entry_date"].unique():
                nav_at_entry[entry_date] = nav
            df_day["nav_at_entry"] = df_day["entry_date"].map(nav_at_entry)
            df_day["scaled_weight"] = df_day["weight"] * df_day["nav_at_entry"]
            df_day = self._compute_daily_pnl(df_day)

            pnl_rows.append(df_day[self._PNL_COLS].sum().rename(d))
            nav_rows.append(pd.Series({"NAV": nav}, name=d))
            drifted_positions.append(df_day)

        logging.info("Backtest computation completed.")
        df_pnl = pd.concat([pd.DataFrame(0.0, columns=self._PNL_COLS, index=[first_date]), pd.DataFrame(pnl_rows)])
        df_nav = pd.concat([pd.DataFrame({"NAV": [1.0]}, index=[first_date]), pd.DataFrame(nav_rows)])
        self._is_backtested = True
        self._df_pnl = df_pnl.drop(columns=["leverage", "cashflow"])
        self._df_nav = df_nav
        self._df_metainfo = df_pnl[["leverage", "cashflow"]].copy()
        self._df_drifted_positions = pd.concat(drifted_positions).reset_index(drop=True)
        return self

    @staticmethod
    def _add_period_changes(df_positions: pd.DataFrame) -> pd.DataFrame:
        """Period to period market changes and previous period greeks, computed along each position so that
        overlapping positions on the same security never contaminate each other and the first day of a position has no P&L."""
        logging.info("Computing period to period difference, for P&L calculations.")
        df_positions = df_positions.sort_values([*_POSITION_KEYS, "date"]).reset_index(drop=True)
        grouped = df_positions.groupby(_POSITION_KEYS)
        df_positions["dv"] = grouped["close"].diff()
        # Implied volatility is not defined (reported as 0) on and after expiry: no vol move there.
        implied_vol, previous_implied_vol = df_positions["implied_volatility"], grouped["implied_volatility"].shift(1)
        df_positions["dsigma"] = (implied_vol - previous_implied_vol).where((implied_vol > 0) & (previous_implied_vol > 0))
        df_positions["dS"] = grouped["underlying_price"].diff()
        df_positions["dt"] = grouped["date"].diff().dt.days / 365.25
        for greek in _GREEKS:
            df_positions[f"prev_{greek}"] = grouped[greek].shift(1)
        change_cols = ["dv", "dsigma", "dS", "dt", *[f"prev_{greek}" for greek in _GREEKS]]
        df_positions[change_cols] = df_positions[change_cols].fillna(0.0)
        # Quantity held just before / after the trades done at each close: a row's weight earns the P&L of that day,
        # so it has to be in place at the previous close. The last row of a position closes it, unless the backtest simply ends.
        next_weight = grouped["weight"].shift(-1)
        is_open_at_end = (df_positions["date"] == df_positions["date"].max()) & ~(df_positions["expiration_date"] <= df_positions["date"])
        df_positions["weight_before"] = df_positions["weight"].where(grouped.cumcount() > 0, 0.0)
        df_positions["weight_after"] = next_weight.fillna(df_positions["weight"].where(is_open_at_end, 0.0))
        return df_positions

    @staticmethod
    def _compute_daily_pnl(df_day: pd.DataFrame) -> pd.DataFrame:
        """P&L and its Taylor attribution (delta, gamma, theta, vega, vanna, volga) for one day. Greeks are those of the previous day."""
        weight = df_day["scaled_weight"]
        df_day["pnl"] = weight * df_day["dv"]
        df_day["delta_pnl"] = weight * df_day["dS"] * df_day["prev_delta"]
        df_day["gamma_pnl"] = 0.5 * weight * df_day["dS"] ** 2 * df_day["prev_gamma"]
        df_day["theta_pnl"] = weight * df_day["dt"] * df_day["prev_theta"]
        df_day["vega_pnl"] = weight * df_day["dsigma"] * df_day["prev_vega"]
        df_day["vanna_pnl"] = weight * df_day["dS"] * df_day["dsigma"] * df_day["prev_vanna"]
        df_day["volga_pnl"] = 0.5 * weight * df_day["dsigma"] ** 2 * df_day["prev_volga"]
        explained = df_day[["delta_pnl", "gamma_pnl", "theta_pnl", "vega_pnl", "vanna_pnl", "volga_pnl"]].sum(axis=1)
        df_day["residual_pnl"] = df_day["pnl"] - explained
        df_day["leverage"] = weight * df_day["underlying_price"]
        # Cash paid when the quantity increases (entry, rebalancing of hedges), cash received when it decreases (hedge, exit).
        df_day["cashflow"] = (-(df_day["weight_after"] - df_day["weight_before"]) * df_day["nav_at_entry"] * df_day["close"]).astype(float)
        return df_day

    @staticmethod
    def _preprocess_positions(df_positions: pd.DataFrame, df_options: pd.DataFrame) -> pd.DataFrame:
        """Extend the position dataframe with market data and shift dates by 1 business day.

        Positions are selected on the close of day d and traded on the close of d + 1 business day, so both `date` and `entry_date` are shifted.
        Rows whose security_id is an underlying (delta hedge) are priced with the underlying price.
        """
        logging.info("Shifting +1 business to ensure valid trading result.")
        df_positions_cp = df_positions.copy()
        df_positions_cp["date"] = df_positions_cp["date"] + pd.offsets.BDay(1)
        df_positions_cp["entry_date"] = df_positions_cp["entry_date"] + pd.offsets.BDay(1)
        is_underlying = df_positions_cp["security_id"] == df_positions_cp["underlying_security_id"]
        merge_keys = ["underlying_security_id", "security_id", "date"]
        df_extended = pd.concat(
            [
                df_positions_cp[~is_underlying].merge(df_options, how="left", on=merge_keys),
                df_positions_cp[is_underlying].merge(StrategyBacktester._underlying_market_data(df_options), how="left", on=merge_keys),
            ],
            ignore_index=True,
        )
        market_cols = [col for col in df_extended.columns if col not in StrategyBacktester._BACKTEST_COLS]
        df_extended = ffill_long_format(df_extended, id_col=_POSITION_KEYS, date_col="date", ffill_cols=market_cols)
        # To ensure not trade after expiration (done after the forward fill: an expired contract has no quote anymore)
        return df_extended[(df_extended["date"] <= df_extended["expiration_date"]) | df_extended["expiration_date"].isna()].reset_index(drop=True)

    @staticmethod
    def _underlying_market_data(df_options: pd.DataFrame) -> pd.DataFrame:
        """Market data of the underlyings seen as linear instruments: price as close (and bid/ask), delta 1 and no other greek."""
        df_spot = df_options.drop_duplicates(subset=["date", "underlying_security_id"])[["date", "underlying_security_id", "underlying_price"]].copy()
        df_spot["security_id"] = df_spot["underlying_security_id"]
        for price_col in [col for col in ("close", "bid", "ask") if col in df_options.columns]:
            df_spot[price_col] = df_spot["underlying_price"]
        df_spot["implied_volatility"] = 0.0
        df_spot["delta"] = 1.0
        for greek in _GREEKS[1:]:
            df_spot[greek] = 0.0
        return df_spot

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
        check_is_true({"bid", "ask"} <= set(df_positions.columns), "Option data must contain 'bid' and 'ask' columns to use bid/ask transaction costs.")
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


class SpreadType(str, Enum):
    """Unit in which the simulated bid/ask spread is expressed."""

    IMPLIED_VOL = "implied_vol"  # full spread in implied vol, e.g. 0.01 = 1 vol point
    PRICE = "price"  # full spread in price units (currency), e.g. 0.05
    PERCENT = "percent"  # full spread as a fraction of the mid price, e.g. 0.02 = 2%


class BacktesterBidAskSimulated(StrategyBacktester):
    """Backtester simulating transaction costs when the option data has no bid/ask columns.

    A symmetric bid/ask spread is built around the mid price (the `close` column) and the same
    trade convention as `BacktesterBidAskFromData` is used: trades only happen at entry and at expiry,
    buys are executed at the ask (mid + half spread), sells at the bid (mid - half spread).

    Args:
        df_positions: positions dataframe (see `StrategyBacktester`).
        spread_type: "implied_vol", "price" or "percent" (or a `SpreadType`).
        spread: FULL bid/ask spread expressed in the unit given by `spread_type`:
            - implied_vol: spread in vol (0.01 = 1 vol pt). Converted to price with vega, ie.
              half_spread_price = vega * spread / 2 (first-order approximation, `vega` must be per 1.0 of vol).
            - price: absolute spread in price units.
            - percent: spread as a fraction of the mid price (0.02 = 2%).
        underlying_percent: full spread (fraction of price) applied on underlying legs (delta hedge).
            Defaults to 0.0 (no cost on the hedge), whatever `spread_type` is.
    """

    def __init__(
        self,
        df_positions: pd.DataFrame,
        spread_type: Union[str, SpreadType] = SpreadType.PERCENT,
        spread: float = 0.0,
        underlying_percent: float = 0.0,
    ) -> None:
        super().__init__(df_positions)
        self._spread_type = SpreadType(spread_type)
        self._check_spread(spread)
        self._check_spread(underlying_percent)
        self._spread = float(spread)
        self._underlying_percent = float(underlying_percent)

    @staticmethod
    def _check_spread(spread: float) -> None:
        check_is_true(spread >= 0, "The bid/ask spread must be non negative.")

    def apply_tcost(self, df_positions: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """Override `close` by the simulated bid/ask execution price on trade dates.

        Optional kwargs `spread_type`, `spread`, `underlying_percent` override the constructor values
        (usable through `compute_backtest(..., tcost_args={...})`).
        """
        spread_type = SpreadType(kwargs.get("spread_type", self._spread_type))
        spread = float(kwargs.get("spread", self._spread))
        underlying_percent = float(kwargs.get("underlying_percent", self._underlying_percent))
        self._check_spread(spread)
        self._check_spread(underlying_percent)
        logging.info("Simulating bid ask spread (%s = %s) on transaction dates.", spread_type.value, spread)

        required = {"close"} | ({"vega"} if spread_type is SpreadType.IMPLIED_VOL else set())
        check_is_true(required <= set(df_positions.columns), f"Option data must contain {required} to simulate '{spread_type.value}' spreads.")

        df_positions_cp = df_positions.copy()
        mid = df_positions_cp["close"].astype(float)
        if spread_type is SpreadType.IMPLIED_VOL:
            half_spread = df_positions_cp["vega"].astype(float).abs() * spread / 2.0
        elif spread_type is SpreadType.PRICE:
            half_spread = pd.Series(spread / 2.0, index=df_positions_cp.index)
        else:
            half_spread = mid.abs() * spread / 2.0

        # Underlying legs (delta hedge) have their own spread, in percent of price.
        is_underlying = df_positions_cp["security_id"] == df_positions_cp["underlying_security_id"]
        half_spread = half_spread.where(~is_underlying, mid.abs() * underlying_percent / 2.0)

        trade_in = df_positions_cp["entry_date"] == df_positions_cp["date"]
        trade_out = df_positions_cp["expiration_date"] == df_positions_cp["date"]
        # +1 when buying (pay the ask), -1 when selling (receive the bid)
        side = np.sign(df_positions_cp["weight"]).replace(0, 1)
        side = np.where(trade_in, side, np.where(trade_out, -side, 0.0))

        df_positions_cp["close"] = np.maximum(mid + side * half_spread, 0.0)
        return df_positions_cp
