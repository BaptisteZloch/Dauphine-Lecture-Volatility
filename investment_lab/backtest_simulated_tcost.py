import logging
from enum import Enum
from typing import Union

import numpy as np
import pandas as pd

from investment_lab.backtest import StrategyBacktester
from investment_lab.util import check_is_true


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
