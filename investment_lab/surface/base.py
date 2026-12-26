import logging
from abc import ABC, abstractmethod
from typing import Callable, Self

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from investment_lab.util import check_is_true

_LOG_MONEYNESS_GRID = np.linspace(-1.0, 1.0, 41)


class VolSmoother(ABC):
    def __init__(self, initial_params: tuple):
        self._params = initial_params

    @property
    def params(self) -> tuple:
        return self._params

    def fit_transform(
        self,
        forward: float | pd.Series | np.ndarray,
        strike: pd.Series | np.ndarray,
        time_to_maturities: pd.Series | np.ndarray | float,
        market_implied_vols: pd.Series | np.ndarray,
        **kwargs,
    ) -> pd.Series | np.ndarray:
        return self.fit(forward=forward, strike=strike, time_to_maturities=time_to_maturities, market_implied_vols=market_implied_vols, **kwargs).transform(
            forward=forward, strike=strike, time_to_maturities=time_to_maturities, **kwargs
        )

    def fit(
        self,
        forward: float | pd.Series | np.ndarray,
        strike: pd.Series | np.ndarray,
        time_to_maturities: pd.Series | np.ndarray | float,
        market_implied_vols: pd.Series | np.ndarray,
        **kwargs,
    ) -> Self:
        forward = np.asarray(forward)
        time_to_maturities = np.asarray(time_to_maturities)
        check_is_true(market_implied_vols.shape == strike.shape, "market_implied_vols and strike must have the same shape.")
        check_is_true(
            np.isnan(forward).sum() == 0 and np.isnan(time_to_maturities).sum() == 0 and np.isnan(strike).sum() == 0,
            "Forward, time to maturities, and strike must not contain NaN values.",
        )
        return self._fit(forward=forward, strike=strike, time_to_maturities=time_to_maturities, market_implied_vols=market_implied_vols, **kwargs)

    @abstractmethod
    def _fit(
        self,
        forward: pd.Series | np.ndarray,
        strike: pd.Series | np.ndarray,
        time_to_maturities: pd.Series | np.ndarray,
        market_implied_vols: pd.Series | np.ndarray,
        **kwargs,
    ) -> Self:
        raise NotImplementedError

    def transform(
        self, forward: float | pd.Series | np.ndarray, strike: pd.Series | np.ndarray, time_to_maturities: pd.Series | np.ndarray | float, **kwargs
    ) -> pd.Series | np.ndarray:
        return self._implied_vol(self._params, np.asarray(forward), np.asarray(strike), np.asarray(time_to_maturities))

    @abstractmethod
    def _implied_vol(self, params: tuple, forward: np.ndarray, strike: np.ndarray, time_to_maturities: np.ndarray) -> np.ndarray:
        """Implied volatility for explicit parameters, so that calibration never mutates the smoother."""
        raise NotImplementedError

    def _calibrate(self, loss: Callable[[np.ndarray], float], bounds: list[tuple], constraints: tuple | dict = ()) -> Self:
        result = minimize(loss, self._params, method="SLSQP", bounds=bounds, constraints=constraints, options={"maxiter": 1000, "ftol": 1e-14})
        if not result.success:
            logging.warning("%s calibration did not converge: %s", type(self).__name__, result.message)
        self._params = tuple(result.x)
        logging.info("Fitted %s parameters: %s", type(self).__name__, self._params)
        return self

    def _butterfly_constraint(self, forward: np.ndarray, strike: np.ndarray, time_to_maturities: np.ndarray) -> dict:
        """Inequality g(k) >= 0 (Durrleman condition, no butterfly arbitrage) on a log-moneyness grid for every (forward, maturity) slice."""
        f, _, t = np.broadcast_arrays(forward, np.asarray(strike), time_to_maturities)
        slices = np.unique(np.column_stack([f.ravel(), t.ravel()]), axis=0)
        fwd, mat = slices[:, :1], slices[:, 1:]
        k = _LOG_MONEYNESS_GRID[None, :]
        h = 1e-3

        def total_variance(params: tuple, shift: float) -> np.ndarray:
            vol = self._implied_vol(params, fwd, fwd * np.exp(k + shift), mat)
            return np.maximum(vol**2 * mat, 1e-12)

        def g(params: tuple) -> np.ndarray:
            w, w_up, w_dn = total_variance(params, 0.0), total_variance(params, h), total_variance(params, -h)
            w1 = (w_up - w_dn) / (2 * h)
            w2 = (w_up - 2 * w + w_dn) / h**2
            return np.nan_to_num(((1 - k * w1 / (2 * w)) ** 2 - w1**2 / 4 * (1 / w + 0.25) + w2 / 2).ravel(), nan=-1.0)

        return {"type": "ineq", "fun": g}
