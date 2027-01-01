import logging
from abc import ABC, abstractmethod
from typing import Callable, Self

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from investment_lab.util import check_is_true

_CONSTRAINT_GRID = np.linspace(-2.0, 2.0, 201)
_CHECK_GRID = np.linspace(-3.0, 3.0, 6001)
_HUBER_DELTA = 0.02


def huber_loss(market_vols: np.ndarray, model_vols: np.ndarray) -> float:
    """Mean Huber loss in vol points: quadratic for small errors, linear beyond 2 vol points, so bad quotes cannot dominate the fit."""
    error = np.abs(market_vols - np.nan_to_num(model_vols, nan=1e3))
    return float(np.mean(np.where(error <= _HUBER_DELTA, 0.5 * error**2, _HUBER_DELTA * (error - 0.5 * _HUBER_DELTA))))


class VolSmoother(ABC):
    def __init__(self, initial_params: tuple):
        self._params = initial_params
        self._converged = True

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
        check_is_true(market_implied_vols.shape == strike.shape, "market_implied_vols and strike must have the same shape.")
        f, k, t, v = (np.asarray(x, dtype=float).ravel() for x in np.broadcast_arrays(forward, strike, time_to_maturities, market_implied_vols))
        valid = np.isfinite([f, k, t, v]).all(axis=0) & (t > 0) & (v > 0)
        check_is_true(valid.any(), "No valid observation: need finite inputs, positive maturity and positive implied volatility.")
        if not valid.all():
            logging.info("%s: dropping %s invalid observations (NaN, zero maturity or non-positive volatility).", type(self).__name__, (~valid).sum())
        return self._fit(forward=f[valid], strike=k[valid], time_to_maturities=t[valid], market_implied_vols=v[valid], **kwargs)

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
        """Fitted implied volatilities; NaN for non-positive maturities and for every point if the last calibration failed."""
        maturities = np.asarray(time_to_maturities, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            vol = self._implied_vol(self._params, np.asarray(forward), np.asarray(strike), maturities)
        return np.where((maturities > 0) & self._converged, vol, np.nan)

    @abstractmethod
    def _implied_vol(self, params: tuple, forward: np.ndarray, strike: np.ndarray, time_to_maturities: np.ndarray) -> np.ndarray:
        """Implied volatility for explicit parameters, so that calibration never mutates the smoother."""
        raise NotImplementedError

    def _calibrate(self, loss: Callable[[np.ndarray], float], bounds: list[tuple], constraints: tuple | dict = ()) -> Self:
        result = minimize(loss, self._params, method="SLSQP", bounds=bounds, constraints=constraints, options={"maxiter": 1000, "ftol": 1e-14})
        self._converged = bool(result.success)
        if not self._converged:
            logging.warning("%s calibration did not converge: %s. Volatilities are set to NaN.", type(self).__name__, result.message)
            return self
        self._params = tuple(result.x)
        logging.info("Fitted %s parameters: %s", type(self).__name__, self._params)
        return self

    def _butterfly_density(self, params: tuple, forward: np.ndarray, strike: np.ndarray, time_to_maturities: np.ndarray, grid: np.ndarray) -> np.ndarray:
        """Durrleman g(k) for every (forward, maturity) slice on a log-moneyness grid; g >= 0 means no butterfly arbitrage."""
        f, _, t = np.broadcast_arrays(forward, np.asarray(strike), time_to_maturities)
        slices = np.unique(np.column_stack([f.ravel(), t.ravel()]), axis=0)
        fwd, mat = slices[:, :1], slices[:, 1:]
        k = grid[None, :]
        h = 1e-3

        def total_variance(shift: float) -> np.ndarray:
            vol = self._implied_vol(params, fwd, fwd * np.exp(k + shift), mat)
            return np.maximum(vol**2 * mat, 1e-12)

        w, w_up, w_dn = total_variance(0.0), total_variance(h), total_variance(-h)
        w1 = (w_up - w_dn) / (2 * h)
        w2 = (w_up - 2 * w + w_dn) / h**2
        return np.nan_to_num((1 - k * w1 / (2 * w)) ** 2 - w1**2 / 4 * (1 / w + 0.25) + w2 / 2, nan=-1.0)

    def _butterfly_constraint(self, forward: np.ndarray, strike: np.ndarray, time_to_maturities: np.ndarray) -> dict:
        return {"type": "ineq", "fun": lambda params: self._butterfly_density(params, forward, strike, time_to_maturities, _CONSTRAINT_GRID).ravel()}

    def _check_butterfly(self, forward: np.ndarray, strike: np.ndarray, time_to_maturities: np.ndarray) -> Self:
        """Post-fit check of min g(k) on a much finer grid than the one used as a constraint."""
        if not self._converged:
            return self
        g_min = self._butterfly_density(self._params, forward, strike, time_to_maturities, _CHECK_GRID).min()
        if g_min < -1e-8:
            logging.warning("%s still has butterfly arbitrage: min g(k) = %.2e", type(self).__name__, g_min)
        return self
