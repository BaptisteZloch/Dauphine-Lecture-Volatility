from typing import Self

import numpy as np
import pandas as pd

from investment_lab.metrics.distance import mse
from investment_lab.surface.base import VolSmoother
from investment_lab.util import check_is_true


class SVISmoother(VolSmoother):
    def __init__(self, initial_params: tuple[float, float, float, float, float]) -> None:
        check_is_true(len(initial_params) == 5, "Initial parameters must be a tuple of (a, b, rho, m, sigma).")
        super().__init__(initial_params)

    def _fit(
        self,
        forward: float | pd.Series | np.ndarray,
        strike: pd.Series | np.ndarray,
        time_to_maturities: pd.Series | np.ndarray | float,
        market_implied_vols: pd.Series | np.ndarray,
        **kwargs,
    ) -> Self:
        """Calibrate raw SVI (a, b, rho, m, sigma) with positive variance, Lee wing bound and no butterfly arbitrage."""
        market_vols = np.asarray(market_implied_vols)
        maturities = np.unique(time_to_maturities)

        def loss(params: tuple) -> float:
            return mse(market_vols, self._implied_vol(params, forward, np.asarray(strike), time_to_maturities))

        def positive_variance(params: tuple) -> float:
            a, b, rho, _, sigma = params
            return a + b * sigma * np.sqrt(1 - rho**2)

        def lee_wing_bound(params: tuple) -> np.ndarray:
            _, b, rho, _, _ = params
            return 4 / maturities - b * (1 + abs(rho))

        bounds = [(None, None), (0, None), (-0.999, 0.999), (None, None), (1e-6, None)]
        constraints = (
            {"type": "ineq", "fun": positive_variance},
            {"type": "ineq", "fun": lee_wing_bound},
            self._butterfly_constraint(forward, strike, time_to_maturities),
        )
        return self._calibrate(loss, bounds, constraints)._check_butterfly(forward, strike, time_to_maturities)

    def _implied_vol(self, params: tuple, forward: np.ndarray, strike: np.ndarray, time_to_maturities: np.ndarray) -> np.ndarray:
        a, b, rho, m, sigma = params
        k = np.log(strike / forward) - m
        total_variance = a + b * (rho * k + np.sqrt(k**2 + sigma**2))
        return np.sqrt(np.maximum(total_variance, 0) / time_to_maturities)
