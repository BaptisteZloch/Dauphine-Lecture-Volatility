from typing import Self

import numpy as np
import pandas as pd

from investment_lab.metrics.distance import mse
from investment_lab.surface.base import VolSmoother
from investment_lab.util import check_is_true


class SABRSmoother(VolSmoother):
    """Hagan (2002) lognormal SABR. Beta is not calibrated: it is fixed to its value in `initial_params`."""

    def __init__(self, initial_params: tuple[float, float, float, float]) -> None:
        check_is_true(len(initial_params) == 4, "Initial parameters must be a tuple of (alpha, beta, rho, nu).")
        super().__init__(initial_params)

    def _fit(
        self,
        forward: float | pd.Series | np.ndarray,
        strike: pd.Series | np.ndarray,
        time_to_maturities: pd.Series | np.ndarray | float,
        market_implied_vols: pd.Series | np.ndarray,
        **kwargs,
    ) -> Self:
        """Calibrate (alpha, rho, nu) with beta fixed, under a no-butterfly-arbitrage constraint.

        Hagan's expansion is only an approximation and can itself admit negative densities, so the constraint is a numerical guard, not a proof.
        """
        beta = self._params[1]
        market_vols = np.asarray(market_implied_vols)

        def loss(params: tuple) -> float:
            return mse(market_vols, np.nan_to_num(self._implied_vol(params, forward, np.asarray(strike), time_to_maturities), nan=1e3))

        bounds = [(1e-6, None), (beta, beta), (-0.999, 0.999), (1e-6, None)]
        return self._calibrate(loss, bounds, self._butterfly_constraint(forward, strike, time_to_maturities))._check_butterfly(
            forward, strike, time_to_maturities
        )

    def _implied_vol(self, params: tuple, forward: np.ndarray, strike: np.ndarray, time_to_maturities: np.ndarray) -> np.ndarray:
        alpha, beta, rho, nu = params
        log_fk = np.log(forward / strike)
        fk_pow = (forward * strike) ** ((1 - beta) / 2)

        z = (nu / alpha) * fk_pow * log_fk
        small = np.abs(z) < 1e-8
        chi = np.log((np.sqrt(1 - 2 * rho * z + z**2) + z - rho) / (1 - rho))
        z_over_chi = np.where(small, 1.0, z / np.where(small, 1.0, chi))

        denom = fk_pow * (1 + (1 - beta) ** 2 / 24 * log_fk**2 + (1 - beta) ** 4 / 1920 * log_fk**4)
        correction = 1 + time_to_maturities * (
            (1 - beta) ** 2 / 24 * alpha**2 / fk_pow**2 + rho * beta * nu * alpha / (4 * fk_pow) + (2 - 3 * rho**2) / 24 * nu**2
        )
        return alpha / denom * z_over_chi * correction
