from typing import Self

import numpy as np
import pandas as pd

from investment_lab.metrics.distance import mse
from investment_lab.surface.base import VolSmoother
from investment_lab.util import check_is_true


class SSVISmoother(VolSmoother):
    """SSVI with power-law kernel phi(theta) = eta / theta^lambda.

    The ATM total variance theta_T is read from the market smile of each maturity, so only (rho, eta, lambda) are calibrated.
    """

    def __init__(self, initial_params: tuple[float, float, float]) -> None:
        check_is_true(len(initial_params) == 3, "Initial parameters must be a tuple of (rho, eta, lamb).")
        super().__init__(initial_params)
        self._maturities: np.ndarray | None = None
        self._atm_total_variance: np.ndarray | None = None

    def _fit(
        self,
        forward: float | pd.Series | np.ndarray,
        strike: pd.Series | np.ndarray,
        time_to_maturities: pd.Series | np.ndarray | float,
        market_implied_vols: pd.Series | np.ndarray,
        **kwargs,
    ) -> Self:
        """Calibrate (rho, eta, lamb) under the Gatheral-Jacquier no-butterfly conditions."""
        f, k, t, market_vols = np.broadcast_arrays(forward, np.log(np.asarray(strike) / forward), time_to_maturities, np.asarray(market_implied_vols))
        self._maturities = np.unique(t)
        atm_vols = [np.interp(0.0, *self._sorted(k[t == m], market_vols[t == m])) for m in self._maturities]
        # Running maximum keeps the ATM variance increasing in maturity (no calendar arbitrage).
        self._atm_total_variance = np.maximum.accumulate(np.square(atm_vols) * self._maturities)

        def loss(params: tuple) -> float:
            return mse(market_vols, self._implied_vol(params, f, np.asarray(strike), t))

        def butterfly_conditions(params: tuple) -> np.ndarray:
            rho, eta, lamb = params
            theta_phi = self._atm_total_variance * eta / self._atm_total_variance**lamb
            return np.concatenate([4 - theta_phi * (1 + abs(rho)), 4 - theta_phi * eta / self._atm_total_variance**lamb * (1 + abs(rho))])

        bounds = [(-0.999, 0.999), (1e-6, None), (1e-6, 1 - 1e-6)]
        return self._calibrate(loss, bounds, {"type": "ineq", "fun": butterfly_conditions})

    def _implied_vol(self, params: tuple, forward: np.ndarray, strike: np.ndarray, time_to_maturities: np.ndarray) -> np.ndarray:
        check_is_true(self._maturities is not None, "The smoother must be fitted before computing volatilities.")
        rho, eta, lamb = params
        k = np.log(strike / forward)
        theta = np.interp(time_to_maturities, self._maturities, self._atm_total_variance)
        phi = eta / theta**lamb
        total_variance = 0.5 * theta * (1 + rho * phi * k + np.sqrt((phi * k + rho) ** 2 + 1 - rho**2))
        return np.sqrt(total_variance / time_to_maturities)

    @staticmethod
    def _sorted(k: np.ndarray, vols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        order = np.argsort(k)
        return k[order], vols[order]
