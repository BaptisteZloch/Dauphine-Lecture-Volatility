from typing import Literal, NotRequired, Required, TypedDict


class OptionLegSpec(TypedDict, total=False):
    underlying_security_id: Required[str]
    day_to_expiry_target: Required[int]
    strike_target: Required[float]
    strike_col: Required[Literal["strike", "moneyness", "delta"]]
    call_or_put: Required[Literal["C", "P"]]
    spot_notional: NotRequired[float]
    vega_notional: NotRequired[float]
    gamma_notional: NotRequired[float]
    leg_name: Required[str]
    rebal_week_day: Required[list[int]]


class VarianceSwapLegSpec(TypedDict, total=False):
    day_to_expiry_target: Required[int]
    strike_spacing: NotRequired[float | int]
    weight: Required[float | int]
    rebal_week_day: Required[list[int]]
