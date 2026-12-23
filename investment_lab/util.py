import logging
from typing import Optional, Sequence, TypeVar

import pandas as pd

T = TypeVar("T")


def check_is_true(condition: bool, message: Optional[str] = None) -> None:
    if not condition:
        raise ValueError(message or "Condition is not true.")


def coerce_to_list(value: T | Sequence[T]) -> list[T]:
    if isinstance(value, list):
        return value

    if isinstance(value, tuple):
        return list(value)

    return [value]


def dict_union(*dicts):
    return dict(i for dct in dicts for i in dct.items())
