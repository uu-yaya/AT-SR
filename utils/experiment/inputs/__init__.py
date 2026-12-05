from dataclasses import dataclass, field

import numpy as np


@dataclass(kw_only=True)
class PreparedPerturbation:
    xy: np.ndarray
    missing: np.ndarray
    offset: np.ndarray
    direction: np.ndarray | None = None
    audit: dict = field(default_factory=dict)


def percent(rule):
    value = rule["percent"]
    if type(value) is not int or not 0 <= value <= 100:
        raise ValueError("percent must be an integer from 0 to 100")
    return value
