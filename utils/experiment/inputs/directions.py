"""按有序清单中的位置独立生成方向。落点使用二进制双精度，保护区边界不设容差。"""

from decimal import Decimal, localcontext
from fractions import Fraction
import math

import numpy as np

MULTIPLIERS = (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)
LIMIT = 32
PRECISION = dict(
    work="binary64",
    stored="binary64",
    order="xy + ((k * L) * u)",
    trig="math.cos,math.sin; binary64 same runtime exact",
    guard="stored x^2 + y^2 < 1, exact",
    verification="Decimal 100 digits; propagated half ULP",
)


def protected(point):
    x, y = map(float, point)
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError("Nonfinite landing")
    if abs(x) >= 1 or abs(y) >= 1:
        return False
    return Fraction(x) ** 2 + Fraction(y) ** 2 < 1


def landing(xy, scale, k, unit):
    length = k * float(scale)
    return [float(x) + length * float(u) for x, u in zip(xy, unit, strict=True)]


def verify_landing(xy, scale, k, angle, unit, stored):
    """按转存后的实际二进制数核对。方向与角度先独立检查，模长预算不能放行错向。"""
    if not 0 <= angle < math.tau or tuple(unit) != (math.cos(angle), math.sin(angle)):
        raise ValueError("Invalid direction or angle")
    if stored.dtype not in (np.float32, np.float64) or stored.shape != (2,):
        raise ValueError("Unsupported storage")
    if protected(stored):
        raise ValueError("Origin guard failed after storage")
    if np.array_equal(stored, xy):
        raise ValueError("Offset unchanged after storage")
    length = k * float(scale)
    with localcontext() as ctx:
        ctx.prec = 100
        target = Decimal(float(k)) * Decimal(float(scale))
        eta2 = error2 = norm2 = direction2 = Decimal(0)
        for x, u, written in zip(xy, unit, stored, strict=True):
            product = length * float(u)
            result = float(x) + product
            if not math.isfinite(result) or float(stored.dtype.type(result)) != written:
                raise ValueError(
                    "Stored coordinate differs from the declared operation chain"
                )
            a = Decimal(float(u))
            budget = (
                Decimal(math.ulp(length)) * abs(a)
                + Decimal(math.ulp(product))
                + Decimal(math.ulp(result))
            ) / 2
            if stored.dtype == np.float32:
                spacing = (
                    math.ldexp(1.0, max(-149, math.frexp(abs(float(written)))[1] - 24))
                    if written
                    else 2.0**-149
                )
                budget += Decimal(spacing) / 2
            actual = Decimal(float(written)) - Decimal(float(x))
            eta2 += budget**2
            error2 += (actual - target * a) ** 2
            norm2 += actual**2
            direction2 += a**2
        if error2 > eta2 or abs(norm2.sqrt() - target) > eta2.sqrt() + target * abs(
            direction2.sqrt() - 1
        ):
            raise ValueError(
                "Offset exceeds the propagated displacement or magnitude bound"
            )


def propose(xy, scale, point, key, angles):
    attempts: list[dict] = []
    report = dict(point=point, scale=float(scale), attempts=attempts)
    for i in range(1, LIMIT + 1):
        angle = float(angles(key, point, i))
        step: dict = dict(attempt=i)
        attempts.append(step)
        report.update(attempt_count=i, retries=i - 1)
        try:
            if not 0 <= angle < math.tau:
                raise ValueError("Nonfinite or out-of-range angle")
            step["angle"] = angle
            unit = [math.cos(angle), math.sin(angle)]
            points = [landing(xy, scale, k, unit) for k in MULTIPLIERS]
            step["rejected"] = [k for k, p in zip(MULTIPLIERS, points) if protected(p)]
            if step["rejected"]:
                continue
            for k, p in zip(MULTIPLIERS, points):
                verify_landing(xy, scale, k, angle, unit, np.asarray(p))
            return dict(
                **report, state="accepted", angle=angle, unit=unit, landings=points
            )
        except (ValueError, OverflowError) as exc:
            return dict(**report, state="invalid", error=str(exc))
    return dict(**report, state="attempts_exhausted")
