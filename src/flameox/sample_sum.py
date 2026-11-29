"""Exact accumulation of integer and fractional sample weights."""

from fractions import Fraction
from math import lcm


class SampleSum:
    """Return an integer for integer-only inputs, otherwise the exact rational sum."""

    __slots__ = ("_denominator", "_numerator")

    def __init__(self) -> None:
        self._numerator = 0
        self._denominator: int | None = None

    def add(self, value: int | float | Fraction) -> None:
        if isinstance(value, int):
            self._numerator += value * (self._denominator or 1)
            return
        numerator, denominator = value.as_integer_ratio()
        if denominator == self._denominator:
            self._numerator += numerator
            return
        previous = self._denominator or 1
        common = lcm(previous, denominator)
        self._numerator = self._numerator * (common // previous) + numerator * (
            common // denominator
        )
        self._denominator = common

    def total(self) -> int | Fraction:
        if self._denominator is None:
            return self._numerator
        return Fraction(self._numerator, self._denominator)
