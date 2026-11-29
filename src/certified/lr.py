"""Fixed-point logistic regression: quantization, exact integer score, error bound.

``error_bound`` sums the worst-case rounding error of features, weights, their product and the bias.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class QuantizedLR:
    sx: int
    sw: int
    w_q: tuple[int, ...]
    b_q: int
    bound: float      # worst-case |dequantized score - float score|
    z_max: int        # exact max |integer score| over the clip box

    @property
    def scale(self) -> int:
        return self.sx * self.sw

    @property
    def bits(self) -> int:
        """Bits of the smallest plaintext modulus t with (t - 1) / 2 >= z_max."""
        return (2 * self.z_max + 1).bit_length()


def error_bound(w: np.ndarray, clip: float, sx: int, sw: int) -> float:
    """B = sum|w|/(2 Sx) + n C/(2 Sw) + n/(4 Sx Sw) + 1/(2 Sx Sw)."""
    n = len(w)
    return (float(np.abs(w).sum()) / (2 * sx) + n * clip / (2 * sw)
            + n / (4 * sx * sw) + 1 / (2 * sx * sw))


def quantize(w: np.ndarray, b: float, clip: float, sx_bits: int, sw_bits: int) -> QuantizedLR:
    sx, sw = 2 ** sx_bits, 2 ** sw_bits
    w_q = tuple(round(float(v) * sw) for v in w)
    b_q = round(float(b) * sx * sw)
    z_max = round(clip * sx) * sum(abs(v) for v in w_q) + abs(b_q)
    return QuantizedLR(sx, sw, w_q, b_q, error_bound(w, clip, sx, sw), z_max)


def quantize_x(q: QuantizedLR, x: np.ndarray) -> list[int]:
    """CLIENT: integer features for one record."""
    return [round(float(v) * q.sx) for v in x]


def integer_scores(q: QuantizedLR, x: np.ndarray) -> list[int]:
    """Exact integer scores Z for every row of x (Python ints, no overflow)."""
    return [sum(a * c for a, c in zip(quantize_x(q, row), q.w_q)) + q.b_q for row in x]


def dequantize(q: QuantizedLR, z_int) -> np.ndarray:
    return np.asarray(z_int, dtype=float) / q.scale
