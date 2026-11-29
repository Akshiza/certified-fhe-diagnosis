"""Exact-integer per-patient bound: what the server computes under encryption.

The float bound (net.patient_bounds with pixel_sum=True) is rewritten as a
polynomial in the client's pixel sum S whose coefficients are non-negative
linear or quadratic forms in the squared hidden activations. The server
evaluates those forms in integers with every real coefficient rounded UP at a
fixed scale; the client decrypts them and adds the public polynomial in S
(computed exactly with fractions). Since every input (squared activations,
S) and every coefficient is non-negative, rounding up keeps an upper bound.

One square layer (M1):
    B = L0 + S L1 + K(S)                       (L0, L1 linear in a1_hat)
Two square layers (M2), with D_k = L0_k + S L1_k + K_k(S):
    B = sum_k c_k D_k^2 + G + eps_b3,          G linear in a2_hat
      = Q00 + 2 S Q01 + S^2 Q11 + sum_m S^m T_m + G + public(S)
where Q.. are sum_k c_k L.._k L.._k and T_m are linear in a1_hat.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import ceil

import numpy as np

from . import net

COEF_BITS = 6          # relative precision of rounded-up coefficients (2^-6)
S_BITS = 16            # extra precision for the coefficients that multiply S


def _up(v: float) -> int:
    return int(ceil(float(v))) if v > 0 else 0


@dataclass
class IntBound:
    depth: int
    outputs: list                      # list of (name, kind, data, scale): integer forms
    public: list                       # Fractions: public polynomial in S, ascending powers
    s_powers: dict                     # output name -> (power of S, multiplier)
    x_scale: int

    def evaluate(self, acts: list) -> dict:
        """Exact integer outputs from the integer activations (list of object arrays)."""
        a1 = acts[0]
        res = {}
        lin = {}
        for name, kind, data, _ in self.outputs:
            if kind == "lin1":                                      # sum_j coef_j * A1_j
                res[name] = a1.dot(np.array(data, dtype=object))
            elif kind == "lin2":                                    # sum_k coef_k * A2_k
                res[name] = acts[1].dot(np.array(data, dtype=object))
            elif kind == "quad":                                    # sum_k C_k * La_k * Lb_k
                ca, cb, ck = data
                if ca not in lin:
                    lin[ca] = a1.dot(np.array(self._forms[ca], dtype=object).T)
                if cb not in lin:
                    lin[cb] = a1.dot(np.array(self._forms[cb], dtype=object).T)
                res[name] = (lin[ca] * lin[cb]).dot(np.array(ck, dtype=object))
        return res

    def combine(self, values: dict, s: Fraction) -> Fraction:
        """CLIENT: upper bound from decrypted integer outputs and its own pixel sum S."""
        total = sum((c * s ** p for p, c in enumerate(self.public)), Fraction(0))
        for name, _, _, scale in self.outputs:
            power, mult = self.s_powers[name]
            total += Fraction(int(values[name]) * mult, scale) * s ** power
        return total


def build(model: net.Net, q: net.QuantizedNet, consts: list) -> IntBound:
    """Integer forms of the per-patient bound for ``q`` (depth 1 or 2)."""
    sx, sw = 2 ** q.x_bits, 2 ** q.w_bits
    w1 = model.weights[0]
    alpha = (0.5 / sx) * np.abs(w1).sum(axis=1) + 0.5 / (sx * sw)
    ew = Fraction(1, 2 * sw)
    c = consts[0]
    s1 = (sx * sw) ** 2                                     # scale of A1
    u0 = 2 * sw * 2 ** COEF_BITS                            # units for L0-type coefficients
    u1 = 2 * sw * 2 ** (COEF_BITS + S_BITS)                 # finer units for the S-coefficients

    def d_parts(wabs: np.ndarray, eps_b: Fraction):
        """D = sum_j a1_j (A0_j + S A1_j) + C + D' S + E S^2 for each row of wabs."""
        a0 = wabs * (alpha / c)[None, :] + float(ew)                  # (rows, H1)
        a1c = wabs * (float(ew) / c)[None, :]
        A0 = [[_up(v * u0) for v in row] for row in a0]
        A1 = [[_up(v * u1) for v in row] for row in a1c]
        C = [sum(Fraction(float(wv)) * Fraction(float(al)) * (Fraction(float(cj)) + Fraction(float(al)))
                 for wv, al, cj in zip(row, alpha, c)) + eps_b for row in wabs]
        Dp = [sum(Fraction(float(wv)) * ew * (Fraction(float(cj)) + 2 * Fraction(float(al)))
                  for wv, al, cj in zip(row, alpha, c)) for row in wabs]
        E = [sum(Fraction(float(wv)) for wv in row) * ew * ew for row in wabs]
        return A0, A1, C, Dp, E

    if model.depth == 1:
        w2 = np.abs(model.weights[1])                                 # (1, H1)
        A0, A1, C, Dp, E = d_parts(w2, Fraction(1, 2 * s1 * sw))
        ib = IntBound(1, [("L0", "lin1", A0[0], s1 * u0), ("L1", "lin1", A1[0], s1 * u1)],
                      [C[0], Dp[0], E[0]], {"L0": (0, 1), "L1": (1, 1)}, sx)
        ib._forms = {}
        return ib

    s2 = s1 * sw                                                      # scale of the second pre-activation
    w2 = np.abs(model.weights[1])                                     # (H2, H1)
    w3 = np.abs(model.weights[2].ravel())
    g = consts[1]
    A0, A1, C, Dp, E = d_parts(w2, Fraction(1, 2 * s2))
    ck = [Fraction(float(w)) * (1 + 1 / Fraction(float(gk))) for w, gk in zip(w3, g)]
    CK = [_up(float(v) * 2 ** COEF_BITS) for v in ck]
    sq0, sq1 = s1 * u0, s1 * u1                                       # scales of L0I, L1I
    outputs = [("Q00", "quad", ("L0", "L0", CK), 2 ** COEF_BITS * sq0 * sq0),
               ("Q01", "quad", ("L0", "L1", CK), 2 ** COEF_BITS * sq0 * sq1),
               ("Q11", "quad", ("L1", "L1", CK), 2 ** COEF_BITS * sq1 * sq1)]
    s_powers = {"Q00": (0, 1), "Q01": (1, 2), "Q11": (2, 1)}
    # cross terms 2 sum_k c_k K_k(S) (L0_k + S L1_k): linear in a1_hat, grouped by power of S
    a0f = [[Fraction(v, u0) for v in row] for row in A0]               # rounded-up coefficients as fractions
    a1f = [[Fraction(v, u1) for v in row] for row in A1]
    h1 = len(alpha)
    tau = {m: [Fraction(0)] * h1 for m in range(4)}
    for k in range(len(w3)):
        kc = (C[k], Dp[k], E[k])
        for p, kv in enumerate(kc):
            for j in range(h1):
                tau[p][j] += 2 * ck[k] * kv * a0f[k][j]
                tau[p + 1][j] += 2 * ck[k] * kv * a1f[k][j]
    for m in range(4):
        nz = [t for t in tau[m] if t > 0]
        unit = (Fraction(2 ** 8) / min(nz)) if nz else Fraction(1)
        unit = 2 ** max(0, ceil(float(np.log2(float(unit)))))           # power of two >= unit
        outputs.append((f"T{m}", "lin1", [int(ceil(t * unit)) for t in tau[m]], s1 * unit))
        s_powers[f"T{m}"] = (m, 1)
    gam = [Fraction(float(w)) * Fraction(float(gk)) + ew for w, gk in zip(w3, g)]
    ug = 2 * sw * 2 ** COEF_BITS
    s_a2 = s2 * s2
    outputs.append(("G", "lin2", [int(ceil(v * ug)) for v in gam], s_a2 * ug))
    s_powers["G"] = (0, 1)
    public = [Fraction(0)] * 5
    for k in range(len(w3)):
        kk = [C[k], Dp[k], E[k]]
        for p in range(3):
            for r in range(3):
                public[p + r] += ck[k] * kk[p] * kk[r]
    public[0] += Fraction(1, 2 * s_a2 * sw)                           # output bias rounding
    ib = IntBound(2, outputs, public, s_powers, sx)
    ib._forms = {"L0": A0, "L1": A1}
    return ib


def output_max(ib: IntBound, q: net.QuantizedNet) -> dict:
    """Worst-case value of every integer output over the input box (for no-wraparound sizing)."""
    sx, sw = 2 ** q.x_bits, 2 ** q.w_bits
    a1max = [int(np.ceil(v * (sx * sw) ** 2)) + 1 for v in q.hidden_amax[0]]
    out = {}
    lmax = {}
    for name, forms in getattr(ib, "_forms", {}).items():
        lmax[name] = [sum(int(c) * m for c, m in zip(row, a1max)) for row in forms]
    for name, kind, data, _ in ib.outputs:
        if kind == "lin1":
            out[name] = sum(int(c) * m for c, m in zip(data, a1max))
        elif kind == "lin2":
            s2 = (sx * sw) ** 2 * sw
            a2max = [int(np.ceil(v * s2 * s2)) + 1 for v in q.hidden_amax[1]]
            out[name] = sum(int(c) * m for c, m in zip(data, a2max))
        else:
            ca, cb, ck = data
            out[name] = sum(int(k) * la * lb for k, la, lb in zip(ck, lmax[ca], lmax[cb]))
    return out


def required_bits(ib: IntBound, q: net.QuantizedNet) -> int:
    """Plaintext bits (CRT product) so neither the logit nor any bound output wraps."""
    m = max([q.z_max] + list(output_max(ib, q).values()))
    return (2 * m + 1).bit_length()


def patient_bounds_int(model: net.Net, q: net.QuantizedNet, x: np.ndarray, consts: list) -> np.ndarray:
    """Per-patient bound exactly as the client would obtain it (float of the exact Fraction)."""
    ib = build(model, q, consts)
    acts, _ = net.integer_forward(q, x)
    vals = ib.evaluate(acts)
    xq = np.rint(x * ib.x_scale).astype(np.int64)
    out = []
    for i in range(len(x)):
        s = Fraction(int(np.abs(xq[i]).sum()), ib.x_scale)
        out.append(float(ib.combine({k: v[i] for k, v in vals.items()}, s)))
    return np.array(out)
