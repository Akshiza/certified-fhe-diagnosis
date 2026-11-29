"""Escalation ladders with per-patient bounds (shared by the evaluation scripts).

For each CRT budget k, the setting (input bits, weight bits) with the highest
VALIDATION certified fraction is kept, among settings whose plaintext (logit
and encrypted bound) fits in k moduli of MODULUS_BITS bits. The ladder subset
is then chosen on validation (fewest referrals, then lowest mean cost).
"""

from itertools import combinations

import numpy as np

from . import certify, net

MODULUS_BITS = 50             # measured with scripts/bfv_modulus_probe.py
MAX_MODULI = 6
X_BITS = range(2, 17)
EXTRA_W_BITS = range(0, 11, 2)


def level_data(model, q, consts, x, pixel_sum=True):
    z_hat = net.dequantize(q, net.integer_logits(q, x))
    return z_hat, net.patient_bounds(model, q, x, consts, pixel_sum=pixel_sum)


def build_ladder(model, x_train, x_val, z_val, pixel_sum=True):
    best = {}
    for xb in X_BITS:
        for extra in EXTRA_W_BITS:
            q = net.quantize(model, xb, xb + extra)
            consts = net.fit_amgm(model, q, x_train)
            bits = max(q.t_bits, net.patient_bound_bits(model, q, consts))
            k = -(-bits // MODULUS_BITS)
            if k > MAX_MODULI:
                continue
            z_hat, b = level_data(model, q, consts, x_val, pixel_sum)
            frac = float(np.mean(np.abs(z_hat) > b))
            if k not in best or frac > best[k][0]:
                best[k] = (frac, q, consts, bits)
    ladder, last = [], -1.0
    for k in sorted(best):
        if best[k][0] > last:
            ladder.append((k, *best[k][1:]))
            last = best[k][0]
    return ladder


def choose(ladder, z_val, val_levels):
    top = len(ladder) - 1
    best = None
    for r in range(top + 1):
        for subset in combinations(range(top), r):
            idx = list(subset) + [top]
            a = certify.escalate_apr(z_val, [val_levels[i][0] for i in idx], [val_levels[i][1] for i in idx],
                                     [ladder[i][0] for i in idx], [ladder[i][1].bound for i in idx])
            key = (a["referred"], a["mean_cost"])
            if best is None or key < best[0]:
                best = (key, idx)
    return best[1]


def build_ladder_exact(model, x_train, x_val, z_val, max_moduli=6):
    """As build_ladder, but each setting's CRT-moduli count is exact: it covers the logit and
    every integer bound output over the whole input box, with the actual 50-bit primes."""
    from . import bound_int, fhe_net
    best = {}
    for xb in X_BITS:
        for extra in EXTRA_W_BITS:
            q = net.quantize(model, xb, xb + extra)
            consts = net.fit_amgm(model, q, x_train)
            ib = bound_int.build(model, q, consts)
            max_abs = max([q.z_max] + list(bound_int.output_max(ib, q).values()))
            if max_abs.bit_length() > 50 * max_moduli:
                continue
            k = fhe_net.moduli_needed(max_abs)
            if k > max_moduli:
                continue
            z_hat, b = level_data(model, q, consts, x_val)
            frac = float(np.mean(np.abs(z_hat) > b))
            if k not in best or frac > best[k][0]:
                best[k] = (frac, q, consts, max_abs.bit_length())
    ladder, last = [], -1.0
    for k in sorted(best):
        if best[k][0] > last:
            ladder.append((k, *best[k][1:]))
            last = best[k][0]
    return ladder
