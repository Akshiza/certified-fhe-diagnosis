"""Per-patient certificate and the certify-or-escalate policy."""

import numpy as np


def certified(z_hat: np.ndarray, bound: float) -> np.ndarray:
    """True where |z_hat| > bound, i.e. the diagnosis provably matches plaintext."""
    return np.abs(np.asarray(z_hat, dtype=float)) > bound


def flips(z_hat: np.ndarray, z: np.ndarray) -> np.ndarray:
    """True where the quantized diagnosis differs from the float model's."""
    return (np.asarray(z_hat) > 0) != (np.asarray(z) > 0)


def single_level(z_hat: np.ndarray, z: np.ndarray, bound: float) -> dict:
    """Certificate statistics for one precision setting."""
    cert, flip = certified(z_hat, bound), flips(z_hat, z)
    n = len(z)
    return {
        "patients": n,
        "certified": int(cert.sum()),
        "certified_fraction": float(cert.mean()) if n else 0.0,
        "flips_total": int(flip.sum()),
        "flips_among_certified": int((flip & cert).sum()),     # must be 0 (theorem)
        "flips_among_uncertified": int((flip & ~cert).sum()),
    }


def escalate_apr(z: np.ndarray, z_hats: list[np.ndarray], bounds: list, costs: list[float],
                 skip_bounds: list[float] | None = None) -> dict:
    """CoMPAQt's Adaptive Precision Refinement, with referral instead of a float fallback.

    ``bounds[k]`` is a scalar (global bound) or an array (one bound per patient).
    Start at level 0. If uncertified, jump to the cheapest higher level whose
    ``skip_bounds`` value (published global bounds, known before running the
    level; defaults to ``bounds``) is below the current |z_hat|. With
    per-patient bounds, a patient with no such level moves to the next level;
    at the top it is referred. Skipping is a heuristic and never affects
    soundness: an encrypted pipeline has no exact real-number fallback.
    """
    z = np.asarray(z, dtype=float)
    n, k_levels = len(z), len(z_hats)
    per_patient = [np.ndim(b) > 0 for b in bounds]
    skip = bounds if skip_bounds is None else skip_bounds
    decision = np.zeros(n, dtype=bool)
    referred = np.zeros(n, dtype=bool)
    final_level = np.full(n, -1)
    cost = np.zeros(n)
    for p in range(n):
        i = 0
        while True:
            cost[p] += costs[i]
            conf = abs(float(z_hats[i][p]))
            b = float(bounds[i][p]) if per_patient[i] else float(bounds[i])
            if conf > b:
                final_level[p], decision[p] = i, z_hats[i][p] > 0
                break
            nxt = next((j for j in range(i + 1, k_levels) if float(np.max(skip[j])) < conf), None)
            if nxt is None and any(per_patient) and i + 1 < k_levels:
                nxt = i + 1
            if nxt is None:
                referred[p] = True
                break
            i = nxt
    diagnosed = ~referred
    wrong = diagnosed & (decision != (z > 0))
    return {
        "patients": n,
        "diagnosed": int(diagnosed.sum()),
        "referred": int(referred.sum()),
        "wrong_diagnoses": int(wrong.sum()),              # must be 0 (theorem)
        "patients_per_level": [int((final_level == k).sum()) for k in range(k_levels)],
        "mean_cost": float(cost.mean()) if n else 0.0,
        "cost_if_always_top": float(costs[-1]),
    }


def escalate(z: np.ndarray, z_hats: list[np.ndarray], bounds: list[float],
             costs: list[float]) -> dict:
    """Run the ladder cheapest-first; escalate only uncertified patients.

    ``z_hats[k]`` are the dequantized scores at level k for every patient.
    A patient still uncertified at the last level is referred, not diagnosed.
    """
    z = np.asarray(z, dtype=float)
    n = len(z)
    pending = np.ones(n, dtype=bool)
    final_level = np.full(n, -1)
    decision = np.zeros(n, dtype=bool)
    cost = np.zeros(n)
    for k, (z_hat, bound, c) in enumerate(zip(z_hats, bounds, costs)):
        cost[pending] += c
        ok = pending & certified(z_hat, bound)
        final_level[ok] = k
        decision[ok] = np.asarray(z_hat)[ok] > 0
        pending &= ~ok
    referred = pending
    diagnosed = ~referred
    wrong = diagnosed & (decision != (z > 0))
    return {
        "patients": n,
        "diagnosed": int(diagnosed.sum()),
        "referred": int(referred.sum()),
        "wrong_diagnoses": int(wrong.sum()),              # must be 0 (theorem)
        "patients_per_level": [int((final_level == k).sum()) for k in range(len(z_hats))],
        "mean_cost": float(cost.mean()) if n else 0.0,
        "cost_if_always_top": float(costs[-1]),
    }
