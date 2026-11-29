"""The certificate theorem and escalation policy, checked on random models (no encryption)."""

import numpy as np

from certified import certify, lr


def random_case(rng, n_features=12, n_patients=400, clip=4.0):
    w = rng.normal(0, 1.5, n_features)
    b = float(rng.normal(0, 1))
    x = np.clip(rng.normal(0, 1.5, (n_patients, n_features)), -clip, clip)
    return w, b, x, clip


def test_bound_covers_every_quantization_error():
    rng = np.random.default_rng(0)
    for _ in range(50):
        w, b, x, clip = random_case(rng)
        for bits in (2, 4, 6, 8, 10):
            q = lr.quantize(w, b, clip, bits, bits)
            z_hat = lr.dequantize(q, lr.integer_scores(q, x))
            assert np.all(np.abs(z_hat - (x @ w + b)) <= q.bound + 1e-12)


def test_certified_diagnoses_never_flip():
    rng = np.random.default_rng(1)
    seen_flips = 0
    for _ in range(50):
        w, b, x, clip = random_case(rng)
        for bits in (2, 3, 4, 6):
            q = lr.quantize(w, b, clip, bits, bits)
            z = x @ w + b
            s = certify.single_level(lr.dequantize(q, lr.integer_scores(q, x)), z, q.bound)
            assert s["flips_among_certified"] == 0
            seen_flips += s["flips_total"]
    assert seen_flips > 0     # the test is not vacuous: coarse settings do flip


def test_z_max_bounds_every_integer_score():
    rng = np.random.default_rng(2)
    w, b, x, clip = random_case(rng)
    corners = np.sign(w) * clip
    x = np.vstack([x, corners, -corners])
    q = lr.quantize(w, b, clip, 8, 8)
    assert max(abs(v) for v in lr.integer_scores(q, x)) <= q.z_max


def test_escalation_never_gives_a_wrong_diagnosis():
    rng = np.random.default_rng(3)
    w, b, x, clip = random_case(rng)
    z = x @ w + b
    qs = [lr.quantize(w, b, clip, k, k) for k in (2, 4, 8)]
    z_hats = [lr.dequantize(q, lr.integer_scores(q, x)) for q in qs]
    r = certify.escalate(z, z_hats, [q.bound for q in qs], [1.0, 1.0, 3.0])
    assert r["wrong_diagnoses"] == 0
    assert r["diagnosed"] + r["referred"] == len(z)
    assert sum(r["patients_per_level"]) == r["diagnosed"]
