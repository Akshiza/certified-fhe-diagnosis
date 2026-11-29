"""Hand-derived certification-loss gradients vs finite differences, and per-patient bound soundness."""

import numpy as np
import pytest

from certified import cert_train, net


def small_net(depth, rng):
    sizes = [12, 5, 1] if depth == 1 else [12, 5, 4, 1]
    return net.init_net(sizes, rng, gain=1.5)


@pytest.mark.parametrize("depth", [1, 2])
def test_gradients_match_finite_differences(depth):
    rng = np.random.default_rng(depth)
    m = small_net(depth, rng)
    for b in m.biases:
        b += rng.normal(0, 0.3, b.shape)
    x = rng.uniform(0, 1, (40, 12))
    consts = [np.full(5, 0.7)] + ([np.full(4, 0.4)] if depth == 2 else [])
    sx, sw, kappa = 3, 4, 1.5               # coarse, so many samples are active in the hinge
    loss, _, _, gw, gb = cert_train.bound_and_grads(m, x, consts, sx, sw, kappa)
    assert loss > 0
    eps = 1e-6
    for params, grads in ((m.weights, gw), (m.biases, gb)):
        for p, g in zip(params, grads):
            for idx in [tuple(rng.integers(0, s) for s in p.shape) for _ in range(6)]:
                old = p[idx]
                p[idx] = old + eps
                up = cert_train.bound_and_grads(m, x, consts, sx, sw, kappa)[0]
                p[idx] = old - eps
                down = cert_train.bound_and_grads(m, x, consts, sx, sw, kappa)[0]
                p[idx] = old
                assert abs((up - down) / (2 * eps) - g[idx]) <= 1e-5 + 1e-4 * abs(g[idx])


@pytest.mark.parametrize("depth", [1, 2])
def test_patient_bound_covers_every_error(depth):
    rng = np.random.default_rng(10 + depth)
    for _ in range(5):
        m = small_net(depth, rng)
        x = rng.uniform(0, 1, (200, 12))
        x_train = rng.uniform(0, 1, (300, 12))
        for xb, wb in ((3, 3), (4, 6), (6, 8)):
            q = net.quantize(m, xb, wb)
            consts = net.fit_amgm(m, q, x_train)
            z_hat = net.dequantize(q, net.integer_logits(q, x))
            b = net.patient_bounds(m, q, x, consts)
            assert np.all(np.abs(z_hat - m.logits(x)) <= b)
            b_sum = net.patient_bounds(m, q, x, consts, pixel_sum=True)
            assert np.all(np.abs(z_hat - m.logits(x)) <= b_sum)
            assert np.all(b_sum <= b + 1e-12)        # never looser than the worst-case form


def test_fast_first_layer_is_bit_identical():
    rng = np.random.default_rng(7)
    m = net.init_net([30, 6, 4, 1], rng, gain=2.0)
    x = rng.uniform(0, 1, (50, 30))
    for xb, wb in ((4, 6), (12, 16), (16, 26), (20, 30)):     # the last ones force the Python-int path
        q = net.quantize(m, xb, wb)
        a = np.rint(x * 2 ** xb).astype(np.int64).astype(object)
        for i, (wq, bq) in enumerate(zip(q.w_q, q.b_q)):
            h = a.dot(wq.T) + bq
            a = h * h if i < len(q.w_q) - 1 else h
        assert net.integer_logits(q, x) == [int(v) for v in a.ravel()]
