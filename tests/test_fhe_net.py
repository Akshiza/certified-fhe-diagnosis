"""Encrypted network inference equals the exact integer reference (small random networks)."""

import numpy as np
import pytest

from certified import bound_int, fhe_net, net


@pytest.mark.parametrize("sizes,bits", [([10, 4, 1], (5, 7)), ([10, 4, 3, 1], (4, 6))])
def test_bfv_crt_matches_integer_reference(sizes, bits):
    rng = np.random.default_rng(3)
    m = net.init_net(sizes, rng, gain=1.2)
    for b in m.biases:
        b += rng.normal(0, 0.2, b.shape)
    x = rng.uniform(0, 1, (37, sizes[0]))
    q = net.quantize(m, *bits)
    consts = net.fit_amgm(m, q, rng.uniform(0, 1, (200, sizes[0])))
    level = fhe_net.bfv_level(m, q, consts, x)
    assert level["values"]["logit"] == net.integer_logits(q, x)
    ib = bound_int.build(m, q, consts)
    ref = ib.evaluate(net.integer_forward(q, x)[0])
    for name, vals in ref.items():
        assert level["values"][name] == [int(v) for v in vals]
    np.testing.assert_allclose(level["bounds"], bound_int.patient_bounds_int(m, q, x, consts), rtol=1e-12)
    assert np.all(np.abs(level["z_hat"] - m.logits(x)) <= level["bounds"])


def test_ckks_matches_float():
    rng = np.random.default_rng(4)
    m = net.init_net([10, 4, 3, 1], rng, gain=1.0)
    x = rng.uniform(0, 1, (20, 10))
    z, _ = fhe_net.ckks_pass(m, x)
    assert np.max(np.abs(z - m.logits(x))) < 1e-6
