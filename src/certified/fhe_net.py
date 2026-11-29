"""Encrypted inference for square-activation networks, patients packed across slots.

Layout: one ciphertext per input pixel; slot p holds patient p (up to BATCH
patients per batch). Every layer is then a weighted sum of ciphertexts, so no
rotations are needed, and BFV and CKKS run exactly the same circuit. The
server sees whole batches only, never which patient occupies which slot.

BFV: the integer circuit (logit and the per-patient bound outputs of
``bound_int``) runs once per CRT plaintext modulus; the client recombines the
residues with the Chinese Remainder Theorem. Multiplicative depth is declared
as square layers + 3 (measured with scripts/bfv_modulus_probe.py).

CKKS: the float network, as the reference for cost.

Timings separate model encoding (a server can encode its model once and reuse
it) from homomorphic evaluation.
"""

import time
from dataclasses import dataclass, field

import numpy as np
import openfhe as fhe

from . import bfv, bound_int, net

BATCH = 1024
F = fhe.PKESchemeFeature


@dataclass
class Timer:
    encode: float = 0.0
    evaluate: float = 0.0
    encrypt: float = 0.0
    decrypt: float = 0.0
    keygen: float = 0.0
    sizes: dict = field(default_factory=dict)

    def add(self, other: "Timer") -> None:
        for k in ("encode", "evaluate", "encrypt", "decrypt", "keygen"):
            setattr(self, k, getattr(self, k) + getattr(other, k))


def crt_primes(count: int) -> list[int]:
    """Distinct 50-bit batching primes (size validated with scripts/bfv_modulus_probe.py)."""
    return bfv.batching_primes(50, count)


def moduli_needed(max_abs: int) -> int:
    """Smallest number of CRT primes whose product T satisfies (T - 1) / 2 >= max_abs."""
    k = 1
    while True:
        T = 1
        for p in crt_primes(k):
            T *= p
        if (T - 1) // 2 >= max_abs:
            return k
        k += 1


def crt_combine(residues: list[list[int]], primes: list[int]) -> list[int]:
    """Centred integers from per-prime residues (one list per prime, same length)."""
    T = 1
    for p in primes:
        T *= p
    out = []
    for vals in zip(*residues):
        x = 0
        for v, p in zip(vals, primes):
            m = T // p
            x += (v % p) * m * pow(m, -1, p)
        x %= T
        out.append(x - T if x > T // 2 else x)
    return out


def _centred(v: int, t: int) -> int:
    v %= t
    return v - t if v > t // 2 else v


def bfv_pass(q: net.QuantizedNet, ib, x: np.ndarray, t: int) -> tuple[dict, Timer]:
    """One BFV evaluation modulo prime t for up to BATCH patients.

    Returns residues mod t of the logit and every bound output, per patient.
    """
    n = len(x)
    if n > BATCH:
        raise ValueError("batch too large")
    tm = Timer()
    depth = len(q.w_q) - 1 + 3
    a = time.perf_counter()
    cc = bfv.make_context(t, depth, BATCH)
    keys = cc.KeyGen()                                            # CLIENT
    cc.EvalMultKeyGen(keys.secretKey)                             # CLIENT -> evaluation key to SERVER
    tm.keygen = time.perf_counter() - a
    tm.sizes["ring_dim"] = cc.GetRingDimension()

    def pt(v: int):
        b = time.perf_counter()
        p = cc.MakePackedPlaintext([_centred(int(v), t)] * BATCH)
        tm.encode += time.perf_counter() - b
        return p

    def wsum(cts, coefs, bias=None):
        acc = None
        for ct, c in zip(cts, coefs):
            if int(c) % t == 0:
                continue
            p = pt(c)
            b = time.perf_counter()
            term = cc.EvalMult(ct, p)
            acc = term if acc is None else cc.EvalAdd(acc, term)
            tm.evaluate += time.perf_counter() - b
        if bias is not None and int(bias) % t:
            p = pt(bias)
            b = time.perf_counter()
            acc = cc.EvalAdd(acc, p) if acc is not None else cc.Encrypt(keys.publicKey, p)
            tm.evaluate += time.perf_counter() - b
        return acc

    def square(ct):
        b = time.perf_counter()
        r = cc.EvalMult(ct, ct)
        tm.evaluate += time.perf_counter() - b
        return r

    # CLIENT: encrypt pixel ciphertexts (patients across slots)
    xq = np.rint(x * 2 ** q.x_bits).astype(np.int64)
    b0 = time.perf_counter()
    cts = []
    for i in range(xq.shape[1]):
        col = [_centred(int(v), t) for v in xq[:, i]] + [0] * (BATCH - n)
        cts.append(cc.Encrypt(keys.publicKey, cc.MakePackedPlaintext(col)))
    tm.encrypt = time.perf_counter() - b0
    tm.sizes["input_ciphertext_bytes"] = len(fhe.Serialize(cts[0], fhe.BINARY)) * len(cts)

    # SERVER: the network
    last = len(q.w_q) - 1
    a1 = None
    acts = []
    layer_in = cts
    for li, (wq, bq) in enumerate(zip(q.w_q, q.b_q)):
        outs = []
        for j in range(wq.shape[0]):
            h = wsum(layer_in, wq[j], bq[j])
            outs.append(square(h) if li < last else h)
        if li < last:
            acts.append(outs)
            layer_in = outs
        else:
            logit = outs[0]
    a1 = acts[0]
    outputs = {"logit": logit}
    lin_cache = {}
    for name, kind, data, _ in ib.outputs:
        if kind == "lin1":
            outputs[name] = wsum(a1, data)
        elif kind == "lin2":
            outputs[name] = wsum(acts[1], data)
        else:
            ca, cb, ck = data
            for form in (ca, cb):
                if form not in lin_cache:
                    lin_cache[form] = [wsum(a1, row) for row in ib._forms[form]]
            prods = []
            for la, lb in zip(lin_cache[ca], lin_cache[cb]):
                b = time.perf_counter()
                prods.append(cc.EvalMult(la, lb))
                tm.evaluate += time.perf_counter() - b
            outputs[name] = wsum(prods, ck)

    # CLIENT: decrypt
    b0 = time.perf_counter()
    res = {}
    for name, ct in outputs.items():
        if ct is None:
            res[name] = [0] * n
            continue
        p = cc.Decrypt(ct, keys.secretKey)
        p.SetLength(n)
        res[name] = [int(v) % t for v in p.GetPackedValue()]
    tm.decrypt = time.perf_counter() - b0
    tm.sizes["output_ciphertexts"] = len(outputs)
    fhe.CryptoContext.ClearStaticMapsAndVectors()
    return res, tm


def bfv_level(model: net.Net, q: net.QuantizedNet, consts: list, x: np.ndarray) -> dict:
    """Run one precision level for one batch: all CRT primes, recombine, certify each patient."""
    from fractions import Fraction
    ib = bound_int.build(model, q, consts)
    max_abs = max([q.z_max] + list(bound_int.output_max(ib, q).values()))
    k = moduli_needed(max_abs)
    primes = crt_primes(k)
    per_prime, timer = [], Timer()
    for t in primes:
        r, tm = bfv_pass(q, ib, x, t)
        per_prime.append(r)
        timer.add(tm)
        timer.sizes = {**tm.sizes, **{f"ring_dim_t{t.bit_length()}": tm.sizes["ring_dim"]}}
    values = {name: crt_combine([r[name] for r in per_prime], primes) for name in per_prime[0]}
    xq = np.rint(x * 2 ** q.x_bits).astype(np.int64)
    z_hat = np.array(values["logit"], dtype=float) / q.out_scale
    bounds = np.array([float(ib.combine({nm: values[nm][i] for nm in values if nm != "logit"},
                                        Fraction(int(np.abs(xq[i]).sum()), 2 ** q.x_bits)))
                       for i in range(len(x))])
    return {"moduli": k, "primes_bits": [p.bit_length() for p in primes], "values": values,
            "z_hat": z_hat, "bounds": bounds, "timer": timer}


def ckks_pass(model: net.Net, x: np.ndarray, scale_bits: int = 45, first_bits: int = 55) -> tuple[np.ndarray, Timer]:
    """The float network under CKKS, same layout; returns decrypted logits."""
    n = len(x)
    tm = Timer()
    depth = 2 * model.depth + 1                       # weighted sum and square per layer, then output layer
    a = time.perf_counter()
    p = fhe.CCParamsCKKSRNS()
    p.SetMultiplicativeDepth(depth)
    p.SetScalingModSize(scale_bits)
    p.SetFirstModSize(first_bits)
    p.SetBatchSize(BATCH)
    p.SetSecurityLevel(fhe.SecurityLevel.HEStd_128_classic)
    cc = fhe.GenCryptoContext(p)
    for feature in (F.PKE, F.KEYSWITCH, F.LEVELEDSHE, F.ADVANCEDSHE):
        cc.Enable(feature)
    keys = cc.KeyGen()
    cc.EvalMultKeyGen(keys.secretKey)
    tm.keygen = time.perf_counter() - a
    tm.sizes["ring_dim"] = cc.GetRingDimension()
    b0 = time.perf_counter()
    cts = [cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext(list(x[:, i]) + [0.0] * (BATCH - n)))
           for i in range(x.shape[1])]
    tm.encrypt = time.perf_counter() - b0
    tm.sizes["input_ciphertext_bytes"] = len(fhe.Serialize(cts[0], fhe.BINARY)) * len(cts)
    layer_in = cts
    for li, (w, bvec) in enumerate(zip(model.weights, model.biases)):
        outs = []
        for j in range(w.shape[0]):
            b = time.perf_counter()
            acc = None
            for ct, c in zip(layer_in, w[j]):
                term = cc.EvalMult(ct, float(c))
                acc = term if acc is None else cc.EvalAdd(acc, term)
            acc = cc.EvalAdd(acc, float(bvec[j]))
            if li < model.depth:
                acc = cc.EvalMult(acc, acc)
            tm.evaluate += time.perf_counter() - b
            outs.append(acc)
        layer_in = outs
    b0 = time.perf_counter()
    pt = cc.Decrypt(layer_in[0], keys.secretKey)
    pt.SetLength(n)
    z = np.array(pt.GetRealPackedValue()[:n])
    tm.decrypt = time.perf_counter() - b0
    fhe.CryptoContext.ClearStaticMapsAndVectors()
    return z, tm
