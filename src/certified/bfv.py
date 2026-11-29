"""BFV contexts and encrypted logistic-regression scores (OpenFHE 1.6.1).

Functions are labelled CLIENT (holds the secret key) or SERVER (holds only the
crypto context and evaluation keys). Both roles run in one process here; the
role split is enforced by which objects each function receives.
"""

import time

import openfhe as fhe

from .lr import QuantizedLR, quantize_x

F = fhe.PKESchemeFeature
CYCLOTOMIC = 1 << 16          # t = 1 (mod 2^16) allows batching for ring dimension <= 2^15
MIN_T_BITS = 17               # smallest prime with that property is 65537


def is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin for n < 3.3e24."""
    if n < 2:
        return False
    bases = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)
    for p in bases:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in bases:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def batching_primes(bits: int, count: int = 1) -> list[int]:
    """The ``count`` smallest primes >= 2^(bits-1) with p = 1 (mod 2^16)."""
    bits = max(bits, MIN_T_BITS)
    k, out = (1 << (bits - 1)) // CYCLOTOMIC + 1, []
    while len(out) < count:
        if is_prime(k * CYCLOTOMIC + 1):
            out.append(k * CYCLOTOMIC + 1)
        k += 1
    return out


def next_pow2(n: int) -> int:
    return 1 << max(n - 1, 0).bit_length()


def make_context(t: int, depth: int, batch: int):
    """CLIENT: BFV context at HEStd_128_classic; OpenFHE chooses the ring dimension."""
    p = fhe.CCParamsBFVRNS()
    p.SetPlaintextModulus(t)
    p.SetMultiplicativeDepth(depth)
    p.SetBatchSize(batch)
    p.SetSecurityLevel(fhe.SecurityLevel.HEStd_128_classic)
    cc = fhe.GenCryptoContext(p)
    for feature in (F.PKE, F.KEYSWITCH, F.LEVELEDSHE, F.ADVANCEDSHE):
        cc.Enable(feature)
    if cc.GetPlaintextModulus() != t:
        raise RuntimeError("OpenFHE changed the plaintext modulus")
    return cc


def run_lr(q: QuantizedLR, x, t: int) -> dict:
    """Encrypt each record, evaluate the integer score, decrypt; one record per ciphertext.

    Returns the decrypted centred integer scores and median per-record timings.
    """
    batch = next_pow2(len(q.w_q))
    t0 = time.perf_counter()
    cc = make_context(t, depth=1, batch=batch)
    keys = cc.KeyGen()                                    # CLIENT
    cc.EvalSumKeyGen(keys.secretKey)                      # CLIENT -> evaluation keys to SERVER
    keygen_s = time.perf_counter() - t0
    w_pt = cc.MakePackedPlaintext(list(q.w_q) + [0] * (batch - len(q.w_q)))   # SERVER
    b_pt = cc.MakePackedPlaintext([q.b_q] * batch)                             # SERVER
    scores, enc, ev, dec = [], [], [], []
    for row in x:
        xq = quantize_x(q, row)
        a = time.perf_counter()
        ct = cc.Encrypt(keys.publicKey, cc.MakePackedPlaintext(xq + [0] * (batch - len(xq))))
        b = time.perf_counter()
        out = cc.EvalAdd(cc.EvalSum(cc.EvalMult(ct, w_pt), batch), b_pt)      # SERVER
        c = time.perf_counter()
        pt = cc.Decrypt(out, keys.secretKey)                                   # CLIENT
        pt.SetLength(1)
        scores.append(int(pt.GetPackedValue()[0]))
        d = time.perf_counter()
        enc.append(b - a), ev.append(c - b), dec.append(d - c)
    ring = cc.GetRingDimension()
    fhe.CryptoContext.ClearStaticMapsAndVectors()

    def med(v):
        return 1e3 * sorted(v)[len(v) // 2]

    return {"scores": scores, "ring_dim": ring, "keygen_s": keygen_s,
            "encrypt_ms": med(enc), "evaluate_ms": med(ev), "decrypt_ms": med(dec)}
