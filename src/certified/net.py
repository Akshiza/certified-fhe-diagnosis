"""Square-activation networks: training, fixed-point integer simulation, error bound.

Architecture (CryptoNets-style): linear -> x^2 -> ... -> linear -> one logit.
Square is the only activation an integer homomorphic scheme computes exactly.
Inputs are pixels in [0, 1]; the bound in ``error_bound`` holds for every input
in [0, 1]^d (sound bound propagation of the quantized-minus-float difference,
the bound-propagation part of CoMPAQt).
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Net:
    weights: list[np.ndarray]     # W_l, shape (out, in)
    biases: list[np.ndarray]

    @property
    def depth(self) -> int:       # number of square activations
        return len(self.weights) - 1

    def logits(self, x: np.ndarray) -> np.ndarray:
        a = x
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            h = a @ w.T + b
            a = h * h if i < self.depth else h
        return a.ravel()


# ---- training (plaintext; the server trains on its own data) ---------------

def init_net(sizes: list[int], rng: np.random.Generator, gain: float = 1.0) -> Net:
    ws = [rng.normal(0, gain / np.sqrt(sizes[i]), (sizes[i + 1], sizes[i])) for i in range(len(sizes) - 1)]
    return Net(ws, [np.zeros(s) for s in sizes[1:]])


def _forward(net: Net, x):
    acts, pre = [x], []
    a = x
    for i, (w, b) in enumerate(zip(net.weights, net.biases)):
        h = a @ w.T + b
        pre.append(h)
        a = h * h if i < net.depth else h
        acts.append(a)
    return pre, acts


def train(net: Net, x, y, x_val, y_val, lr=3e-3, weight_decay=1e-4, epochs=80,
          batch=128, patience=12, seed=0) -> dict:
    """Class-weighted logistic loss, Adam, early stopping on validation ROC AUC."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    n = len(y)
    cw = {c: n / (2 * np.sum(y == c)) for c in (0, 1)}
    sw = np.where(y == 1, cw[1], cw[0])
    params = net.weights + net.biases
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    best = (-1.0, None, 0)
    step = 0
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            pre, acts = _forward(net, x[idx])
            z = acts[-1].ravel()
            p = 1 / (1 + np.exp(-np.clip(z, -40, 40)))
            g = (sw[idx] * (p - y[idx]) / len(idx))[:, None]
            gw, gb = [None] * len(net.weights), [None] * len(net.weights)
            for i in reversed(range(len(net.weights))):
                if i < net.depth:
                    g = g * 2 * pre[i]
                gw[i] = g.T @ acts[i] + weight_decay * net.weights[i]
                gb[i] = g.sum(axis=0)
                g = g @ net.weights[i]
            step += 1
            for k, (p_, gr) in enumerate(zip(params, gw + gb)):
                m[k] = 0.9 * m[k] + 0.1 * gr
                v[k] = 0.999 * v[k] + 0.001 * gr * gr
                p_ -= lr * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v[k] / (1 - 0.999 ** step)) + 1e-8)
        auc = roc_auc_score(y_val, net.logits(x_val))
        if auc > best[0]:
            best = (auc, ([w.copy() for w in net.weights], [b.copy() for b in net.biases]), epoch)
        elif epoch - best[2] >= patience:
            break
    net.weights, net.biases = best[1]
    return {"val_auc": best[0], "best_epoch": best[2]}


# ---- fixed-point integer simulation (what BFV computes exactly) -------------

@dataclass(frozen=True)
class QuantizedNet:
    x_bits: int                        # input scale Sx = 2^x_bits
    w_bits: int                        # weight scale Sw = 2^w_bits (every layer)
    w_q: list                          # integer weight matrices (object arrays)
    b_q: list                          # integer biases, at the layer's output scale
    out_scale: int                     # scale of the final integer logit
    bound: float                       # worst-case |dequantized logit - float logit| on the input box
    z_max: int                         # worst-case |integer logit| on the input box
    hidden_delta: tuple                # per hidden layer: worst-case |h_hat - h| per unit (before squaring)
    hidden_amax: tuple                 # per hidden layer: worst-case a_hat = h_hat^2 per unit on the box

    @property
    def t_bits(self) -> int:
        """Bits of the smallest plaintext modulus (or CRT product) with no wraparound."""
        return (2 * self.z_max + 1).bit_length()


def quantize(net: Net, x_bits: int, w_bits: int | None = None,
             lo: np.ndarray | None = None, hi: np.ndarray | None = None) -> QuantizedNet:
    """Quantize ``net`` and bound its error for every input with lo <= x <= hi (default [0, 1]^d).

    Separate input and weight scales (option B); a narrower published input box
    (option A) is sound for every input the client verifies lies inside it.
    """
    w_bits = x_bits if w_bits is None else w_bits
    sx, sw = 2 ** x_bits, 2 ** w_bits
    d = net.weights[0].shape[1]
    lo = np.zeros(d) if lo is None else np.asarray(lo, dtype=float)
    hi = np.ones(d) if hi is None else np.asarray(hi, dtype=float)
    scale, w_q, b_q, hidden_delta, hidden_amax = sx, [], [], [], []
    delta = np.full(d, 0.5 / sx)                                  # |x_hat - x| <= 1/(2 Sx)
    # x_hat = round(x Sx)/Sx is monotone in x, so |x_hat| <= max(|round(lo Sx)|, |round(hi Sx)|)/Sx
    mag = np.maximum(np.abs(np.rint(lo * sx)), np.abs(np.rint(hi * sx))) / sx
    for i, (w, b) in enumerate(zip(net.weights, net.biases)):
        out_scale = scale * sw
        wq = np.rint(w * sw).astype(np.int64).astype(object)
        bq = np.array([round(float(v) * out_scale) for v in b], dtype=object)
        w_q.append(wq), b_q.append(bq)
        # float interval of h = W a + b over the box a in [lo, hi]
        h_lo = b + np.minimum(w * lo, w * hi).sum(axis=1)
        h_hi = b + np.maximum(w * lo, w * hi).sum(axis=1)
        # |h_hat - h| <= sum |W| delta + (1/(2 Sw)) sum |a_hat| + 1/(2 S_out)
        delta = np.abs(w) @ delta + (0.5 / sw) * mag.sum() + 0.5 / out_scale
        m_h = np.maximum(np.abs(h_lo), np.abs(h_hi))
        if i < net.depth:                # square: |h_hat^2 - h^2| <= delta_h (2|h| + delta_h)
            straddle = (h_lo <= 0) & (h_hi >= 0)
            lo = np.where(straddle, 0.0, np.minimum(h_lo ** 2, h_hi ** 2))
            hi = m_h ** 2
            delta_h = delta
            hidden_delta.append(delta_h.copy())
            delta = delta_h * (2 * m_h + delta_h)
            mag = (m_h + delta_h) ** 2       # |h_hat| <= |h| + delta_h, then squared
            hidden_amax.append(mag.copy())
            scale = out_scale * out_scale
        else:
            mag = m_h + delta
            scale = out_scale
    bound = float(delta[0])
    z_max = int(np.ceil(float(mag[0]) * scale)) + 1
    return QuantizedNet(x_bits, w_bits, w_q, b_q, scale, bound, z_max, tuple(hidden_delta),
                        tuple(hidden_amax))


def integer_logits(q: QuantizedNet, x: np.ndarray) -> list[int]:
    """Exact integer logits (Python ints) for every row of x in [0, 1]^d."""
    a = _first_layer(q, x)
    last = len(q.w_q) - 1
    for i, (wq, bq) in enumerate(zip(q.w_q, q.b_q)):
        h = a if i == 0 else a.dot(wq.T) + bq
        a = h * h if i < last else h
    return [int(v) for v in a.ravel()]


def _first_layer(q: QuantizedNet, x: np.ndarray) -> np.ndarray:
    """Exact first-layer integer pre-activations (object array).

    Uses int64 when |x_q| * sum|w_q| + |b_q| < 2^62 is guaranteed for every
    unit (exact, and much faster); otherwise Python integers.
    """
    xq = np.rint(x * 2 ** q.x_bits).astype(np.int64)
    wq, bq = q.w_q[0], q.b_q[0]
    x_max = int(np.abs(xq).max()) if xq.size else 0
    w_abs = max(sum(abs(int(v)) for v in row) for row in wq)
    if x_max * w_abs + max(abs(int(v)) for v in bq) < 2 ** 62:
        h = xq @ wq.astype(np.int64).T + bq.astype(np.int64)
        return h.astype(object)
    return xq.astype(object).dot(wq.T) + bq


def dequantize(q: QuantizedNet, z_int) -> np.ndarray:
    return np.array([int(v) for v in z_int], dtype=float) / q.out_scale


# ---- per-patient bound, computable by the server under encryption (option C) ----
#
# Notation (dequantized units): h_hat, a_hat = h_hat^2 are the quantized hidden
# values the encrypted circuit computes for this patient; delta1 is the global
# worst-case |h_hat - h| of the first hidden layer.
#
# Layer 1:  |a_hat - a| <= delta1 (2|h_hat| + delta1)
#           2|h_hat| <= a_hat / c + c            (AM-GM, any c > 0)
# so the first-layer activation error is linear in a_hat with non-negative
# coefficients. A linear layer keeps it linear (|W| times it, plus weight and
# bias rounding). For a second square layer with per-patient pre-activation
# error D (linear in a_hat, >= 0):
#           |a2_hat - a2| <= D (2|h2_hat| + D) <= (1 + 1/g) D^2 + g a2_hat   (any g > 0)
# which the server evaluates with one extra squaring (D^2) per unit. The
# output layer is linear again. Every coefficient is non-negative and every
# input to it (a_hat, D, a2_hat) is non-negative, so rounding coefficients up
# keeps the result an upper bound.

def integer_forward(q: QuantizedNet, x: np.ndarray) -> tuple[list, list[int]]:
    """Exact integer activations after every square layer, and their scales."""
    sx, sw = 2 ** q.x_bits, 2 ** q.w_bits
    a, scale = None, sx
    acts, scales = [], []
    last = len(q.w_q) - 1
    for i, (wq, bq) in enumerate(zip(q.w_q, q.b_q)):
        h = _first_layer(q, x) if i == 0 else a.dot(wq.T) + bq
        scale *= sw
        if i < last:
            a, scale = h * h, scale * scale
            acts.append(a), scales.append(scale)
    return acts, scales


def fit_amgm(model: Net, q: QuantizedNet, x_train: np.ndarray) -> list[np.ndarray]:
    """Per-unit AM-GM constants that keep the expected bound small (server side).

    Any positive constants keep the bound sound; these are chosen from the
    float network's hidden activations on training data, which makes the
    bound tight for typical patients.
    """
    h1 = x_train @ model.weights[0].T + model.biases[0]
    a1 = h1 * h1
    consts = [np.sqrt(np.mean(a1, axis=0)) + 1e-12]
    if model.depth == 2:
        sw = 2 ** q.w_bits
        d1 = q.hidden_delta[0]
        s2 = (2 ** q.x_bits * sw) ** 2 * sw
        err1 = a1 * (d1 / consts[0]) + d1 * (consts[0] + d1)
        dk = err1 @ np.abs(model.weights[1]).T + (0.5 / sw) * a1.sum(axis=1, keepdims=True) + 0.5 / s2
        h2 = a1 @ model.weights[1].T + model.biases[1]
        consts.append(np.sqrt(np.mean(dk ** 2, axis=0)) / (np.sqrt(np.mean(h2 ** 2, axis=0)) + 1e-12) + 1e-12)
    return consts


def patient_bounds(model: Net, q: QuantizedNet, x: np.ndarray, consts: list[np.ndarray],
                   pixel_sum: bool = False) -> np.ndarray:
    """Per-patient upper bound on |dequantized logit - float logit| (depth 1 or 2).

    With ``pixel_sum`` the first-layer weight-rounding term uses the patient's
    own quantized pixel sum S(x) instead of its worst case over the input box
    (option E'). The bound is then a polynomial in S whose coefficients the
    server computes under encryption; the client, which knows S, combines them.
    """
    if model.depth not in (1, 2):
        raise ValueError("per-patient bound implemented for one or two square layers")
    sw = 2 ** q.w_bits
    acts, scales = integer_forward(q, x)
    a1 = acts[0].astype(float) / scales[0]
    d1, c = q.hidden_delta[0], consts[0]
    if pixel_sum:
        sx = 2 ** q.x_bits
        xq = np.rint(x * sx) / sx                                       # the client's quantized pixels
        alpha = (0.5 / sx) * np.abs(model.weights[0]).sum(axis=1) + 0.5 / (sx * sw)
        d1 = alpha[None, :] + (0.5 / sw) * np.abs(xq).sum(axis=1, keepdims=True)
    # first-layer activation error, per patient and unit: e_j = d1_j (a_hat_j / c_j + c_j + d1_j)
    err1 = a1 * (d1 / c) + d1 * (c + d1)
    if model.depth == 1:
        w2 = model.weights[1].ravel()
        return err1 @ np.abs(w2) + (0.5 / sw) * a1.sum(axis=1) + 0.5 / (scales[0] * sw)
    w2, w3 = model.weights[1], model.weights[2].ravel()
    a2 = acts[1].astype(float) / scales[1]
    s2 = scales[0] * sw                               # scale of the second pre-activation
    dk = err1 @ np.abs(w2).T + (0.5 / sw) * a1.sum(axis=1, keepdims=True) + 0.5 / s2
    g = consts[1]
    err2 = (1 + 1 / g) * dk ** 2 + g * a2
    return err2 @ np.abs(w3) + (0.5 / sw) * a2.sum(axis=1) + 0.5 / (scales[1] * sw)


BOUND_EXTRA_BITS = 4      # the integer bound is computed at 2^4 times the logit scale


def patient_bound_bits(model: Net, q: QuantizedNet, consts: list[np.ndarray]) -> int:
    """Plaintext bits so the encrypted per-patient bound (and D^2) never wraps, for any box input."""
    sw = 2 ** q.w_bits
    a1 = q.hidden_amax[0]
    d1, c = q.hidden_delta[0], consts[0]
    err1 = a1 * (d1 / c) + d1 * (c + d1)
    s1 = (2 ** q.x_bits * sw) ** 2                     # scale of a1
    if model.depth == 1:
        b_max = err1 @ np.abs(model.weights[1].ravel()) + (0.5 / sw) * a1.sum() + 0.5 / (s1 * sw)
        return (2 * int(np.ceil(b_max * s1 * sw * 2 ** BOUND_EXTRA_BITS)) + 1).bit_length()
    s2 = s1 * sw
    dk = err1 @ np.abs(model.weights[1]).T + (0.5 / sw) * a1.sum() + 0.5 / s2
    a2, g = q.hidden_amax[1], consts[1]
    err2 = (1 + 1 / g) * dk ** 2 + g * a2
    b_max = err2 @ np.abs(model.weights[2].ravel()) + (0.5 / sw) * a2.sum() + 0.5 / (s2 * s2 * sw)
    d_sq_max = float((dk.max() * s2 * 2 ** BOUND_EXTRA_BITS) ** 2)
    return max((2 * int(np.ceil(b_max * s2 * s2 * sw * 2 ** BOUND_EXTRA_BITS)) + 1).bit_length(),
               (2 * int(np.ceil(d_sq_max)) + 1).bit_length())
