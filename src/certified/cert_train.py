"""Option D: fine-tune a network so its per-patient bound certifies more patients.

Adds to the training loss lambda * mean(relu(kappa * B(x) - |z(x)|)), where
B(x) is the float form of the per-patient bound (net.patient_bounds) at a
target precision. The AM-GM constants are held fixed during each epoch.
Gradients are derived by hand and checked by finite differences in
tests/test_cert_train.py.
"""

import numpy as np

from . import net


def _setting(sx_bits: int, sw_bits: int, d: int) -> dict:
    sx, sw = 2.0 ** sx_bits, 2.0 ** sw_bits
    s1 = sx * sw
    return {"ex": 0.5 / sx, "ew": 0.5 / sw, "eb1": 0.5 / s1, "mag": float(d),
            "eb2": 0.5 / (s1 * s1 * sw), "s1": s1, "sw": sw}


def bound_and_grads(model: net.Net, x: np.ndarray, consts: list, sx_bits: int, sw_bits: int,
                    kappa: float = 1.0):
    """Hinge loss mean(relu(kappa*B - |z|)) and its gradients w.r.t. weights and biases.

    Uses float activations (the quantized ones differ by at most the bound itself).
    Returns (loss, B, z, grad_weights, grad_biases).
    """
    st = _setting(sx_bits, sw_bits, x.shape[1])
    w1, b1 = model.weights[0], model.biases[0]
    h1 = x @ w1.T + b1
    a1 = h1 * h1
    delta = st["ex"] * np.abs(w1).sum(axis=1) + st["ew"] * st["mag"] + st["eb1"]   # per unit
    c = consts[0]
    e1 = delta * (a1 / c + c + delta)                                               # (n, H1)
    n = len(x)
    gw = [np.zeros_like(w) for w in model.weights]
    gb = [np.zeros_like(b) for b in model.biases]

    if model.depth == 1:
        w2, b2 = model.weights[1].ravel(), model.biases[1]
        z = a1 @ w2 + b2[0]
        B = e1 @ np.abs(w2) + st["ew"] * a1.sum(axis=1) + st["eb2"]
        active = (kappa * B - np.abs(z)) > 0
        loss = float(np.mean(np.maximum(kappa * B - np.abs(z), 0.0)))
        r = active / n                                  # d loss / d (kappa B - |z|) per sample
        sz = np.sign(z)
        # d/d w2
        gw[1] = (kappa * (r[:, None] * e1).sum(axis=0) * np.sign(w2)
                 - (r * sz)[:, None].T @ a1).reshape(gw[1].shape)
        gb[1] = np.array([-(r * sz).sum()])
        # d/d a1 and d/d delta
        dB_da1 = np.abs(w2) * delta / c + st["ew"]                                  # (H1,)
        g_a1 = r[:, None] * (kappa * dB_da1[None, :] - sz[:, None] * w2[None, :])
        g_delta = kappa * (r[:, None] * np.abs(w2)[None, :] * (a1 / c + c + 2 * delta)).sum(axis=0)
    else:
        w2, b2 = model.weights[1], model.biases[1]
        w3, b3 = model.weights[2].ravel(), model.biases[2]
        h2 = a1 @ w2.T + b2
        a2 = h2 * h2
        z = a2 @ w3 + b3[0]
        D = e1 @ np.abs(w2).T + st["ew"] * a1.sum(axis=1, keepdims=True) + st["eb2"]
        g = consts[1]
        f = (1 + 1 / g) * D * D + g * a2
        eb3 = 0.5 / ((st["s1"] ** 2 * st["sw"]) ** 2 * st["sw"])                   # output bias rounding
        B = f @ np.abs(w3) + st["ew"] * a2.sum(axis=1) + eb3
        active = (kappa * B - np.abs(z)) > 0
        loss = float(np.mean(np.maximum(kappa * B - np.abs(z), 0.0)))
        r = active / n
        sz = np.sign(z)
        gw[2] = (kappa * (r[:, None] * f).sum(axis=0) * np.sign(w3)
                 - (r * sz) @ a2).reshape(gw[2].shape)
        gb[2] = np.array([-(r * sz).sum()])
        dB_dD = kappa * np.abs(w3)[None, :] * (1 + 1 / g)[None, :] * 2 * D * r[:, None]     # (n, H2)
        dL_da2 = r[:, None] * (kappa * (np.abs(w3) * g + st["ew"])[None, :] - sz[:, None] * w3[None, :])
        dL_dh2 = dL_da2 * 2 * h2
        gw[1] = dL_dh2.T @ a1 + np.sign(w2) * (dB_dD.T @ e1)
        gb[1] = dL_dh2.sum(axis=0)
        g_a1 = dL_dh2 @ w2 + dB_dD @ (np.abs(w2) * (delta / c)[None, :]) + st["ew"] * dB_dD.sum(axis=1, keepdims=True)
        g_delta = ((dB_dD @ np.abs(w2)) * (a1 / c + c + 2 * delta)).sum(axis=0)

    g_h1 = g_a1 * 2 * h1
    gw[0] = g_h1.T @ x + g_delta[:, None] * st["ex"] * np.sign(w1)
    gb[0] = g_h1.sum(axis=0)
    return loss, B, z, gw, gb


def amgm_consts(model: net.Net, x: np.ndarray, sx_bits: int, sw_bits: int) -> list:
    """AM-GM constants from training statistics (same rule as net.fit_amgm, float form)."""
    q = net.quantize(model, sx_bits, sw_bits)
    return net.fit_amgm(model, q, x)


def finetune(model: net.Net, data: dict, sx_bits: int, sw_bits: int, lam: float, kappa: float = 1.5,
             lr: float = 1e-3, epochs: int = 40, batch: int = 128, seed: int = 0) -> tuple[net.Net, dict]:
    """Class-weighted logistic loss + lam * certification hinge, Adam; keep the epoch with the
    highest validation certified fraction at the target setting whose validation AUC is within
    0.005 of the starting model's."""
    from sklearn.metrics import roc_auc_score
    (x, y), (xv, yv) = data["train"], data["val"]
    m = net.Net([w.copy() for w in model.weights], [b.copy() for b in model.biases])
    base_auc = roc_auc_score(yv, model.logits(xv))
    rng = np.random.default_rng(seed)
    nn = len(y)
    cw = {c_: nn / (2 * np.sum(y == c_)) for c_ in (0, 1)}
    sw_ = np.where(y == 1, cw[1], cw[0])
    params = m.weights + m.biases
    mom = [np.zeros_like(p) for p in params]
    vel = [np.zeros_like(p) for p in params]
    step, best, history = 0, None, []

    def val_cert(mm):
        q = net.quantize(mm, sx_bits, sw_bits)
        consts = net.fit_amgm(mm, q, x)
        z_hat = net.dequantize(q, net.integer_logits(q, xv))
        return float(np.mean(np.abs(z_hat) > net.patient_bounds(mm, q, xv, consts)))

    for epoch in range(epochs):
        consts = amgm_consts(m, x, sx_bits, sw_bits)
        order = rng.permutation(nn)
        for s in range(0, nn, batch):
            idx = order[s:s + batch]
            pre, acts = net._forward(m, x[idx])
            z = acts[-1].ravel()
            p = 1 / (1 + np.exp(-np.clip(z, -40, 40)))
            g = (sw_[idx] * (p - y[idx]) / len(idx))[:, None]
            gw, gb = [None] * len(m.weights), [None] * len(m.weights)
            for i in reversed(range(len(m.weights))):
                if i < m.depth:
                    g = g * 2 * pre[i]
                gw[i] = g.T @ acts[i]
                gb[i] = g.sum(axis=0)
                g = g @ m.weights[i]
            _, _, _, cgw, cgb = bound_and_grads(m, x[idx], consts, sx_bits, sw_bits, kappa)
            step += 1
            for k, (p_, gr) in enumerate(zip(params, [a + lam * b for a, b in zip(gw + gb, cgw + cgb)])):
                mom[k] = 0.9 * mom[k] + 0.1 * gr
                vel[k] = 0.999 * vel[k] + 0.001 * gr * gr
                p_ -= lr * (mom[k] / (1 - 0.9 ** step)) / (np.sqrt(vel[k] / (1 - 0.999 ** step)) + 1e-8)
        auc = roc_auc_score(yv, m.logits(xv))
        cert = val_cert(m)
        history.append({"epoch": epoch, "val_auc": float(auc), "val_certified": cert})
        if auc >= base_auc - 0.005 and (best is None or cert > best[0]):
            best = (cert, [w.copy() for w in m.weights], [b.copy() for b in m.biases], epoch, auc)
    if best is None:
        return model, {"improved": False, "history": history, "base_val_auc": float(base_auc)}
    out = net.Net(best[1], best[2])
    return out, {"improved": True, "val_certified": best[0], "best_epoch": best[3], "val_auc": float(best[4]),
                 "base_val_auc": float(base_auc), "lambda": lam, "kappa": kappa,
                 "target_bits": [sx_bits, sw_bits], "history": history}
