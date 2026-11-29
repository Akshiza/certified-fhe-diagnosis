"""Option D: fine-tune M1 and M2 so a cheaper precision level certifies more patients.

Target setting per model: M1 at its 2-moduli level from option C (2^10 / 2^10);
M2 at the 4-moduli setting with the smallest median per-patient validation
bound. lambda is chosen on validation (AUC may drop by at most 0.005).
The fine-tuned models are saved as M1-cert and M2-cert.

Run: uv run python scripts/train_certifiable.py
"""

import json
from pathlib import Path

import numpy as np

from certified import cert_train, net
from certified.pneumonia import load, reference_net, save_net

ROOT = Path(__file__).resolve().parents[1]
MODULUS_BITS = 50                      # measured with scripts/bfv_modulus_probe.py
LAMBDAS = (0.1, 1.0, 10.0)


def target_setting(model, data, moduli: int) -> tuple[int, int]:
    (xt, _), (xv, _) = data["train"], data["val"]
    best = None
    for xb in range(2, 17):
        for wb in range(xb, xb + 11, 2):
            q = net.quantize(model, xb, wb)
            consts = net.fit_amgm(model, q, xt)
            bits = max(q.t_bits, net.patient_bound_bits(model, q, consts))
            if -(-bits // MODULUS_BITS) != moduli:
                continue
            med = float(np.median(net.patient_bounds(model, q, xv, consts)))
            if best is None or med < best[0]:
                best = (med, xb, wb)
    return best[1], best[2]


def main() -> None:
    data = load()
    summary = {}
    for name, target in (("M1", (10, 10)), ("M2", None)):
        model, _ = reference_net(name, data)
        sx, sw = target if target else target_setting(model, data, moduli=4)
        best = None
        for lam in LAMBDAS:
            tuned, info = cert_train.finetune(model, data, sx, sw, lam)
            print(f"{name} target 2^{sx}/2^{sw} lambda={lam}: improved={info['improved']} "
                  f"val_cert={info.get('val_certified')} val_auc={info.get('val_auc')} "
                  f"(base {info['base_val_auc']:.4f})", flush=True)
            if info["improved"] and (best is None or info["val_certified"] > best[1]["val_certified"]):
                best = (tuned, info)
        if best is None:
            summary[name] = {"improved": False, "target_bits": [sx, sw]}
            continue
        save_net(f"{name}-cert", best[0], {k: v for k, v in best[1].items() if k != "history"})
        summary[name] = {k: v for k, v in best[1].items() if k != "history"}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "train_certifiable.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("saved results/train_certifiable.json")


if __name__ == "__main__":
    main()
