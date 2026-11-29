"""Encrypted inference on OCT (disease vs normal): BFV with CRT and certificates vs CKKS.

Levels and the escalation ladder are chosen on VALIDATION (float bound, exact
CRT-moduli counts). Every chosen level then runs encrypted on all test
patients in one batch (patients across slots). A patient's escalated result
equals that level's result for them, so escalation outcomes are read from the
per-level runs; costs are reported per batch of 1024 patients, with model
encoding timed separately. CKKS runs the same float networks as the reference.

Run: OMP_NUM_THREADS=1 uv run python scripts/encrypted_oct.py [M1-16 M2-16]
Writes results/encrypted_oct.json.
"""

import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from certified import certify, fhe_net, ladder
from certified.pneumonia import load_binary, load_net

ROOT = Path(__file__).resolve().parents[1]
TASK = "oct_abnormal"


def timer_dict(t) -> dict:
    return {"keygen_s": t.keygen, "encrypt_s": t.encrypt, "model_encode_s": t.encode,
            "evaluate_s": t.evaluate, "decrypt_s": t.decrypt, **t.sizes}


def main() -> None:
    names = [a for a in sys.argv[1:]] or ["M1-16", "M2-16"]
    data = load_binary(TASK, 28)
    (xt, _), (xv, _), (xs, ys) = data["train"], data["val"], data["test"]
    out = {"task": TASK, "test_patients": len(ys), "batch_size": fhe_net.BATCH,
           "environment": {"cpu": next((l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                                        if l.startswith("model name")), ""), "logical_cpus": os.cpu_count(),
                           "omp_num_threads": os.environ.get("OMP_NUM_THREADS"), "python": platform.python_version()},
           "models": {}}
    for name in names:
        model, _ = load_net(f"{TASK}_28_{name}")
        z, z_val = model.logits(xs), model.logits(xv)
        lad = ladder.build_ladder_exact(model, xt, xv, z_val)
        val_levels = [ladder.level_data(model, q, c, xv) for _, q, c, _ in lad]
        chosen = ladder.choose(lad, z_val, val_levels)
        print(f"{name}: ladder levels {[k for k, *_ in lad]}, chosen on validation {[lad[i][0] for i in chosen]}", flush=True)
        levels = []
        for i in chosen:
            k, q, consts, bits = lad[i]
            r = fhe_net.bfv_level(model, q, consts, xs)
            s = certify.single_level(r["z_hat"], z, r["bounds"])
            lv = {"moduli": r["moduli"], "x_bits": q.x_bits, "w_bits": q.w_bits, "plaintext_bits": bits,
                  "sound_every_patient": bool(np.all(np.abs(r["z_hat"] - z) <= r["bounds"])),
                  **s, **timer_dict(r["timer"])}
            levels.append((lv, r))
            print(f"  BFV {r['moduli']} moduli (2^{q.x_bits}/2^{q.w_bits}): certified {s['certified_fraction']:.3f}, "
                  f"wrong {s['flips_among_certified']}, sound {lv['sound_every_patient']}, "
                  f"evaluate {lv['evaluate_s']:.1f}s + model encode {lv['model_encode_s']:.1f}s, ring {lv['ring_dim']}", flush=True)
        apr = certify.escalate_apr(z, [r["z_hat"] for _, r in levels], [r["bounds"] for _, r in levels],
                                   [lv["moduli"] for lv, _ in levels], [lad[i][1].bound for i in chosen])
        esc_frac = 1 - apr["patients_per_level"][0] / len(z)
        ppl = apr["patients_per_level"]
        reach = [1.0] + [1 - sum(ppl[:i]) / len(z) for i in range(1, len(levels))]   # share reaching each level
        cost = {"cheap_level_eval_s": levels[0][0]["evaluate_s"],
                "top_level_eval_s": levels[-1][0]["evaluate_s"],
                "escalated_fraction": esc_frac, "reach_fraction_per_level": reach,
                "per_patient_at_volume_ms": 1e3 * sum(r * lv["evaluate_s"] for r, (lv, _) in zip(reach, levels))
                / fhe_net.BATCH}
        zc, tc = fhe_net.ckks_pass(model, xs)
        ckks = {"max_abs_error": float(np.max(np.abs(zc - z))), "decision_agreement": float(np.mean((zc > 0) == (z > 0))),
                "auc": float(roc_auc_score(ys, zc)), **timer_dict(tc),
                "per_patient_ms": 1e3 * tc.evaluate / fhe_net.BATCH}
        print(f"  CKKS: evaluate {tc.evaluate:.1f}s, ring {tc.sizes['ring_dim']}, max error {ckks['max_abs_error']:.2e}", flush=True)
        print(f"  escalation: {apr}", flush=True)
        out["models"][name] = {"test_auc": float(roc_auc_score(ys, z)), "ladder": [lv for lv, _ in levels],
                               "escalation": apr, "cost": cost, "ckks": ckks}
        (ROOT / "results" / "encrypted_oct.json").write_text(json.dumps(out, indent=2) + "\n")
    print("saved results/encrypted_oct.json")


if __name__ == "__main__":
    main()
