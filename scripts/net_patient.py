"""Option C: per-patient bounds computed by the server alongside the encrypted logit.

For every candidate setting (input bits, weight bits), the plaintext modulus
must hold both the logit and the encrypted bound without wraparound; that
decides its CRT-moduli cost. For each cost k the setting with the highest
VALIDATION certified fraction is kept; the escalation ladder is then chosen on
validation. Test results include a per-patient soundness check: every
patient's actual error must be below its bound.

Run: uv run python scripts/net_patient.py
Writes results/net_patient.json.
"""

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

from certified import certify, net
from certified.pneumonia import load, reference_net

ROOT = Path(__file__).resolve().parents[1]
MODULUS_BITS = 50             # measured with scripts/bfv_modulus_probe.py
MAX_MODULI = 6
X_BITS = range(2, 17)
EXTRA_W_BITS = range(0, 11, 2)


PIXEL_SUM = "--pixel-sum" in sys.argv


def level_data(model, q, consts, x):
    z_hat = net.dequantize(q, net.integer_logits(q, x))
    return z_hat, net.patient_bounds(model, q, x, consts, pixel_sum=PIXEL_SUM)


def build_ladder(model, x_train, x_val, z_val):
    best = {}
    for xb in X_BITS:
        for extra in EXTRA_W_BITS:
            q = net.quantize(model, xb, xb + extra)
            consts = net.fit_amgm(model, q, x_train)
            bits = max(q.t_bits, net.patient_bound_bits(model, q, consts))
            k = -(-bits // MODULUS_BITS)
            if k > MAX_MODULI:
                continue
            z_hat, b = level_data(model, q, consts, x_val)
            frac = float(np.mean(np.abs(z_hat) > b))
            if k not in best or frac > best[k][0]:
                best[k] = (frac, q, consts, bits)
    ladder, last = [], -1.0
    for k in sorted(best):
        if best[k][0] > last:
            ladder.append((k, *best[k][1:]))
            last = best[k][0]
    return ladder


def choose(ladder, z_val, val_levels):
    top = len(ladder) - 1
    best = None
    for r in range(top + 1):
        for subset in combinations(range(top), r):
            idx = list(subset) + [top]
            a = certify.escalate_apr(z_val, [val_levels[i][0] for i in idx], [val_levels[i][1] for i in idx],
                                     [ladder[i][0] for i in idx], [ladder[i][1].bound for i in idx])
            key = (a["referred"], a["mean_cost"])
            if best is None or key < best[0]:
                best = (key, idx)
    return best[1]


def main() -> None:
    data = load()
    (xt, _), (xv, _), (xs, _) = data["train"], data["val"], data["test"]
    out = {"modulus_bits_assumption": MODULUS_BITS, "bound_extra_bits": net.BOUND_EXTRA_BITS, "models": {}}
    names = [a for a in sys.argv[1:] if not a.startswith("--")] or ["M1", "M2"]
    for name in names:
        model, _ = reference_net(name, data)
        z_val, z = model.logits(xv), model.logits(xs)
        ladder = build_ladder(model, xt, xv, z_val)
        if not ladder:
            out["models"][name] = {"ladder": []}
            print(name, "no setting fits", flush=True)
            continue
        val_levels = [level_data(model, q, c, xv) for _, q, c, _ in ladder]
        chosen = choose(ladder, z_val, val_levels)
        test_levels = [level_data(model, q, c, xs) for _, q, c, _ in ladder]
        rows = []
        for (k, q, c, bits), (z_hat, b) in zip(ladder, test_levels):
            err = np.abs(z_hat - z)
            s = certify.single_level(z_hat, z, b)
            rows.append({"moduli": k, "x_bits": q.x_bits, "w_bits": q.w_bits, "plaintext_bits": bits,
                         "global_bound": q.bound, "patient_bound_median": float(np.median(b)),
                         "sound_every_patient": bool(np.all(err <= b)),
                         "max_error_over_bound": float(np.max(err / b)), **s})
        apr = certify.escalate_apr(z, [test_levels[i][0] for i in chosen], [test_levels[i][1] for i in chosen],
                                   [ladder[i][0] for i in chosen], [ladder[i][1].bound for i in chosen])
        top_fixed = rows[-1]
        out["models"][name] = {"levels": rows, "ladder_chosen_on_validation": [ladder[i][0] for i in chosen],
                               "apr": apr}
        for r in rows:
            print(f"{name} k={r['moduli']} 2^{r['x_bits']}/2^{r['w_bits']} bits={r['plaintext_bits']} "
                  f"global={r['global_bound']:.3g} median_patient={r['patient_bound_median']:.3g} "
                  f"cert={r['certified_fraction']:.3f} sound={r['sound_every_patient']} "
                  f"max err/bound={r['max_error_over_bound']:.3f} flips cert={r['flips_among_certified']}", flush=True)
        print(f"{name} ladder {out['models'][name]['ladder_chosen_on_validation']}: cost {apr['mean_cost']:.2f} "
              f"vs top {top_fixed['moduli']}; referred {apr['referred']}; wrong {apr['wrong_diagnoses']}", flush=True)

    tag = ("" if names == ["M1", "M2"] else "_" + "_".join(names)) + ("_pixel_sum" if PIXEL_SUM else "")
    (ROOT / "results" / f"net_patient{tag}.json").write_text(json.dumps(out, indent=2) + "\n")
    lines = ["# Option C: per-patient bounds computed under encryption\n",
             "Generated by `scripts/net_patient.py`. Costs in modulus-passes per patient (assumes "
             f"~{MODULUS_BITS} usable bits per modulus). The plaintext must hold the logit and the bound.\n"]
    for name, m in out["models"].items():
        lines += [f"\n## {name}\n",
                  "| moduli | Sx / Sw | bits | global bound | median per-patient bound | certified | sound for every patient | flips among certified |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in m.get("levels", []):
            lines.append(f"| {r['moduli']} | 2^{r['x_bits']} / 2^{r['w_bits']} | {r['plaintext_bits']} | "
                         f"{r['global_bound']:.3g} | {r['patient_bound_median']:.3g} | {r['certified_fraction']:.3f} | "
                         f"{r['sound_every_patient']} | {r['flips_among_certified']} |")
        if m.get("apr"):
            a = m["apr"]
            lines.append(f"\nLadder chosen on validation: {m['ladder_chosen_on_validation']} moduli. Mean cost "
                         f"{a['mean_cost']:.2f} modulus-passes per patient; referred {a['referred']}; "
                         f"wrong diagnoses {a['wrong_diagnoses']}; patients per level {a['patients_per_level']}.")
    print("\n".join(lines) + "\n")
    print(f"saved results/net_patient{tag}.json")


if __name__ == "__main__":
    main()
