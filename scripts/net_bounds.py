"""Tightening the network bound: options A (published input box) and B (separate scales).

For each network and variant, the escalation ladder is built per CRT budget:
for k = 1..MAX_MODULI moduli, the setting with the smallest bound whose
plaintext needs at most k * MODULUS_BITS bits. Certificates use the global
(worst-case over the input box) bound. Under option A the box is the per-pixel
range of the TRAINING images; a test image outside it is referred, never
certified (the client can check this itself before encrypting).

Run: uv run python scripts/net_bounds.py
Writes results/net_bounds.json.
"""

import json
from pathlib import Path

import numpy as np

from certified import certify, net
from certified.pneumonia import load, reference_net

ROOT = Path(__file__).resolve().parents[1]
MODULUS_BITS = 50             # measured with scripts/bfv_modulus_probe.py
MAX_MODULI = 6
X_BITS = range(2, 17)
EXTRA_W_BITS = range(0, 11)


def candidates(model, separate: bool, lo, hi):
    for xb in X_BITS:
        for extra in (EXTRA_W_BITS if separate else (0,)):
            yield net.quantize(model, xb, xb + extra, lo, hi)


def build_ladder(model, separate: bool, lo, hi) -> list:
    best = {}
    for q in candidates(model, separate, lo, hi):
        k = -(-q.t_bits // MODULUS_BITS)
        if k <= MAX_MODULI and (k not in best or q.bound < best[k].bound):
            best[k] = q
    ladder, last = [], float("inf")
    for k in sorted(best):                       # keep only levels that improve the bound
        if best[k].bound < last:
            ladder.append((k, best[k]))
            last = best[k].bound
    return ladder


def level_scores(ladder, x, inside):
    out = []
    for _, q in ladder:
        z_hat = net.dequantize(q, net.integer_logits(q, x))
        out.append(np.where(inside, z_hat, 0.0))     # outside the published box: never certified
    return out


def choose_levels(ladder, z_val, val_hats) -> list[int]:
    """Ladder subset (always ending at the top level) with the lowest VALIDATION cost."""
    from itertools import combinations
    top = len(ladder) - 1
    best = None
    for r in range(0, top + 1):
        for subset in combinations(range(top), r):
            idx = list(subset) + [top]
            a = certify.escalate_apr(z_val, [val_hats[i] for i in idx],
                                     [ladder[i][1].bound for i in idx], [ladder[i][0] for i in idx])
            key = (a["referred"], a["mean_cost"])
            if best is None or key < best[0]:
                best = (key, idx)
    return best[1]


def evaluate(ladder, z, z_hats, inside, chosen) -> dict:
    levels = []
    for (k, q), z_hat in zip(ladder, z_hats):
        s = certify.single_level(z_hat, z, q.bound)
        err = np.abs(z_hat - z)[inside]
        levels.append({"moduli": k, "x_bits": q.x_bits, "w_bits": q.w_bits, "t_bits": q.t_bits,
                       "bound": q.bound, "max_observed_error": float(err.max()),
                       "bound_covers_errors": bool(err.max() <= q.bound), **s})
    apr = certify.escalate_apr(z, [z_hats[i] for i in chosen], [ladder[i][1].bound for i in chosen],
                               [ladder[i][0] for i in chosen]) if ladder else None
    return {"outside_box": int((~inside).sum()), "levels": levels,
            "ladder_chosen_on_validation": [ladder[i][0] for i in chosen], "apr": apr}


def main() -> None:
    data = load()
    (xt, _), (xv, _), (xs, _) = data["train"], data["val"], data["test"]
    train_lo, train_hi = xt.min(axis=0), xt.max(axis=0)
    variants = {
        "baseline": (False, None, None),
        "A_training_box": (False, train_lo, train_hi),
        "B_separate_scales": (True, None, None),
        "A+B": (True, train_lo, train_hi),
    }
    out = {"modulus_bits_assumption": MODULUS_BITS,
           "training_box_width_mean": float((train_hi - train_lo).mean()), "models": {}}
    for name in ("M1", "M2"):
        model, _ = reference_net(name, data)
        z, z_val = model.logits(xs), model.logits(xv)
        out["models"][name] = {}
        for v, (sep, lo, hi) in variants.items():
            def box(x):
                return np.ones(len(x), bool) if lo is None else np.all((x >= lo) & (x <= hi), axis=1)
            ladder = build_ladder(model, sep, lo, hi)
            chosen = choose_levels(ladder, z_val, level_scores(ladder, xv, box(xv)))
            inside = box(xs)
            r = evaluate(ladder, z, level_scores(ladder, xs, inside), inside, chosen)
            out["models"][name][v] = r
            a = r["apr"]
            print(f"{name} {v:18} chosen={r['ladder_chosen_on_validation']} levels={[(l['moduli'], round(l['bound'], 3), round(l['certified_fraction'], 3)) for l in r['levels']]}"
                  f" APR cost={a['mean_cost']:.2f} referred={a['referred']} wrong={a['wrong_diagnoses']}"
                  if a else f"{name} {v}: no ladder", flush=True)

    (ROOT / "results" / "net_bounds.json").write_text(json.dumps(out, indent=2) + "\n")
    lines = ["# Tightening the bound: options A and B\n",
             "Generated by `scripts/net_bounds.py`. Costs in modulus-passes per patient, assuming "
             f"~{MODULUS_BITS} usable bits per plaintext modulus. Test images: 624.\n"]
    for name, vs in out["models"].items():
        lines += [f"\n## {name}\n",
                  "| variant | outside box | levels: moduli → bound (certified alone) | ladder chosen on validation | escalation cost | top-level cost | referred | wrong |",
                  "|---|---|---|---|---|---|---|---|"]
        for v, r in vs.items():
            lad = "; ".join(f"{l['moduli']} → {l['bound']:.3g} ({l['certified_fraction']:.2f})" for l in r["levels"])
            a = r["apr"]
            lines.append(f"| {v} | {r['outside_box']} | {lad} | {r['ladder_chosen_on_validation']} | {a['mean_cost']:.2f} | "
                         f"{a['cost_if_always_top']:.0f} | {a['referred']} | {a['wrong_diagnoses']} |")
    print("\n".join(lines) + "\n")
    print("saved results/net_bounds.json")


if __name__ == "__main__":
    main()
