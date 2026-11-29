"""MedMNIST data (binary tasks) and the reference models (trained once, cached in artifacts/).

The reference models use PneumoniaMNIST averaged to 14x14 (196 pixels in
[0, 1]) with the official train/validation/test split. Hyperparameters are
chosen on validation only.
"""

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from . import net

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"
SIZES = {"M1": [196, 16, 1], "M2": [196, 16, 16, 1]}


def load(name: str = "pneumoniamnist", size: int = 14) -> dict:
    """A binary MedMNIST task with its official split; pixels in [0, 1].

    ``size`` 14 averages 2x2 blocks (196 pixels); 28 keeps the original 784.
    """
    d = np.load(ROOT / "data" / f"{name}.npz", allow_pickle=False)
    out = {}
    for split in ("train", "val", "test"):
        img = d[f"{split}_images"].astype(float) / 255.0
        if size == 14:
            img = img.reshape(-1, 14, 2, 14, 2).mean(axis=(2, 4))
        elif size != 28:
            raise ValueError("size must be 14 or 28")
        out[split] = (img.reshape(len(img), -1), d[f"{split}_labels"].ravel().astype(int))
    return out


def fit_lr(data) -> tuple[np.ndarray, float, dict]:
    (xt, yt), (xv, yv) = data["train"], data["val"]
    best = None
    for c in (0.01, 0.03, 0.1, 0.3, 1, 3):
        m = LogisticRegression(C=c, class_weight="balanced", max_iter=5000).fit(xt, yt)
        auc = roc_auc_score(yv, m.decision_function(xv))
        if best is None or auc > best[0]:
            best = (auc, c, m)
    return best[2].coef_.ravel(), float(best[2].intercept_[0]), {"C": best[1], "val_auc": best[0]}


def fit_net(data, sizes, grid=((1e-3, 1e-4), (1e-3, 1e-3), (3e-3, 1e-4), (3e-3, 1e-3)),
            **train_kwargs) -> tuple[net.Net, dict]:
    (xt, yt), (xv, yv) = data["train"], data["val"]
    best = None
    for lr_, wd in grid:
        n = net.init_net(sizes, np.random.default_rng(0))
        info = net.train(n, xt, yt, xv, yv, lr=lr_, weight_decay=wd, **train_kwargs)
        if best is None or info["val_auc"] > best[0]:
            best = (info["val_auc"], n, {"lr": lr_, "weight_decay": wd, **info})
    return best[1], best[2]


def save_net(name: str, model: net.Net, info: dict) -> None:
    ARTIFACTS.mkdir(exist_ok=True)
    arrays = {f"w{i}": w for i, w in enumerate(model.weights)}
    arrays |= {f"b{i}": b for i, b in enumerate(model.biases)}
    np.savez(ARTIFACTS / f"{name}.npz", **arrays)
    (ARTIFACTS / f"{name}.json").write_text(json.dumps(info, indent=2) + "\n")


def load_net(name: str) -> tuple[net.Net, dict]:
    a = np.load(ARTIFACTS / f"{name}.npz", allow_pickle=False)
    k = len([f for f in a.files if f.startswith("w")])
    model = net.Net([a[f"w{i}"] for i in range(k)], [a[f"b{i}"] for i in range(k)])
    return model, json.loads((ARTIFACTS / f"{name}.json").read_text())


def reference_net(name: str, data) -> tuple[net.Net, dict]:
    """The cached reference model ``name`` (M1 or M2), training it on first use."""
    if (ARTIFACTS / f"{name}.npz").exists():
        return load_net(name)
    model, info = fit_net(data, SIZES[name])
    save_net(name, model, info)
    return model, info


# Binary questions built from multi-class MedMNIST tasks (label indices from the
# official MedMNIST INFO table). Label 1 = disease / abnormal.
BINARY_TASKS = {
    "oct_abnormal": ("octmnist", (0, 1, 2), (3,)),          # CNV, DME, drusen vs normal
    "oct_drusen": ("octmnist", (2,), (3,)),                 # drusen vs normal
    "derma_melanoma": ("dermamnist", (4,), (5,)),           # melanoma vs melanocytic nevi
    "blood_immature": ("bloodmnist", (3,), (6,)),           # immature granulocytes vs neutrophils
    "path_tumour": ("pathmnist", (8,), (6,)),               # adenocarcinoma epithelium vs normal mucosa
}


def load_binary(task: str, size: int = 28, max_train: int = 20000, max_val: int = 5000,
                seed: int = 0) -> dict:
    """A binary question from a multi-class MedMNIST dataset; greyscale pixels in [0, 1].

    Colour images are averaged over channels. Training and validation sets are
    capped by stratified subsampling (fixed seed) for speed; the test set is
    used in full.
    """
    name, pos, neg = BINARY_TASKS[task]
    d = np.load(ROOT / "data" / f"{name}.npz", allow_pickle=False)
    rng = np.random.default_rng(seed)
    out = {}
    for split, cap in (("train", max_train), ("val", max_val), ("test", None)):
        labels = d[f"{split}_labels"].ravel()
        keep = np.where(np.isin(labels, pos + neg))[0]
        y = np.isin(labels[keep], pos).astype(int)
        if cap is not None and len(keep) > cap:
            idx = np.concatenate([rng.choice(np.where(y == c)[0], int(round(cap * np.mean(y == c))), replace=False)
                                  for c in (0, 1)])
            keep, y = keep[np.sort(idx)], y[np.sort(idx)]
        img = d[f"{split}_images"][keep].astype(float) / 255.0
        if img.ndim == 4:
            img = img.mean(axis=3)
        if size == 14:
            img = img.reshape(-1, 14, 2, 14, 2).mean(axis=(2, 4))
        out[split] = (img.reshape(len(img), -1), y)
    return out
