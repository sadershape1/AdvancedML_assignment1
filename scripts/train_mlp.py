"""B1.5: train FC(H)-BN-ReLU-Dropout-FC(H)-BN-ReLU-FC(43) and plot the curves.

Usage:
  python scripts/train_mlp.py                 # validation only (track split)
  python scripts/train_mlp.py --compare       # also random split, to show the optimism gap
  python scripts/train_mlp.py --final         # evaluate on the test set (do this ONCE, at the end)
Add --synthetic to try the pipeline on fake data.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import S, H, N_CLASSES
from nn.data import load_gtsrb, synthetic_gtsrb, track_split, random_split, preprocess
from nn.train import make_mlp, fit, accuracy, log_run

HP = dict(H=H, p_drop=0.3, lr=2e-3, optimizer="adam", l2=1e-4, batch=128, epochs=30,
          warmup=1, min_lr=1e-5, val_frac=0.2)


def run(split_name, tr, va, X, y, name):
    Xtr, m, s = preprocess(X[tr])
    Xva, _, _ = preprocess(X[va], m, s)
    rng = np.random.default_rng(S)
    model = make_mlp(Xtr.shape[1], H, N_CLASSES, rng, p_drop=HP["p_drop"])
    hist = fit(model, Xtr, y[tr], Xva, y[va], rng, epochs=HP["epochs"], batch=HP["batch"],
               lr=HP["lr"], l2=HP["l2"], warmup=HP["warmup"], min_lr=HP["min_lr"])
    log_run("experiment_log.csv", name, S, dict(HP, split=split_name), hist)
    return model, hist, (m, s)


if "--synthetic" in sys.argv:
    X, y, tracks = synthetic_gtsrb(tracks_per_class=10)
    Xte = yte = None
    HP["epochs"] = 8
else:
    X, y, tracks, Xte, yte = load_gtsrb()

rng = np.random.default_rng(S)
tr, va = track_split(tracks, HP["val_frac"], rng)
model, hist, (m, s) = run("track", tr, va, X, y, "mlp_track_split")
print(f"\nTRACK split  val acc = {hist['val_acc'][-1]:.4f}")

if "--compare" in sys.argv:
    tr_r, va_r = random_split(len(X), HP["val_frac"], np.random.default_rng(S))
    _, hist_r, _ = run("random", tr_r, va_r, X, y, "mlp_random_split")
    gap = hist_r["val_acc"][-1] - hist["val_acc"][-1]
    print(f"RANDOM split val acc = {hist_r['val_acc'][-1]:.4f}   (optimism gap = {gap:+.4f})")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
e = np.arange(1, len(hist["train_loss"]) + 1)
ax[0].plot(e, hist["train_loss"], label="train"); ax[0].plot(e, hist["val_loss"], label="validation (track split)")
ax[0].set(title="Loss", xlabel="epoch", ylabel="cross-entropy"); ax[0].legend()
ax[1].plot(e, hist["train_acc"], label="train"); ax[1].plot(e, hist["val_acc"], label="validation (track split)")
ax[1].set(title="Accuracy", xlabel="epoch", ylabel="accuracy"); ax[1].legend()
plt.tight_layout(); plt.savefig("mlp_curves.png", dpi=150)
print("saved mlp_curves.png")

if "--final" in sys.argv and Xte is not None:
    Xt, _, _ = preprocess(Xte, m, s)
    acc = accuracy(model, Xt, yte)
    print(f"TEST accuracy = {acc:.4f}  (target >= 0.82)")
    log_run("experiment_log.csv", "mlp_final_test", S, HP, hist, test_acc=acc, notes="final test evaluation")
