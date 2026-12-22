"""B1.4: overfit 32 images to 100% training accuracy in at most 20 epochs.

Usage: python scripts/overfit32.py [--synthetic]
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from config import S, H, N_CLASSES
from nn.data import load_gtsrb, synthetic_gtsrb, preprocess
from nn.train import make_mlp, fit, log_run

if "--synthetic" in sys.argv:
    X, y, _ = synthetic_gtsrb()
else:
    X, y, _, _, _ = load_gtsrb()

rng = np.random.default_rng(S)
idx = rng.choice(len(X), 32, replace=False)
Xs, _, _ = preprocess(X[idx])
ys = y[idx]

# dropout off, higher learning rate, no weight decay (allowed by the assignment)
hp = dict(H=H, p_drop=0.0, lr=1e-2, optimizer="adam", l2=0.0, batch=16, epochs=20)
model = make_mlp(Xs.shape[1], H, N_CLASSES, rng, p_drop=hp["p_drop"])
hist = fit(model, Xs, ys, None, None, rng, epochs=hp["epochs"], batch=hp["batch"],
           lr=hp["lr"], l2=hp["l2"], target_train_acc=1.0)
n_ep = len(hist["train_acc"])
print(f"\nreached train accuracy {hist['train_acc'][-1]:.4f} after {n_ep} epochs "
      f"({'PASS' if hist['train_acc'][-1] == 1.0 and n_ep <= 20 else 'FAIL'})")
log_run("experiment_log.csv", "overfit32", S, hp, hist, notes="B1.4 sanity check")
