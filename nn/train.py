"""Model factory, training loop, evaluation and the experiment log (CSV)."""
import csv, json, os, time
from datetime import datetime
import numpy as np
from nn.layers import FullyConnected, ReLU, Dropout, BatchNorm1d, Sequential
from nn.loss import softmax_with_cross_entropy, l2_regularization
from nn.optim import SGD, Adam, CosineSchedule


def make_mlp(n_in, H, n_classes, rng, p_drop=0.3):
    """FC(H) -> BN -> ReLU -> Dropout -> FC(H) -> BN -> ReLU -> FC(43)"""
    return Sequential([
        FullyConnected(n_in, H, rng), BatchNorm1d(H), ReLU(), Dropout(p_drop, rng),
        FullyConnected(H, H, rng), BatchNorm1d(H), ReLU(),
        FullyConnected(H, n_classes, rng)])


def predict(model, X, batch=1024):
    model.eval()
    return np.concatenate([model.forward(X[i:i + batch]).argmax(1)
                           for i in range(0, len(X), batch)])


def accuracy(model, X, y):
    return float((predict(model, X) == y).mean())


def evaluate_loss(model, X, y, batch=1024):
    model.eval()
    tot = 0.0
    for i in range(0, len(X), batch):
        tot += softmax_with_cross_entropy(model.forward(X[i:i + batch]), y[i:i + batch])[0] * len(X[i:i + batch])
    return tot / len(X)


def fit(model, Xtr, ytr, Xva, yva, rng, epochs, batch=128, lr=1e-3, optimizer="adam",
        momentum=0.9, l2=1e-4, warmup=0, min_lr=0.0, target_train_acc=None, verbose=True):
    """Mini-batch training. Returns a history dict with per-epoch curves.

    If target_train_acc is given, stops as soon as train accuracy reaches it."""
    params = model.params()
    opt = Adam(params, lr=lr) if optimizer == "adam" else SGD(params, lr=lr, momentum=momentum)
    sched = CosineSchedule(lr, epochs, warmup=warmup, min_lr=min_lr)
    hist = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc", "lr")}
    t0 = time.time()
    n = len(Xtr)
    for ep in range(epochs):
        opt.lr = sched.lr(ep)
        model.train()
        perm = rng.permutation(n)
        run, cnt = 0.0, 0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            if len(idx) < 2:           # BatchNorm needs more than one sample
                continue
            model.zero_grad()
            loss, dl = softmax_with_cross_entropy(model.forward(Xtr[idx]), ytr[idx])
            model.backward(dl)
            loss += l2_regularization(params, l2)
            opt.step()
            run += loss * len(idx); cnt += len(idx)
        hist["train_loss"].append(run / cnt)
        hist["train_acc"].append(accuracy(model, Xtr, ytr))
        if Xva is not None:
            hist["val_loss"].append(evaluate_loss(model, Xva, yva))
            hist["val_acc"].append(accuracy(model, Xva, yva))
        hist["lr"].append(opt.lr)
        if verbose:
            va = f"  val_acc {hist['val_acc'][-1]:.4f}" if Xva is not None else ""
            print(f"epoch {ep + 1:3d}  loss {hist['train_loss'][-1]:.4f}  "
                  f"train_acc {hist['train_acc'][-1]:.4f}{va}", flush=True)
        if target_train_acc is not None and hist["train_acc"][-1] >= target_train_acc:
            break
    hist["time_s"] = time.time() - t0
    return hist


LOG_FIELDS = ["date", "run", "seed", "hyperparams", "epochs", "train_acc", "val_acc",
              "test_acc", "time_s", "notes"]


def log_run(path, run, seed, hyperparams, hist, test_acc="", notes=""):
    """Append one row to the experiment log CSV (created with a header if missing)."""
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow({
            "date": datetime.now().isoformat(timespec="seconds"), "run": run, "seed": seed,
            "hyperparams": json.dumps(hyperparams, sort_keys=True),
            "epochs": len(hist["train_acc"]),
            "train_acc": f"{hist['train_acc'][-1]:.4f}",
            "val_acc": f"{hist['val_acc'][-1]:.4f}" if hist["val_acc"] else "",
            "test_acc": f"{test_acc:.4f}" if test_acc != "" else "",
            "time_s": f"{hist['time_s']:.1f}", "notes": notes})
