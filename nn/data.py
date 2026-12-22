"""GTSRB loading, 32x32 resizing, track-based and random splits."""
import os
import numpy as np


def load_gtsrb(root="data", cache="data/gtsrb32.npz", size=32):
    """Returns Xtr, ytr, tracks, Xte, yte. X is uint8 (N, 32, 32, 3).

    tracks[i] is an integer id of the physical sign that image i belongs to.
    The result is cached in an .npz file so the download/resize happens once."""
    if os.path.exists(cache):
        z = np.load(cache)
        return z["Xtr"], z["ytr"], z["tracks"], z["Xte"], z["yte"]
    from torchvision.datasets import GTSRB   # only needed here
    out = {}
    for split in ("train", "test"):
        ds = GTSRB(root=root, split=split, download=True)
        paths = [p for p, _ in ds._samples]
        X = np.stack([np.asarray(ds[i][0].convert("RGB").resize((size, size)))
                      for i in range(len(ds))]).astype(np.uint8)
        y = np.array([t for _, t in ds._samples], dtype=np.int64)
        out[split] = (X, y, paths)
    # track key = (class folder, track number): Training/<class>/<track>_<frame>.ppm
    keys = [(os.path.basename(os.path.dirname(p)), os.path.basename(p).split("_")[0])
            for p in out["train"][2]]
    _, tracks = np.unique(np.array([f"{a}_{b}" for a, b in keys]), return_inverse=True)
    os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
    np.savez_compressed(cache, Xtr=out["train"][0], ytr=out["train"][1], tracks=tracks,
                        Xte=out["test"][0], yte=out["test"][1])
    return out["train"][0], out["train"][1], tracks, out["test"][0], out["test"][1]


def track_split(tracks, val_frac, rng):
    """Whole tracks go either to train or to validation. Returns index arrays."""
    ids = np.unique(tracks)
    val_ids = rng.choice(ids, size=int(round(val_frac * len(ids))), replace=False)
    is_val = np.isin(tracks, val_ids)
    return np.where(~is_val)[0], np.where(is_val)[0]


def random_split(n, val_frac, rng):
    """Naive split of single images (frames of one sign end up on both sides)."""
    perm = rng.permutation(n)
    k = int(round(val_frac * n))
    return np.sort(perm[k:]), np.sort(perm[:k])


def preprocess(X, mean=None, std=None):
    """uint8 images -> flat float64 vectors, standardised per pixel with TRAIN statistics."""
    X = X.reshape(len(X), -1).astype(np.float64) / 255.0
    if mean is None:
        mean, std = X.mean(axis=0, keepdims=True), X.std(axis=0, keepdims=True) + 1e-8
    return (X - mean) / std, mean, std


def synthetic_gtsrb(n_classes=43, tracks_per_class=8, frames=30, seed=0):
    """Fake data with the same structure (tracks of near-identical frames), for tests."""
    rng = np.random.default_rng(seed)
    protos = rng.random((n_classes, 32, 32, 3))
    X, y, t = [], [], []
    tid = 0
    for c in range(n_classes):
        for _ in range(tracks_per_class):
            base = protos[c] * 0.5 + 0.5 * rng.random((32, 32, 3))   # track-specific look
            for _ in range(frames):
                X.append(np.clip(base + 0.05 * rng.standard_normal(base.shape), 0, 1))
                y.append(c); t.append(tid)
            tid += 1
    X = (np.array(X) * 255).astype(np.uint8)
    return X, np.array(y), np.array(t)
