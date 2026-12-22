"""Checks for the splits and for the training loop on synthetic data."""
from common import *
from nn.data import track_split, random_split, synthetic_gtsrb, preprocess
from nn.train import make_mlp, fit

ok = True
X, y, tracks = synthetic_gtsrb(tracks_per_class=6, frames=10)
rng = np.random.default_rng(S)

tr, va = track_split(tracks, 0.2, rng)
overlap = set(tracks[tr]) & set(tracks[va])
good = len(overlap) == 0 and len(tr) + len(va) == len(X) and len(set(tr) & set(va)) == 0
print(f"  {'OK ' if good else 'FAIL'} track split: no track on both sides ({len(set(tracks[va]))} val tracks)")
ok &= good

tr_r, va_r = random_split(len(X), 0.2, rng)
shared = len(set(tracks[tr_r]) & set(tracks[va_r]))
good = shared > 0
print(f"  {'OK ' if good else 'FAIL'} random split leaks: {shared} tracks appear on both sides")
ok &= good

# same seed -> same split
a = track_split(tracks, 0.2, np.random.default_rng(S))[1]
b = track_split(tracks, 0.2, np.random.default_rng(S))[1]
good = np.array_equal(a, b)
print(f"  {'OK ' if good else 'FAIL'} split is reproducible for a fixed seed")
ok &= good

# training loop learns something on a small problem
Xp, m, s = preprocess(X[tr])
Xv, _, _ = preprocess(X[va], m, s)
model = make_mlp(Xp.shape[1], 32, 43, np.random.default_rng(S))
h = fit(model, Xp, y[tr], Xv, y[va], np.random.default_rng(S), epochs=5, batch=64, lr=3e-3, verbose=False)
good = h["train_loss"][-1] < h["train_loss"][0]
print(f"  {'OK ' if good else 'FAIL'} loss decreases: {h['train_loss'][0]:.3f} -> {h['train_loss'][-1]:.3f}")
ok &= good
print("\nDATA / TRAIN CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
