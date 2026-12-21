"""Gradient checks for the loss, L2 and the full network (B1.3)."""
from common import *
from nn.layers import FullyConnected, ReLU, Dropout, BatchNorm1d, Sequential
from nn.loss import softmax_with_cross_entropy, l2_regularization

ok = True
# ---- softmax cross-entropy (incl. huge logits for stability)
print("softmax_with_cross_entropy")
L = rng.standard_normal((6, 7)) * 3; y = rng.integers(0, 7, 6)
_, d = softmax_with_cross_entropy(L, y)
N = L.shape[0]
# check the un-averaged loss (x N): the 1/N factor makes entries tiny, and finite-difference
# rounding noise (~1e-10) would then dominate the relative error
ok &= check("dlogits (loss*N)", lambda: softmax_with_cross_entropy(L, y)[0] * N, L, d * N)
big_loss, _ = softmax_with_cross_entropy(L * 1000, y)
print(f"  stability: loss with logits*1000 = {big_loss:.3f} (finite: {np.isfinite(big_loss)})")

# ---- full model: FC(H)-BN-ReLU-Dropout-FC(H)-BN-ReLU-FC(43), with L2
print(f"Full model (H={H}), loss = CE + L2")
n_in, n_cls, lam = 20, 43, 1e-3
model = Sequential([
    FullyConnected(n_in, H, rng), BatchNorm1d(H), ReLU(), Dropout(0.3, rng),
    FullyConnected(H, H, rng), BatchNorm1d(H), ReLU(), FullyConnected(H, n_cls, rng)])
# non-trivial BN affine params so the check is meaningful
for l in model.layers:
    if isinstance(l, BatchNorm1d):
        l.gamma.value[...] = 1 + 0.3 * rng.standard_normal(l.gamma.value.shape)
        l.beta.value[...] = 0.3 * rng.standard_normal(l.beta.value.shape)
Xb = rng.standard_normal((16, n_in)); yb = rng.integers(0, n_cls, 16)
model.train(); model.forward(Xb)
model.layers[3].freeze_mask = True


def full_loss():
    logits = model.forward(Xb)
    loss, _ = softmax_with_cross_entropy(logits, yb)
    return loss + sum(lam * np.sum(p.value ** 2) for p in model.params() if p.decay)


model.zero_grad()
logits = model.forward(Xb)
_, dl = softmax_with_cross_entropy(logits, yb)
model.backward(dl)
l2_regularization(model.params(), lam)
named = model.named_params()
grads = {k: p.grad.copy() for k, p in named.items()}
zero_report = []
for k, p in named.items():
    # numerical gradient on a random subset of entries for the big matrices
    idx = [i for i in np.ndindex(*p.value.shape)]
    sel = [idx[j] for j in rng.choice(len(idx), size=min(15, len(idx)), replace=False)]
    worst, worst_abs = 0.0, 0.0
    for i in sel:
        old = p.value[i]
        p.value[i] = old + 1e-6; fp = full_loss()
        p.value[i] = old - 1e-6; fm = full_loss()
        p.value[i] = old
        n = (fp - fm) / 2e-6; a = grads[k][i]
        if abs(a) + abs(n) > 1e-4:
            worst = max(worst, abs(a - n) / (abs(a) + abs(n)))
        else:
            worst_abs = max(worst_abs, abs(a - n))
    good = worst < 1e-5 and worst_abs < 1e-7
    ok &= good
    print(f"  {'OK ' if good else 'FAIL'} {k:28s} rel={worst:.2e} abs(near-zero)={worst_abs:.2e}")
    z = np.abs(grads[k]).max()
    if z < 1e-10:
        zero_report.append((k, z))

print("\nParameters with (numerically) zero gradient, max|grad| < 1e-10:")
for k, z in zero_report:
    print(f"  {k}: max|grad| = {z:.2e}")
print("\nALL GRADIENT CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
