"""Shared helpers for gradient checks."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np

# ---- your variant numbers (seed s, hidden size H = 100 + 10*d)
S, D = 0, 5          # TODO: put your variant numbers here
H = 100 + 10 * D
rng = np.random.default_rng(S)


def num_grad(f, x, eps=1e-6):
    g = np.zeros_like(x)
    for i in np.ndindex(*x.shape):
        old = x[i]
        x[i] = old + eps; fp = f()
        x[i] = old - eps; fm = f()
        x[i] = old
        g[i] = (fp - fm) / (2 * eps)
    return g


def rel_err(a, n):
    """Relative error where gradients are not ~0; absolute error otherwise."""
    big = (np.abs(a) + np.abs(n)) > 1e-4
    r = np.abs(a - n)[big] / (np.abs(a) + np.abs(n))[big] if big.any() else np.array([0.0])
    return max(r.max(), 0.0), np.abs(a - n)[~big].max() if (~big).any() else 0.0


def check(name, f, x, analytic):
    n = num_grad(f, x)
    r, a = rel_err(analytic, n)
    ok = r < 1e-5 and a < 1e-7
    print(f"  {'OK ' if ok else 'FAIL'} {name:32s} rel={r:.2e}  abs(near-zero)={a:.2e}")
    return ok


def check_layer(title, layer, X, check_params=True):
    print(title)
    R = rng.standard_normal(layer.forward(X).shape)
    f = lambda: (layer.forward(X) * R).sum()
    for p in layer.params().values():
        p.zero_grad()
    layer.forward(X)
    dX = layer.backward(R)
    ok = check("dX", f, X, dX)
    if check_params:
        grads = {k: p.grad.copy() for k, p in layer.params().items()}
        for k, p in layer.params().items():
            ok &= check(f"d{k}", f, p.value, grads[k])
    return ok
