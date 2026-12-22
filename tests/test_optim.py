"""Optimisers and LR schedule on a toy quadratic."""
from common import *
from nn.layers import Param
from nn.optim import SGD, Adam, CosineSchedule

target = np.array([[1.0, -2.0, 3.0]])
ok = True
for name, make, steps in [("SGD+momentum", lambda p: SGD([p], lr=0.05, momentum=0.9), 300),
                          ("Adam", lambda p: Adam([p], lr=0.1), 500)]:
    p = Param(np.zeros((1, 3)))
    opt = make(p)
    for _ in range(steps):
        p.zero_grad(); p.grad += 2 * (p.value - target); opt.step()
    err = np.abs(p.value - target).max()
    print(f"  {'OK ' if err < 1e-3 else 'FAIL'} {name:14s} final error {err:.2e}")
    ok &= err < 1e-3

# Adam, step 1: with bias correction the update is ~ lr * sign(grad)
p = Param(np.zeros((1, 2))); p.grad += np.array([[5.0, -0.01]])
Adam([p], lr=0.1).step()
good = np.allclose(p.value, [[-0.1, 0.1]], atol=1e-6)
print(f"  {'OK ' if good else 'FAIL'} Adam first step = -lr*sign(g): {p.value.ravel()}")
ok &= good

s = CosineSchedule(0.1, total_epochs=10, warmup=2, min_lr=0.0)
lrs = [s.lr(e) for e in range(10)]
good = abs(lrs[0] - 0.05) < 1e-12 and abs(lrs[1] - 0.1) < 1e-12 and lrs[-1] < lrs[2] and min(lrs) >= 0
print(f"  {'OK ' if good else 'FAIL'} CosineSchedule warm-up + decay: {np.round(lrs, 4)}")
ok &= good
print("\nOPTIM CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
