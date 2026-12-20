"""Gradient checks for FullyConnected, ReLU, Dropout, BatchNorm1d (B1.3)."""
from common import *
from nn.layers import FullyConnected, ReLU, Dropout, BatchNorm1d

ok = True
X = rng.standard_normal((6, 5))
fc = FullyConnected(5, 4, rng)
ok &= check_layer("FullyConnected", fc, X.copy())

Xr = X + 0.3 * np.sign(X)          # keep values away from the kink at 0
ok &= check_layer("ReLU", ReLU(), Xr.copy())

dr = Dropout(0.4, rng)
dr.forward(X.copy()); dr.freeze_mask = True   # fix the mask during the check
ok &= check_layer("Dropout (train, fixed mask)", dr, X.copy())
dr.eval()
ok &= check_layer("Dropout (eval)", dr, X.copy())

bn = BatchNorm1d(5)
bn.gamma.value[...] = rng.standard_normal((1, 5)); bn.beta.value[...] = rng.standard_normal((1, 5))
ok &= check_layer("BatchNorm1d (train)", bn, X.copy())
bn.running_mean = rng.standard_normal((1, 5)); bn.running_var = rng.random((1, 5)) + 0.5
bn.eval()
ok &= check_layer("BatchNorm1d (eval)", bn, X.copy())

print("\nLAYER CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
