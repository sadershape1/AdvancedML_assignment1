"""Param, layers and the Sequential container (pure NumPy)."""
import numpy as np


class Param:
    """A parameter: value + accumulated gradient. `decay` marks L2 regularisation."""

    def __init__(self, value, decay=True):
        self.value = value
        self.grad = np.zeros_like(value)
        self.decay = decay

    def zero_grad(self):
        self.grad[...] = 0.0


class Layer:
    training = True

    def params(self):
        return {}

    def train(self):
        self.training = True

    def eval(self):
        self.training = False


class FullyConnected(Layer):
    def __init__(self, n_in, n_out, rng):
        # He initialisation (suited for ReLU)
        self.W = Param(rng.standard_normal((n_in, n_out)) * np.sqrt(2.0 / n_in))
        self.B = Param(np.zeros((1, n_out)), decay=False)

    def params(self):
        return {"W": self.W, "B": self.B}

    def forward(self, X):
        self.X = X
        return X @ self.W.value + self.B.value

    def backward(self, dout):
        self.W.grad += self.X.T @ dout
        self.B.grad += dout.sum(axis=0, keepdims=True)
        return dout @ self.W.value.T


class ReLU(Layer):
    def forward(self, X):
        self.mask = X > 0
        return X * self.mask

    def backward(self, dout):
        return dout * self.mask


class Dropout(Layer):
    """Inverted dropout: scale by 1/(1-p) at train time, identity at eval time."""

    def __init__(self, p, rng):
        self.p = p
        self.rng = rng
        self.freeze_mask = False  # True -> reuse the last mask (for gradient checks)
        self.mask = None

    def forward(self, X):
        if not self.training or self.p == 0.0:
            self.mask = None
            return X
        if not (self.freeze_mask and self.mask is not None):
            self.mask = (self.rng.random(X.shape) >= self.p) / (1.0 - self.p)
        return X * self.mask

    def backward(self, dout):
        return dout if self.mask is None else dout * self.mask


class BatchNorm1d(Layer):
    def __init__(self, n, momentum=0.9, eps=1e-5):
        self.gamma = Param(np.ones((1, n)), decay=False)
        self.beta = Param(np.zeros((1, n)), decay=False)
        self.running_mean = np.zeros((1, n))
        self.running_var = np.ones((1, n))
        self.momentum = momentum
        self.eps = eps

    def params(self):
        return {"gamma": self.gamma, "beta": self.beta}

    def forward(self, X):
        if self.training:
            mu = X.mean(axis=0, keepdims=True)
            var = X.var(axis=0, keepdims=True)
            self.inv_std = 1.0 / np.sqrt(var + self.eps)
            self.xhat = (X - mu) * self.inv_std
            m = self.momentum
            self.running_mean = m * self.running_mean + (1 - m) * mu
            self.running_var = m * self.running_var + (1 - m) * var
        else:
            self.inv_std = 1.0 / np.sqrt(self.running_var + self.eps)
            self.xhat = (X - self.running_mean) * self.inv_std
        return self.gamma.value * self.xhat + self.beta.value

    def backward(self, dout):
        self.gamma.grad += (dout * self.xhat).sum(axis=0, keepdims=True)
        self.beta.grad += dout.sum(axis=0, keepdims=True)
        dxhat = dout * self.gamma.value
        if not self.training:  # statistics are constants
            return dxhat * self.inv_std
        N = dout.shape[0]
        return self.inv_std / N * (
            N * dxhat - dxhat.sum(axis=0, keepdims=True)
            - self.xhat * (dxhat * self.xhat).sum(axis=0, keepdims=True)
        )


class Sequential:
    def __init__(self, layers):
        self.layers = layers

    def forward(self, X):
        for l in self.layers:
            X = l.forward(X)
        return X

    def backward(self, dout):
        for l in reversed(self.layers):
            dout = l.backward(dout)
        return dout

    def train(self):
        for l in self.layers:
            l.train()

    def eval(self):
        for l in self.layers:
            l.eval()

    def named_params(self):
        out = {}
        for i, l in enumerate(self.layers):
            for k, p in l.params().items():
                out[f"{i}.{type(l).__name__}.{k}"] = p
        return out

    def params(self):
        return list(self.named_params().values())

    def zero_grad(self):
        for p in self.params():
            p.zero_grad()
