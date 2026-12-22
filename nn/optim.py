import numpy as np


# --------------------------------------------------------------- optimisers
class SGD:
    def __init__(self, params, lr=0.01, momentum=0.9):
        self.params, self.lr, self.mu = params, lr, momentum
        self.v = [np.zeros_like(p.value) for p in params]

    def step(self):
        for p, v in zip(self.params, self.v):
            v *= self.mu
            v -= self.lr * p.grad
            p.value += v


class Adam:
    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.params, self.lr = params, lr
        self.b1, self.b2, self.eps = beta1, beta2, eps
        self.m = [np.zeros_like(p.value) for p in params]
        self.v = [np.zeros_like(p.value) for p in params]
        self.t = 0

    def step(self):
        self.t += 1
        c1 = 1 - self.b1 ** self.t  # bias corrections
        c2 = 1 - self.b2 ** self.t
        for p, m, v in zip(self.params, self.m, self.v):
            m *= self.b1
            m += (1 - self.b1) * p.grad
            v *= self.b2
            v += (1 - self.b2) * p.grad ** 2
            p.value -= self.lr * (m / c1) / (np.sqrt(v / c2) + self.eps)


# ------------------------------------------------------------- LR schedule
class CosineSchedule:
    """Linear warm-up, then cosine decay from base_lr to min_lr. Call .lr(epoch)."""

    def __init__(self, base_lr, total_epochs, warmup=0, min_lr=0.0):
        self.base, self.T, self.warm, self.min = base_lr, total_epochs, warmup, min_lr

    def lr(self, epoch):
        if epoch < self.warm:
            return self.base * (epoch + 1) / self.warm
        t = (epoch - self.warm) / max(1, self.T - self.warm)
        return self.min + 0.5 * (self.base - self.min) * (1 + np.cos(np.pi * t))
