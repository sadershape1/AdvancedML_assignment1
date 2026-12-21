import numpy as np


# ---------------------------------------------------------------- loss / L2
def softmax_with_cross_entropy(logits, y, class_weights=None):
    """Mean cross-entropy and its gradient wrt logits (stable log-sum-exp form).

    y: integer labels, shape (N,). Returns (loss, dlogits)."""
    N = logits.shape[0]
    z = logits - logits.max(axis=1, keepdims=True)
    logsumexp = np.log(np.exp(z).sum(axis=1, keepdims=True))
    logp = z - logsumexp
    w = np.ones(N) if class_weights is None else class_weights[y]
    loss = -(w * logp[np.arange(N), y]).sum() / N
    d = np.exp(logp)
    d[np.arange(N), y] -= 1.0
    return loss, d * w[:, None] / N


def l2_regularization(params, lam):
    """Adds lam * ||W||^2 to the loss; accumulates 2*lam*W into the gradients.
    Only params with decay=True (weights, not biases / BN affine) are penalised."""
    loss = 0.0
    for p in params:
        if p.decay:
            loss += lam * np.sum(p.value ** 2)
            p.grad += 2.0 * lam * p.value
    return loss
