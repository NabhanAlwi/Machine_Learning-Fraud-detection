"""Membandingkan gradien backprop dengan gradien numerik (beda pusat)."""
import numpy as np
from nn import MLP


def gradient_check(aktivasi, eps=1e-5):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(8, 4))
    y = np.array([0, 1, 0, 1, 1, 0, 0, 1], dtype=float)
    bobot = np.where(y == 1, 3.0, 0.7)
    model = MLP(4, [5, 3], aktivasi, seed=1)
    gW, gb = model.backward(X, y, bobot)

    analitik, numerik = [], []
    for params, grads in ((model.W, gW), (model.b, gb)):
        for p, g in zip(params, grads):
            for idx in np.ndindex(p.shape):
                asli = p[idx]
                p[idx] = asli + eps
                plus = model.loss(X, y, bobot)
                p[idx] = asli - eps
                minus = model.loss(X, y, bobot)
                p[idx] = asli
                numerik.append((plus - minus) / (2 * eps))
                analitik.append(g[idx])
    a, n = np.array(analitik), np.array(numerik)
    return float(np.linalg.norm(a - n) / (np.linalg.norm(a) + np.linalg.norm(n)))


if __name__ == "__main__":
    for nama in ("sigmoid", "tanh", "relu"):
        print(nama, gradient_check(nama))
