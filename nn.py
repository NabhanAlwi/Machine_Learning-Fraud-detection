"""Jaringan saraf (MLP) dari nol: forward, backpropagation, SGD momentum."""
import numpy as np


def sigmoid(z):
    # clip mencegah overflow pada np.exp
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


# nama: (fungsi aktivasi, turunannya terhadap z)
AKTIVASI = {
    "sigmoid": (sigmoid, lambda z: sigmoid(z) * (1 - sigmoid(z))),
    "tanh": (np.tanh, lambda z: 1 - np.tanh(z) ** 2),
    "relu": (lambda z: np.maximum(0, z), lambda z: (z > 0).astype(float)),
}


class MLP:
    def __init__(self, n_input, hidden, aktivasi, seed=42):
        if aktivasi not in AKTIVASI:
            raise ValueError(f"Aktivasi harus salah satu dari {list(AKTIVASI)}")
        rng = np.random.default_rng(seed)
        self.f, self.df = AKTIVASI[aktivasi]
        ukuran = [n_input, *hidden, 1]
        self.W, self.b = [], []
        for i, (masuk, keluar) in enumerate(zip(ukuran[:-1], ukuran[1:])):
            layer_output = i == len(ukuran) - 2
            if aktivasi == "relu" and not layer_output:
                std = np.sqrt(2.0 / masuk)               # He
            else:
                std = np.sqrt(2.0 / (masuk + keluar))    # Xavier (output = sigmoid)
            self.W.append(rng.normal(0, std, (masuk, keluar)))
            self.b.append(np.zeros(keluar))
        self.vW = [np.zeros_like(w) for w in self.W]
        self.vb = [np.zeros_like(b) for b in self.b]

    def forward(self, X):
        """Kembalikan logit (z output), daftar input tiap layer, dan z hidden."""
        a, A, Z = X, [X], []
        for W, b in zip(self.W[:-1], self.b[:-1]):
            z = a @ W + b
            a = self.f(z)
            Z.append(z)
            A.append(a)
        logit = (a @ self.W[-1] + self.b[-1]).ravel()
        return logit, A, Z

    def predict_proba(self, X):
        return sigmoid(self.forward(X)[0])

    def loss(self, X, y, bobot):
        """Binary cross-entropy berbobot, dihitung dari logit agar stabil."""
        z = self.forward(X)[0]
        # -[y log p + (1-y) log(1-p)] = max(z,0) - z*y + log(1 + e^-|z|)
        per_data = np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))
        return float(np.mean(bobot * per_data))

    def backward(self, X, y, bobot):
        logit, A, Z = self.forward(X)
        # Untuk sigmoid + BCE: dL/dz = p - y (turunan sigmoid saling menghapus)
        delta = (bobot * (sigmoid(logit) - y) / len(y))[:, None]
        gW = [None] * len(self.W)
        gb = [None] * len(self.b)
        for i in range(len(self.W) - 1, -1, -1):
            gW[i] = A[i].T @ delta
            gb[i] = delta.sum(axis=0)
            if i > 0:  # dihitung dengan W lama (update dilakukan di step)
                delta = (delta @ self.W[i].T) * self.df(Z[i - 1])
        return gW, gb

    def step(self, gW, gb, lr, beta):
        """v <- beta*v + g ; theta <- theta - lr*v"""
        for i in range(len(self.W)):
            self.vW[i] = beta * self.vW[i] + gW[i]
            self.vb[i] = beta * self.vb[i] + gb[i]
            self.W[i] -= lr * self.vW[i]
            self.b[i] -= lr * self.vb[i]

    def salin_bobot(self):
        return [w.copy() for w in self.W], [b.copy() for b in self.b]

    def muat_bobot(self, bobot):
        self.W, self.b = [w.copy() for w in bobot[0]], [b.copy() for b in bobot[1]]
