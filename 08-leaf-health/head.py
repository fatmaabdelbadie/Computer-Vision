import numpy as np


class SoftmaxHead:
    def __init__(self, hidden=0, l2=1e-4, lr=1e-3, epochs=40, batch=128, class_weight=None, seed=0):
        self.hidden, self.l2, self.lr, self.epochs, self.batch = hidden, l2, lr, epochs, batch
        self.class_weight, self.rng = class_weight, np.random.default_rng(seed)

    def _forward(self, X):
        if self.hidden:
            h = np.maximum(X @ self.W1 + self.b1, 0)
        else:
            h = X
        z = h @ self.W2 + self.b2
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        return h, p / p.sum(1, keepdims=True)

    def fit(self, X, y):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        X = (X - self.mu) / self.sd
        n, d = X.shape
        k = int(y.max()) + 1
        w = np.ones(k) if self.class_weight is None else np.asarray(self.class_weight, float)
        params = []
        if self.hidden:
            self.W1 = self.rng.normal(0, np.sqrt(2 / d), (d, self.hidden))
            self.b1 = np.zeros(self.hidden)
            params += ["W1", "b1"]
        m = self.hidden or d
        self.W2 = self.rng.normal(0, np.sqrt(1 / m), (m, k)) * 0.1
        self.b2 = np.zeros(k)
        params += ["W2", "b2"]
        mom = {p: [np.zeros_like(getattr(self, p)), np.zeros_like(getattr(self, p))] for p in params}
        t = 0
        Y = np.eye(k)[y]
        for _ in range(self.epochs):
            order = self.rng.permutation(n)
            for i in range(0, n, self.batch):
                idx = order[i:i + self.batch]
                xb, yb, sw = X[idx], Y[idx], w[y[idx]][:, None]
                h, p = self._forward(xb)
                g = (p - yb) * sw / sw.sum()
                grads = {"W2": h.T @ g + self.l2 * self.W2, "b2": g.sum(0)}
                if self.hidden:
                    gh = (g @ self.W2.T) * (h > 0)
                    grads["W1"] = xb.T @ gh + self.l2 * self.W1
                    grads["b1"] = gh.sum(0)
                t += 1
                for p_ in params:
                    m1, m2 = mom[p_]
                    m1[:] = 0.9 * m1 + 0.1 * grads[p_]
                    m2[:] = 0.999 * m2 + 0.001 * grads[p_] ** 2
                    step = self.lr * (m1 / (1 - 0.9 ** t)) / (np.sqrt(m2 / (1 - 0.999 ** t)) + 1e-8)
                    setattr(self, p_, getattr(self, p_) - step)
        return self

    def predict_proba(self, X):
        return self._forward((X - self.mu) / self.sd)[1]

    def predict(self, X):
        return self.predict_proba(X).argmax(1)


def knn_proba(train_x, train_y, test_x, k=5, classes=None, chunk=1000):
    a = train_x / (np.linalg.norm(train_x, axis=1, keepdims=True) + 1e-9)
    b = test_x / (np.linalg.norm(test_x, axis=1, keepdims=True) + 1e-9)
    classes = classes or int(train_y.max()) + 1
    out = np.zeros((len(b), classes))
    for i in range(0, len(b), chunk):
        s = b[i:i + chunk] @ a.T
        nn = np.argpartition(-s, k, axis=1)[:, :k]
        for j in range(k):
            np.add.at(out, (np.arange(i, i + len(nn)), train_y[nn[:, j]]), 1.0 / k)
    return out


def confusion(y, p, k):
    m = np.zeros((k, k), int)
    np.add.at(m, (y, p), 1)
    return m
