import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    logits = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(logits)
    probs: np.ndarray = exp / np.sum(exp, axis=1, keepdims=True)
    return probs


class SoftmaxRegression:
    def __init__(self, n_features: int, n_classes: int, l2: float = 1e-4, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.W = self.rng.normal(size=(n_features, n_classes)) * 0.01
        self.b = np.zeros(n_classes)
        self.l2 = l2

    def loss_and_grads(self, x: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        n = len(x)
        logits = x @ self.W + self.b
        probs = softmax(logits)
        p_true = probs[np.arange(n), y]
        data_loss = np.mean(-np.log(p_true))
        loss = data_loss + 0.5 * self.l2 * np.sum(self.W**2)

        dlogits = probs.copy()
        dlogits[np.arange(n), y] -= 1
        dlogits = dlogits / n
        dW = x.T @ dlogits + self.l2 * self.W
        db = dlogits.sum(axis=0)
        return float(loss), dW, db

    def fit(
        self, x: np.ndarray, y: np.ndarray, *, epochs: int, lr: float, batch_size: int
    ) -> list[float]:
        losses: list[float] = []
        n = len(x)
        for _ in range(epochs):
            order = self.rng.permutation(n)
            epoch_losses: list[float] = []
            for start in range(0, n, batch_size):
                idx = order[start : start + batch_size]
                loss, dW, db = self.loss_and_grads(x[idx], y[idx])
                self.W -= lr * dW
                self.b -= lr * db
                epoch_losses.append(loss)
            losses.append(float(np.mean(epoch_losses)))
        return losses

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        logits = x @ self.W + self.b
        return softmax(logits)

    def predict(self, x: np.ndarray) -> np.ndarray:
        preds: np.ndarray = np.argmax(self.predict_proba(x), axis=1)
        return preds
