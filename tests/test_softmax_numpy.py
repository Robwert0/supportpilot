import numpy as np

from supportpilot.intent.softmax_numpy import SoftmaxRegression, softmax


def problem(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(20, 5)), rng.integers(0, 3, size=20)


def test_softmax_is_stable_for_extreme_logits() -> None:
    logits = np.array([[1e4, -1e4, 0.0], [-1e4, -1e4, -1e4]])
    result = softmax(logits)
    assert np.isfinite(result).all()
    np.testing.assert_allclose(result.sum(axis=1), 1.0)


def test_gradients_match_numerical_gradients() -> None:
    X, y = problem()
    model = SoftmaxRegression(5, 3, l2=1e-2, seed=1)
    _, dW, db = model.loss_and_grads(X, y)
    eps = 1e-6

    for i, j in [(0, 0), (2, 1), (4, 2)]:
        model.W[i, j] += eps
        up, _, _ = model.loss_and_grads(X, y)
        model.W[i, j] -= 2 * eps
        down, _, _ = model.loss_and_grads(X, y)
        model.W[i, j] += eps
        assert abs((up - down) / (2 * eps) - dW[i, j]) < 1e-6

    model.b[0] += eps
    up, _, _ = model.loss_and_grads(X, y)
    model.b[0] -= 2 * eps
    down, _, _ = model.loss_and_grads(X, y)
    model.b[0] += eps
    assert abs((up - down) / (2 * eps) - db[0]) < 1e-6


def test_training_lowers_the_loss() -> None:
    X, y = problem()
    model = SoftmaxRegression(5, 3, seed=0)
    losses = model.fit(X, y, epochs=30, lr=0.5, batch_size=8)
    assert losses[0] > losses[-1]


def test_learns_separable_data() -> None:
    X = np.vstack([np.eye(3) * 5] * 10)
    y = np.tile(np.arange(3), 10)
    model = SoftmaxRegression(3, 3, seed=0)
    model.fit(X, y, epochs=50, lr=0.5, batch_size=10)
    assert (model.predict(X) == y).all()


def test_zero_row_gives_a_valid_distribution() -> None:
    X = np.zeros((1, 5))
    model = SoftmaxRegression(5, 3, seed=0)
    p = model.predict_proba(X)
    assert np.isfinite(p).all()
    assert np.isclose(p.sum(), 1.0)


def test_same_seed_same_weights() -> None:
    X, y = problem()
    model1 = SoftmaxRegression(5, 3, seed=3)
    model1.fit(X, y, epochs=10, lr=0.5, batch_size=10)
    model2 = SoftmaxRegression(5, 3, seed=3)
    model2.fit(X, y, epochs=10, lr=0.5, batch_size=10)
    np.testing.assert_array_equal(model1.W, model2.W)
    np.testing.assert_array_equal(model1.b, model2.b)
