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
    # X, y = problem()
    # Train SoftmaxRegression(5, 3, seed=0) with fit(X, y, epochs=30, lr=0.5, batch_size=8)
    # fit returns the mean loss per epoch: assert the last is lower than the first
    raise NotImplementedError


def test_learns_separable_data() -> None:
    # Build an easy dataset the model must get 100% right:
    #   X = 10 stacked copies of np.eye(3) * 5   (np.vstack)  -> 30 x 3
    #   y = [0, 1, 2] repeated 10 times          (np.tile)    -> 30 labels
    # Train SoftmaxRegression(3, 3, seed=0) with epochs=50, lr=0.5, batch_size=10
    # Assert predict(X) equals y for every example ((... == y).all())
    raise NotImplementedError


def test_zero_row_gives_a_valid_distribution() -> None:
    # An all-zero input (like an empty message after TF-IDF) must still give probabilities
    # model = SoftmaxRegression(5, 3, seed=0); p = predict_proba on np.zeros((1, 5))
    # Assert all values are finite and they sum to 1 (np.isclose)
    raise NotImplementedError


def test_same_seed_same_weights() -> None:
    # Reproducibility: two models with seed=3, trained the same way, end up identical
    # X, y = problem(); build two SoftmaxRegression(5, 3, seed=3)
    # fit both with epochs=5, lr=0.1, batch_size=4
    # Assert a.W and b.W are exactly equal (np.testing.assert_array_equal, not allclose)
    raise NotImplementedError
