import numpy as np
import pytest

from adaptive_fusion.simplex import minimise_on_simplex


def project_on_simplex(v):
    """Return the point of the simplex closest to v.

    All coordinates are lowered by one common number and negative ones become 0. The number is
    chosen so that the sum is 1.
    """
    ordered = np.sort(v)[::-1]
    shifts = (np.cumsum(ordered) - 1) / np.arange(1, len(v) + 1)
    shift = shifts[np.nonzero(ordered > shifts)[0][-1]]
    return np.maximum(v - shift, 0)


def projected_gradient(A, b, steps=3000):
    """Minimise the same function in many small steps. It shares no code with the exact solver."""
    w = np.full(len(A), 1 / len(A))
    length = 1 / (2 * np.linalg.eigvalsh(A)[-1])
    for _ in range(steps):
        w = project_on_simplex(w - length * 2 * (A @ w - b))
    return w


def random_problem(seed, n_models):
    """Return a well-conditioned problem. A larger b moves the solution towards the edge."""
    rng = np.random.default_rng(seed)
    E = rng.normal(size=(50, n_models)) @ (
        np.eye(n_models) + 0.3 * rng.normal(size=(n_models,) * 2)
    )
    return E.T @ E / 50 + 0.05 * np.eye(n_models), rng.normal(scale=0.7, size=n_models)


def test_best_weights_match_hand_calculation():
    # On the line w = (x, 1 - x) the function is 0.1 * (x - 0.7)^2 plus a constant.
    R = np.array([[0.185, 0.155], [0.155, 0.225]])
    np.testing.assert_allclose(minimise_on_simplex(R), [0.7, 0.3])


def test_linear_part_matches_hand_calculation():
    # w'w - 2b'w is the squared distance from b, so the solution is the closest point.
    np.testing.assert_allclose(minimise_on_simplex(np.eye(2), [0.6, 0.2]), [0.7, 0.3])
    np.testing.assert_allclose(minimise_on_simplex(np.eye(2), [3.0, 0.0]), [1, 0], atol=1e-12)


def test_projection_used_below_matches_hand_calculation():
    np.testing.assert_allclose(project_on_simplex(np.array([0.6, 0.2])), [0.7, 0.3])
    np.testing.assert_allclose(project_on_simplex(np.array([3.0, 0.0])), [1, 0])


@pytest.mark.parametrize("n_models", [2, 3, 4])
def test_solver_agrees_with_projected_gradient_descent(n_models):
    at_the_edge = 0
    for seed in range(20):
        A, b = random_problem(seed, n_models)
        weights = minimise_on_simplex(A, b)
        assert np.all(weights >= 0)
        assert weights.sum() == pytest.approx(1)
        np.testing.assert_allclose(weights, projected_gradient(A, b), atol=1e-6)
        at_the_edge += np.any(weights == 0)
    # Both kinds of problems must occur, otherwise one of them would not be tested.
    assert 0 < at_the_edge < 20


def test_scale_of_the_problem_does_not_change_the_weights():
    A, b = random_problem(0, 4)
    np.testing.assert_allclose(
        minimise_on_simplex(1e-6 * A, 1e-6 * b), minimise_on_simplex(A, b), atol=1e-9
    )


def test_identical_models_do_not_break_the_solver():
    weights = minimise_on_simplex(np.full((3, 3), 0.2))
    assert np.all(weights >= 0)
    assert weights.sum() == pytest.approx(1)
