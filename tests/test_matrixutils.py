import numpy as np
import pytest
from xdeps.optimize.matrixutils import SVD

def test_svd_initialization():
    A = np.array([[1, 2], [3, 4], [5, 6]])
    svd = SVD(A)

    assert svd.U.shape == A.shape
    assert svd.s.shape[0] == min(A.shape)
    assert svd.Vh.shape == (A.shape[1], A.shape[1])

    assert np.isclose(svd.cond, np.linalg.cond(A))
    assert svd.rank == np.linalg.matrix_rank(A)

    assert np.isclose(svd.U, np.linalg.svd(A, full_matrices=False)[0]).all()
    assert np.isclose(svd.s, np.linalg.svd(A, full_matrices=False)[1]).all()
    assert np.isclose(svd.Vh, np.linalg.svd(A, full_matrices=False)[2]).all()

def test_svd_lstsq():
    A = np.array([[2, 1], [1, 3], [0, 1]])
    b = np.array([1, 2, 3])
    svd = SVD(A)

    x = svd.lstsq(b)
    x_sol = np.array([-0.2, 1.])

    assert np.allclose(x, x_sol)

def test_svd_lstsq_cutoff():

    A = np.array([[1, 0, 0], [0, 1e-10, 0], [0, 0, 1]])
    b = np.array([1, 1, 1])
    svd = SVD(A, rcond=1e-5)
    svd2 = SVD(A, sing_val_cutoff=2)

    x = svd.lstsq(b)
    x2 = svd2.lstsq(b)

    s_i = np.array([1, 1, 0])
    U, s, Vh = np.linalg.svd(A, full_matrices=False)
    x_expected = Vh.T @ (np.diag(s_i) @ (U.T @ b))

    assert np.allclose(x, x_expected)
    assert np.allclose(x2, x_expected)

@pytest.mark.parametrize('multiple_rhs', [False, True])
def test_knob_regularization_matches_augmented_system(multiple_rhs, monkeypatch):
    matrix = np.array([[1., 3., 2.], [2., -1., 1.]])
    rhs = np.array([[2., 1.], [3., -1.]]) if multiple_rhs else np.array([2., 3.])
    svd = SVD(matrix)
    ordinary = svd.lstsq(rhs)
    monkeypatch.setattr(np.linalg, 'svd', lambda *a, **k: pytest.fail('Unexpected SVD'))
    for weight in (0.03, 2.):
        augmented = np.vstack([matrix, weight * np.eye(3)])
        padded = np.concatenate([rhs, np.zeros((3,) + rhs.shape[1:])])
        expected = np.linalg.lstsq(augmented, padded, rcond=None)[0]
        np.testing.assert_allclose(
            svd.lstsq(rhs, knob_regularization_weight=weight), expected)
    np.testing.assert_array_equal(svd.lstsq(rhs, knob_regularization_weight=0.), ordinary)


def test_knob_regularization_with_cutoffs():
    svd = SVD(np.diag([2., 1., 0.]))
    for kwargs, expected in [({}, [0.25, 0.2, 0.]),
                             ({'rcond': 0.6}, [0.25, 0., 0.]),
                             ({'sing_val_cutoff': 1}, [0.25, 0., 0.]),
                             ({'sing_val_cutoff': 0}, [0., 0., 0.])]:
        result = svd.lstsq(np.ones(3), knob_regularization_weight=2., **kwargs)
        np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize('weight', [-1., np.nan, np.inf, [1., 2.]])
def test_invalid_knob_regularization_weight(weight):
    with pytest.raises(ValueError, match='knob_regularization_weight'):
        SVD(np.eye(2)).lstsq(np.ones(2), knob_regularization_weight=weight)


def test_import_factors_matches_solve_without_decomposition(monkeypatch):
    matrix = np.array([[1., 3., 2.], [2., -1., 1.]])
    original = SVD(matrix)
    monkeypatch.setattr(np.linalg, 'svd', lambda *a, **k: pytest.fail('Unexpected decomposition'))
    restored = SVD.from_factors(matrix, original.U, original.s, original.Vh)
    for rhs in (np.array([2., 3.]), np.array([[1., 2.], [3., 4.]])):
        np.testing.assert_allclose(restored.lstsq(rhs), original.lstsq(rhs))
    assert restored.rank == original.rank and restored.cond == original.cond


def test_import_rejects_malformed_factors():
    matrix = np.eye(2)
    with pytest.raises(ValueError, match='shape'):
        SVD.from_factors(matrix, np.eye(3), [1., 1.], np.eye(2))
    with pytest.raises(ValueError, match='finite'):
        SVD.from_factors(matrix, np.eye(2), [np.nan, 1.], np.eye(2))
    for singular_values in ([1., -1.], [1., 2.]):
        with pytest.raises(ValueError, match='nonnegative and descending'):
            SVD.from_factors(matrix, np.eye(2), singular_values, np.eye(2))
