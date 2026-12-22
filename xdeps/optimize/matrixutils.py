from numbers import Real

import numpy as np


def _validate_knob_regularization_weight(weight):
    if not isinstance(weight, Real) or not np.isfinite(weight) or weight < 0:
        raise ValueError('knob_regularization_weight must be finite and nonnegative')


class SVD:

    def __init__(self, matrix, rcond=1e-14, sing_val_cutoff = None):
        """
        A class for performing singular value decomposition on a matrix and
        solving least squares problems using the SVD and to keep metrics
        like the condition number and rank of the matrix.

        Parameters
        ----------
        matrix : array_like
            The matrix to perform the SVD on.
        rcond : float, optional
            Cutoff for small singular values. Singular values less than
            rcond * largest_singular_value are set to zero. The default
            is None.
        sing_val_cutoff : int, optional
            Number of singular values to use for least squares solution.
            The default is None.
        """
        self.matrix = matrix
        self.rcond = rcond
        self.empty = matrix.size == 0
        if not self.empty:
            self.U, self.s, self.Vh = np.linalg.svd(matrix, full_matrices=False)
        self._update_rank_and_condition(sing_val_cutoff)

    @classmethod
    def from_factors(cls, matrix, U, s, Vh, *, rcond=1e-14, sing_val_cutoff=None):
        """Restore a real thin SVD without decomposing or reconstructing the matrix.

        Shapes, finite values and descending nonnegative singular values are
        checked. The caller must ensure the factors actually describe matrix;
        no expensive matrix product or orthogonality check is performed.
        Factors are shared as read-only views, including memory-mapped arrays.
        """
        if any(np.iscomplexobj(value) for value in (matrix, U, s, Vh)):
            raise ValueError('Imported SVD matrix and factors must be real')
        result = cls.__new__(cls)
        result.matrix = np.asarray(matrix)
        result.rcond = rcond
        result.empty = result.matrix.size == 0
        if result.matrix.ndim != 2:
            raise ValueError('SVD matrix must be two-dimensional')
        m, n = result.matrix.shape
        k = min(m, n)
        factors = [np.asanyarray(value, dtype=float).view() for value in (U, s, Vh)]
        for factor, shape in zip(factors, ((m, k), (k,), (k, n))):
            if factor.shape != shape:
                raise ValueError(f'SVD factor shape {factor.shape}; expected {shape}')
            if not np.all(np.isfinite(factor)):
                raise ValueError('SVD factors must contain only finite values')
            factor.flags.writeable = False
        result.U, result.s, result.Vh = factors
        if np.any(result.s < 0) or np.any(np.diff(result.s) > 0):
            raise ValueError('Singular values must be nonnegative and descending')
        result._update_rank_and_condition(sing_val_cutoff)
        return result

    def _update_rank_and_condition(self, sing_val_cutoff):
        if self.empty:
            self.cond = self.rank = -1
            self.sing_val_cutoff = None
        else:
            self.cond = np.inf if self.s[-1] < 1e-16 else self.s[0] / self.s[-1]
            rank_tol = self.s[0] * max(self.matrix.shape) * np.finfo(self.s.dtype).eps
            self.rank = int(np.count_nonzero(self.s > rank_tol))
            self.sing_val_cutoff = len(self.s) if sing_val_cutoff is None else sing_val_cutoff

    def lstsq(self, b, rcond=None, sing_val_cutoff=None, *,
              knob_regularization_weight=0.):
        """
        Minimize ||A x - b||² + λ² ||x||² in the retained singular modes.

        Parameters
        ----------
        b : array_like
            Right-hand side of the equation to solve.
        rcond : float, optional
            Cutoff for small singular values. Singular values less than
            rcond * largest_singular_value are set to zero. The default
            is None.
        sing_val_cutoff : int, optional
            Number of singular values to use for least squares solution.
            The default is None.
        knob_regularization_weight : float, optional
            Nonnegative λ multiplying the solution before squaring its norm.
            Zero gives ordinary least squares. Changing λ reuses the same
            SVD and leaves both singular-value cutoffs in effect.
        """
        _validate_knob_regularization_weight(knob_regularization_weight)
        if self.empty:
            return np.array([])

        if rcond is None:
            rcond = self.rcond
        if sing_val_cutoff is None:
            sing_val_cutoff = self.sing_val_cutoff

        U = self.U[:, :sing_val_cutoff]
        Vh = self.Vh[:sing_val_cutoff, :]
        s = self.s[:sing_val_cutoff]

        if knob_regularization_weight == 0:
            s_inv = np.zeros_like(s)
            s_inv[s > 0] = 1 / s[s > 0]
        else:
            # s / (s² + λ²), avoiding overflow or underflow when squaring.
            norm = np.hypot(s, knob_regularization_weight)
            s_inv = (s / norm) / norm
        if rcond is not None and s.size:
            s_inv[s < rcond * s[0]] = 0

        projected = U.T @ b
        if projected.ndim == 1:
            x = Vh.T @ (s_inv * projected)
        else:
            x = Vh.T @ (s_inv[:, None] * projected)
        return x
