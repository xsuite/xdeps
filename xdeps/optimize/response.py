import numpy as np

from .matrixutils import SVD
from ._target_rows import component_labels, row_count, row_mask, row_weights


class ResponseMismatchError(Exception):
    """Saved response definitions do not match the receiving optimizer.

    A configuration mismatch, distinct from a numerical evaluation failure.
    """


class ResponseMatrix:
    """A fixed, local derivative of unweighted residuals w.r.t. physical knobs.

    Rows and columns follow the optimizer's full target and vary lists, including
    inactive entries. Each vector target contributes consecutive rows in
    component order. Index by target number or unique tag for a 2D block.
    Target transformations (including log10 for optimize_log)
    belong in this derivative; target weights and Vary weights do not. Changing
    weights or activation does not require rebuilding the response. Changing the
    observable definitions does.

    Construct through ``opt.set_response(matrix)`` or ``opt.build_response()``.
    This object is bound to that optimizer's targets and varies. It intentionally
    remains fixed when the machine changes; rebuild explicitly when appropriate.
    Use to_dict()/from_dict() to transfer numerical response data between
    optimizers without transferring their actions or target/vary objects.

    Examples
    --------
    opt.set_response(opt.build_response())  # Freeze a numerical response.
    svd = opt.response.svd                 # Inspect U, s, Vh, rank and cond.
    opt.run_lstsq(rcond=1e-5)             # Apply one linear correction.
    opt.step(rcond=1e-5)                   # Or use the existing step policy.
    data = opt.response.to_dict(include_svd=True)
    other_opt.set_response(data)          # Bind data and reuse its weighted SVD.
    opt.set_response(None)                # Return to the default Jacobian.
    """

    def __init__(self, matrix, optimizer, metadata=None):
        matrix = np.array(matrix, dtype=float, copy=True)
        self._target_rows = optimizer._err._target_rows
        expected = (row_count(self._target_rows), len(optimizer.vary))
        if matrix.shape != expected:
            raise ValueError(f"Response shape {matrix.shape}; expected {expected}")
        if not np.all(np.isfinite(matrix)):
            raise ValueError("Response matrix must contain only finite values")
        matrix.flags.writeable = False
        self._matrix = matrix
        self._targets = tuple(optimizer.targets)
        self._vary = tuple(optimizer.vary)
        names = []
        for tt, row in zip(self._targets, self._target_rows):
            name = tt.tag or str(tt.tar)
            if isinstance(row, slice):
                names.extend(f"{name}[{label}]" for label in component_labels(tt, row))
            else:
                names.append(name)
        self.rows = tuple(names)
        self.columns = tuple(vv.name for vv in self._vary)
        self.reference_knobs = tuple(vv.get_value() for vv in self._vary)
        self.metadata = dict(metadata or {})
        self._svd = None
        self._scaled_matrix = None
        self._scaling = None
        self._svd_source = None
        self._svd_masks = None

    def _layout(self):
        layout = dict(rows=list(self.rows), columns=list(self.columns),
            target_weights=row_weights(self._targets, self._target_rows).tolist(),
            knob_weights=[float(v.weight if v.weight is not None else 1.) for v in self._vary],
            targets_log=[bool(t.optimize_log) for t in self._targets],
            targets_active=row_mask(self._targets, self._target_rows).tolist(),
            knobs_active=[bool(v.active) for v in self._vary])
        if any(isinstance(row, slice) for row in self._target_rows):
            # Preserve the legacy scalar layout, including its fingerprint.
            layout['target_sizes'] = [row.stop - row.start if isinstance(row, slice)
                                      else None for row in self._target_rows]
        return layout

    def to_dict(self, *, include_svd=False):
        """Export numerical data, with no optimizer, action or container references.

        Arrays are shared, not copied; treat the returned data as read-only.
        include_svd=True materializes the currently weighted, scaled, active
        thin SVD if necessary. Otherwise export never computes a decomposition.
        Targets' desired values, tolerances and current knob values do not need
        to match when importing; observable definitions/order must still match.
        The caller is responsible for the physical validity of the response.
        """
        data = dict(matrix=self.matrix, layout=self._layout(),
                    reference_knobs=list(self.reference_knobs), metadata=dict(self.metadata))
        if include_svd:
            svd = self.svd
            m, n = svd.matrix.shape
            data['svd'] = dict(
                U=svd.U if not svd.empty else np.empty((m, 0)),
                s=svd.s if not svd.empty else np.empty(0),
                Vh=svd.Vh if not svd.empty else np.empty((0, n)),
                rcond=svd.rcond, sing_val_cutoff=svd.sing_val_cutoff)
        return data

    @classmethod
    def from_dict(cls, data, optimizer):
        """Bind exported response data to an optimizer without tracking or probes.

        Row and column labels/order must match. When SVD factors are included,
        weights/scales and activation must also match; a mismatch raises
        ResponseMismatchError. Without factors, new weights and masks are allowed.
        Later weight or activation changes invalidate the imported SVD normally.
        Factors can be read-only memory maps. Their consistency with the matrix
        is trusted, rather than checked with a full matrix reconstruction.
        """
        response = cls(data['matrix'], optimizer, metadata=data.get('metadata'))
        saved, current = data['layout'], response._layout()
        keys = ['rows', 'columns', 'targets_log']
        if saved.get('target_sizes') != current.get('target_sizes'):
            raise ResponseMismatchError('Saved response target sizes differ from this optimizer')
        if 'svd' in data:
            keys += ['target_weights', 'knob_weights', 'targets_active', 'knobs_active']
        for key in keys:
            if not np.array_equal(saved[key], current[key]):
                raise ResponseMismatchError(f'Saved response {key} differ from this optimizer')
        if 'reference_knobs' in data:
            response.reference_knobs = tuple(data['reference_knobs'])
        if 'svd' in data:
            scaled = response._scaled()
            inputs = np.array(current['knobs_active'], dtype=bool)
            outputs = np.array(current['targets_active'], dtype=bool)
            matrix = scaled if inputs.all() and outputs.all() else scaled[outputs, :][:, inputs]
            response._svd = SVD.from_factors(matrix, **data['svd'])
            response._svd_source = scaled
            response._svd_masks = (inputs.tobytes(), outputs.tobytes())
        return response

    @property
    def matrix(self):
        """Read-only unweighted response; install a new response to replace it."""
        return self._matrix

    def __getitem__(self, key):
        """Return the read-only matrix block for one target, including inactive rows."""
        if isinstance(key, str):
            matches = [i for i, tt in enumerate(self._targets) if tt.tag == key]
            if len(matches) != 1:
                raise KeyError(f"Expected one target with tag {key!r}, found {len(matches)}")
            key = matches[0]
        row = self._target_rows[key]
        return self.matrix[row] if isinstance(row, slice) else self.matrix[row:row+1]

    @property
    def svd(self):
        """Cached SVD of the currently weighted, scaled, active response.

        Exposes U, s, Vh and lstsq(). Changing the solve cutoff reuses this
        object; changing weights, scales or activation rebuilds it lazily.
        """
        outputs = row_mask(self._targets, self._target_rows)
        inputs = np.array([vv.active for vv in self._vary], dtype=bool)
        return self._get_svd(self._scaled(), inputs, outputs)

    def _get_svd(self, jac, inputs, outputs):
        masks = (inputs.tobytes(), outputs.tobytes())
        if jac is not self._svd_source or masks != self._svd_masks:
            matrix = (
                jac
                if np.all(inputs) and np.all(outputs)
                else jac[outputs, :][:, inputs]
            )
            if self._svd is None or not np.array_equal(self._svd.matrix, matrix):
                self._svd = SVD(matrix)
            self._svd_source = jac
            self._svd_masks = masks
        return self._svd

    def _validate(self, merit):
        if (tuple(merit.targets) != self._targets or tuple(merit.vary) != self._vary
                or merit._target_rows != self._target_rows):
            raise ValueError("Response targets/varies differ from this optimizer")

    def _scaled(self, merit=None):
        if merit is not None:
            self._validate(merit)
        weights = row_weights(self._targets, self._target_rows)
        scales = tuple(vv.weight if vv.weight is not None else 1.0 for vv in self._vary)
        if (self._scaling is None or scales != self._scaling[1]
                or not np.array_equal(weights, self._scaling[0])):
            self._scaled_matrix = (
                self.matrix * weights[:, None] * np.array(scales)[None, :]
            )
            self._scaled_matrix.flags.writeable = False
            self._scaling = (weights, scales)
        return self._scaled_matrix
