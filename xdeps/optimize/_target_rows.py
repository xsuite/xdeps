"""Mapping from declared targets to the real rows used by the solvers."""

import numpy as np


def target_rows(targets, values):
    """An integer selects a scalar, a slice selects a vector (even length one)."""
    rows = []
    start = 0
    for i, (target, value) in enumerate(zip(targets, values)):
        shape = np.shape(value)
        if shape == ():
            rows.append(start)
            start += 1
        elif len(shape) == 1 and shape[0]:
            rows.append(slice(start, start + shape[0]))
            start += shape[0]
        else:
            raise ValueError(f"Target {i} must return a scalar or a nonempty 1D vector")
        if target.labels is not None and shape != (len(target.labels),):
            raise ValueError(f"Target {i} labels must match its vector length")
    return tuple(rows)


def row_count(rows):
    if not rows:
        return 0
    last = rows[-1]
    return last.stop if isinstance(last, slice) else last + 1


def row_sizes(rows):
    return [r.stop - r.start if isinstance(r, slice) else 1 for r in rows]


def flatten(values, rows, field, *, broadcast=False):
    """Pack one value per target, allowing scalar settings for vector targets."""
    if not any(isinstance(row, slice) for row in rows):
        # Keep the common case of many scalar targets a single NumPy operation.
        out = np.asarray(values)
        if out.shape != (len(rows),):
            raise ValueError(f"Expected one scalar {field} per target")
        if np.iscomplexobj(out):
            raise ValueError(f"Target {field} must be real")
        return out.astype(float, copy=False)

    out = np.empty(row_count(rows))
    for i, (value, row) in enumerate(zip(values, rows)):
        v = np.asarray(value)
        shape = (row.stop - row.start,) if isinstance(row, slice) else ()
        if v.shape != shape and not (broadcast and v.ndim == 0):
            raise ValueError(f"Target {i} {field} has shape {v.shape}, expected {shape}")
        if np.iscomplexobj(v):
            raise ValueError(f"Target {i} {field} must be real")
        out[row] = v
    return out


def row_weights(targets, rows):
    weights = flatten([t.weight if t.weight is not None else 1. for t in targets],
                      rows, "weight", broadcast=True)
    if not np.all(np.isfinite(weights) & (weights > 0)):
        raise ValueError("`weight` must be positive and finite.")
    return weights


def row_mask(targets, rows):
    mask = np.array([t.active for t in targets], dtype=bool)
    if rows is None or len(rows) == row_count(rows):
        return mask
    return np.repeat(mask, row_sizes(rows))


def component_labels(target, row):
    if not isinstance(row, slice):
        return ('',)
    if target.labels is not None:
        return target.labels
    return range(row.stop - row.start)
