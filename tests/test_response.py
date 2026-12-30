import numpy as np
import pytest

import xdeps as xd


def make_optimizer(function, x0=(0.0, 0.0), target=(1.0, 2.0)):
    return xd.Optimize.from_callable(
        function,
        x0=list(x0),
        tar=list(target),
        steps=[1e-5] * len(x0),
        tols=[1e-10] * len(target),
        show_call_counter=False,
    )


def test_scalar_response_with_legacy_merit_wrapper():
    class LegacyWrapper(xd.MeritFunctionForMatch):
        def __init__(self, merit):
            # Xtrack 0.122.0 copies a fixed set of attributes into its wrapper.
            for name in ('vary', 'targets', 'actions', 'return_scalar',
                         'call_counter', 'verbose', 'tw_kwargs', 'steps_for_jacobian',
                         'found_point_within_tol', 'zero_if_met', 'show_call_counter',
                         'check_limits', '_print'):
                setattr(self, name, getattr(merit, name))

    opt = make_optimizer(lambda x: x)
    opt._err = LegacyWrapper(opt._err)
    response = opt.build_response()
    np.testing.assert_allclose(response.matrix, np.eye(2))
    opt.set_response(response)
    opt.step()
    np.testing.assert_allclose(opt._extract_knob_values(), [1., 2.])


@pytest.mark.parametrize('method', ['run_lstsq', 'step', 'solve'])
@pytest.mark.parametrize('fixed_response', [False, True])
def test_optimizer_rcond_default_and_override(method, fixed_response):
    matrix = np.diag([1., 0.01])
    opt = make_optimizer(lambda x: matrix @ x, target=(1., 0.02))
    opt.assert_within_tol = False
    assert opt.rcond is None
    opt.rcond = 0.1
    if fixed_response:
        opt.set_response(matrix)
        svd = opt.response.svd
    for kwargs, expected in [({}, [1., 0.]), ({'rcond': 0.}, [1., 2.])]:
        for vary in opt.vary:
            vary.container[vary.name] = 0.
        if method == 'solve':
            kwargs['n_steps'] = 1
        getattr(opt, method)(**kwargs)
        result = list(opt.get_knob_values().values())
        np.testing.assert_allclose(result, expected, atol=1e-10)
        assert opt.rcond == 0.1
        if fixed_response:
            assert opt.response.svd is svd


def test_residual_activation_mask_scales_linearly_and_refreshes(monkeypatch):
    opt = make_optimizer(lambda x: np.full(100, 10.0), target=np.ones(100))
    for target in opt.targets:
        target.optimize_log = True
    merit = opt._err
    original_mask = type(merit).mask_output.fget
    calls = []

    def counted_mask(self):
        calls.append(1)
        return original_mask(self)

    monkeypatch.setattr(type(merit), 'mask_output', property(counted_mask))
    for active in (False, True):
        opt.targets[0].active = active
        calls.clear()
        residuals = merit(merit._get_x())
        np.testing.assert_array_equal(residuals, [float(active)] + [1.0] * 99)
        # Each mask scans all targets, so its call count must stay bounded.
        assert len(calls) <= 3


def test_supplied_response_scaling_masks_and_svd_reuse():
    matrix = np.array([[2.0, 1.0], [1.0, 3.0], [1.0, -1.0]])
    opt = make_optimizer(lambda x: matrix @ x, target=(1.0, 2.0, 0.0))
    for vv, scale in zip(opt.vary, (0.1, 4.0)):
        vv.weight = scale
    for tt, weight in zip(opt.targets, (3.0, 0.2, 5.0)):
        tt.weight = weight
    opt.set_response(matrix)
    weights = np.array([3.0, 0.2, 5.0])
    scales = np.array([0.1, 4.0])
    expected = (
        scales
        * np.linalg.lstsq(
            weights[:, None] * matrix * scales,
            weights * np.array([1.0, 2.0, 0.0]),
            rcond=1e-12,
        )[0]
    )
    opt.run_lstsq(rcond=1e-12)
    np.testing.assert_allclose(opt._extract_knob_values(), expected)
    cached = opt.solver._last_jac_svd
    assert opt.response.svd is cached
    for vary in opt.vary:
        vary.container[vary.name] = 0.
    opt.run_lstsq(action_results=[[0., 0., 0.]], tag_outcome=False)
    np.testing.assert_allclose(opt._extract_knob_values(), expected)
    assert opt.solver._last_jac_svd is cached
    for vary in opt.vary:
        vary.container[vary.name] = 0.
    opt.step(rcond=1e-12)
    np.testing.assert_allclose(opt._extract_knob_values(), expected)
    assert opt.solver._last_jac_svd is cached

    opt.targets[2].active = False
    opt.vary[1].active = False
    before = opt.vary[1].get_value()
    opt.run_lstsq()
    assert opt.vary[1].get_value() == before
    assert opt.solver._last_jac_svd is not cached
    cached = opt.solver._last_jac_svd
    opt.targets[0].weight = 7.0
    opt.run_lstsq()
    assert opt.solver._last_jac_svd is not cached


def test_run_lstsq_regularizes_scaled_increment_and_reuses_svd():
    opt = make_optimizer(lambda x: x, x0=(3., 4.), target=(4., 6.))
    opt.vary[0].weight = 2.
    opt.targets[1].weight = 3.
    opt.set_response(np.eye(2))
    svd = opt.response.svd
    for weight in (0.03, 2., 0.):
        before = np.array(opt._extract_knob_values())
        delta = np.array([4., 6.]) - before
        expected = before + delta / (1 + weight**2 / np.array([4., 9.]))
        opt.run_lstsq(knob_regularization_weight=weight)
        np.testing.assert_allclose(opt._extract_knob_values(), expected)
        assert opt.response.svd is svd


def test_lstsq_reference_penalizes_accumulated_change_in_scaled_coordinates():
    matrix = np.array([[2., -1.], [1., 3.], [1., 0.]])
    target = np.array([1., 2., 0.])
    opt = make_optimizer(lambda x: matrix @ x, x0=(1., 2.), target=target)
    scales = np.array([0.2, 4.])
    for vary, scale in zip(opt.vary, scales):
        vary.weight = scale
    opt.set_response(matrix)
    svd = opt.response.svd
    reference = opt.get_knob_values()
    start = np.array(list(reference.values()))
    weight = 0.5
    penalty = weight * np.diag(1 / scales)
    expected = np.linalg.lstsq(np.vstack([matrix, penalty]),
                               np.r_[target, penalty @ start], rcond=None)[0]
    kwargs = dict(knob_regularization_target=reference, knob_regularization_weight=weight)
    opt.run_lstsq(step_scale=0.25, **kwargs)
    current = np.array(opt._extract_knob_values())
    np.testing.assert_allclose(current, start + 0.25 * (expected - start))
    step = opt.compute_lstsq_step(action_results=[matrix @ current], **kwargs)
    np.testing.assert_allclose(current + step, expected)
    np.testing.assert_array_equal(opt._extract_knob_values(), current)
    opt.run_lstsq(**kwargs)
    np.testing.assert_allclose(opt._extract_knob_values(), expected)
    assert opt.response.svd is svd


def test_lstsq_reference_with_masks_and_null_space():
    matrix = np.array([[1., 1., 0.], [0., 1., 1.]])
    opt = make_optimizer(lambda x: matrix @ x, x0=(2., -2., 7.), target=(3., 1.))
    opt.set_response(matrix)
    opt.targets[1].active = False
    opt.vary[2].active = False
    # Unit ridge gives equal final strengths, even with a large null component.
    opt.run_lstsq(knob_regularization_target=0., knob_regularization_weight=1.)
    np.testing.assert_allclose(opt._extract_knob_values(), [1., 1., 7.])
    np.testing.assert_allclose(opt.compute_lstsq_step(knob_regularization_target=[2., -2., 9.]),
                               [.5, .5, 0.])
    for reference in ([0., 1.], [0., np.nan, 1.], {0: 1.}):
        with pytest.raises(ValueError, match='knob_regularization_target'):
            opt.run_lstsq(knob_regularization_target=reference, knob_regularization_weight=1.)
    np.testing.assert_allclose(opt._extract_knob_values(), [1., 1., 7.])


def test_finite_difference_log_response_restores_and_includes_inactive():
    opt = make_optimizer(
        lambda x: [np.exp(x[0]), x[0] + 2 * x[1]], x0=(0.3, 0.4), target=(1.0, 0.0)
    )
    opt.targets[0].optimize_log = True
    opt.targets[0].weight = 7.0
    opt.vary[0].weight = 0.02
    opt.vary[1].active = False
    opt.targets[1].active = False
    response = opt.build_response()
    np.testing.assert_allclose(
        response.matrix, [[1 / np.log(10), 0], [1, 2]], atol=1e-10
    )
    np.testing.assert_array_equal(opt._extract_knob_values(), [0.3, 0.4])
    assert not opt.vary[1].active
    assert not opt.targets[1].active
    assert opt.response is None
    opt.set_response(response)
    opt.solve()
    np.testing.assert_allclose(opt._extract_knob_values(), [0.0, 0.4], atol=1e-10)
    opt.set_response(None)
    assert opt.response is None


def test_failed_probe_restores_knobs_and_activation():
    def function(x):
        if x[0] > 0:
            raise RuntimeError("unstable model")
        return x

    opt = make_optimizer(function)
    opt.vary[0].active = False
    with pytest.raises(RuntimeError, match="unstable"):
        opt.build_response()
    np.testing.assert_array_equal(opt._extract_knob_values(), [0.0, 0.0])
    assert not opt.vary[0].active
    opt.vary[0].active = True
    with pytest.raises(RuntimeError, match="unstable"):
        opt.run_lstsq()
    np.testing.assert_array_equal(opt._extract_knob_values(), [0.0, 0.0])


def test_response_validation_builder_and_regularization():
    matrix = np.diag([1.0, 1e-8])
    opt = make_optimizer(lambda x: matrix @ x)
    with pytest.raises(ValueError, match="shape"):
        opt.set_response(np.zeros((2, 3)))
    with pytest.raises(ValueError, match="finite"):
        opt.set_response([[np.nan, 0], [0, 1]])
    response = opt.build_response(lambda opt, factor: factor * matrix, factor=1.0)
    opt.set_response(response)
    for kwargs in ({'rcond': 1e-6}, {'sing_val_cutoff': 1}):
        for vary in opt.vary:
            vary.container[vary.name] = 0.
        opt.run_lstsq(**kwargs)
        np.testing.assert_allclose(opt._extract_knob_values(), [1.0, 0.0])
    other = make_optimizer(lambda x: x)
    with pytest.raises(ValueError, match="differ"):
        other.set_response(response)


def test_limits_and_default_jacobian_after_reset():
    opt = make_optimizer(lambda x: x)
    opt.vary[0].limits = (-2.0, 0.5)
    opt.set_response(np.eye(2))
    opt.step(take_best=False)
    assert opt.vary[0].get_value() <= 0.5
    opt.set_response(None)
    opt.vary[0].limits = (-2.0, 2.0)
    opt.solve()
    np.testing.assert_allclose(opt._extract_knob_values(), [1.0, 2.0], atol=1e-8)


def test_failed_action_is_not_a_zero_response():
    knobs = {"a": 0.0}

    class Action(xd.Action):
        def run(self):
            return "failed" if knobs["a"] != 0.0 else [0.0]

    action = Action()
    opt = xd.Optimize(
        vary=[xd.Vary("a", container=knobs, step=1e-5)],
        targets=[action.target(0, value=1.0, tol=1e-10)],
        show_call_counter=False,
    )
    with pytest.raises(ValueError, match="probe failed"):
        opt.build_response()
    assert knobs["a"] == 0.0


def test_supplied_results_skip_evaluation_and_scale_cache_updates():
    calls = []

    def function(x):
        calls.append(1)
        return [x[0] + x[1]]

    opt = make_optimizer(function, target=(1.0,))
    opt.set_response([[1.0, 1.0]])
    before = len(calls)
    first_svd = opt.response.svd
    opt.run_lstsq(action_results=[[0.]], tag_outcome=False)
    np.testing.assert_allclose(opt._extract_knob_values(), [0.5, 0.5])
    for vary in opt.vary:
        vary.container[vary.name] = 0.
    opt.vary[1].weight = 2.0
    opt.run_lstsq(action_results=[[0.]], tag_outcome=False)
    np.testing.assert_allclose(opt._extract_knob_values(), [0.2, 0.8])
    assert opt.response.svd is not first_svd
    assert len(calls) == before


def test_step_and_live_snapshot_allow_explicit_rollback():
    opt = make_optimizer(lambda x: x, x0=(0.0,), target=(1.0,))
    opt.solver.n_bisections = 0
    opt.set_response([[-1.0]])  # Deliberately wrong direction.
    before = opt.get_knob_values()
    opt.step(take_best=False)
    assert opt.target_status(ret=True).penalty > 1.
    for key, value in before.items():
        opt.vary[0].container[key] = value
    assert opt.get_knob_values() == before
    assert opt.get_knob_values(iteration=-1) != before  # History is preserved.
    opt.set_response([[1.0]])
    opt.step(take_best=False)
    status = opt.target_status(ret=True)
    assert np.all(status.tol_met)
    assert status.penalty == pytest.approx(0.0, abs=1e-12)


def test_run_jacobian_preserves_return_and_step_behavior():
    opt = make_optimizer(lambda x: x, x0=(0.0,), target=(1.0,))
    opt.solver.n_bisections = 0
    opt.set_response([[-1.0]])
    assert opt.run_jacobian() is None
    assert opt.get_knob_values() == {0: 0.0}
    opt.set_response([[1.0]])
    assert opt.run_jacobian(n_steps=0) is None
    assert opt.get_knob_values() == {0: 0.0}
    assert opt.run_jacobian(n_steps=1) is None
    assert opt.get_knob_values()[0] == pytest.approx(1.)


@pytest.mark.parametrize('inactive', [False, True, 'all_targets', 'all_knobs'])
def test_response_data_rebinds_to_new_optimizer_without_decomposition(monkeypatch, inactive):
    matrix = np.array([[2., 1.], [1., 3.], [1., -1.]])
    def build():
        opt = make_optimizer(lambda x: matrix @ x, target=(1., 2., 0.))
        for target, weight in zip(opt.targets, [3., .2, 5.]):
            target.weight = weight
        for vary, weight in zip(opt.vary, [.1, 4.]):
            vary.weight = weight
        if inactive is True:
            opt.targets[2].active = opt.vary[1].active = False
        elif inactive == 'all_targets':
            for target in opt.targets:
                target.active = False
        elif inactive == 'all_knobs':
            for vary in opt.vary:
                vary.active = False
        return opt
    original = build()
    original.set_response(matrix)
    data = original.response.to_dict(include_svd=True)
    imported = build()
    def unexpected(*args, **kwargs):
        pytest.fail('Import decomposed or evaluated the response')
    with monkeypatch.context() as patch:
        patch.setattr(np.linalg, 'svd', unexpected)
        for action in imported.actions:
            patch.setattr(action, 'run', unexpected)
        imported.set_response(data)
        svd = imported.response.svd
        assert svd.rank == original.response.svd.rank
        assert svd.cond == original.response.svd.cond
        np.testing.assert_array_equal(imported.response.matrix, matrix)
        if inactive not in ('all_targets', 'all_knobs'):
            rhs = np.arange(svd.matrix.shape[0], dtype=float)
            np.testing.assert_allclose(svd.lstsq(rhs), original.response.svd.lstsq(rhs))
            # Exercise the optimizer's actual solve, not only SVD.lstsq().
            imported.run_lstsq(action_results=[[0., 0., 0.]], tag_outcome=False)
            assert imported.response.svd is svd
        else:
            assert svd.empty
    imported.targets[0].weight *= 2
    if inactive not in ('all_targets', 'all_knobs'):
        assert imported.response.svd is not svd


@pytest.mark.parametrize('change', ['rows', 'columns', 'log', 'target_weight', 'knob_weight',
                                     'target_active', 'knob_active'])
def test_import_rejects_incompatible_layout_without_replacing_response(change):
    opt = make_optimizer(lambda x: x)
    opt.set_response(np.eye(2))
    data = opt.response.to_dict(include_svd=True)
    other = make_optimizer(lambda x: x)
    other.set_response(2*np.eye(2))
    previous = other.response
    if change in ('rows', 'columns'):
        data['layout'][change].reverse()
    elif change == 'log':
        other.targets[0].optimize_log = True
    elif change == 'target_weight':
        other.targets[0].weight *= 2
    elif change == 'knob_weight':
        other.vary[0].weight *= 2
    elif change == 'target_active':
        other.targets[0].active = False
    else:
        other.vary[0].active = False
    with pytest.raises(xd.ResponseMismatchError, match='differ'):
        other.set_response(data)
    assert other.response is previous


def test_raw_response_export_is_lazy_and_allows_new_weights(monkeypatch):
    opt = make_optimizer(lambda x: x)
    opt.set_response(np.eye(2))
    monkeypatch.setattr(np.linalg, 'svd', lambda *a, **k: pytest.fail('Unexpected SVD'))
    data = opt.response.to_dict()
    assert 'svd' not in data
    other = make_optimizer(lambda x: x, x0=(.1, .2), target=(3., 4.))
    other.targets[0].weight = 3.
    other.vary[1].active = False
    other.set_response(data)
    np.testing.assert_array_equal(other.response.matrix, np.eye(2))
    assert other.response.reference_knobs == opt.response.reference_knobs


def test_response_data_roundtrip_with_memmapped_factors(tmp_path, monkeypatch):
    import json
    matrix = np.diag([1., 1e-5])
    opt = make_optimizer(lambda x: matrix @ x)
    opt.set_response(matrix)
    data = opt.response.to_dict(include_svd=True)
    data['metadata'] = dict(source='clean model')
    np.save(tmp_path/'matrix.npy', data.pop('matrix'))
    for key in ('U', 's', 'Vh'):
        np.save(tmp_path/f'{key}.npy', data['svd'].pop(key))
    data = json.loads(json.dumps(data))
    data['matrix'] = np.load(tmp_path/'matrix.npy', mmap_mode='r')
    for key in ('U', 's', 'Vh'):
        data['svd'][key] = np.load(tmp_path/f'{key}.npy', mmap_mode='r')
    monkeypatch.setattr(np.linalg, 'svd', lambda *a, **k: pytest.fail('Unexpected SVD'))
    other = make_optimizer(lambda x: matrix @ x)
    restored = xd.ResponseMatrix.from_dict(data, optimizer=other)
    other.set_response(restored)
    svd = other.response.svd
    assert svd is restored.svd
    assert np.shares_memory(svd.U, data['svd']['U'])
    assert not svd.U.flags.writeable
    assert other.response.metadata == dict(source='clean model')
    np.testing.assert_allclose(svd.lstsq([1., 1.], rcond=1e-3), [1., 0.])
    np.testing.assert_allclose(svd.lstsq([1., 1.], rcond=1e-8), [1., 1e5])
    np.testing.assert_allclose(svd.lstsq([1., 1.], sing_val_cutoff=1), [1., 0.])
