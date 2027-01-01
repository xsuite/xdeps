import numpy as np
import pytest

import xdeps as xd


def make_optimizer(labels=('b1', 'b2')):
    knobs = dict(a=0., b=0.)
    action = xd.Action()
    calls = []

    def measure():
        a, b = knobs.values()
        calls.append((a, b))
        return dict(q=a-b, orbit=np.array([2*a+b, a+3*b]))

    action.run = measure
    opt = xd.Optimize(
        vary=[xd.Vary(k, knobs, step=1e-5) for k in knobs],
        targets=[
            action.target('q', -1., tol=1e-8, weight=2., tag='q'),
            action.target(lambda data: data['orbit'], np.array([4., 7.]),
                          tol=[1e-8, 1e-8], weight=np.array([3., 4.]),
                          tag='orbit', labels=labels),
        ], show_call_counter=False)
    calls.clear()
    return opt, action, calls


@pytest.mark.parametrize('fixed', [False, True])
def test_mixed_targets(fixed):
    opt, _, calls = make_optimizer()
    np.testing.assert_allclose(opt._err(), [2., -12., -28.])
    assert len(calls) == 1
    if fixed:
        response = opt.build_response()
        assert len(calls) == 5  # One shared action at each of four probes.
        assert response.rows == ('q', 'orbit[b1]', 'orbit[b2]')
        np.testing.assert_allclose(response[0], [[1., -1.]])
        np.testing.assert_allclose(response['orbit'], [[2., 1.], [1., 3.]])
        opt.set_response(response)
        svd = response.svd
    opt.solve()
    np.testing.assert_allclose(list(opt.get_knob_values().values()), [1., 2.])
    assert opt.log().tol_met[-1] == 'yy'
    np.testing.assert_allclose(opt.log().target_1[-1], [4., 7.])
    assert opt.log().target_0.ndim == 1
    if fixed:
        assert response.svd is svd


def test_status_and_replay():
    opt, action, calls = make_optimizer()
    supplied = {action: dict(q=-1., orbit=np.array([0., 5.]))}
    opt.targets[1].tol = [5., 1.]
    summary = opt.target_status(ret=True, action_results=supplied)
    np.testing.assert_array_equal(summary.tol_met, [True, False])
    # b1 has a larger error, but is within tolerance.
    assert summary.component[1] == 'b2'
    assert summary.residue[1] == -2.
    assert summary.penalty == pytest.approx(np.hypot(12., 8.))
    full = opt.target_status(ret=True, expand=True, action_results=supplied)
    np.testing.assert_array_equal(full.target_id, [0, 1, 1])
    np.testing.assert_array_equal(full.component, ['', 'b1', 'b2'])
    np.testing.assert_array_equal(full.residue, [0., -4., -2.])
    np.testing.assert_array_equal(full.tol_met, [True, True, False])
    assert full.penalty == summary.penalty
    failed = opt.target_mismatch(ret=True, expand=True, action_results=supplied)
    assert list(failed.component) == ['b2']
    opt.disable(target='orbit')
    opt.tag('q_only', action_results=supplied)
    assert opt.log().target_active[-1] == 'yn'
    assert opt.log().penalty[-1] == 0.
    opt.enable(target='orbit')
    opt.reload(tag='q_only', action_results=supplied)
    np.testing.assert_array_equal(opt._err.mask_output, [True, False, False])
    assert not calls


def test_portable_vector_response():
    opt, _, _ = make_optimizer()
    saved = opt.build_response().to_dict(include_svd=True)
    other, action, calls = make_optimizer()
    other.set_response(saved)
    response = other.response
    svd = response.svd
    step = other.compute_lstsq_step(action_results={action: dict(q=0., orbit=[0., 0.])})
    np.testing.assert_allclose(step, [1., 2.])
    assert not calls
    assert response.svd is svd
    other.targets[1].weight[1] = 5.
    assert response.svd is not svd
    np.testing.assert_allclose(response.svd.matrix, [[2., -2.], [6., 3.], [5., 15.]])
    other.disable(target='orbit')
    assert response.svd.matrix.shape == (1, 2)
    with pytest.raises(xd.ResponseMismatchError):
        other.set_response(saved)
    reordered, _, _ = make_optimizer(labels=('b2', 'b1'))
    with pytest.raises(xd.ResponseMismatchError, match='rows'):
        reordered.set_response(saved)


def test_large_vector_one_callable_per_evaluation():
    action = xd.Action()
    readings = np.arange(100_000, dtype=float)
    supplied = {action: readings}
    calls = []

    def read(data):
        calls.append(1)
        return data

    opt = xd.Optimize(
        vary=[xd.Vary('k', dict(k=0.))],
        targets=[action.target(read, 'preserve', tol=1e-6)],
        action_results=supplied, show_call_counter=False)
    readings[-1] += 2.
    calls.clear()
    status = opt.target_status(ret=True, action_results=supplied)
    assert len(calls) == len(opt.targets) == len(status) == 1
    assert status.component[0] == '99999'
    assert status.penalty == 2.


def test_vector_log_and_fixed_shape():
    opt, action, _ = make_optimizer(labels=None)
    opt.targets[1].optimize_log = True
    values = dict(q=-1., orbit=[40., 0.7])
    np.testing.assert_allclose(opt._err(action_results={action: values}), [0., 3., -4.])
    values['orbit'] = [40.]
    with pytest.raises(ValueError, match='reading'):
        opt._err(action_results={action: values})


@pytest.mark.parametrize('reading, options', [
    ([], {}), ([[1., 2.]], {}), ([1j, 0.], {}),
    ([1., 2.], dict(tol=[1.])), ([1., 2.], dict(weight=[1., 0.])),
    ([1., 2.], dict(value=[1.])), ([1., 2.], dict(labels=['a'])),
    (1., dict(value=[0.])),
])
def test_invalid_vectors(reading, options):
    action = xd.Action()
    settings = dict(value=0., tol=1e-6)
    settings.update(options)
    with pytest.raises(ValueError):
        xd.Optimize(vary=[xd.Vary('k', dict(k=0.))],
                    targets=[action.target('v', **settings)],
                    action_results={action: dict(v=reading)}, show_call_counter=False)


def test_each_probe_restores_knobs_after_shape_error():
    knobs = {'k': 0.}
    action = xd.Action()
    action.run = lambda: [0., 1.] if knobs['k'] == 0. else [0.]
    opt = xd.Optimize(
        vary=[xd.Vary('k', knobs, step=1e-5)],
        targets=[action.target(lambda v: v, 0., tol=1e-6)],
        show_call_counter=False)
    with pytest.raises(ValueError, match='reading'):
        opt._err.get_jacobian([0.])
    assert knobs['k'] == 0.
    with pytest.raises(ValueError, match='reading'):
        opt.build_response()
    assert knobs['k'] == 0.


def test_single_component_stays_a_vector():
    opt = xd.Optimize.from_callable(lambda x: [np.array([x[0]])],
                                    x0=[0.], tar=[1.], tols=[1e-8],
                                    show_call_counter=False)
    opt.solve()
    assert opt.log().target_0.shape == (len(opt.log()), 1)
    assert opt.target_status(ret=True).component[0] == '0'
    assert opt.build_response().rows == ('0[0]',)


def test_vector_and_scalar_declarations_give_same_step():
    knobs = dict(a=0., b=0.)
    action = xd.Action()
    action.run = lambda: np.array([knobs['a'], knobs['b'], knobs['a'] + knobs['b']])
    values = [1., 3., 2.]
    weights = [1., 2., 4.]
    scalar = [action.target(i, values[i], weight=weights[i], tol=1e-9) for i in range(3)]
    vector = [action.target(lambda r: r[:2], values[:2], weight=weights[:2],
                            tol=1e-9, tag='pair'), scalar[2].copy()]

    def optimizer(targets):
        opt = xd.Optimize(vary=[xd.Vary(k, knobs, step=1e-5) for k in knobs],
                          targets=targets, show_call_counter=False)
        opt.set_response(opt.build_response())
        return opt

    separate, grouped = optimizer(scalar), optimizer(vector)
    assert 'target_sizes' not in separate.response.to_dict()['layout']
    np.testing.assert_allclose(grouped.response.matrix, separate.response.matrix)
    np.testing.assert_allclose(grouped.compute_lstsq_step(), separate.compute_lstsq_step())
    grouped.disable(target=0)
    separate.disable(target=[0, 1])
    np.testing.assert_allclose(grouped.compute_lstsq_step(), separate.compute_lstsq_step())
