"""Reproducible examples for bounded residual calibration."""
from math import inf, isclose
from radiusfit import Block, Bounds, Huber, Model, Settings, SoftL1, solve
from radiusfit.agreement import compare
from radiusfit.comparison import score
from radiusfit.identifiability import rank_report
from radiusfit.influence import summary
from radiusfit.profile import scan
from radiusfit.stopping import Status
from radiusfit.trace_summary import summarize


def affine():
    return Model((Block('line', 2, lambda p: (p[0] + p[1] - 3, p[0] - p[1] - 1),
                        lambda p: ((1, 1), (1, -1))),), Bounds((-inf, -inf), (inf, inf)))


def nonlinear():
    """Fit a curved residual valley and account for accepted reductions."""
    model = Model((Block('valley', 2, lambda p: (10 * (p[1] - p[0] ** 2), 1 - p[0]),
                         lambda p: ((-20 * p[0], 10), (-1, 0))),), Bounds((-3, -3), (3, 3)))
    result = solve(model, (-1.2, 1.0))
    stats = summarize(result)
    assert result.cost < 1e-12 and stats.rejected > 0
    assert isclose(stats.net_reduction + result.cost, result.trace[0].previous_cost)
    return result.point, stats


def box_boundary():
    """Fit outside the feasible interval and recognize a stationary bound."""
    model = Model((Block('target', 1, lambda p: (p[0] - 3,)),), Bounds((0,), (1,)))
    result = solve(model, (0.2,))
    assert result.point == (1,) and result.active == ('upper',)
    assert result.status == Status.STATIONARY and result.projected_gradient_norm == 0
    return result


def fixed_coordinate():
    """Keep a fixed calibration reference during coupled residual fitting."""
    results = scan(affine(), (0, 0), 1, (0, 1, 2))
    assert all(fit.point[1] == fixed and isclose(fit.point[0], 2) for fixed, fit in results)
    assert [round(fit.cost, 9) for _, fit in results] == [1, 0, 1]
    return [(fixed, fit.point, fit.cost) for fixed, fit in results]


def robust_outlier():
    """Use two robust penalties on measurements with a large outlier."""
    bounds = Bounds((-100,), (100,))
    baseline = Block('nominal', 3, lambda p: (p[0], p[0], p[0]))
    def fit(loss):
        model = Model((baseline, Block('outlier', 1, lambda p: (p[0] - 40,), loss=loss)), bounds)
        result = solve(model, (0,))
        return result.point[0], summary(model, result.point)
    huber, soft = fit(Huber()), fit(SoftL1())
    assert isclose(huber[0], 1 / 3, abs_tol=1e-7) and abs(soft[0] - 1/3) < 0.001
    assert huber[1][1].mean_weight < 0.03 and soft[1][1].maximum_score < 1
    return huber, soft


def agreement():
    """Check analytic rows with feasible differencing and physical scales."""
    def residual(p):
        if p[0] < 0:
            raise RuntimeError('invalid probe')
        return p[0] + p[1] ** 2 - 1,
    model = Model((Block('curve', 1, residual, lambda p: ((1, 2 * p[1]),), sigma=2),),
                  Bounds((0, -1), (2, 1)), (10, 0.01))
    result = compare(model, (0, 0.5))[0]
    assert result.max_absolute_error < 1e-8
    return result


def mixed_rows():
    """Combine analytic and numerical blocks in a scaled calibration."""
    m = Model((Block('small', 1, lambda p: (p[0] - 1000,), lambda p: ((1,),), 1000),
               Block('unit', 1, lambda p: (p[0] / 1000 - 1,))), Bounds((-2000,), (2000,)), (1000,))
    result = solve(m, (0,))
    assert isclose(result.point[0], 1000, abs_tol=1e-6) and result.cost < 1e-15
    return result.point, result.callbacks


def rank_deficit():
    """Distinguish redundant columns from coordinates fixed by design."""
    model = Model((Block('sum', 2, lambda p: (p[0] + p[1], 2 * (p[0] + p[1])),
                         lambda p: ((1, 1, 0), (2, 2, 0))),), Bounds((-2, -2, 0), (2, 2, 0)))
    result = rank_report(model, (0, 0, 0))
    assert result.independent == (0,) and result.dependent == (1,) and result.fixed == (2,)
    return result


def held_out():
    """Score named fits against a common separate residual model."""
    result = score(affine(), [('outside-optimum', (3, 1)), ('calibrated', (2, 1))])
    assert [row.label for row in result] == ['calibrated', 'outside-optimum']
    assert result[0].block_costs == (('line', 0.0),)
    return result


def callback_limit():
    """Keep the accepted point when work ends before a full observation."""
    model = Model((Block('a', 1, lambda p: (p[0],)), Block('b', 1, lambda p: (p[0] + 1,))),
                  Bounds((-2,), (2,)))
    partial = solve(model, (0,), Settings(callbacks=1))
    after_read = solve(model, (0,), Settings(callbacks=2))
    assert partial.status == after_read.status == Status.BUDGET
    assert partial.cost is None and after_read.cost == 0.5 and after_read.point == (0,)
    return partial, after_read


def invalid_trial():
    """Shrink after a callback returns a nonfinite trial within the box."""
    def residual(p):
        return (p[0] - 1,) if p[0] <= 0.4 else (inf,)
    model = Model((Block('limited', 1, residual, lambda p: ((1,),)),), Bounds((0,), (1,)))
    result = solve(model, (0,), Settings(iterations=12))
    assert result.point[0] <= 0.4 and result.trace[0].reason == 'invalid trial residual'
    assert any(s.accepted for s in result.trace)
    return result.point, summarize(result)


def infeasible_start():
    """Reject an infeasible initial point before making a model call."""
    model = Model((Block('unused', 1, lambda p: (_ for _ in ()).throw(RuntimeError('unexpected call'))),),
                  Bounds((0,), (1,)))
    try:
        solve(model, (-0.1,))
    except ValueError as error:
        return str(error)
    raise AssertionError('out-of-box point accepted')



def _joint_calibration():
    from radiusfit import Block, Bounds, Experiment, JointCalibration, Model, ParameterMap

    bounds = Bounds((-10, -10), (10, 10))
    experiments = []
    for name, center, mapping in (('anchor', 2, (1, 0)), ('sensor-a', 5, (1, 1)), ('sensor-b', 1, (1, -1))):
        residual = lambda p, value=center: (p[0] - value,)
        model = Model((Block('reading', 1, residual, lambda p: ((1.0,),)),), Bounds((-20,), (20,)))
        experiments.append(Experiment(name, model, ParameterMap((mapping,), (0,))))
    return JointCalibration(experiments, bounds)


def shared_calibration():
    calibration = _joint_calibration()
    result = calibration.fit((0, 0))
    assert abs(result.shared.point[0] - 8 / 3) < 1e-8 and abs(result.shared.point[1] - 2) < 1e-8
    return result.shared.point, result.experiments


def holdout_experiments():
    from radiusfit import leave_experiments_out

    calibration = _joint_calibration()
    fitted = calibration.fit((0, 0))
    held, = leave_experiments_out(calibration, fitted, (('anchor',),))
    assert abs(held.training_fit.shared.point[0] - 3) < 1e-8 and held.excess_cost > 0
    return held.heldout_costs, held.reference_costs, held.validation_callbacks


def information_design():
    from radiusfit import Measurement, local_information, select_measurements

    calibration = _joint_calibration()
    point = calibration.fit((0, 0)).shared.point
    information = local_information(calibration.model, point)
    plan = select_measurements(information, (Measurement('slope', ((0, 1),)),
                                              Measurement('intercept', ((1, 0),))), 1)
    assert plan.steps[0].measurement == 'slope' and plan.remaining == 0
    return plan.steps, plan.excluded


def contrast_design():
    from radiusfit import Measurement, local_information, select_measurements

    calibration = _joint_calibration()
    information = local_information(calibration.model, (0, 0))
    plan = select_measurements(information, (Measurement('slope', ((0, 3),)),
                                              Measurement('intercept', ((1, 0),))), 1,
                               contrasts=((1, 0),), criterion='contrast')
    assert plan.steps[0].measurement == 'intercept'
    assert plan.steps[0].variances[0] < plan.initial_variances[0]
    return plan.initial_variances, plan.steps[0].variances

WORKFLOWS = (nonlinear, box_boundary, fixed_coordinate, robust_outlier, agreement, mixed_rows,
             rank_deficit, held_out, callback_limit, invalid_trial, infeasible_start)

WORKFLOWS += (shared_calibration, holdout_experiments, information_design, contrast_design,)

def main():
    from argparse import ArgumentParser
    choices = {workflow.__name__.replace('_', '-'): workflow for workflow in WORKFLOWS}
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('workflow', choices=(*choices, 'all'), default='all', nargs='?')
    selected = parser.parse_args().workflow
    cases = choices if selected == 'all' else {selected: choices[selected]}
    for label, run in cases.items():
        print(label, run())


if __name__ == '__main__':
    main()
