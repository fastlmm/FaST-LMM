import numpy as np
import scipy.optimize as opt

# Match brent's default tolerance; on [0, 1], fminbound's absolute xtol is comparable.
_BRENT_TOLERANCE = 1.48e-8


def minimize1D(
    f,
    evalgrid=None,
    nGrid=10,
    minval=0.0,
    maxval=0.99999,
    verbose=False,
    brent=True,
    check_boundaries=True,
    resultgrid=None,
    return_grid=False,
):
    """
    minimize a function f(x) in the grid between minval and maxval.
    The function will be evaluated on a grid and then all triplets,
    where the inner value is smaller than the two outer values are optimized by
    Brent's algorithm.
    --------------------------------------------------------------------------
    Input:
    f(x)    : callable target function
    evalgrid: 1-D array prespecified grid of x-values
    nGrid   : number of intervals in the generated x-grid
    minval  : minimum x-value for optimization of f(x)
    maxval  : maximum x-value for optimization of f(x)
    brent   : boolean indicator whether to do Brent search or not.
              (default: True)
    resultgrid: precomputed objective values paired with evalgrid
    return_grid: also return the grid and its latest evaluated values
    --------------------------------------------------------------------------
    Output list:
    [xopt, f(xopt)]
    xopt    : x-value at the optimum
    f(xopt) : function value at the optimum
    --------------------------------------------------------------------------
    """
    # evaluate the target function on a grid:
    if verbose:
        print("evaluating target function on a grid")
    if resultgrid is not None and (evalgrid is None or resultgrid.shape != evalgrid.shape):
        raise ValueError("resultgrid must match evalgrid")
    if evalgrid is not None and brent:
        order = evalgrid.argsort()
        evalgrid = evalgrid[order]
        if resultgrid is not None:
            resultgrid = resultgrid[order]
    if resultgrid is None:
        evalgrid, resultgrid = evalgrid1D(
            f, evalgrid=evalgrid, nGrid=nGrid, minval=minval, maxval=maxval
        )

    if not brent or len(evalgrid) < 2:
        winner = resultgrid.argmin()
        minimum = (evalgrid[winner], resultgrid[winner])
        if return_grid:
            return (*minimum, evalgrid, resultgrid)
        return minimum

    # Keep the original grid values by index. Repeated coordinates can
    # have distinct supplied values until the objective is reevaluated there.
    updates = dict.fromkeys(evalgrid)

    def evaluate(point):
        result = f(point)
        # Scalarize one-element arrays only for bookkeeping. SciPy gets the
        # objective's own result: with a one-element array, its later trial
        # points are arrays, which can set the precision of the objective's
        # arithmetic (for example, float32 inputs under NumPy 1.x).
        if _scalar(point) in updates:
            updates[_scalar(point)] = _scalar(result)
        return result

    def consider(refinement):
        point, value = map(_scalar, refinement[:2])
        # The optimizer can return a previously sampled grid point. In that
        # case keep the value from its latest evaluation.
        updates.setdefault(point, value)

    if check_boundaries:
        if verbose:
            print("checking grid point boundaries to see if further search is required")
        if evalgrid[0] < evalgrid[1] and resultgrid[0] < resultgrid[1]:
            consider(opt.fminbound(evaluate, evalgrid[0], evalgrid[1], full_output=True))
        if evalgrid[-2] < evalgrid[-1] and resultgrid[-1] < resultgrid[-2]:
            consider(opt.fminbound(evaluate, evalgrid[-2], evalgrid[-1], full_output=True))

    if verbose:
        print("exploring triplets with brent search")
    # onebrent = False
    for start in range(len(evalgrid) - 2):
        left, middle, right = evalgrid[start : start + 3]
        left_value, middle_value, right_value = resultgrid[start : start + 3]
        if left < middle < right and middle_value < left_value and middle_value < right_value:
            # onebrent = True
            consider(_refine_triplet(evaluate, left, middle, right))

    values = np.asarray([
        original if updates.get(point) is None else updates[point]
        for point, original in zip(evalgrid, resultgrid)
    ])
    winner = values.argmin()
    minimum = (evalgrid[winner], values[winner])
    for point, value in updates.items():
        if value is not None and value < minimum[1]:
            minimum = (point, value)
    if return_grid:
        return (*minimum, evalgrid, values)
    return minimum


def _refine_triplet(evaluate, left, middle, right):
    # Brent validates a bracket by evaluating all three points again. Do
    # that explicitly so an exception from the objective always propagates.
    bracket = {point: evaluate(point) for point in (left, middle, right)}
    if bracket[middle] < bracket[left] and bracket[middle] < bracket[right]:
        # Supply those same samples for Brent's initial bracket evaluations.
        def evaluate_with_bracket(point):
            if _scalar(point) in bracket:
                return bracket.pop(_scalar(point))
            return evaluate(point)

        return opt.brent(
            evaluate_with_bracket, brack=(left, middle, right), full_output=True
        )

    # The caller retains all three fresh grid samples. A bounded search
    # typically samples only the interior and can miss a better endpoint.
    return opt.fminbound(
        evaluate, left, right, xtol=_BRENT_TOLERANCE, full_output=True
    )


def _scalar(value):
    # Scalarize a one-element array without changing its precision.
    return np.asarray(value).reshape(())[()]


def evalgrid1D(f, evalgrid=None, nGrid=10, minval=0.0, maxval=0.99999, dimF=0):
    """
    evaluate a function f(x) on all values of a grid.
    --------------------------------------------------------------------------
    Input:
    f(x)    : callable target function
    evalgrid: 1-D array pre-specified grid of x-values
    nGrid   : number of intervals in the generated x-grid
    minval  : minimum x-value for optimization of f(x)
    maxval  : maximum x-value for optimization of f(x)
    --------------------------------------------------------------------------
    Output:
    evalgrid    : x-values
    resultgrid  : f(x)-values
    --------------------------------------------------------------------------
    """
    if evalgrid is None:
        # Keep the original grid coordinates and dtype. Even last-bit
        # changes can change the fitted chi-square mixture for SNP sets.
        step = (maxval - minval) / nGrid
        evalgrid = np.arange(minval, maxval + step, step)
    if dimF:
        resultgrid = np.ones((evalgrid.shape[0], dimF)) * 9999999999999.0
    else:
        resultgrid = np.ones(evalgrid.shape[0]) * 9999999999999.0
    for i in range(evalgrid.shape[0]):
        fevalgrid = f(evalgrid[i])

        if not dimF:
            fevalgrid = np.asarray(fevalgrid).item()

        is_real = False
        try:
            is_real = np.isreal(fevalgrid).all()
        except Exception:
            is_real = np.isreal(fevalgrid)
        assert is_real, "function returned imaginary value"

        resultgrid[i] = fevalgrid
    return (evalgrid, resultgrid)
