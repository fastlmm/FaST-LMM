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

    # Use the original grid to choose search intervals, but replace any
    # candidate's old value when the objective is reevaluated at that point.
    candidates = dict(zip(evalgrid, resultgrid))

    def evaluate(point):
        # Scalarize one-element arrays without changing the objective's precision.
        value = np.asarray(f(point)).reshape(())[()]
        if point in candidates:
            candidates[point] = value
        return value

    def consider(refinement):
        point, value = refinement[:2]
        # The optimizer can return a previously sampled grid point. In that
        # case keep the value from its latest evaluation.
        candidates.setdefault(point, value)

    if check_boundaries:
        if verbose:
            print("checking grid point boundaries to see if further search is required")
        if resultgrid[0] < resultgrid[1]:
            consider(opt.fminbound(evaluate, evalgrid[0], evalgrid[1], full_output=True))
        if resultgrid[-1] < resultgrid[-2]:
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

    minimum = min(candidates.items(), key=lambda candidate: candidate[1])
    if return_grid:
        return (*minimum, evalgrid, np.asarray([candidates[point] for point in evalgrid]))
    return minimum


def _refine_triplet(evaluate, left, middle, right):
    # Brent validates a bracket by evaluating all three points again. Do
    # that explicitly so an exception from the objective always propagates.
    bracket = {point: evaluate(point) for point in (left, middle, right)}
    if bracket[middle] < bracket[left] and bracket[middle] < bracket[right]:
        # Supply those same samples for Brent's initial bracket evaluations.
        def evaluate_with_bracket(point):
            if point in bracket:
                return bracket.pop(point)
            return evaluate(point)

        return opt.brent(
            evaluate_with_bracket, brack=(left, middle, right), full_output=True
        )

    # The caller retains all three fresh grid samples. A bounded search
    # typically samples only the interior and can miss a better endpoint.
    return opt.fminbound(
        evaluate, left, right, xtol=_BRENT_TOLERANCE, full_output=True
    )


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
        if nGrid < 1:
            raise ValueError("nGrid must be positive")
        if not 0 <= maxval - minval <= np.finfo(float).max:
            raise ValueError("optimization bounds must form a finite, ordered interval")
        if minval == maxval:
            evalgrid = np.asarray([minval], dtype=float)
        else:
            evalgrid = np.linspace(minval, maxval, nGrid + 1)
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
