import doctest
import sys

import unittest
import os.path


# We do it this way instead of using doctest.DocTestSuite because doctest.DocTestSuite requires modules to be pickled, which python doesn't allow.
# We need tests to be pickleable so that they can be run on a cluster.
class TestDocStrings(unittest.TestCase):

    def test_vertex_cut(self):
        import fastlmm.util.VertexCut

        old_dir = os.getcwd()
        os.chdir(os.path.dirname(os.path.realpath(__file__)))
        result = doctest.testmod(fastlmm.util.VertexCut)
        os.chdir(old_dir)
        assert result.failed == 0, "failed doc test: " + __file__

    def test_sample_util(self):
        import fastlmm.util.util

        old_dir = os.getcwd()
        os.chdir(os.path.dirname(os.path.realpath(__file__)))


        result = doctest.testmod(fastlmm.util.util)
        os.chdir(old_dir)
        assert result.failed == 0, "failed doc test: " + __file__

    def deprecated_test_compute_auto_pcs(self):

        old_dir = os.getcwd()
        os.chdir(os.path.dirname(os.path.realpath(__file__)))
        result = doctest.testmod(sys.modules["fastlmm.util.compute_auto_pcs"])
        os.chdir(old_dir)
        assert result.failed == 0, "failed doc test: " + __file__


class TestPlotP(unittest.TestCase):

    def test_qqplot_legend_handles(self):
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
        import numpy as np

        from fastlmm.util.stats import plotp

        figure, axes = plt.subplots()
        try:
            axes.plot([0.0, 1.0], [0.0, 1.0], ".")
            plt.sca(axes)
            plotp.addqqplotinfo(
                np.array([0.0, 1.0]),
                2,
                alphalevel=None,
                legendlist=["observed"],
            )

            legend = axes.get_legend()
            self.assertIsNotNone(legend)
            self.assertEqual(legend.legend_handles[0].get_markersize(), 10)
        finally:
            plt.close(figure)


class TestMinimize1D(unittest.TestCase):
    """minimize1D refines grid minima with SciPy's brent, which re-evaluates the bracket."""

    grid = [index / 10 for index in range(11)]

    def quadratic(self, x):
        return (x - 0.42) ** 2

    def flaky(self, on_reevaluation):
        # Like an inner optimization (findA2 calling findH2), the second evaluation
        # of the grid minimum at 0.4 comes out different from the first one.
        import numpy as np

        seen = set()

        def function(x):
            x = float(x)
            if x == 0.4 and x in seen:
                return on_reevaluation()
            seen.add(x)
            return self.quadratic(x)

        return function, np.array(self.grid)

    def test_rejected_bracket_falls_back_to_bounded_search(self):
        from fastlmm.util.mingrid import minimize1D

        function, grid = self.flaky(lambda: 1.0)  # no longer the lowest of the triplet
        x_min, f_min = minimize1D(function, evalgrid=grid)
        self.assertAlmostEqual(x_min, 0.42, places=6)
        self.assertAlmostEqual(f_min, 0.0, places=10)

    def test_other_errors_from_the_function_propagate(self):
        from fastlmm.util.mingrid import minimize1D

        def fail():
            raise ValueError("inner optimization failed")

        function, grid = self.flaky(fail)
        with self.assertRaisesRegex(ValueError, "inner optimization failed"):
            minimize1D(function, evalgrid=grid)

    def test_rejected_bracket_replaces_stale_grid_minimum(self):
        import numpy as np
        from fastlmm.util.mingrid import minimize1D

        seen = False

        def function(x):
            nonlocal seen
            if x == 0.4 and not seen:
                seen = True
                return 1 - 1e-9
            return 1 + 1e-6 * (x - 0.49) ** 2

        x_min, f_min, grid, values = minimize1D(
            function, evalgrid=np.array(self.grid), return_grid=True
        )

        self.assertAlmostEqual(x_min, 0.49, places=4)
        self.assertEqual(f_min, function(x_min))
        self.assertEqual(values[grid == 0.4].item(), function(0.4))

    def test_rejected_bracket_keeps_better_reevaluated_endpoint(self):
        import numpy as np
        from fastlmm.util.mingrid import minimize1D

        seen = False

        def function(x):
            nonlocal seen
            if x == 0.5:
                if seen:
                    return -1.0
                seen = True
            return self.quadratic(x)

        self.assertEqual(
            minimize1D(function, evalgrid=np.array(self.grid)), (0.5, -1.0)
        )

    def test_nested_bracket_error_propagates(self):
        from scipy.optimize import brent
        from fastlmm.util.mingrid import minimize1D

        with self.assertRaises(ValueError) as nested:
            brent(float, brack=(0.0, 0.5, 1.0))

        def fail():
            raise nested.exception

        function, grid = self.flaky(fail)
        with self.assertRaises(ValueError) as actual:
            minimize1D(function, evalgrid=grid)
        self.assertIs(actual.exception, nested.exception)

    def test_sorting_preserves_precomputed_grid_pairs(self):
        import numpy as np
        from fastlmm.util.mingrid import minimize1D

        grid = np.array([2, 0, 1])
        values = grid.copy()
        x_min, f_min, sorted_grid, sorted_values = minimize1D(
            float,
            evalgrid=grid,
            resultgrid=values,
            check_boundaries=False,
            return_grid=True,
        )
        self.assertEqual((x_min, f_min), (0, 0))
        np.testing.assert_array_equal(sorted_grid, [0, 1, 2])
        np.testing.assert_array_equal(sorted_values, [0, 1, 2])
        np.testing.assert_array_equal(grid, [2, 0, 1])
        np.testing.assert_array_equal(values, [2, 0, 1])

    def test_precomputed_grid_rejects_unpaired_values(self):
        import numpy as np
        from fastlmm.util.mingrid import minimize1D

        with self.assertRaisesRegex(ValueError, "resultgrid must match evalgrid"):
            minimize1D(float, evalgrid=np.array([0, 1]), resultgrid=np.array([0, 1, 2]))

    def test_precomputed_duplicate_coordinates_keep_distinct_values(self):
        import numpy as np
        from fastlmm.util.mingrid import minimize1D

        grid = np.array([0.0, 0.0, 1.0])
        values = np.array([-2.0, 0.0, 1.0])
        x_min, f_min, _, actual_values = minimize1D(
            float, evalgrid=grid, resultgrid=values, return_grid=True
        )
        self.assertEqual((x_min, f_min), (0.0, -2.0))
        np.testing.assert_array_equal(actual_values, values)

    def test_nan_grid_value_is_not_hidden_by_a_finite_minimum(self):
        import numpy as np
        from fastlmm.util.mingrid import minimize1D

        grid = np.array([0.0, 1.0, 2.0])
        values = np.array([2.0, np.nan, 3.0])
        x_min, f_min = minimize1D(float, evalgrid=grid, resultgrid=values)
        self.assertEqual(x_min, 1.0)
        self.assertTrue(np.isnan(f_min))

    def test_nan_coordinate_keeps_its_paired_value(self):
        import numpy as np
        from fastlmm.util.mingrid import minimize1D

        grid = np.array([0.0, np.nan, 2.0])
        values = np.array([2.0, 7.0, 3.0])
        x_min, f_min, sorted_grid, sorted_values = minimize1D(
            float, evalgrid=grid, resultgrid=values, check_boundaries=False, return_grid=True
        )
        self.assertEqual((x_min, f_min), (0.0, 2.0))
        np.testing.assert_array_equal(sorted_grid, [0.0, 2.0, np.nan])
        np.testing.assert_array_equal(sorted_values, [2.0, 3.0, 7.0])

    def test_valid_bracket_result_is_unchanged(self):
        import numpy as np
        import scipy.optimize as opt
        from fastlmm.util.mingrid import minimize1D

        expected = opt.brent(self.quadratic, brack=(0.3, 0.4, 0.5), full_output=True)
        x_min, f_min = minimize1D(self.quadratic, evalgrid=np.array(self.grid))
        self.assertEqual((x_min, f_min), (expected[0], expected[1]))

    def test_valid_float32_bracket_result_is_unchanged(self):
        import numpy as np
        from scipy.optimize import brent
        from fastlmm.util.mingrid import minimize1D

        def objective(x):
            return np.float32(1e-10 + (x - 0.201) ** 2)

        grid = np.array(self.grid)
        expected = brent(objective, brack=tuple(grid[1:4]), full_output=True)
        self.assertEqual(minimize1D(objective, evalgrid=grid), expected[:2])


class TestRandomEffects(unittest.TestCase):
    @staticmethod
    def reml_reference(beta, ste):
        """Independent float64 REML fit: the root of the score equation in tau."""
        import numpy as np
        from scipy.optimize import brentq
        from scipy.stats import chi2

        beta, ste = beta.astype(np.float64), ste.astype(np.float64)

        def score(tau):
            weights = 1 / (ste * ste + tau)
            residuals = beta - weights @ beta / weights.sum()
            return (
                weights.sum()
                - weights @ weights / weights.sum()
                - (weights * residuals) @ (weights * residuals)
            ) / 2

        # Compare only cases whose optimum is inside RandomEffects' search interval.
        upper = (beta * beta).mean()
        if not score(0) < 0 < score(upper):
            return None
        tau = brentq(score, 0, upper, xtol=1e-14, rtol=1e-14)
        weights = 1 / (ste * ste + tau)
        return tau, chi2.sf((weights @ beta) ** 2 / weights.sum(), 1)

    def assert_matches_reference(self, beta, ste, tau_rtol, p_rtol):
        import numpy as np
        from fastlmm.association.meta_analysis import RandomEffects

        reference = self.reml_reference(beta, ste)
        if reference is None:
            return None
        fit = RandomEffects(beta, ste)
        p_value = np.asarray(fit.meta_pvalue()).item()
        np.testing.assert_allclose(np.asarray(fit.tau).item(), reference[0], rtol=tau_rtol)
        np.testing.assert_allclose(p_value, reference[1], rtol=p_rtol)
        return p_value

    # With float32 effects and NumPy 1.x, the grid evaluations run in float32,
    # which limits how closely tau can match the float64 reference. FaST-LMM
    # 1.0.0 came within 0.06% (tau) and 0.8% (p) in the first test, and within
    # 0.42% and 1.6% in the second. Scalarizing the objective before SciPy saw
    # it gave 1.8% and 30% (tau 1940.71, p 6.35e-8) in the first test, and 3.4%
    # and 30% in the second. With NumPy 2, all of these agree within 0.014% and 0.14%.
    def test_float32_effects_near_genome_wide_threshold_match_reference(self):
        import numpy as np

        beta = np.array(
            [146.188232421875, 15.338584899902344, 45.2495231628418, 247.9730224609375],
            dtype=np.float32,
        )
        ste = np.array(
            [2052.779541015625, 223.16278076171875, 7746.630859375, 9.581254005432129],
            dtype=np.float32,
        )
        p_value = self.assert_matches_reference(beta, ste, tau_rtol=2e-3, p_rtol=2e-2)
        self.assertLess(p_value, 5e-8)

    def test_float32_effects_match_reference(self):
        import numpy as np

        rng = np.random.default_rng(7)
        compared = 0
        for case in range(300):
            count = int(rng.integers(2, 12))
            beta = rng.normal(rng.normal(0, 2), rng.uniform(0.05, 3), count).astype(np.float32)
            ste = rng.uniform(0.05, 2, count).astype(np.float32)
            with self.subTest(case=case):
                p_value = self.assert_matches_reference(beta, ste, tau_rtol=1e-2, p_rtol=5e-2)
                compared += p_value is not None
        self.assertGreater(compared, 150)

    def test_float32_effects_preserve_legacy_grid_precision(self):
        import numpy as np
        from unittest.mock import patch
        from fastlmm.association.meta_analysis import RandomEffects
        from fastlmm.util import mingrid

        minimize = mingrid.minimize1D

        def minimize_on_legacy_grid(f, *, evalgrid, nGrid, minval, maxval, **kwargs):
            self.assertIsNone(evalgrid)
            step = (maxval - minval) / nGrid
            grid = np.arange(minval, maxval + step, step)
            return minimize(f, evalgrid=grid, **kwargs)

        cases = (
            ([5.581306, 5.4342356, 3.8143342], [0.18067701, 1.9416673, 1.4437754], 1.0),
            ([1, 2, 3], [0.1, 0.1, 0.1], 1e-20),
        )
        for effects, errors, scale in cases:
            with self.subTest(scale=scale):
                beta = np.array(effects, dtype=np.float32) * scale
                standard_errors = np.array(errors, dtype=np.float32) * scale
                with patch.object(mingrid, "minimize1D", minimize_on_legacy_grid):
                    expected = RandomEffects(beta, standard_errors)
                actual = RandomEffects(beta, standard_errors)
                np.testing.assert_allclose(actual.tau, expected.tau, rtol=1e-10, atol=0)

                expected_p = np.asarray(expected.meta_pvalue())
                actual_p = np.asarray(actual.meta_pvalue())
                # NumPy 1.x can overflow the subnormal case even on the legacy
                # grid. Check that the missingness and zeros match explicitly.
                np.testing.assert_array_equal(np.isnan(actual_p), np.isnan(expected_p))
                np.testing.assert_array_equal(actual_p == 0, expected_p == 0)
                positive = np.isfinite(expected_p) & (expected_p > 0)
                np.testing.assert_array_equal(np.isfinite(actual_p) & (actual_p > 0), positive)
                np.testing.assert_allclose(
                    np.log10(actual_p[positive]), np.log10(expected_p[positive]), rtol=0, atol=1e-10
                )


def getTestSuite():
    """
    set up composite test suite
    """

    test_suite = unittest.TestSuite([])
    test_suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestDocStrings))
    test_suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestPlotP))
    test_suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestMinimize1D))
    test_suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestRandomEffects))

    return test_suite


if __name__ == "__main__":
    suites = getTestSuite()
    r = unittest.TextTestRunner(failfast=False)
    ret = r.run(suites)
    assert ret.wasSuccessful()
    print("done")
