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

    def test_generated_grid_respects_upper_bound(self):
        from fastlmm.util.mingrid import minimize1D

        def decreasing(x):
            self.assertGreaterEqual(x, 0.1)
            self.assertLessEqual(x, 0.5)
            return -x

        self.assertEqual(minimize1D(decreasing, minval=0.1, maxval=0.5), (0.5, -0.5))
        self.assertEqual(minimize1D(decreasing, minval=0.5, maxval=0.5), (0.5, -0.5))

    def test_invalid_bounds_are_rejected_before_evaluation(self):
        from fastlmm.util.mingrid import minimize1D

        def unexpected_evaluation(x):
            self.fail(f"evaluated invalid grid at {x}")

        for lower, upper in [(1.0, 0.0), (float("nan"), 1.0), (0.0, float("inf"))]:
            with self.subTest(lower=lower, upper=upper):
                with self.assertRaisesRegex(ValueError, "finite, ordered interval"):
                    minimize1D(unexpected_evaluation, minval=lower, maxval=upper)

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


def getTestSuite():
    """
    set up composite test suite
    """

    test_suite = unittest.TestSuite([])
    test_suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestDocStrings))
    test_suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestPlotP))
    test_suite.addTests(unittest.TestLoader().loadTestsFromTestCase(TestMinimize1D))

    return test_suite


if __name__ == "__main__":
    suites = getTestSuite()
    r = unittest.TextTestRunner(failfast=False)
    ret = r.run(suites)
    assert ret.wasSuccessful()
    print("done")
