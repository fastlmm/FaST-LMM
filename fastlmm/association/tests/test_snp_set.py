import numpy as np
import logging
import unittest
import os.path
import sys
import doctest
import pickle
from types import SimpleNamespace
from unittest.mock import patch

from fastlmm.association import snp_set
from fastlmm.association.FastLmmSet import FastLmmSet
# from pysnptools.util.mapreduce1.runner import Local
import fastlmm.util.util as ut

tolerance = 1e-4


class TestSnpSet(unittest.TestCase):

    #!!created a Expect Durbin, too

    @classmethod
    def setUpClass(self):

        from pysnptools.util import create_directory_if_necessary

        create_directory_if_necessary(self.tempout_dir, isfile=False)
        self.currentFolder = os.path.dirname(os.path.realpath(__file__))

    tempout_dir = "tempout/snp_set"

    def file_name(self, testcase_name):
        temp_fn = os.path.join(self.tempout_dir, testcase_name)
        if os.path.exists(temp_fn):
            os.remove(temp_fn)
        return temp_fn

    def test_one(self):
        logging.info("TestSnpSet test_one")

        fn = "lrt_one_kernel_fixed_mixed_effect_linear_qqfit.N300.txt"
        tmpOutfile = self.file_name(fn)
        referenceOutfile = self._referenceOutfile(fn)

        _result_dataframe = snp_set(
            test_snps=self.currentFolder
            + "/../../../tests/datasets/all_chr.maf0.001.N300",
            set_list=self.currentFolder + "/../../../tests/datasets/set_input.23.txt",
            pheno=self.currentFolder
            + "/../../../tests/datasets/phenSynthFrom22.23.N300.txt",
            output_file_name=tmpOutfile,
        )

        out, msg = ut.compare_files(tmpOutfile, referenceOutfile, tolerance)
        self.assertTrue(
            out,
            "msg='{0}', ref='{1}', tmp='{2}'".format(msg, referenceOutfile, tmpOutfile),
        )

    def test_two(self):
        logging.info("TestSnpSet test_two")

        fn = "lrt_up_two_kernel_mixed_effect_linear_qqfit.N300.fullrank.txt"
        tmpOutfile = self.file_name(fn)
        referenceOutfile = self._referenceOutfile(fn)

        _result_dataframe = snp_set(
            test_snps=self.currentFolder
            + "/../../../tests/datasets/all_chr.maf0.001.N300",
            set_list=self.currentFolder + "/../../../tests/datasets/set_input.23.txt",
            pheno=self.currentFolder
            + "/../../../tests/datasets/phenSynthFrom22.23.N300.txt",
            G0=self.currentFolder
            + "/../../../tests/datasets/all_chr.maf0.001.chr22.23.N300.bed",
            output_file_name=tmpOutfile,
            test="lrt",
        )

        out, msg = ut.compare_files(tmpOutfile, referenceOutfile, tolerance)
        self.assertTrue(
            out, msg
        )  # msg='Files %s and %s are different.' % (tmpOutfile, referenceOutfile))

    def test_lrt_preserves_legacy_qq_grid(self):
        from fastlmm.association.tests.Cv import Cv
        from fastlmm.util import mingrid
        from fastlmm.util.stats import chi2mixture

        def minimize_on_legacy_grid(f, nGrid, minval, maxval):
            step = (maxval - minval) / nGrid
            grid = np.arange(minval, maxval + step, step)
            return mingrid.minimize1D(f, evalgrid=grid)

        datasets = os.path.join(self.currentFolder, "../../../tests/datasets")
        settings = dict(
            test_snps=os.path.join(datasets, "all_chr.maf0.001.N300"),
            set_list=os.path.join(datasets, "set_input.23.txt"),
            pheno=os.path.join(datasets, "phenSynthFrom22.23.N300.txt"),
            seed=42,
        )
        # This one-set fit can use a single null quantile for two parameters.
        # Compare the same observed and permuted statistics using the
        # original coordinates, since last-bit rounding can affect the fit.
        reference_optimizer = SimpleNamespace(minimize1D=minimize_on_legacy_grid)
        for background in (None, os.path.join(datasets, "all_chr.maf0.001.chr22.23.N300.bed")):
            with self.subTest(background=background):
                with patch.object(Cv, "lrtpvals_qqfit", wraps=Cv.lrtpvals_qqfit) as qq_fit:
                    actual = snp_set(
                        **settings, G0=background, output_file_name=self.file_name("qq_actual.txt")
                    )
                qq_fit.assert_called_once()
                with patch.object(chi2mixture, "mingrid", reference_optimizer):
                    expected_p, *_ = Cv.lrtpvals_qqfit(*qq_fit.call_args.args, **qq_fit.call_args.kwargs)

                self.assertEqual(actual.SetId.tolist(), ["set23"])
                actual_p = actual["P-value"].to_numpy()
                np.testing.assert_array_equal(np.isnan(actual_p), np.isnan(expected_p))
                np.testing.assert_array_equal(actual_p == 0, expected_p == 0)
                positive = np.isfinite(expected_p) & (expected_p > 0)
                np.testing.assert_array_equal(np.isfinite(actual_p) & (actual_p > 0), positive)
                np.testing.assert_allclose(
                    np.log10(actual_p[positive]), np.log10(expected_p[positive]),
                    rtol=0, atol=1e-8,
                )

    def test_three(self):
        logging.info("TestSnpSet test_three")

        fn = "sc_davies_one_kernel_linear_qqfit.N300.txt"
        tmpOutfile = self.file_name(fn)
        referenceOutfile = self._referenceOutfile(fn)

        _result_dataframe = snp_set(
            test_snps=self.currentFolder
            + "/../../../tests/datasets/all_chr.maf0.001.N300",
            set_list=self.currentFolder
            + "/../../../tests/datasets/set_input.small.txt",
            pheno=self.currentFolder
            + "/../../../tests/datasets/phenSynthFrom22.23.N300.txt",
            test="sc_davies",
            output_file_name=tmpOutfile,
        )

        out, msg = ut.compare_files(tmpOutfile, referenceOutfile, tolerance)
        self.assertTrue(
            out,
            "msg='{0}', ref='{1}', tmp='{2}'".format(msg, referenceOutfile, tmpOutfile),
        )

    def test_four(self):
        logging.info("TestSnpSet test_four")

        fn = "sc_davies_two_kernel_linear_qqfit.N300.noautoselect.txt"
        tmpOutfile = self.file_name(fn)
        referenceOutfile = self._referenceOutfile(fn)

        _result_dataframe = snp_set(
            test_snps=self.currentFolder
            + "/../../../tests/datasets/all_chr.maf0.001.N300",
            set_list=self.currentFolder
            + "/../../../tests/datasets/set_input.small.txt",
            pheno=self.currentFolder
            + "/../../../tests/datasets/phenSynthFrom22.23.N300.randcidorder.txt",
            G0=self.currentFolder
            + "/../../../tests/datasets/all_chr.maf0.001.chr22.23.N300.bed",
            test="sc_davies",
            output_file_name=tmpOutfile,
        )

        out, msg = ut.compare_files(tmpOutfile, referenceOutfile, tolerance)
        self.assertTrue(
            out,
            "msg='{0}', ref='{1}', tmp='{2}'".format(msg, referenceOutfile, tmpOutfile),
        )

    def test_notebook(self):
        # define file names
        test_snps_fn = self.currentFolder + "/../../../tests/datasets/synth/chr1"
        pheno_fn = (
            self.currentFolder + "/../../../tests/datasets/synth/pheno_10_causals.txt"
        )
        cov_fn = self.currentFolder + "/../../../tests/datasets/synth/cov.txt"
        set_list_fn = (
            self.currentFolder + "/../../../tests/datasets/synth/chr1.sets.txt"
        )
        G0_fn = None

        # run SNP-set analysis
        results_df = snp_set(
            test_snps=test_snps_fn,
            G0=G0_fn,
            set_list=set_list_fn,
            pheno=pheno_fn,
            covar=cov_fn,
            test="lrt",
        )
        top = results_df.iloc[0]
        logging.debug(top)
        assert top["SetId"] == "set_65"
        assert np.abs(top["P-value"] - 0.002564) < 0.0001

    def test_doctest(self):
        old_dir = os.getcwd()
        os.chdir(os.path.dirname(os.path.realpath(__file__)) + "/..")
        result = doctest.testmod(sys.modules["fastlmm.association.snp_set"])
        os.chdir(old_dir)
        assert result.failed == 0, "failed doc test: " + __file__

    def _referenceOutfile(self, _infile):
        import platform

        os_string = platform.platform()
        outfile = os.path.splitext(_infile)[0]

        windows_fn = (
            self.currentFolder + "/../../../tests/expected-Windows/" + outfile + ".txt"
        )
        assert os.path.exists(windows_fn), "Can't find file '{0}'".format(windows_fn)
        debian_fn = (
            self.currentFolder + "/../../../tests/expected-debian/" + outfile + ".txt"
        )
        if not os.path.exists(
            debian_fn
        ):  # If reference file is not in debian folder, look in windows folder
            debian_fn = windows_fn

        if "debian" in os_string or "Linux" in os_string:
            if "Linux" in os_string:
                logging.warning(
                    "comparing to Debian output even though found: %s" % os_string
                )
            return debian_fn
        else:
            if "Windows" not in os_string:
                logging.warning(
                    "comparing to Windows output even though found: %s" % os_string
                )
            return windows_fn


class TestFastLmmSetAutoselect(unittest.TestCase):
    """FastLmmSet's autoselect ran the legacy C++ program, removed in FaST-LMM 1.1.

    Before 1.1, autoselect defaulted to True, so a call with filenull and no autoselect
    must not silently switch to using all filenull SNPs.
    """

    def _entries(self, **overrides):
        datasets = os.path.join(
            os.path.dirname(os.path.realpath(__file__)), "../../../tests/datasets"
        )
        entries = dict(
            test="sc_davies",
            outfile=os.path.join(TestSnpSet.tempout_dir, "autoselect.txt"),
            phenofile=os.path.join(datasets, "phenSynthFrom22.23.N300.txt"),
            alt_snpreader=os.path.join(datasets, "all_chr.maf0.001.N300"),
            altset_list=os.path.join(datasets, "set_input.small.txt"),
            covarfile=None,
            filenull=os.path.join(datasets, "all_chr.maf0.001.chr22.23.N300.bed"),
            mindist=0,
            idist=2,
            nperm=0,
            nullModel={"link": "linear", "effect": "mixed"},
            altModel={"link": "linear", "effect": "mixed"},
        )
        entries.update(overrides)
        return entries

    def test_filenull_requires_explicit_autoselect(self):
        with self.assertRaisesRegex(ValueError, "requires an explicit autoselect"):
            FastLmmSet(**self._entries())

    def test_filenull_rejects_none_autoselect(self):
        with self.assertRaisesRegex(ValueError, "requires an explicit autoselect"):
            FastLmmSet(**self._entries(autoselect=None))

    def test_filenull_rejects_autoselect_true(self):
        with self.assertRaisesRegex(ValueError, "was removed in FaST-LMM 1.1"):
            FastLmmSet(**self._entries(autoselect=True))

    def test_filenull_accepts_autoselect_false(self):
        fast_lmm_set = FastLmmSet(**self._entries(autoselect=False))
        self.assertIs(fast_lmm_set.autoselect, False)

    def test_autoselect_ignored_without_filenull(self):
        for autoselect in (True, False, None):
            with self.subTest(autoselect=autoselect):
                entries = self._entries(filenull=None)
                if autoselect is not None:
                    entries["autoselect"] = autoselect
                FastLmmSet(**entries)

    def test_restored_job_is_checked_before_reading_filenull(self):
        # Unpickling skips __init__, so a job saved by an older FaST-LMM (where
        # autoselect defaulted to True) reaches run_once without constructor checks.
        for state, message in (
            ({"autoselect": True}, "was removed in FaST-LMM 1.1"),
            ({"autoselect": None}, "requires an explicit autoselect"),
            ({}, "requires an explicit autoselect"),
        ):
            for initialized in (False, True):
                with self.subTest(state=state, initialized=initialized):
                    fast_lmm_set = FastLmmSet(**self._entries(autoselect=False))
                    del fast_lmm_set.__dict__["autoselect"]
                    fast_lmm_set.__dict__.update(state)
                    fast_lmm_set._ran_once = initialized
                    restored = pickle.loads(pickle.dumps(fast_lmm_set))
                    before = pickle.dumps(restored)
                    for _ in range(2):
                        with self.assertRaisesRegex(ValueError, message):
                            restored.run_once()
                        self.assertEqual(pickle.dumps(restored), before)


def getTestSuite():

    suite1 = unittest.TestLoader().loadTestsFromTestCase(TestSnpSet)
    suite2 = unittest.TestLoader().loadTestsFromTestCase(TestFastLmmSetAutoselect)
    return unittest.TestSuite([suite1, suite2])


if __name__ == "__main__":
    from fastlmm.association.tests.test_snp_set import TestSnpSet

    suites = unittest.TestSuite([getTestSuite()])

    if True:  # Standard test run
        r = unittest.TextTestRunner(failfast=False)
        ret = r.run(suites)
        assert ret.wasSuccessful()
    # else:  # Cluster test run
    #     from pysnptools.util.mapreduce1.distributabletest import DistributableTest

    #     runner = HPC(
    #         10,
    #         "RR1-N13-09-H44",
    #         r"\\msr-arrays\Scratch\msr-pool\Scratch_Storage4\Redmond",
    #         remote_python_parent=r"\\msr-arrays\Scratch\msr-pool\Scratch_Storage4\REDMOND\carlk\Source\carlk\july_7_14\tests\runs\2014-07-24_15_02_02_554725991686\pythonpath",
    #         update_remote_python_parent=True,
    #         priority="AboveNormal",
    #         mkl_num_threads=1,
    #     )
    #     runner = Local()
    #     # runner = LocalMultiProc(taskcount=20,mkl_num_threads=5)
    #     # runner = LocalInParts(1,2,mkl_num_threads=1) # For debugging the cluster runs
    #     # runner = Hadoop(100, mapmemory=8*1024, reducememory=8*1024, mkl_num_threads=1, queue="default")
    #     distributable_test = DistributableTest(suites, "temp_test")
    #     print(runner.run(distributable_test))

    logging.info("done with testing")
