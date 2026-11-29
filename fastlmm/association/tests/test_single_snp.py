# flake8: noqa: E501

import sys
import numpy as np
import logging
import unittest
import os.path
import doctest
import pandas as pd
import scipy.linalg
from numpy.random import RandomState
from pathlib import Path

from fastlmm.association import single_snp
from fastlmm.association import single_snp_linreg
import pysnptools.util.pheno as pstpheno
from fastlmm.feature_selection.test import TestFeatureSelection
from pysnptools.util.mapreduce1.runner import LocalMultiProc
from pysnptools.kernelreader import Identity as KernelIdentity
from pysnptools.standardizer import Unit
from pysnptools.snpreader import Bed, Pheno, SnpData
from pysnptools.kernelreader import SnpKernel
from unittest.mock import patch


class TestSingleSnp(unittest.TestCase):
    # !!! created a Expect Durbin, too

    @classmethod
    def setUpClass(self):
        from pysnptools.util import create_directory_if_necessary

        create_directory_if_necessary(self.tempout_dir, isfile=False)
        self.pythonpath = os.path.abspath(
            os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", "..")
        )
        self.bedbase = os.path.join(
            self.pythonpath, "tests/datasets/all_chr.maf0.001.N300"
        )
        self.phen_fn = os.path.join(
            self.pythonpath, "tests/datasets/phenSynthFrom22.23.N300.randcidorder.txt"
        )
        self.cov_fn = os.path.join(
            self.pythonpath, "tests/datasets/all_chr.maf0.001.covariates.N300.txt"
        )

    tempout_dir = "tempout/single_snp"

    def test_mixing_and_h2_use_the_same_fit_after_bracket_rejection(self):
        # Keep the production grid and mixing code, and perturb only the inner fit.
        from importlib import import_module

        association = import_module("fastlmm.association.single_snp")
        zero = np.zeros((1, 1))
        one = np.ones((1, 1))

        for use_design in (True, False):
            for better_endpoint in (True, False):
                with self.subTest(use_design=use_design, better_endpoint=better_endpoint):
                    seen = False

                    def inner_fit(*, G, K, **kwargs):
                        nonlocal seen
                        mixing = G[0, 1] ** 2 if G is not None else K[0, 0]
                        h2 = mixing
                        if better_endpoint:
                            nll = 1 + 1e-12 * (mixing - 0.42) ** 2
                            if abs(mixing - 0.5) < 1e-15:
                                if seen:
                                    nll = 1 - 1e-15
                                    h2 = 0.25
                                seen = True
                        else:
                            nll = 1 + 1e-8 * (mixing - 0.49) ** 2
                            if abs(mixing - 0.4) < 1e-15 and not seen:
                                seen = True
                                nll = 1 - 1e-9
                                h2 = 0.25
                        model = unittest.mock.Mock()
                        model.findH2.return_value = {"nLL": np.array([nll]), "h2": h2}
                        return model

                    with patch.object(association, "lmm_cov", side_effect=inner_fit):
                        if use_design:
                            mixing, h2 = association._find_mixing_from_Gs(
                                np.empty((1, 2)), one, zero, one, None, one, np
                            )
                        else:
                            mixing, h2 = association._find_mixing_from_Ks(
                                np.empty((1, 1)), one, zero, one, None, one, np
                            )

                    if better_endpoint:
                        self.assertEqual((mixing, h2), (0.5, 0.25))
                    else:
                        self.assertAlmostEqual(mixing, 0.49, places=3)
                        self.assertAlmostEqual(mixing, h2)

    def test_match_cpp(self):
        """
        match
            FaSTLMM.207\\Data\\DemoData>..\\.cd.\bin\\windows\\cpp_mkl\fastlmmc -bfile snps -extract topsnps.txt -bfileSim snps -extractSim ASout.snps.txt -pheno pheno.txt -covar covariate.txt -out topsnps.singlesnp.txt -logDelta 0 -verbose 100

        """
        logging.info("TestSingleSnp test_match_cpp")
        snps = Bed(
            os.path.join(self.pythonpath, "tests/datasets/selecttest/snps.bed"),
            count_A1=False,
        )
        pheno = os.path.join(self.pythonpath, "tests/datasets/selecttest/pheno.txt")
        covar = os.path.join(self.pythonpath, "tests/datasets/selecttest/covariate.txt")
        sim_sid = [
            "snp26250_m0_.19m1_.19",
            "snp82500_m0_.28m1_.28",
            "snp63751_m0_.23m1_.23",
            "snp48753_m0_.4m1_.4",
            "snp45001_m0_.26m1_.26",
            "snp52500_m0_.05m1_.05",
            "snp75002_m0_.39m1_.39",
            "snp41253_m0_.07m1_.07",
            "snp11253_m0_.2m1_.2",
            "snp86250_m0_.33m1_.33",
            "snp3753_m0_.23m1_.23",
            "snp75003_m0_.32m1_.32",
            "snp30002_m0_.25m1_.25",
            "snp26252_m0_.19m1_.19",
            "snp67501_m0_.15m1_.15",
            "snp63750_m0_.28m1_.28",
            "snp30001_m0_.28m1_.28",
            "snp52502_m0_.35m1_.35",
            "snp33752_m0_.31m1_.31",
            "snp37503_m0_.37m1_.37",
            "snp15002_m0_.11m1_.11",
            "snp3751_m0_.34m1_.34",
            "snp7502_m0_.18m1_.18",
            "snp52503_m0_.3m1_.3",
            "snp30000_m0_.39m1_.39",
            "isnp4457_m0_.11m1_.11",
            "isnp23145_m0_.2m1_.2",
            "snp60001_m0_.39m1_.39",
            "snp33753_m0_.16m1_.16",
            "isnp60813_m0_.2m1_.2",
            "snp82502_m0_.34m1_.34",
            "snp11252_m0_.13m1_.13",
        ]
        sim_idx = snps.sid_to_index(sim_sid)
        test_sid = [
            "snp26250_m0_.19m1_.19",
            "snp63751_m0_.23m1_.23",
            "snp82500_m0_.28m1_.28",
            "snp48753_m0_.4m1_.4",
            "snp45001_m0_.26m1_.26",
            "snp52500_m0_.05m1_.05",
            "snp75002_m0_.39m1_.39",
            "snp41253_m0_.07m1_.07",
            "snp86250_m0_.33m1_.33",
            "snp15002_m0_.11m1_.11",
            "snp33752_m0_.31m1_.31",
            "snp26252_m0_.19m1_.19",
            "snp30001_m0_.28m1_.28",
            "snp11253_m0_.2m1_.2",
            "snp67501_m0_.15m1_.15",
            "snp3753_m0_.23m1_.23",
            "snp52502_m0_.35m1_.35",
            "snp30000_m0_.39m1_.39",
            "snp30002_m0_.25m1_.25",
        ]
        test_idx = snps.sid_to_index(test_sid)

        for G0, G1 in [
            (snps[:, sim_idx], KernelIdentity(snps.iid)),
            (KernelIdentity(snps.iid), snps[:, sim_idx]),
        ]:
            frame_h2 = single_snp(
                test_snps=snps[:, test_idx],
                pheno=pheno,
                G0=G0,
                G1=G1,
                covar=covar,
                h2=0.5,
                leave_out_one_chrom=False,
                count_A1=False,
            )
            frame_log_delta = single_snp(
                test_snps=snps[:, test_idx],
                pheno=pheno,
                G0=G0,
                G1=G1,
                covar=covar,
                log_delta=0,
                leave_out_one_chrom=False,
                count_A1=False,
            )
            for frame in [frame_h2, frame_log_delta]:
                referenceOutfile = TestFeatureSelection.reference_file(
                    "single_snp/topsnps.single.txt"
                )
                reference = pd.read_csv(
                    referenceOutfile, sep="\t"
                )  # We've manually remove all comments and blank lines from this file
                assert len(frame) == len(reference)
                for _, row in reference.iterrows():
                    sid = row.SNP
                    pvalue = frame[frame["SNP"] == sid].iloc[0].PValue
                    reldiff = abs(row.Pvalue - pvalue) / row.Pvalue
                    assert (
                        reldiff < 0.035
                    ), "'{0}' pvalue_list differ too much {3} -- {1} vs {2}".format(
                        sid, row.Pvalue, pvalue, reldiff
                    )

    def file_name(self, testcase_name):
        temp_fn = os.path.join(self.tempout_dir, testcase_name + ".txt")
        if os.path.exists(temp_fn):
            os.remove(temp_fn)
        return temp_fn

    def test_mixing(self):
        logging.info("TestSingleSnp test_mixing")
        test_snps = Bed(self.bedbase, count_A1=False)
        pheno = self.phen_fn
        covar = self.cov_fn

        output_file_name = self.file_name("mixing")
        frame = single_snp(
            test_snps=test_snps[:, :10],
            pheno=pheno,
            G0=test_snps[:, 10:100],
            leave_out_one_chrom=False,
            covar=covar,
            G1=test_snps[:, 100:200],
            mixing=None,
            output_file_name=output_file_name,
            count_A1=False,
        )

        self.compare_files(frame, "mixing")

    def test_mixingKs(self):
        logging.info("TestSingleSnp test_mixingKs")
        test_snps = Bed(self.bedbase, count_A1=False)
        pheno = self.phen_fn
        covar = self.cov_fn

        output_file_name = self.file_name("mixingKs")
        frame = single_snp(
            test_snps=test_snps[:, :10],
            pheno=pheno,
            K0=SnpKernel(test_snps[:, 10:100], Unit()),
            leave_out_one_chrom=False,
            covar=covar,
            K1=SnpKernel(test_snps[:, 100:200], Unit()),
            mixing=None,
            output_file_name=output_file_name,
            count_A1=False,
        )

        self.compare_files(frame, "mixing")

    def test_mixid(self):
        logging.info("TestSingleSnp test_mixid")
        test_snps = Bed(self.bedbase, count_A1=False)
        pheno = self.phen_fn
        covar = self.cov_fn

        output_file_name = self.file_name("mixid")
        frame = single_snp(
            test_snps=test_snps[:, :10],
            pheno=pheno,
            G0=test_snps[:, 10:100],
            leave_out_one_chrom=False,
            covar=covar,
            K1=KernelIdentity(test_snps.iid),
            mixing=0.25,
            output_file_name=output_file_name,
            count_A1=False,
        )

        self.compare_files(frame, "mixid")

    def test_one(self):
        logging.info("TestSingleSnp test_one")
        test_snps = Bed(self.bedbase, count_A1=False)
        pheno = self.phen_fn
        covar = self.cov_fn

        output_file = self.file_name("one")
        frame = single_snp(
            test_snps=test_snps[:, :10],
            pheno=pheno,
            mixing=0,
            leave_out_one_chrom=False,
            G0=test_snps,
            covar=covar,
            output_file_name=output_file,
            count_A1=False,
        )

        self.compare_files(frame, "one")

    def test_snp_fract_var_exp(self):
        from fastlmm.util import example_file  # Download and return local file name

        logging.info("TestSingleSnp test_snp_fract_var_exp")
        bed_fn = example_file("tests/datasets/synth/all.*", "*.bed")
        pheno_fn = example_file("tests/datasets/synth/pheno_10_causals.txt")
        cov_fn = example_file("tests/datasets/synth/cov.txt")

        output_file = self.file_name("snp_fract_var_exp")
        frame = single_snp(
            bed_fn,
            pheno_fn,
            covar=cov_fn,
            show_snp_fract_var_exp=True,
            output_file_name=output_file,
            count_A1=False,
        )

        self.compare_files(
            frame,
            "snp_fract_var_exp",
            columns=["PValue", "EffectSize", "SnpFractVarExpl"],
        )

    def test_zero_pheno(self):
        logging.info("TestSingleSnp test_zero_pheno")
        test_snps = Bed(self.bedbase, count_A1=False)
        pheno = Pheno(self.phen_fn)[:, 0:0]
        covar = self.cov_fn

        got_expected_fail = False
        try:
            single_snp(
                test_snps=test_snps[:, :10],
                pheno=pheno,
                mixing=0,
                leave_out_one_chrom=False,
                G0=test_snps,
                covar=covar,
                count_A1=False,
            )
        except Exception:
            got_expected_fail = True
        assert got_expected_fail, "Did not get expected fail"

    def test_missing_covar(self):
        logging.info("TestSingleSnp test_missing_covar")
        test_snps = Bed(self.bedbase, count_A1=False)
        pheno = self.phen_fn
        covar = Pheno(self.cov_fn).read()
        covar.val[0, 0] = np.nan

        got_expected_fail = False
        try:
            single_snp(
                test_snps=test_snps[:, :10],
                pheno=pheno,
                mixing=0,
                leave_out_one_chrom=False,
                G0=test_snps,
                covar=covar,
                count_A1=False,
            )
        except Exception:
            got_expected_fail = True
        assert got_expected_fail, "Did not get expected fail"

        covar_by_chrom = {chrom: covar for chrom in set(test_snps.pos[:, 0])}
        got_expected_fail = False
        try:
            single_snp(
                test_snps=test_snps[:, :10],
                pheno=pheno,
                mixing=0,
                leave_out_one_chrom=True,
                G0=test_snps,
                covar_by_chrom=covar_by_chrom,
                count_A1=False,
            )
        except Exception:
            got_expected_fail = True
        assert got_expected_fail, "Did not get expected fail"

    def test_thres(self):
        logging.info("TestSingleSnp test_thres")
        test_snps = Bed(self.bedbase, count_A1=False)
        pheno = self.phen_fn
        covar = self.cov_fn

        reffile = TestFeatureSelection.reference_file("single_snp/one.txt")
        reference = pd.read_csv(reffile, delimiter=r"\s", comment=None, engine="python")

        for random_seed in [0, 1]:
            for pvalue_threshold in [0.5, None, 1.0]:
                for random_threshold in [0.5, None, 1.0]:
                    frame = single_snp(
                        test_snps=test_snps[:, :10],
                        pheno=pheno,
                        mixing=0,
                        leave_out_one_chrom=False,
                        G0=test_snps,
                        covar=covar,
                        pvalue_threshold=pvalue_threshold,
                        random_threshold=random_threshold,
                        random_seed=random_seed,
                        count_A1=False,
                    )

                    assert len(frame) <= len(
                        reference
                    ), "# of pairs differs from file '{0}'".format(reffile)
                    if len(frame) < len(reference):
                        assert frame["PValueCount"].iloc[0] == len(
                            reference
                        ), "row_count doesn't match the reference # of rows"
                    if random_threshold is not None:
                        assert np.all(
                            frame["RandomThreshold"] == random_threshold
                        ), "Expect all rows to have 'RandomThreshold'"
                        assert np.all(
                            frame["RandomSeed"] == random_seed
                        ), "Expect all rows to have right 'RandomSeed'"
                        if pvalue_threshold is not None:
                            assert np.all(
                                (frame["RandomValue"] <= random_threshold)
                                + (frame["PValue"] <= pvalue_threshold)
                            ), "Expect all rows have random value or pvalue less than threshold"
                    if pvalue_threshold is not None:
                        assert np.all(
                            frame["PValueThreshold"] == pvalue_threshold
                        ), "Expect all rows to have 'PValueThreshold'"
                    for _, row in frame.iterrows():
                        sid = row.SNP
                        pvalue = reference[reference["SNP"] == sid].iloc[0].PValue
                        diff = abs(row.PValue - pvalue)
                        if diff > 1e-5 or np.isnan(diff):
                            raise Exception(
                                "pair {0} differs too much from file '{1}'".format(
                                    sid, reffile
                                )
                            )
                        assert abs(row.PValue - pvalue) < 1e-5, "wrong"

    def test_linreg(self):
        logging.info("TestSingleSnp test_linreg")
        test_snps = Bed(self.bedbase, count_A1=False)
        pheno = self.phen_fn
        covar = self.cov_fn

        output_file = self.file_name("linreg")

        frame1 = single_snp(
            test_snps=test_snps[:, :10],
            pheno=pheno,
            mixing=0,
            leave_out_one_chrom=False,
            G0=KernelIdentity(iid=test_snps.iid),
            covar=covar,
            output_file_name=output_file,
            count_A1=False,
        )

        frame1 = frame1[["sid_index", "SNP", "Chr", "GenDist", "ChrPos", "PValue"]]
        self.compare_files(frame1, "linreg")

        with patch.dict("os.environ", {"ARRAY_MODULE": "numpy"}) as _:
            frame2 = single_snp_linreg(
                test_snps=test_snps[:, :10],
                pheno=pheno,
                covar=covar,
                output_file_name=output_file,
            )
        self.compare_files(frame2, "linreg")

    def test_noK0(self):
        logging.info("TestSingleSnp test_noK0")
        test_snps = Bed(self.bedbase, count_A1=False)
        pheno = self.phen_fn
        covar = self.cov_fn

        output_file = self.file_name("noK0")
        frame = single_snp(
            test_snps=test_snps[:, :10],
            pheno=pheno,
            mixing=1,
            leave_out_one_chrom=False,
            G1=test_snps,
            covar=covar,
            output_file_name=output_file,
            count_A1=False,
        )

        self.compare_files(frame, "one")

    def test_gb_goal(self):
        logging.info("TestSingleSnp test_gb_goal")
        test_snps = Bed(self.bedbase, count_A1=False)
        pheno = self.phen_fn
        covar = self.cov_fn

        output_file = self.file_name("gb_goal")
        frame = single_snp(
            test_snps=test_snps[:, :10],
            pheno=pheno,
            mixing=0,
            leave_out_one_chrom=False,
            G0=test_snps,
            covar=covar,
            GB_goal=0,
            output_file_name=output_file,
            count_A1=False,
        )

        self.compare_files(frame, "one")

        output_file = self.file_name("gb_goal2")
        frame = single_snp(
            test_snps=test_snps[:, :10],
            pheno=pheno,
            mixing=0,
            leave_out_one_chrom=False,
            G0=test_snps,
            covar=covar,
            GB_goal=0.12,
            output_file_name=output_file,
            count_A1=False,
        )

        self.compare_files(frame, "one")

    def test_other(self):
        logging.info("TestSingleSnp test_other")
        test_snps = Bed(self.bedbase, count_A1=False)
        pheno = self.phen_fn
        covar = self.cov_fn

        output_file = self.file_name("other")
        frame = single_snp(
            test_snps=test_snps[:, :10],
            pheno=pheno,
            leave_out_one_chrom=False,
            K1=test_snps,
            covar=covar,
            output_file_name=output_file,
            count_A1=False,
        )

        self.compare_files(frame, "one")

    def test_none(self):
        logging.info("TestSingleSnp test_none")
        test_snps = Bed(self.bedbase, count_A1=False)
        pheno = self.phen_fn
        covar = self.cov_fn

        output_file = self.file_name("none")
        frame = single_snp(
            test_snps=test_snps[:, :10],
            pheno=pheno,
            mixing=0,
            leave_out_one_chrom=False,
            K0=KernelIdentity(test_snps.iid),
            covar=covar,
            output_file_name=output_file,
            count_A1=False,
        )

        self.compare_files(frame, "none")

    def test_interact(self):
        logging.info("TestSingleSnp test_interact")
        test_snps = Bed(self.bedbase, count_A1=False)
        pheno = self.phen_fn
        covar = self.cov_fn

        output_file = self.file_name("interact")
        frame = single_snp(
            test_snps=test_snps[:, :10],
            pheno=pheno,
            mixing=0,
            leave_out_one_chrom=False,
            G0=test_snps,
            covar=covar,
            interact_with_snp=1,
            output_file_name=output_file,
            count_A1=False,
        )

        self.compare_files(frame, "interact")

    def test_preload_files(self):
        logging.info("TestSingleSnp test_preload_files")
        test_snps = self.bedbase
        pheno = pstpheno.loadOnePhen(self.phen_fn, vectorize=True)
        covar = pstpheno.loadPhen(self.cov_fn)
        bed = Bed(test_snps, count_A1=False)

        output_file_name = self.file_name("preload_files")

        frame = single_snp(
            test_snps=bed[:, :10],
            pheno=pheno,
            G0=test_snps,
            mixing=0,
            leave_out_one_chrom=False,
            covar=covar,
            output_file_name=output_file_name,
            count_A1=False,
        )
        self.compare_files(frame, "one")

    def test_SNC(self):
        logging.info("TestSNC")
        test_snps = self.bedbase
        pheno = pstpheno.loadOnePhen(self.phen_fn, vectorize=True)
        covar = pstpheno.loadPhen(self.cov_fn)
        bed = Bed(test_snps, count_A1=False)
        snc = bed.read()
        snc.val[:, 2] = 0  # make SNP #2 have constant values (aka a SNC)

        output_file_name = self.file_name("snc")

        frame = single_snp(
            test_snps=snc[:, :10],
            pheno=pheno,
            G0=snc,
            mixing=0,
            leave_out_one_chrom=False,
            covar=covar,
            output_file_name=output_file_name,
            count_A1=False,
        )
        self.compare_files(frame, "snc")

    def test_G0_has_reader(self):
        logging.info("TestSingleSnp test_G0_has_reader")
        test_snps = Bed(self.bedbase, count_A1=False)
        pheno = self.phen_fn
        covar = self.cov_fn

        output_file_name = self.file_name("G0_has_reader")

        frame0 = single_snp(
            test_snps=test_snps[:, :10],
            pheno=pheno,
            G0=test_snps,
            leave_out_one_chrom=False,
            covar=covar,
            mixing=0,
            output_file_name=output_file_name,
            count_A1=False,
        )
        self.compare_files(frame0, "one")

        frame1 = single_snp(
            test_snps=test_snps[:, :10],
            pheno=pheno,
            G0=KernelIdentity(test_snps.iid),
            G1=test_snps,
            leave_out_one_chrom=False,
            covar=covar,
            mixing=1,
            output_file_name=output_file_name,
            count_A1=False,
        )
        self.compare_files(frame1, "one")

    def test_no_cov(self):
        logging.info("TestSingleSnp test_no_cov")
        test_snps = Bed(self.bedbase, count_A1=False)
        pheno = self.phen_fn

        output_file_name = self.file_name("no_cov")
        frame = single_snp(
            test_snps=test_snps[:, :10],
            pheno=pheno,
            G0=test_snps,
            mixing=0,
            leave_out_one_chrom=False,
            output_file_name=output_file_name,
            count_A1=False,
        )

        self.compare_files(frame, "no_cov")

    def test_no_cov_b(self):
        logging.info("TestSingleSnp test_no_cov_b")
        test_snps = Bed(self.bedbase, count_A1=False)
        pheno = self.phen_fn

        output_file_name = self.file_name("no_cov_b")
        covar = pstpheno.loadPhen(self.cov_fn)
        covar["vals"] = np.delete(covar["vals"], np.s_[:], 1)  # Remove all the columns
        covar["header"] = []

        frame = single_snp(
            test_snps=test_snps[:, :10],
            pheno=pheno,
            G0=test_snps,
            leave_out_one_chrom=False,
            covar=covar,
            mixing=0,
            output_file_name=output_file_name,
            count_A1=False,
        )

        self.compare_files(frame, "no_cov")

    def test_G1(self):
        logging.info("TestSingleSnp test_G1")
        test_snps = Bed(self.bedbase, count_A1=False)
        pheno = self.phen_fn
        covar = self.cov_fn

        output_file_name = self.file_name("G1")
        for force_full_rank, force_low_rank in [
            (False, True),
            (False, False),
            (True, False),
        ]:
            logging.info("{0},{1}".format(force_full_rank, force_low_rank))
            frame = single_snp(
                test_snps=test_snps[:, :10],
                pheno=pheno,
                G0=test_snps[:, 10:100],
                leave_out_one_chrom=False,
                covar=covar,
                G1=test_snps[:, 100:200],
                mixing=0.5,
                force_full_rank=force_full_rank,
                force_low_rank=force_low_rank,
                output_file_name=output_file_name,
                count_A1=False,
            )
            self.compare_files(frame, "G1")

    def test_file_cache(self):
        logging.info("TestSingleSnp test_file_cache")
        test_snps = Bed(self.bedbase, count_A1=False)
        pheno = self.phen_fn
        covar = self.cov_fn

        output_file_name = self.file_name("G1")
        cache_file = self.file_name("cache_file") + ".npz"
        if os.path.exists(cache_file):
            os.remove(cache_file)
        frame = single_snp(
            test_snps=test_snps[:, :10],
            pheno=pheno,
            G0=test_snps[:, 10:100],
            leave_out_one_chrom=False,
            covar=covar,
            G1=test_snps[:, 100:200],
            mixing=0.5,
            output_file_name=output_file_name,
            cache_file=cache_file,
            count_A1=False,
        )
        self.compare_files(frame, "G1")
        frame = single_snp(
            test_snps=test_snps[:, :10],
            pheno=pheno,
            G0=test_snps[:, 10:100],
            leave_out_one_chrom=False,
            covar=covar,
            G1=test_snps[:, 100:200],
            mixing=0.5,
            output_file_name=output_file_name,
            cache_file=cache_file,
            count_A1=False,
        )
        self.compare_files(frame, "G1")

    def test_G1_mixing(self):
        logging.info("TestSingleSnp test_G1_mixing")
        test_snps = Bed(self.bedbase, count_A1=False)
        pheno = self.phen_fn
        covar = self.cov_fn

        output_file_name = self.file_name("G1_mixing")
        frame = single_snp(
            test_snps=test_snps[:, :10],
            pheno=pheno,
            G0=test_snps,
            leave_out_one_chrom=False,
            covar=covar,
            G1=test_snps[:, 100:200],
            mixing=0,
            output_file_name=output_file_name,
            count_A1=False,
        )

        self.compare_files(frame, "one")

    def test_unknown_sid(self):
        logging.info("TestSingleSnp test_unknown_sid")

        test_snps = Bed(self.bedbase, count_A1=False)
        pheno = self.phen_fn
        covar = self.cov_fn

        try:
            single_snp(
                test_snps=test_snps,
                G0=test_snps,
                pheno=pheno,
                leave_out_one_chrom=False,
                mixing=0,
                covar=covar,
                sid_list=["1_4", "bogus sid", "1_9"],
                count_A1=False,
            )
            failed = False
        except Exception:
            failed = True

        assert failed

    def test_cid_intersect(self):
        logging.info("TestSingleSnp test_cid_intersect")
        test_snps = Bed(self.bedbase, count_A1=False)
        pheno = pstpheno.loadOnePhen(self.phen_fn, vectorize=True)
        pheno["iid"] = np.vstack([pheno["iid"][::-1], [["Bogus", "Bogus"]]])
        pheno["vals"] = np.hstack([pheno["vals"][::-1], [-34343]])

        covar = self.cov_fn
        output_file_name = self.file_name("cid_intersect")
        frame = single_snp(
            test_snps=test_snps[:, :10],
            pheno=pheno,
            G0=test_snps,
            leave_out_one_chrom=False,
            covar=covar,
            mixing=0,
            output_file_name=output_file_name,
            count_A1=False,
        )

        self.compare_files(frame, "one")

    def compare_files(self, frame, ref_base, columns=["PValue"]):
        reffile = TestFeatureSelection.reference_file("single_snp/" + ref_base + ".txt")

        # sid_list,pvalue_list = frame['SNP'].values,frame['Pvalue'].values

        # sid_to_pvalue = {}
        # for index, sid in enumerate(sid_list):
        #    sid_to_pvalue[sid] = pvalue_list[index]

        reference = pd.read_csv(reffile, delimiter=r"\s", comment=None, engine="python")
        assert len(frame) == len(
            reference
        ), "# of pairs differs from file '{0}'".format(reffile)
        for _, row in reference.iterrows():
            sid = row.SNP
            for column in columns:
                value = frame[frame["SNP"] == sid].iloc[0][column]
                diff = abs(row[column] - value)
                if diff > 1e-5 or np.isnan(diff):
                    raise Exception(
                        f"pair {sid} differs too much on {column} from file '{reffile}'"
                    )
                assert abs(row[column] - value) < 1e-5, "wrong"

    def test_doctest(self):
        old_dir = os.getcwd()
        os.chdir(os.path.dirname(os.path.realpath(__file__)) + "/..")
        result = doctest.testmod(sys.modules["fastlmm.association.single_snp"])
        os.chdir(old_dir)
        assert result.failed == 0, "failed doc test: " + __file__

    def _dtype_frame(self, dtype, force_low_rank, xp="numpy", **kwargs):
        # Small single_snp run; kwargs override the defaults below.
        test_snps = Bed(self.bedbase, count_A1=False)
        options = dict(
            test_snps=test_snps[:, :50],
            pheno=self.phen_fn,
            covar=self.cov_fn,
            G0=test_snps[:, ::10] if force_low_rank else test_snps,
            mixing=0,
            leave_out_one_chrom=False,
            force_low_rank=force_low_rank,
            force_full_rank=not force_low_rank,
            count_A1=False,
        )
        options.update(kwargs)
        frame = single_snp(**options, xp=xp, dtype=dtype)
        index = ["Pheno", "SNP"] if "Pheno" in frame.columns else "SNP"
        return frame.set_index(index).sort_index()

    def _two_phenos(self):
        pheno = Pheno(self.phen_fn).read()
        rng = np.random.default_rng(0)
        second = -0.5 * pheno.val[:, 0] + rng.standard_normal(pheno.iid_count)
        return SnpData(iid=pheno.iid, sid=["pheno0", "pheno1"], val=np.c_[pheno.val, second])

    def _scaled_pheno(self, factor):
        pheno = Pheno(self.phen_fn).read()
        return SnpData(iid=pheno.iid, sid=pheno.sid, val=pheno.val * factor)

    @staticmethod
    def _decomposition_dtypes(run):
        # Record the dtype of every eigh/svd that lmm_cov runs (through np.linalg).
        dtypes = []
        real_eigh, real_svd = np.linalg.eigh, np.linalg.svd

        def eigh(a, *args, **kwargs):
            dtypes.append(a.dtype)
            return real_eigh(a, *args, **kwargs)

        def svd(a, *args, **kwargs):
            dtypes.append(a.dtype)
            return real_svd(a, *args, **kwargs)

        with patch.object(np.linalg, "eigh", eigh), patch.object(np.linalg, "svd", svd):
            frame = run()
        return frame, dtypes

    @staticmethod
    def _max_log10_pvalue_diff(frame_a, frame_b):
        assert list(frame_a.index) == list(frame_b.index)
        return np.max(np.abs(np.log10(frame_a.PValue) - np.log10(frame_b.PValue)))

    # Max |Δlog10 p| measured on this data (full rank / low rank), RTX 3060, cupy 14.2:
    #   numpy float32 vs float64: 5.7e-6 / 2.6e-6 (including float32 kernel formation)
    #   cupy vs numpy, float64:   2.5e-14 / 8.9e-10
    #   cupy vs numpy, float32:   4.8e-6 / 4.8e-6 (both kernels formed in float32)
    # The CPU precision comparison allows about 1.75x the larger measurement.
    # The GPU comparisons allow about 22x (float64) and 31x (float32).
    FLOAT32_VS_FLOAT64_LOG10P_TOL = 1e-5
    CUPY_VS_NUMPY_FLOAT64_LOG10P_TOL = 2e-8
    CUPY_VS_NUMPY_FLOAT32_LOG10P_TOL = 1.5e-4
    # Two kernels with mixing=None, float32 vs float64 (full rank / low rank): the mixing search
    # lands about 1e-4 apart (mixing 6e-5 / 9e-5), giving max |Δlog10 p| 8.0e-5 / 1.2e-4.
    # With mixing and h2 pinned, the difference is 9.6e-7 / 3.9e-7 (within the tolerance above).
    FLOAT32_VS_FLOAT64_MIXING_TOL = 2e-3
    FLOAT32_VS_FLOAT64_MIXING_SEARCH_LOG10P_TOL = 2.5e-3

    def test_dtype_float32_matches_float64(self):
        for force_low_rank in [False, True]:
            frame64 = self._dtype_frame("float64", force_low_rank)
            frame32 = self._dtype_frame("float32", force_low_rank)
            diff = self._max_log10_pvalue_diff(frame64, frame32)
            assert diff < self.FLOAT32_VS_FLOAT64_LOG10P_TOL, (force_low_rank, diff)
            assert abs(frame64.Nullh2.iloc[0] - frame32.Nullh2.iloc[0]) < 1e-4

    def test_numpy_builds_kernel_in_run_dtype(self):
        real = SnpKernel._read_with_standardizing
        observed = []

        def spy(kernel, *args, **kwargs):
            result = real(kernel, *args, **kwargs)
            data = result[0]
            values = data.val if hasattr(data, "val") else data.snpreader.val
            assert isinstance(values, np.ndarray)
            assert np.dtype(kwargs["dtype"]) == np.dtype("float32")
            assert values.dtype == np.dtype("float32")
            observed.append(values.shape)
            return result

        for force_low_rank in [False, True]:
            observed.clear()
            with patch.object(SnpKernel, "_read_with_standardizing", spy):
                self._dtype_frame("float32", force_low_rank)
            assert observed

    def test_numpy_float32_decomposition_stays_float32(self):
        real_eigh = scipy.linalg.eigh
        real_svd = scipy.linalg.svd
        observed = []

        def eigh(values, *args, **kwargs):
            routine = scipy.linalg.get_lapack_funcs(("syevd",), (values,))[0]
            assert routine.typecode == "s"
            assert kwargs["driver"] == "evd"
            result = real_eigh(values, *args, **kwargs)
            assert values.dtype == np.float32
            assert all(item.dtype == np.float32 for item in result)
            observed.append("eigh")
            return result

        def svd(values, *args, **kwargs):
            routine = scipy.linalg.get_lapack_funcs(("gesdd",), (values,))[0]
            assert routine.typecode == "s"
            assert kwargs["lapack_driver"] == "gesdd"
            result = real_svd(values, *args, **kwargs)
            assert values.dtype == np.float32
            assert all(item.dtype == np.float32 for item in result)
            observed.append("svd")
            return result

        for force_low_rank, expected in [(False, "eigh"), (True, "svd")]:
            observed.clear()
            with patch.object(scipy.linalg, "eigh", eigh), patch.object(
                scipy.linalg, "svd", svd
            ), patch.object(
                np.linalg,
                expected,
                side_effect=AssertionError("float32 decomposition used NumPy LAPACK"),
            ):
                self._dtype_frame("float32", force_low_rank)
            assert observed == [expected]

    def test_decomposition_rejects_unsupported_dtype(self):
        # NumPy's pinv rejects float16 before the decomposition, so bypass the
        # covariate regression to reach the decomposition's dtype dispatch.
        from fastlmm.inference.lmm_cov import LMM, Linreg

        rng = np.random.default_rng(0)
        G = rng.standard_normal((20, 5)).astype(np.float16)
        for forcefullrank in [True, False]:
            with patch.object(Linreg, "regress", lambda self, Y: Y):
                lmm = LMM(G=G, X=np.ones((20, 1)), forcefullrank=forcefullrank)
                with self.assertRaisesRegex(ValueError, "dtype float16"):
                    lmm.getSU()

    def test_dtype_float32_cache(self):
        # Low rank keeps UUY, which the cache must round-trip for float32, too.
        for force_low_rank in [False, True]:
            cache_file = self.file_name(f"dtype32_cache_{force_low_rank}") + ".npz"
            for p in Path(cache_file).parent.glob(Path(cache_file).name + "*"):
                p.unlink()
            first = self._dtype_frame("float32", force_low_rank, cache_file=cache_file)
            second = self._dtype_frame("float32", force_low_rank, cache_file=cache_file)
            pd.testing.assert_frame_equal(first, second)
            with self.assertRaises(ValueError):
                self._dtype_frame("float64", force_low_rank, cache_file=cache_file)

    def test_dtype_invalid(self):
        with self.assertRaises(ValueError):
            self._dtype_frame("float16", force_low_rank=True)

    def test_cupy_matches_numpy(self):
        # cupy is optional; this test needs it and a GPU.
        from pysnptools.util.gpu import has_gpu_support
        if not has_gpu_support():
            raise unittest.SkipTest("requires CuPy and a usable CUDA device")
        try:
            import cupy  # noqa: F401
        except ModuleNotFoundError:
            raise unittest.SkipTest("cupy is not installed")
        for dtype, tol in [
            ("float64", self.CUPY_VS_NUMPY_FLOAT64_LOG10P_TOL),
            ("float32", self.CUPY_VS_NUMPY_FLOAT32_LOG10P_TOL),
        ]:
            for force_low_rank in [False, True]:
                frame_np = self._dtype_frame(dtype, force_low_rank, xp="numpy")
                frame_cp = self._dtype_frame(dtype, force_low_rank, xp="cupy")
                diff = self._max_log10_pvalue_diff(frame_np, frame_cp)
                assert diff < tol, (dtype, force_low_rank, diff)


    def test_dtype_float32_large_phenotype(self):
        # Squaring residuals of a 1e20-scale phenotype overflows float32, so the
        # statistics after rotation must be computed in float64.
        for force_low_rank in [False, True]:
            frame64 = self._dtype_frame("float64", force_low_rank)
            frame32 = self._dtype_frame("float32", force_low_rank, pheno=self._scaled_pheno(1e20))
            diff = self._max_log10_pvalue_diff(frame64, frame32)
            assert diff < self.FLOAT32_VS_FLOAT64_LOG10P_TOL, (force_low_rank, diff)
            # Two essentially zero effects (6.23e-6 and 2.35e-8) differed by at
            # most 9.78e-10 after float32 kernel formation, or 1.57e-4 relative.
            np.testing.assert_allclose(
                frame32.EffectSize, frame64.EffectSize, rtol=1e-4, atol=1e-9
            )

    def test_dtype_float32_out_of_range_input(self):
        # Values that float32 cannot hold (or that could overflow a length-N sum)
        # must raise rather than silently become inf or zero.
        covar = Pheno(self.cov_fn).read()
        tiny_covar = SnpData(iid=covar.iid, sid=covar.sid, val=covar.val * 1e-40)
        for kwargs in [dict(pheno=self._scaled_pheno(1e36)), dict(covar=tiny_covar)]:
            with self.assertRaises(ValueError):
                self._dtype_frame("float32", force_low_rank=True, **kwargs)
        # float64 accepts the same inputs.
        self._dtype_frame("float64", force_low_rank=True, covar=tiny_covar)

    def test_dtype_float32_preserves_near_collinear_phenotype(self):
        from tempfile import TemporaryDirectory

        rng = np.random.default_rng(12)
        iid = [["family", str(index)] for index in range(40)]
        covariate = rng.normal(size=(40, 1))
        signal = rng.normal(size=(40, 1))
        phenotype = covariate + 4e-5 * signal + 1e-5 * rng.normal(size=(40, 1))
        covar = SnpData(iid=iid, sid=["covariate"], val=covariate, xp=np)
        pheno = SnpData(iid=iid, sid=["phenotype"], val=phenotype, xp=np)
        snps = SnpData(iid=iid, sid=["signal", "other"],
                       val=np.hstack([signal, rng.normal(size=(40, 1))]), xp=np)
        options = dict(covar=covar, xp=np, leave_out_one_chrom=False, h2=0.3)
        with TemporaryDirectory() as directory:
            legacy_float64 = Path(directory) / "float64.npz"
            reference_options = dict(options, cache_file=str(legacy_float64))
            expected = single_snp(snps, pheno, dtype="float64", **reference_options).set_index("SNP")
            with np.load(legacy_float64) as saved:
                old_cache = dict(saved)
            np.savez(legacy_float64, **{**old_cache, "version": 3})
            cached = single_snp(snps, pheno, dtype="float64", **reference_options).set_index("SNP")
            pd.testing.assert_frame_equal(expected, cached)

            cache = Path(directory) / "near-collinear.npz"
            options["cache_file"] = str(cache)
            actual = single_snp(snps, pheno, dtype="float32", **options).set_index("SNP")
            cached = single_snp(snps, pheno, dtype="float32", **options).set_index("SNP")
            pd.testing.assert_frame_equal(actual, cached)
            with np.load(cache) as saved:
                old_cache = dict(saved)
            np.savez(cache, **{**old_cache, "version": 3})
            with self.assertRaisesRegex(ValueError, "predates the float32 residual fix"):
                single_snp(snps, pheno, dtype="float32", **options)
        assert actual.index.tolist() == expected.index.tolist()
        assert actual.loc["signal", "PValue"] < 1e-8
        # Input narrowing rounds the nearly collinear phenotype before the recheck.
        np.testing.assert_allclose(
            np.log10(actual.PValue), np.log10(expected.PValue), rtol=0, atol=0.01
        )

    def test_dtype_float32_snp_explained_by_covariates(self):
        # A test SNP that a covariate explains gets PValue 1 and SnpWeight 0 in float64.
        # float32 regression leaves roundoff residuals that must not be tested as signal.
        covar = Pheno(self.cov_fn).read()
        snps = Bed(self.bedbase, count_A1=False)[:, :1].read()
        sid = snps.sid[0]
        covar = SnpData(iid=covar.iid, sid=list(covar.sid) + ["dup"], val=np.c_[covar.val, snps.val[:, 0] * 3 + 1])
        for force_low_rank in [False, True]:
            for dtype in ["float64", "float32"]:
                row = self._dtype_frame(dtype, force_low_rank, covar=covar).loc[sid]
                assert row.PValue == 1.0 and row.SnpWeight == 0.0, (dtype, force_low_rank, row.PValue, row.SnpWeight)

    def test_rotate_dispatches_on_result_dtype(self):
        # rotate picks its explained-by-covariates cutoff from the regression result's dtype.
        from fastlmm.inference.lmm_cov import LMM

        rng = np.random.default_rng(0)
        n = 50
        X = np.c_[rng.standard_normal(n), np.ones(n)]
        G = rng.standard_normal((n, 10))
        lmm = LMM(X=X, Y=rng.standard_normal((n, 1)), G=G, K=None)
        genotypes = rng.integers(0, 3, (n, 4))
        genotypes[:, 1] = 1  # constant, so explained by the intercept: rotate zeroes it
        # Integer input regresses to float64, so it must match float64 input exactly.
        UA, UUA = lmm.rotate(genotypes)
        for actual, expected in zip((UA, UUA), lmm.rotate(genotypes.astype(np.float64))):
            np.testing.assert_array_equal(actual, expected)
        assert not UA[:, 1].any() and not UUA[:, 1].any()
        with self.assertRaisesRegex(TypeError, "float32 and float64"):
            lmm.rotate(genotypes.astype(np.complex128))

    def test_as_dtype_rejects_other_dtypes(self):
        from fastlmm.association.single_snp import _as_dtype

        with self.assertRaisesRegex(TypeError, "float32 or float64"):
            _as_dtype(np, np.ones((3, 1)), np.float16, "covar")

    def test_dtype_float32_two_kernels(self):
        # Two-kernel mixing uses the agreed CPU/float64 fallback, with a warning.
        test_snps = Bed(self.bedbase, count_A1=False)
        kernels = dict(G0=test_snps[:, ::20], G1=test_snps[:, 5::20], mixing=None)
        for force_low_rank in [False, True]:
            frame64 = self._dtype_frame("float64", force_low_rank, **kernels)
            with self.assertWarnsRegex(UserWarning, "single_snp.*numpy/float64"):
                frame32, dtypes = self._decomposition_dtypes(
                    lambda: self._dtype_frame("float32", force_low_rank, **kernels)
                )
            assert len(dtypes) > 1 and all(dtype == np.float64 for dtype in dtypes), dtypes
            np.testing.assert_array_equal(frame32.PValue, frame64.PValue)
            diff = self._max_log10_pvalue_diff(frame64, frame32)
            assert diff < self.FLOAT32_VS_FLOAT64_MIXING_SEARCH_LOG10P_TOL, (force_low_rank, diff)
            mixing64, mixing32 = frame64.Mixing.iloc[0], frame32.Mixing.iloc[0]
            assert abs(mixing64 - mixing32) < self.FLOAT32_VS_FLOAT64_MIXING_TOL

            # Pinned search parameters also use the same warned CPU/float64 path.
            pinned = dict(kernels, mixing=mixing64, h2=frame64.Nullh2.iloc[0])
            frame64 = self._dtype_frame("float64", force_low_rank, **pinned)
            with self.assertWarnsRegex(UserWarning, "single_snp.*numpy/float64"):
                frame32 = self._dtype_frame("float32", force_low_rank, **pinned)
            np.testing.assert_array_equal(frame32.PValue, frame64.PValue)
            diff = self._max_log10_pvalue_diff(frame64, frame32)
            assert diff < self.FLOAT32_VS_FLOAT64_LOG10P_TOL, (force_low_rank, diff)

    def test_dtype_cache_checks_every_array(self):
        for force_low_rank in [False, True]:
            # A base cache whose UY dtype disagrees with the run must be rejected.
            cache_file = self.file_name(f"dtype_check_base_{force_low_rank}") + ".npz"
            for p in Path(cache_file).parent.glob(Path(cache_file).name + "*"):
                p.unlink()
            self._dtype_frame("float32", force_low_rank, cache_file=cache_file)
            with np.load(cache_file) as data:
                arrays = dict(data)
            arrays["UY"] = arrays["UY"].astype(np.float64)
            np.savez(cache_file, **arrays)
            with self.assertRaises(ValueError):
                self._dtype_frame("float32", force_low_rank, cache_file=cache_file)

            # So must an extra-phenotype cache from a float64 run.
            cache64 = self.file_name(f"dtype_check_64_{force_low_rank}") + ".npz"
            cache32 = self.file_name(f"dtype_check_32_{force_low_rank}") + ".npz"
            for cache in [cache64, cache32]:
                for p in Path(cache).parent.glob(Path(cache).name + "*"):
                    p.unlink()
            pheno = self._two_phenos()
            self._dtype_frame("float64", force_low_rank, pheno=pheno, cache_file=cache64)
            self._dtype_frame("float32", force_low_rank, pheno=pheno, cache_file=cache32)
            Path(cache32 + ".extra.npz").write_bytes(Path(cache64 + ".extra.npz").read_bytes())
            with self.assertRaises(ValueError):
                self._dtype_frame("float32", force_low_rank, pheno=pheno, cache_file=cache32)

    def test_cupy_standardizes_cpu_bed_reads(self):
        # BED blocks are read on CPU, transferred, and standardized with CuPy;
        # preserve the established backend comparisons.
        try:
            import cupy  # noqa: F401
        except ModuleNotFoundError:
            raise unittest.SkipTest("cupy is not installed")
        from pysnptools.util.gpu import has_gpu_support
        from pysnptools.standardizer import Standardizer

        if not has_gpu_support():
            raise unittest.SkipTest("requires CuPy and a usable CUDA device")
        for dtype, tolerance in [("float64", self.CUPY_VS_NUMPY_FLOAT64_LOG10P_TOL),
                                 ("float32", self.CUPY_VS_NUMPY_FLOAT32_LOG10P_TOL)]:
            for force_low_rank in [False, True]:
                frame_np = self._dtype_frame(dtype, force_low_rank, xp="numpy")
                with patch.object(Standardizer, "_standardize_cupy", wraps=Standardizer._standardize_cupy) as standardizes:
                    frame_cp = self._dtype_frame(dtype, force_low_rank, xp="cupy")
                assert standardizes.call_count > 0
                diff = self._max_log10_pvalue_diff(frame_np, frame_cp)
                assert diff < tolerance, (dtype, force_low_rank, diff)
                if dtype == "float64":
                    # Retain the independent-fit P-value comparison above. Effect
                    # sizes here must compare the same model: tiny fitted-h2
                    # differences near a likelihood plateau can otherwise exceed
                    # this relative bound for near-zero effects (about 1e-14
                    # absolute). Pin both backends to the CPU fit without changing
                    # the effect-size tolerance.
                    fitted_h2 = frame_np.Nullh2.unique()
                    self.assertEqual(len(fitted_h2), 1)
                    frame_np_fixed = self._dtype_frame(dtype, force_low_rank, xp="numpy", h2=fitted_h2[0])
                    frame_cp_fixed = self._dtype_frame(dtype, force_low_rank, xp="cupy", h2=fitted_h2[0])
                    np.testing.assert_allclose(frame_cp_fixed.EffectSize, frame_np_fixed.EffectSize, rtol=1e-8)

    def test_cupy_builds_kernel_on_gpu(self):
        from pysnptools.util.gpu import has_gpu_support
        if not has_gpu_support():
            raise unittest.SkipTest("requires CuPy and a usable CUDA device")
        try:
            import cupy as cp
        except ModuleNotFoundError:
            raise unittest.SkipTest("cupy is not installed")

        real = SnpKernel._read_with_standardizing
        observed = []

        def spy(kernel, *args, **kwargs):
            result = real(kernel, *args, **kwargs)
            data = result[0]
            val = data.val if hasattr(data, "val") else data.snpreader.val
            assert isinstance(val, cp.ndarray)
            assert val.dtype == np.dtype(kwargs["dtype"])
            observed.append(val.shape)
            return result

        for dtype, tolerance in [("float64", self.CUPY_VS_NUMPY_FLOAT64_LOG10P_TOL),
                                 ("float32", self.CUPY_VS_NUMPY_FLOAT32_LOG10P_TOL)]:
            for force_low_rank in [False, True]:
                frame_np = self._dtype_frame(dtype, force_low_rank, xp="numpy")
                observed.clear()
                with patch.object(SnpKernel, "_read_with_standardizing", spy):
                    frame_cp = self._dtype_frame(dtype, force_low_rank, xp="cupy")
                assert observed
                diff = self._max_log10_pvalue_diff(frame_np, frame_cp)
                assert diff < tolerance, (dtype, force_low_rank, diff)
                assert abs(frame_np.Nullh2.iloc[0] - frame_cp.Nullh2.iloc[0]) < 1e-6

    def test_cupy_two_kernels_warns(self):
        # Two kernels run only on numpy; asking for cupy must warn rather than switch silently.
        try:
            import cupy  # noqa: F401
        except ModuleNotFoundError:
            raise unittest.SkipTest("cupy is not installed")
        import warnings

        test_snps = Bed(self.bedbase, count_A1=False)
        kernels = dict(G0=test_snps[:, ::20], G1=test_snps[:, 5::20], mixing=0.5)
        with self.assertWarnsRegex(UserWarning, "second kernel"):
            frame_cp = self._dtype_frame("float64", True, xp="cupy", **kernels)
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*second kernel.*")
            frame_np = self._dtype_frame("float64", True, xp="numpy", **kernels)
        pd.testing.assert_frame_equal(frame_np, frame_cp, check_exact=True)

    def test_cupy_options_match_numpy(self):
        # GPU runs of options beyond the basic case: multiple phenotypes, log_delta,
        # and a cache reused by a second run. (Two kernels always run on numpy.)
        from pysnptools.util.gpu import has_gpu_support
        if not has_gpu_support():
            raise unittest.SkipTest("requires CuPy and a usable CUDA device")
        try:
            import cupy as cp
        except ModuleNotFoundError:
            raise unittest.SkipTest("cupy is not installed")
        option_list = [
            ("two phenos", dict(pheno=self._two_phenos())),
            ("log_delta", dict(log_delta=1.0)),
        ]
        for dtype, tol in [
            ("float64", self.CUPY_VS_NUMPY_FLOAT64_LOG10P_TOL),
            ("float32", self.CUPY_VS_NUMPY_FLOAT32_LOG10P_TOL),
        ]:
            for force_low_rank in [False, True]:
                for name, kwargs in option_list:
                    frame_np = self._dtype_frame(dtype, force_low_rank, xp="numpy", **kwargs)
                    frame_cp = self._dtype_frame(dtype, force_low_rank, xp="cupy", **kwargs)
                    diff = self._max_log10_pvalue_diff(frame_np, frame_cp)
                    # With two phenotypes, h2 is fitted separately for the second, and the optimizer's
                    # stopping point moves with BLAS rounding (thread count): float64 full rank measured
                    # 1.9e-8 (32 threads) and 6.7e-8 (4 threads), so use the refit tolerance there.
                    case_tol = max(tol, self.REFIT_TOL) if name == "two phenos" else tol
                    assert diff < case_tol, (name, dtype, force_low_rank, diff)
                    assert (frame_np.Mixing == frame_cp.Mixing).all(), name
                    assert np.allclose(frame_np.Nullh2, frame_cp.Nullh2), name

                cache_file = self.file_name(f"cupy_cache_{dtype}_{force_low_rank}") + ".npz"
                for p in Path(cache_file).parent.glob(Path(cache_file).name + "*"):
                    p.unlink()
                pheno = self._two_phenos()
                first = self._dtype_frame(dtype, force_low_rank, xp="cupy", pheno=pheno, cache_file=cache_file)
                second = self._dtype_frame(dtype, force_low_rank, xp="cupy", pheno=pheno, cache_file=cache_file)
                # Not bit-identical at full rank: the first run rotates with a non-contiguous view
                # of U and the second with the contiguous cached U, so BLAS rounds differently
                # (measured 1.5e-7 in SnpWeight for float32; 2e-16 for float64, as on numpy).
                diff = self._max_log10_pvalue_diff(first, second)
                assert diff < tol, ("cache", dtype, force_low_rank, diff)
                assert (first.Nullh2 == second.Nullh2).all() and (first.Mixing == second.Mixing).all()

        # A rank-0 kernel (no kernel SNPs) keeps the array module and dtype.
        from fastlmm.inference.lmm_cov import LMM

        for dtype in [np.float64, np.float32]:
            lmm = LMM(X=cp.ones((5, 1), dtype=dtype), Y=cp.ones((5, 1), dtype=dtype), G=cp.zeros((5, 0), dtype=dtype), K=None, xp="cupy")
            S, U = lmm.getSU()
            assert isinstance(S, cp.ndarray) and isinstance(U, cp.ndarray)
            assert S.dtype == dtype and U.dtype == dtype


    def _h2_frame(self, force_low_rank, **kwargs):
        # Small single_snp run; kwargs override the defaults below.
        test_snps = Bed(self.bedbase, count_A1=False)
        options = dict(
            test_snps=test_snps[:, :30],
            pheno=self.phen_fn,
            covar=self.cov_fn,
            G0=test_snps[:, ::10] if force_low_rank else test_snps,
            leave_out_one_chrom=False,
            force_low_rank=force_low_rank,
            force_full_rank=not force_low_rank,
            count_A1=False,
        )
        options.update(kwargs)
        frame = single_snp(**options)
        index = ["Pheno", "SNP"] if "Pheno" in frame.columns else "SNP"
        return frame.set_index(index).sort_index()

    def _h2_two_phenos(self):
        pheno = Pheno(self.phen_fn).read()
        rng = np.random.default_rng(0)
        second = -0.5 * pheno.val[:, 0] + rng.standard_normal(pheno.iid_count)
        return SnpData(iid=pheno.iid, sid=["pheno0", "pheno1"], val=np.c_[pheno.val, second])

    def _fresh_cache(self, name):
        cache_file = self.file_name(name) + ".npz"
        for p in Path(cache_file).parent.glob(Path(cache_file).name + "*"):
            p.unlink()
        return cache_file

    # A run that reuses a cache is not bit-identical to one that does not: at full rank the
    # first run rotates with a non-contiguous view of U and a cached run with a contiguous
    # copy, so BLAS rounds differently (about 1e-15 relative). 1e-10 in log10 p allows that.
    CACHE_LOG10P_TOL = 1e-10
    # Fitting h2 from a cache vs fitting it fresh: the optimizer stops within its tolerance, and
    # BLAS rounding (which depends on the thread count) moves where. Measured, second of two
    # phenotypes at full rank: h2 3.6e-8 relative and log10 p 3.4e-8 apart with 4 threads,
    # 2.7e-12 with 32 threads. 1e-6 is about 30x the larger.
    REFIT_TOL = 1e-6

    def _assert_frames_close(self, frame_a, frame_b, tol=CACHE_LOG10P_TOL):
        assert list(frame_a.index) == list(frame_b.index)
        diff = np.max(np.abs(np.log10(frame_a.PValue) - np.log10(frame_b.PValue)))
        assert diff < tol, diff

    def test_cache_with_given_h2(self):
        # cache_file with a given h2 used to fail in save_cache (S and U were never computed).
        for pheno in [self.phen_fn, self._h2_two_phenos()]:
            for force_low_rank in [False, True]:
                reference = self._h2_frame(force_low_rank, pheno=pheno, h2=0.3)
                assert (reference.Nullh2 == 0.3).all()
                cache_file = self._fresh_cache(f"given_h2_{force_low_rank}")
                for _ in range(2):  # creates the cache, then reuses it
                    frame = self._h2_frame(force_low_rank, pheno=pheno, h2=0.3, cache_file=cache_file)
                    self._assert_frames_close(reference, frame)
                    assert (frame.Nullh2 == 0.3).all()

                # The cache stores no fitted h2, so a run without h2 fits it.
                fitted = self._h2_frame(force_low_rank, pheno=pheno)
                frame = self._h2_frame(force_low_rank, pheno=pheno, cache_file=cache_file)
                self._assert_frames_close(fitted, frame, tol=self.REFIT_TOL)
                np.testing.assert_allclose(frame.Nullh2, fitted.Nullh2, rtol=self.REFIT_TOL)

    def test_integer_h2_cache_uses_nan_sentinel(self):
        for pheno in [self.phen_fn, self._h2_two_phenos()]:
            cache_file = self._fresh_cache(
                "integer_h2_multi" if isinstance(pheno, SnpData) else "integer_h2"
            )
            self._h2_frame(True, pheno=pheno, h2=0, cache_file=cache_file)

            cache_paths_and_keys = [(cache_file, "h2_0")]
            if isinstance(pheno, SnpData):
                cache_paths_and_keys.append((f"{cache_file}.extra.npz", "h2"))
            for cache_path, key in cache_paths_and_keys:
                with np.load(cache_path) as data:
                    sentinel = data[key]
                    assert np.issubdtype(sentinel.dtype, np.floating)
                    assert np.isnan(sentinel).all()

            fitted = self._h2_frame(True, pheno=pheno, cache_file=cache_file)
            assert np.isfinite(fitted.Nullh2).all()
            assert ((0 <= fitted.Nullh2) & (fitted.Nullh2 <= 1)).all()

    def test_cache_given_h2_overrides_cached_fit(self):
        # A given h2 used to be silently replaced by the h2 fitted when the cache was made.
        for pheno in [self.phen_fn, self._h2_two_phenos()]:
            for force_low_rank in [False, True]:
                cache_file = self._fresh_cache(f"override_h2_{force_low_rank}")
                self._h2_frame(force_low_rank, pheno=pheno, cache_file=cache_file)
                reference = self._h2_frame(force_low_rank, pheno=pheno, h2=0.3)
                frame = self._h2_frame(force_low_rank, pheno=pheno, h2=0.3, cache_file=cache_file)
                self._assert_frames_close(reference, frame)
                assert (frame.Nullh2 == 0.3).all()

    def test_cache_mixing_mismatch(self):
        # The cached S and U depend on mixing, so a different given mixing must not reuse them.
        test_snps = Bed(self.bedbase, count_A1=False)
        kernels = dict(G0=test_snps[:, ::20], G1=test_snps[:, 5::20])
        cache_file = self._fresh_cache("mixing_mismatch")
        self._h2_frame(True, mixing=0.25, cache_file=cache_file, **kernels)
        self._h2_frame(True, mixing=0.25, cache_file=cache_file, **kernels)  # same mixing is fine
        self._h2_frame(True, cache_file=cache_file, **kernels)  # no given mixing uses the cache
        with self.assertRaises(ValueError):
            self._h2_frame(True, mixing=0.75, cache_file=cache_file, **kernels)


class TestSingleSnpLeaveOutOneChrom(unittest.TestCase):
    @classmethod
    def setUpClass(self):
        from pysnptools.util import create_directory_if_necessary

        create_directory_if_necessary(self.tempout_dir, isfile=False)
        self.pythonpath = os.path.abspath(
            os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", "..")
        )
        self.bedbase = os.path.join(
            self.pythonpath, "fastlmm/feature_selection/examples/toydata.5chrom.bed"
        )
        self.phen_fn = os.path.join(
            self.pythonpath, "fastlmm/feature_selection/examples/toydata.phe"
        )
        self.cov_fn = os.path.join(
            self.pythonpath, "fastlmm/feature_selection/examples/toydata.cov"
        )

    tempout_dir = "tempout/single_snp"

    def file_name(self, testcase_name):
        temp_fn = os.path.join(self.tempout_dir, testcase_name + ".txt")
        if os.path.exists(temp_fn):
            os.remove(temp_fn)
        return temp_fn

    def test_leave_one_out_with_prekernels(self):
        logging.info("TestSingleSnpLeaveOutOneChrom test_leave_one_out_with_prekernels")
        from pysnptools.kernelstandardizer import DiagKtoN

        test_snps = Bed(self.bedbase, count_A1=False)
        pheno = self.phen_fn
        covar = self.cov_fn

        chrom_to_kernel = {}
        with patch.dict("os.environ", {"ARRAY_MODULE": "numpy"}) as _:
            for chrom in np.unique(test_snps.pos[:, 0]):
                other_snps = test_snps[:, test_snps.pos[:, 0] != chrom]
                kernel = other_snps.read_kernel(
                    standardizer=Unit(), block_size=500
                )  # Create a kernel from the SNPs not used in testing
                chrom_to_kernel[chrom] = kernel.standardize(
                    DiagKtoN()
                )  # improves the kernel numerically by making its diagonal sum to iid_count

        output_file = self.file_name("one_looc_prekernel")
        frame = single_snp(
            test_snps,
            pheno,
            covar=covar,
            K0=chrom_to_kernel,
            output_file_name=output_file,
            count_A1=False,
        )

        self.compare_files(frame, "one_looc")

    def test_one_looc(self):
        logging.info("TestSingleSnpLeaveOutOneChrom test_one_looc")
        test_snps = Bed(self.bedbase, count_A1=False)
        pheno = self.phen_fn
        covar = self.cov_fn

        output_file = self.file_name("one_looc")
        frame = single_snp(
            test_snps,
            pheno,
            covar=covar,
            mixing=0,
            output_file_name=output_file,
            count_A1=False,
        )

        self.compare_files(frame, "one_looc")

    def test_runner(self):
        logging.info("TestRunner")
        test_snps = Bed(self.bedbase, count_A1=False)
        pheno = self.phen_fn
        covar = self.cov_fn

        runner = LocalMultiProc(6, just_one_process=True)
        for map_reduce_outer in [True, False]:
            frame = single_snp(
                test_snps,
                pheno,
                covar=covar,
                mixing=0,
                count_A1=False,
                runner=runner,
                map_reduce_outer=map_reduce_outer,
            )

            self.compare_files(frame, "one_looc")

    def test_multipheno(self):
        logging.info("TestSingleSnpLeaveOutOneChrom test_multipheno")
        test_snps = Bed(self.bedbase, count_A1=False)
        pheno = self.phen_fn
        covar = self.cov_fn

        pheno2 = Pheno(pheno).read()
        pheno2.val[0, 0] = 100
        pheno2.val[1, 0] = -100

        cache_file = None

        if True:
            pheno12 = SnpData(
                iid=pheno2.iid,
                sid=["pheno1", "pheno2"],
                val=np.c_[Pheno(pheno).read().val, pheno2.val],
            )
            output_file = self.file_name("multipheno12")
            frame = single_snp(
                test_snps[:, ::10],
                pheno12,
                force_full_rank=True,
                covar=covar,
                cache_file=cache_file,
                output_file_name=output_file,
            )
            frame1 = frame[frame["Pheno"] == "pheno1"]
            del frame1["Pheno"]
            frame1_ef = frame1.copy()
            self.compare_files(frame1, "two_looc")
            self.compare_files_effect_size(frame1_ef, "two_looc")

            frame2 = frame[frame["Pheno"] == "pheno2"]
            del frame2["Pheno"]
            frame2_ef = frame2.copy()
            self.compare_files(frame2, "multipheno2")
            self.compare_files_effect_size(frame2_ef, "multipheno2")

        if True:
            pheno11 = SnpData(
                iid=pheno2.iid,
                sid=["pheno1a", "pheno1b"],
                val=np.c_[Pheno(pheno).read().val, Pheno(pheno).read().val],
            )
            output_file = self.file_name("multipheno11")
            frame = single_snp(
                test_snps[:, ::10],
                pheno11,
                force_full_rank=True,
                covar=covar,
                output_file_name=output_file,
                count_A1=False,
            )

            frame1 = frame[frame["Pheno"] == "pheno1a"]
            del frame1["Pheno"]
            self.compare_files(frame1, "two_looc")

            frame2 = frame[frame["Pheno"] == "pheno1b"]
            del frame2["Pheno"]
            self.compare_files(frame2, "two_looc")

        if True:
            output_file = self.file_name("multipheno1")
            frame = single_snp(
                test_snps[:, ::10],
                pheno,
                force_full_rank=True,
                covar=covar,
                output_file_name=output_file,
                count_A1=False,
            )

            self.compare_files(frame, "two_looc")

        if True:
            output_file = self.file_name("multipheno2")
            frame = single_snp(
                test_snps[:, ::10],
                pheno2,
                force_full_rank=True,
                covar=covar,
                output_file_name=output_file,
                count_A1=False,
            )

            self.compare_files(frame, "multipheno2")

        if True:
            pheno22 = SnpData(
                iid=pheno2.iid,
                sid=["pheno2a", "pheno2b"],
                val=np.c_[pheno2.val, pheno2.val],
            )
            output_file = self.file_name("multipheno22")
            frame = single_snp(
                test_snps[:, ::10],
                pheno22,
                force_full_rank=True,
                covar=covar,
                output_file_name=output_file,
                count_A1=False,
            )
            frame1 = frame[frame["Pheno"] == "pheno2a"]
            del frame1["Pheno"]
            self.compare_files(frame1, "multipheno2")

            frame2 = frame[frame["Pheno"] == "pheno2b"]
            del frame2["Pheno"]
            self.compare_files(frame2, "multipheno2")

    def test_multipheno2(self):
        logging.info("test_multipheno")
        from fastlmm.util import example_file  # Download and return local file name

        bed = Bed(example_file("tests/datasets/synth/all.*", "*.bed"), count_A1=True)[
            :, ::10
        ]
        phen_fn = example_file("tests/datasets/synth/pheno_10_causals.txt")
        cov_fn = example_file("tests/datasets/synth/cov.txt")

        random_state = RandomState(29921)
        pheno_reference = Pheno(phen_fn).read()
        for pheno_count in [2, 5, 1]:
            val = random_state.normal(
                loc=pheno_count,
                scale=pheno_count,
                size=(pheno_reference.iid_count, pheno_count),
            )
            pheno_col = ["pheno{0}".format(i) for i in range(pheno_count)]
            pheno_multi = SnpData(iid=pheno_reference.iid, sid=pheno_col, val=val)

            reference = pd.concat(
                [
                    single_snp(
                        test_snps=bed, pheno=pheno_multi[:, pheno_index], covar=cov_fn
                    )
                    for pheno_index in range(pheno_count)
                ]
            )

            for force_full_rank, force_low_rank in [
                (True, False),
                (False, True),
                (False, False),
            ]:
                frame = single_snp(
                    test_snps=bed,
                    pheno=pheno_multi,
                    covar=cov_fn,
                    force_full_rank=force_full_rank,
                    force_low_rank=force_low_rank,
                )

                assert len(frame) == len(reference), "# of pairs differs"
                for sid in sorted(
                    set(reference.SNP)
                ):  # This ignores which pheno produces which pvalue
                    pvalue_frame = np.array(sorted(frame[frame["SNP"] == sid].PValue))
                    pvalue_reference = np.array(
                        sorted(reference[reference["SNP"] == sid].PValue)
                    )
                    assert (
                        abs(pvalue_frame - pvalue_reference) < 1e-5
                    ).all, "pair {0} differs too much from reference".format(sid)

    def create_phen3(self, phen):

        phen = phen.read()
        rng = np.random.RandomState(seed=0)
        val1 = phen.val.copy()
        rng.shuffle(val1)
        val2 = phen.val.copy()
        rng.shuffle(val2)
        phen3 = SnpData(
            iid=phen.iid,
            sid=["phen0", "phen1", "phen2"],
            val=np.c_[phen.val, val1, val2],
        )
        return phen3

    def test_multipheno3(self):
        from pysnptools.kernelreader import SnpKernel
        from fastlmm.util import example_file  # Download and return local file name
        from pysnptools.standardizer import Unit

        bed = Bed(example_file("tests/datasets/synth/all.*", "*.bed"), count_A1=True)[
            :, ::10
        ]
        phen3 = self.create_phen3(
            Pheno(example_file("tests/datasets/synth/pheno_10_causals.txt"))
        )

        combo_index = 0
        for covar, interact in [
            (None, None),
            (Pheno(example_file("tests/datasets/synth/cov.txt")), None),
            (Pheno(example_file("tests/datasets/synth/cov.txt")), 0),
        ]:
            for force_full_rank, force_low_rank in [
                (True, False),
                (False, True),
                (False, False),
            ]:
                for k0_as_snps in [True, False]:
                    logging.info(f"combo_index {combo_index}")
                    combo_index += 1
                    k0 = bed
                    if not k0_as_snps:
                        k0 = SnpKernel(k0, standardizer=Unit())

                    for leave_out_one_chrom in [False, True]:
                        logging.info(
                            [
                                covar,
                                interact,
                                force_full_rank,
                                force_low_rank,
                                k0_as_snps,
                                leave_out_one_chrom,
                            ]
                        )

                        result3 = single_snp(
                            test_snps=bed,
                            pheno=phen3,
                            covar=covar,
                            K0=k0,
                            interact_with_snp=interact,
                            force_full_rank=force_full_rank,
                            force_low_rank=force_low_rank,
                            leave_out_one_chrom=leave_out_one_chrom,
                        )

                        result_list = [
                            single_snp(
                                test_snps=bed,
                                pheno=phen3[:, i],
                                covar=covar,
                                K0=k0,
                                interact_with_snp=interact,
                                force_full_rank=force_full_rank,
                                force_low_rank=force_low_rank,
                                leave_out_one_chrom=leave_out_one_chrom,
                            )
                            for i in range(3)
                        ]

                        for i in range(3):
                            self.compare_df(
                                result3[result3["Pheno"] == phen3.sid[i]],
                                result_list[i],
                                "test_multipheno3",
                            )

    def test_multipheno_expected_exceptions(self):
        from fastlmm.util import example_file  # Download and return local file name

        bed = Bed(example_file("tests/datasets/synth/all.*", "*.bed"), count_A1=True)[
            :, ::10
        ]
        phen = Pheno(example_file("tests/datasets/synth/pheno_10_causals.txt"))
        phen3 = self.create_phen3(phen)

        got_expected_fail = False
        try:
            single_snp(
                test_snps=bed,
                pheno=phen3,
                covar=None,
                K0=bed,
                K1=bed,
                interact_with_snp=None,
                force_full_rank=False,
                force_low_rank=False,
            )
        except Exception as e:
            assert "2nd kernel" in str(e)
            got_expected_fail = True
        assert got_expected_fail, "Did not get expected fail"

        phen3.val[1, :] = np.nan  # Add a missing value to all phenos
        single_snp(
            test_snps=bed,
            pheno=phen3,
            covar=None,
            K0=bed,
            interact_with_snp=None,
            force_full_rank=False,
            force_low_rank=False,
        )
        phen3.val[0, 0] = np.nan  # Add a missing value to one pheno, but not the others
        got_expected_fail = False
        try:
            single_snp(
                test_snps=bed,
                pheno=phen3,
                covar=None,
                K0=bed,
                interact_with_snp=None,
                force_full_rank=False,
                force_low_rank=False,
            )
        except Exception as e:
            assert "multiple phenotypes" in str(e)
            got_expected_fail = True
        assert got_expected_fail, "Did not get expected fail"

    def test_cache(self):
        test_snpsx = Bed(self.bedbase, count_A1=False)
        phen1 = self.phen_fn
        phen3 = self.create_phen3(Pheno(self.phen_fn))
        covar = self.cov_fn

        for leave_out_one_chrom, ref_file1, ref_file3, test_snps in [
            (True, "one_looc", "one_looc3", test_snpsx),
            (False, "one", "one3", test_snpsx[:, :10]),
        ]:
            for force_full_rank, force_low_rank in [
                (False, True),
                (True, False),
                (False, False),
            ]:
                for pheno, ref_file in [(phen3, ref_file3), (phen1, ref_file1)]:
                    output_file = self.file_name(
                        f"cache{leave_out_one_chrom}{force_full_rank}{force_low_rank}"
                    )
                    cache_file = self.file_name(output_file + "cache")
                    for p in Path(cache_file).parent.glob(Path(cache_file).name + ".*"):
                        p.unlink()
                    frame = single_snp(
                        test_snps,
                        pheno,
                        cache_file=cache_file,
                        covar=covar,
                        mixing=0,
                        output_file_name=output_file,
                        count_A1=False,
                        leave_out_one_chrom=leave_out_one_chrom,
                        force_full_rank=force_full_rank,
                        force_low_rank=force_low_rank,
                    )

                    self.compare_files(frame, ref_file)
                    frame = single_snp(
                        test_snps,
                        pheno,
                        cache_file=cache_file,
                        covar=covar,
                        mixing=0,
                        output_file_name=output_file,
                        count_A1=False,
                        leave_out_one_chrom=leave_out_one_chrom,
                        force_full_rank=force_full_rank,
                        force_low_rank=force_low_rank,
                    )
                    self.compare_files(frame, ref_file)

    def test_two_looc(self):
        logging.info("TestSingleSnpLeaveOutOneChrom test_two_looc")
        test_snps = Bed(self.bedbase, count_A1=False)
        pheno = self.phen_fn
        covar = self.cov_fn

        output_file = self.file_name("two_looc")
        frame = single_snp(
            test_snps[:, ::10],
            pheno,
            covar=covar,
            output_file_name=output_file,
            count_A1=False,
        )

        self.compare_files(frame, "two_looc")

    def test_interact_looc(self):
        logging.info("TestSingleSnpLeaveOutOneChrom test_interact_looc")
        test_snps = Bed(self.bedbase, count_A1=False)
        pheno = self.phen_fn
        covar = self.cov_fn

        output_file = self.file_name("interact_looc")
        frame = single_snp(
            test_snps,
            pheno,
            covar=covar,
            mixing=0,
            interact_with_snp=0,
            output_file_name=output_file,
            count_A1=False,
        )

        self.compare_files(frame, "interact_looc")

    def test_covar_by_chrom(self):
        logging.info("TestSingleSnpLeaveOutOneChrom test_covar_by_chrom")
        test_snps = Bed(self.bedbase, count_A1=False)
        pheno = self.phen_fn
        covar = Pheno(self.cov_fn).read()
        covar = SnpData(iid=covar.iid, sid=["pheno-1"], val=covar.val)
        covar_by_chrom = {chrom: self.cov_fn for chrom in range(1, 6)}
        output_file = self.file_name("covar_by_chrom")
        frame = single_snp(
            test_snps,
            pheno,
            covar=covar,
            mixing=0,
            covar_by_chrom=covar_by_chrom,
            output_file_name=output_file,
            count_A1=False,
        )

        self.compare_files(frame, "covar_by_chrom")

    def test_covar_by_chrom_mixing(self):
        logging.info("TestSingleSnpLeaveOutOneChrom test_covar_by_chrom_mixing")
        test_snps = Bed(self.bedbase, count_A1=False)
        pheno = self.phen_fn
        covar = self.cov_fn
        covar = Pheno(self.cov_fn).read()
        covar = SnpData(iid=covar.iid, sid=["pheno-1"], val=covar.val)
        covar_by_chrom = {chrom: self.cov_fn for chrom in range(1, 6)}
        output_file = self.file_name("covar_by_chrom_mixing")
        frame = single_snp(
            test_snps,
            pheno,
            covar=covar,
            covar_by_chrom=covar_by_chrom,
            output_file_name=output_file,
            count_A1=False,
        )
        self.compare_files(frame, "covar_by_chrom_mixing")

    def compare_files(self, frame, ref_base):
        reffile = TestFeatureSelection.reference_file("single_snp/" + ref_base + ".txt")

        # sid_list,pvalue_list = frame['SNP'].values,frame['Pvalue'].values

        # sid_to_pvalue = {}
        # for index, sid in enumerate(sid_list):
        #    sid_to_pvalue[sid] = pvalue_list[index]

        reference = pd.read_csv(reffile, delimiter=r"\s", comment=None, engine="python")
        self.compare_df(frame, reference, reffile)

    def compare_df(self, frame, reference, name):
        assert len(frame) == len(
            reference
        ), "# of pairs differs from file '{0}'".format(name)
        if "Pheno" not in frame.columns or "Pheno" not in reference.columns:
            frame.set_index("SNP", inplace=True)
            reference.set_index("SNP", inplace=True)
        else:
            frame.set_index(["Pheno", "SNP"], inplace=True)
            reference.set_index(["Pheno", "SNP"], inplace=True)

        diff = frame.PValue - reference.PValue
        bad = diff[np.abs(diff) > 1e-5]
        if len(bad) > 0:
            raise Exception(
                "snps differ too much from file '{0}' at these snps {1}".format(
                    name, bad
                )
            )

    def compare_files_effect_size(self, frame, ref_base):
        reffile = TestFeatureSelection.reference_file("single_snp/" + ref_base + ".txt")
        reference = pd.read_csv(reffile, delimiter=r"\s", comment=None, engine="python")
        self.compare_df_effect_size(frame, reference, reffile)

    def compare_df_effect_size(self, frame, reference, name):
        assert len(frame) == len(
            reference
        ), "# of pairs differs from file '{0}'".format(name)
        if "Pheno" not in frame.columns or "Pheno" not in reference.columns:
            frame.set_index("SNP", inplace=True)
            reference.set_index("SNP", inplace=True)
        else:
            frame.set_index(["Pheno", "SNP"], inplace=True)
            reference.set_index(["Pheno", "SNP"], inplace=True)

        diff = frame.EffectSize - reference.EffectSize
        bad = diff[np.abs(diff) > 1e-5]
        if len(bad) > 0:
            raise Exception(
                "EffectSize of snps differ too much from file '{0}' at these snps {1}".format(
                    name, bad
                )
            )


def getTestSuite():
    suite1 = unittest.TestLoader().loadTestsFromTestCase(TestSingleSnp)
    suite2 = unittest.TestLoader().loadTestsFromTestCase(TestSingleSnpLeaveOutOneChrom)
    return unittest.TestSuite([suite1, suite2])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from pysnptools.util.mapreduce1.runner import LocalMultiProc

    # this import is needed for the runner
    from fastlmm.association.tests.test_single_snp import (
        TestSingleSnp,
        TestSingleSnpLeaveOutOneChrom,
    )

    suites = unittest.TestSuite([getTestSuite()])

    if True:  # Standard test run
        r = unittest.TextTestRunner(failfast=False)
        ret = r.run(suites)
        assert ret.wasSuccessful()
    else:  # Cluster test run
        logging.basicConfig(level=logging.INFO)

        from pysnptools.util.mapreduce1.distributabletest import DistributableTest

        # runner = Local()
        runner = LocalMultiProc(taskcount=2, mkl_num_threads=5, just_one_process=False)
        # runner = LocalInParts(0,2,mkl_num_threads=1) # For debugging the cluster runs
        distributable_test = DistributableTest(suites, "temp_test")
        print(runner.run(distributable_test))

    logging.info("done with testing")
