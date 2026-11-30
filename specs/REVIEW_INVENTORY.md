<!-- TODO0 consider deleting this inventory after Carl's review is complete. -->

# GPU alpha review inventory

This inventory supports Carl's review of the current GPU changes in PySnpTools
and FaST-LMM and the CPU-only migration in bed-reader. Each base is the
comparison point requested for the review; changed-line estimates count both
additions and deletions and are rounded to the nearest ten. The listed head
commit identifies the reviewed snapshot. Review later changes separately.

## bed-reader

Comparison: `origin/main` (`a462625e4c44a9c0b18703501559f219bd2cd63c`, 1.2.1) to
`implement/cpu-only` (`05f8f16005861895c5659d2b07cdeb63b743df82`, the 1.3.0
release candidate), approximately 1,890 changed lines across 27 files. Review
with `git diff origin/main implement/cpu-only`.

| Batch | Files and approximate size | Review focus |
| --- | --- | --- |
| CPU reader and public API (~800 lines) | `bed_reader/_dtype.py`, `bed_reader/_open_bed.py`, `src/bed_cloud.rs`, `src/lib.rs`, `src/python_module.rs` | Shared index resolution, axis handling, dtype defaults and rejection of unsupported dtypes, cloud-reader parity, chunked positional reads with a thread pool per read (fork safety), and the standardizer fixes (constant fractional SNPs, f64 sums for float32, parallel C-order standardization). |
| Regression tests (~650 lines) | `bed_reader/tests/test_array_dtype.py`, `bed_reader/tests/test_open_bed.py`, `bed_reader/tests/test_standardize.py`, `src/tests.rs`, `tests/tests_api.rs`, `tests/tests_api_cloud.rs` | Index edge cases, dtype policy, multi-chunk reads, standardizer accuracy, and CPU API behavior. |
| Documentation and release notes (~340 lines) | `CHANGELOG.md`, `README.md`, `doc/source/conf.py`, `doc/source/index.rst`, `src/supplemental_documents/options_etc.md`, `examples/no_cloud.rs`, `AGENTS.md`, `RELEASING.md`, `useful.md` | CPU-only release wording, intersphinx retry behavior, user-facing API accuracy, and the final-release checklist. |
| CI and packaging (~110 lines) | `.cargo/config.toml`, `.github/workflows/ci.yml`, `.github/workflows/release.yml`, `Cargo.lock`, `Cargo.toml`, `pyproject.toml`, `uv.lock` | Edition 2024 with MSRV 1.85, MSRV-aware resolution, removed GPU build/release paths, dependency features, and artifact workflows. |

An earlier version of this inventory described `b535ef3`. If that review is
already done, only the code changed since then needs reading (~940 lines under
`src`, `bed_reader`, `tests`, and `examples`; `git diff b535ef3 implement/cpu-only`):

| Change | Commits | Files |
| --- | --- | --- |
| Edition 2024 migration (#44) | `4b5fba2` | `Cargo.toml`, `src/*.rs`, `examples/no_cloud.rs`, Rust tests (mechanical) |
| Chunked positional reads and a thread pool per read (#45) | `d4a048d`, `ca5e025`, `f45152e`, `c7592df`, `7db1474`, `6bd890d`, `346c175` | `src/lib.rs`, `src/python_module.rs`, `src/tests.rs`, `tests/tests_api.rs`, `bed_reader/tests/test_open_bed.py` |
| Unsupported explicit dtypes raise `ValueError` on every path | `6080012`, `19427ab`, `6e86d51` | `bed_reader/_dtype.py`, `bed_reader/_open_bed.py`, `bed_reader/tests/test_array_dtype.py` |
| Constant fractional SNPs standardize to zero | `915b4c7` | `src/lib.rs`, `src/tests.rs`, `bed_reader/tests/test_standardize.py` |
| Faster C-order standardization; f64 sums for float32 | `4952d78`, `9b831b0` | `src/lib.rs`, `bed_reader/tests/test_standardize.py` |

## PySnpTools

Comparison: `v1.0.1` (`bd0a04244e4c0bdef0129f757375b84df4e6b062`) to
`cupy-sub-matrix` (`d839fe2a76fbd9d6cda6c8ee6194cc4867967b62`), approximately
3,940 changed lines across 53 files.

| Batch | Files and approximate size | Review focus |
| --- | --- | --- |
| Reader and public API (~1,150 lines) | `pysnptools/distreader/bgen.py`, `distdata.py`, `distreader.py`; `pysnptools/kernelreader/_subset.py`, `kerneldata.py`, `kernelreader.py`, `snpkernel.py`; `pysnptools/pstreader/pstdata.py`, `pstreader.py`; `pysnptools/snpreader/_subset.py`, `bed.py`, `dat.py`, `dense.py`, `ped.py`, `pheno.py`, `snpdata.py`, `snpreader.py`; `pysnptools/util/__init__.py`, `_array.py`, `gpu.py`; `pysnptools/util/mapreduce1/runner/_threads.py`, `localinparts.py`, `localmultiproc.py` | Backend selection and propagation, index/view behavior, BGEN compatibility, thread control, and public API boundaries. |
| Numerical and GPU paths (~330 lines) | `pysnptools/standardizer/_cupy.py`, `beta.py`, `betatrained.py`, `diag_K_to_N.py`, `standardizer.py`, `unit.py`, `unittrained.py`; `pysnptools/util/_gpu_warnings.py`, `_precision.py` | CuPy allocation and standardization, dtype defaults, precision warnings, and trained-statistic behavior. |
| Tests (~1,470 lines) | `pysnptools/kernelreader/test.py`, `pysnptools/test.py`, `pysnptools/test_array_dtype.py`, `test_gpu_allocator.py`, `test_gpu_api.py`, `test_gpu_precision_warning.py`, `test_gpu_standardize_general.py`, `test_gpu_support.py`, `pysnptools/util/mapreduce1/test_threads.py`, `pysnptools/util/test.py` | CPU/GPU parity, ownership, dtype and layout, optional dependency errors, runner limits, and regression coverage. |
| User documentation and notebook (~850 lines) | `CHANGELOG.md`, `README.md`, `doc/ipynb/gpu_workflow.ipynb`, `doc/source/gpu-api-preview.rst`, `doc/source/gpu.rst`, `doc/source/index.rst`, `specs/GPU_DOCUMENTATION_AUDIT.md` | CPU-read/CuPy-transfer workflow, public support matrix, installation requirements, warnings, and saved example outputs. |
| CI and packaging (~140 lines) | `.github/workflows/ci.yml`, `.github/workflows/release.yml`, `pyproject.toml`, `uv.lock` | Optional GPU dependency, build metadata, supported Python versions, and release validation. |

### Carl's PySnpTools review against `main` (started November 23, 2026)

Comparison: `git diff origin/main...cupy-sub-matrix` (merge base `8c68afc`),
about 4,700 changed lines across 64 files at `9ae0a1d`. This supersedes the
batch table above for tracking Carl's progress.

| Batch | Files | Status |
| --- | --- | --- |
| 1. GPU and precision core | `util/_array.py`, `util/_precision.py`, `util/_gpu_warnings.py`, `util/gpu.py`, `util/_device.py`, `standardizer/_cupy.py`, `standardizer/standardizer.py` | Approved November 23 at `69112e4`; delta (`_device.py`, the explicit stats-shape check) approved at `9ae0a1d`. Review fixed constant fractional SNPs standardizing to +/-1 on CuPy and the Python CPU path. |
| 2. Standardizers | `standardizer/{unit,unittrained,beta,betatrained,diag_K_to_N}.py` | Approved November 23 at `077f35b`. Review fixed `UnitTrained` reordering with repeated SNP IDs (silently used the last copy's moments) and the Python Beta path accepting means outside [0, 2]. |
| 3. Array utilities and containers | `util/__init__.py`, `pstreader/{pstdata,pstreader,_oneshot,_subset,pstmemmap}.py`, `snpreader/_subset.py`, `kernelreader/_subset.py` | Approved November 23 at `30ebc30`. Review removed a dead CuPy-fallback flag and corrected the `sub_matrix` dtype default documentation. |
| 4. SNP readers | `snpreader/{__init__,snpreader,snpdata,snpmemmap,bed,dat,dense,ped,pheno}.py`, `util/generate.py` | Approved November 23 at `bba4f6b`. Review fixed the SnpData Identity kernel fast path ignoring an explicit `block_size`, made `SnpData.standardize(block_size=...)` warn like the standardizers (FaST-LMM `11833d2` stopped passing it), and noted the explicit-block-size rounding change in the changelog. |
| 5. Kernels and distributed readers | `kernelreader/{kerneldata,kernelreader,snpkernel}.py`, `distreader/{bgen,distdata,distreader,distmemmap}.py` | Approved November 23 at `89db1f1`. Review added explicit NumPy copies in every writer (writing is an explicit request to leave the GPU), normalized deprecated writer argument order first, kept F layout in `asnumpy`, and fixed the `Dense.write` reversed-argument typo. |
| 6. Thread control | `util/mapreduce1/runner/{_threads,localinparts,localmultiproc,localmultithread}.py` | Approved November 23 at `d48b746`. Review made an unset runner `num_threads` raise AttributeError rather than KeyError. |
| 7. Tests | `test*.py` | Approved November 23 at `d200e3b`. Agent review found that CI's legacy runner did not collect the pytest-only modules; `80fac2d` added an explicit pytest CI step for them. |
| 8. Docs and packaging | `CHANGELOG.md`, `README.md`, `doc/`, `pyproject.toml`, `uv.lock`, `.github/`, `specs/` | Approved November 23 at `4645f66`. Review corrected release notes and GPU documentation, extended CPU pytest coverage to Python 3.15 and Windows ARM, added installed-artifact Python 3.15 tests, and removed two completed specifications. |

A post-approval review found that blocked `DiagKtoN` kernels fitted a separate
normalization factor to every SNP block, an old bug newly exposed for narrow
data by the explicit-`block_size` change. PySnpTools `9d6f294` scales the summed
kernel once, returns `DiagKtoNTrained`, adds CPU/GPU regressions, and rejects
invalid manually supplied `UnitTrained` deviations before mutation. This
supersedes the previously reviewed `8a9c624` head. Corrected head `0510bfc`
passed all 39 CI jobs (run 45417729712) and final source/GPU/artifact
qualification on November 24. The subsequent release-record refresh changes
documentation only and still requires its own final CI result.

### PySnpTools 1.1.0 release-candidate fixes (November 28, 2026)

Carl's last recorded batch approval is `8a9c624`; the candidate on PR #29 was
`32f7704` (CI passed all 39 jobs). Two correctness regressions were found in
separate review chats and fixed on branches from `32f7704`, to be integrated
with the documentation commit `8af58fb` and pushed together:

| Fix | Branch and commit | Status |
| --- | --- | --- |
| `sub_matrix` range indices: `np.arange` sized ranges in floating point, so a huge step could drop the only out-of-range element and the range was accepted (from `df052a3`). Now validated with exact integer arithmetic. | `range-index-validation`, `b6a897f` | Approved by Carl November 28. |
| `UnitTrained` deviation validation: the check used `np.asarray(stats)`, which rejected CuPy stats (from `9d6f294`), and validated before converting to the SNP dtype, so float32 could turn a tiny deviation into zero or a large one into infinity. Now one check runs after conversion on every path. | `unittrained-deviation-validation`, `25df07e` | Approved by Carl November 28. |

Integrated head `d57c62c` (`25df07e`, `26fb383` = `b6a897f`, and the documentation commit) was frozen by Carl on November 28. Combined local acceptance against published bed-reader 1.3.0 passed: 782 legacy tests; 352 pytest; 118 GPU tests with no skips; 20 BGEN; strict docs; wheel and sdist in clean environments (Python 3.11 and 3.14 with all extras, 150 tests each; Python 3.15 core, 43 tests).

An outside review of `d57c62c` then found two small standardizer defects, which Carl approved fixing before release. Both fixes are in `87d195e`: `UnitTrained` CuPy stats are now reordered on the GPU, so a SNP subset or reordering no longer fails; and a positive deviation whose reciprocal overflows (float32 below about 2.9e-39, float64 below about 5.6e-309) is now rejected instead of turning values equal to the mean into NaN on the reciprocal-multiplying paths. Each regression test fails with only its fix reverted. The native bed-reader path has the same reciprocal overflow; it is deferred to bed-reader #49. Carl approved `87d195e` subject to combined acceptance, which passed with the same counts as above. `b8ea457` adds only the AGENTS.md release-discipline section.

Final candidate `b8ea457`: CI passed all 39 jobs (run 46221066389). Carl merged PR #29 as `f702671` (tree identical to `b8ea457`), pushed tag `v1.1.0`, and approved the `pypi` deployment; release workflow 46275066161 passed. Checked after publishing: both PyPI files' SHA-256 match the workflow artifacts, and clean installs from PyPI passed the installed test modules on Python 3.11 with all extras (149 passed; 1 skipped, needing external QCTool) and Python 3.15 core (43 passed).

The strict `xp=None` rule (commit `8f37851`, Carl's decision November 23):
`xp=None` never copies an existing NumPy or CuPy array to the other module;
constructors, `.val` assignment, and reads of in-memory values raise
`ValueError`, while lists, `val=None`, and file-decoded values follow
`ARRAY_MODULE`.

## FaST-LMM

Comparison: `git diff v1.0.0...gpu-bed-reader` (merge base `9da663a`) at
`4bad15d`, approximately 11,930 changed lines across 77 files. Notebook JSON
and generated numerical evidence inflate the textual line counts; review those
batches semantically as noted below.

| Batch | Files and approximate size | Review focus | Status |
| --- | --- | --- | --- |
| 1. `single_snp` numerical and GPU path (~610 lines) | `fastlmm/association/single_snp.py` | Precision and dtype policy, NumPy/CuPy switching, covariate placement, worker propagation, memory behavior, and result changes. | Approved November 24, 2026 at `8a98823`. Review fixed integer `h2` corrupting the cache's NaN sentinel (`3e6fff3`) and float32 validation accepting infinity (`6715e09`). Validation added usable-CUDA checks (`cd0078f`, `ffb4e33`). Later `single_snp` changes are tracked with batch 2. |
| 2. Remaining numerical and GPU paths (~430 lines) | `fastlmm/association/epistasis.py`; `fastlmm/inference/lmm_cov.py`; `fastlmm/util/{_backend,_gpu_warnings,_precision}.py` | Numerical equivalence, GPU linear algebra, fallback boundaries and warnings, thread/environment propagation, and float32 behavior. | Approved November 24, 2026 at `d035567`. Review fixed the `LocalMultiThread` deadlock (`66390cd`) and preserved small float32 residual signals while requiring affected older caches to be rebuilt (`8148066`). |
| 3. Public API and integration (~150 lines) | `fastlmm/association/{heritability_spatial_correction,single_snp_all_plus_select,single_snp_linreg,single_snp_scale,single_snp_select,snp_set,varcomp_test}.py`; `fastlmm/inference/{__init__,fastlmm_predictor,glmm,linear_regression,lmm}.py`; `fastlmm/util/{compute_auto_pcs,run_fastlmmc,util}.py`; `fastlmm/util/matrix/mmultfile.py` | Compatibility of forwarded backend/dtype options and interactions with existing inference and association APIs. | Approved November 24, 2026 at `e826bff` with fixes for threaded spatial correction and inherited predictor state validation. The pre-existing `fastlmmc` SIGILL remains tracked in `specs/todo.md`. |
| 4. API-policy tests (~770 lines including Batch 3 regression tests) | `fastlmm/association/tests/test_api_policy.py` | Public defaults, fallback warnings, worker propagation, nested execution, and failure behavior. | Approved November 24, 2026 at `485b1fc`. The cache matrix verifies cache loads and forbids recomputation. The failure-restoration test requires the exact injected exception. Both tests rejected the simulated regressions. |
| 5. Backend and numerical tests (former 5–6) | Backend/dtype/GPU modules plus `test_gwas.py`, `test_single_snp.py`, and `testepistasis.py` | Check the regression contracts and numerical tolerances. | Approved November 24, 2026 at `4bad15d`. The dtype race and warning contract were tightened in `4c797a7`. The published-prerequisite suite had 135 passes and 26 CUDA skips before the LOCO expansion. The expanded covariate module had six passes and six CUDA skips. |
| 6. User documentation and notebook evidence (former 7–8, 10–12) | README, release notes, Sphinx guides, notebooks, and qualification specs | Review the current installation instructions, cache migration, and what the notebook evidence supports. | Approved November 24, 2026. `9337de9` corrects the alpha and notebook claims; `06adad5` fixes the two first-party association doctests. The re-review fixed the notebook's local GPU-guide link and the README's branch link and added the `fastlmmc` release note. A fresh notebook run completed with no errors. The three vendored PCA doctests remain open in `specs/todo.md`. |
| 7. CI, artifacts, and maintenance tools (former 9, 13–14) | Workflow and dependency changes, artifact contents, runner helpers, and generated feature-selection evidence | Review the CI test step, dependency bounds, package contents, and whether to untrack the historical CSVs. | Approved November 24, 2026. `da89be7` wires pytest into CI; `34b9de3`, `7afea48`, and `2ebb688` isolate output and harden qualification helpers. Locally built wheel and source archive passed installed smoke tests. Carl accepted the CI pytest scope with CUDA qualified separately, the prerelease dependency bounds, the release workflow guards, and Dependabot's monthly `uv` group. The five `tmp/feature_selection/` files are untracked and ignored. |

### Consolidated review commands

Use the committed branch diff for the baseline and inspect any pending edits
to the same paths with `git diff -- <paths>`.

**5. Backend and numerical tests**

```bash
git diff v1.0.0...gpu-bed-reader -- \
  fastlmm/association/tests/{test_array_dtype,test_backend_environment,test_backend_selection,test_gpu_covariates,test_gpu_precision_warning,test_gwas,test_single_snp,testepistasis}.py
```

On Linux/WSL2 with Python 3.14.5, published PySnpTools 1.1.0b1 and
bed-reader 1.3.0b3, the canonical runner passed 230 tests and skipped six
CUDA cases. The focused suite passed 135 tests and 12 subtests, with 26
CUDA skips. The five CI pytest modules also passed with CuPy imports
disabled (18 passed, 30 skipped).

**6. User documentation and notebook evidence**

```bash
git diff v1.0.0...gpu-bed-reader -- README.md RELEASE_NOTES.md RELEASING.md \
  doc/source doc/ipynb/FaST-LMM.ipynb tests/notebooks.toml \
  fastlmm/association/{single_snp_scale,snp_set}.py \
  fastlmm/association/tests/test_single_snp_scale.py \
  specs AGENTS.md CLAUDE.md
```

Historical notebooks and timing records were reviewed for provenance and
consistency. Their timings still describe the original configurations.
The main notebook's interrupted output requires a full rerun. The
strict Sphinx build passed, and both fixed association doctests passed
under pytest and their canonical unittest wrappers. The broader doctest
rerun had 14 passes and three known failures in the vendored PCA examples,
which remain tracked in `specs/todo.md`.

**7. CI, artifacts, and maintenance tools**

```bash
git diff v1.0.0...gpu-bed-reader -- .github conftest.py pyproject.toml uv.lock tests/test.py \
  external/fastlmmc/fastlmmc fastlmm/association/Fastlmm_autoselect/fastlmmc \
  tools fastlmm/feature_selection/test.py tmp/feature_selection
git diff -- pyproject.toml uv.lock
```

The two executable blobs match the baseline and gained executable permissions. After the review (November 24, 2026), both bundled copies were replaced with `fastlmmc` 2.08 (Apache 2.0, oneMKL 2026.2.1) from the verified v2.08 release archives, with its license, notice, and third-party licenses beside the executables.
The reviewed wheel and source archive preserve the packaged executable bit and
exclude the generated feature-selection files. The reviewed dependency-bound
and lockfile edits are in `5318980`. The artifacts built with those edits
still have the existing `1.1.0a1` version and are local test
artifacts. Platform CI and GPU acceptance remain open.

### FaST-LMM 1.1.0 release-candidate fixes (November 29, 2026)

Review of `3b6265f..16a8faa` (PR #76) found two correctness problems and several packaging and documentation errors. Carl approved both fixes, which separate review chats committed from `16a8faa`; the release coordinator integrated them and made the packaging and documentation fixes:

| Commit | Change | Status |
| --- | --- | --- |
| `f2f76e3` (= `30e9596`, `fastlmmset-autoselect-explicit`) | `FastLmmSet` requires an explicit `autoselect` when `filenull` is given: 1.0 documented `autoselect` with a default of `True`, so an omitted `autoselect` would have silently switched from FaST-LMM-Select to all null SNPs. Restored (pickled) jobs are checked before reading `filenull`. | Approved by Carl November 29. |
| `0d86cbf` (= `45d495c`, `mingrid-fallback-correctness`) | `minimize1D` uses each point's latest evaluation and builds its grid with `linspace`; two-kernel `single_snp` pairs `h2` with the chosen mixing's fit. Independent check: on every production default grid the old and new grids are identical (except the chi-square mixture's upper point, which the old grid overshot by 8.9e-16), and with deterministic objectives the old and new optimizers return bit-identical results with the same number of evaluations. | Approved by Carl November 29. |
| `21ad983` | Exclude generated `tempout` test output from the wheel and sdist (`uv_build` ignores `.gitignore`); `tests/check_artifact_contents.py` fails on generated or untracked packaged files, run in CI (with a simulated tempout file) and the release workflow. | Packaging fix requested by Carl. |
| `e5226a1` | Release notes and docs: wheel size 9.5 MB to 1.4 MB; CUDA 13 and driver 580 instead of glibc 2.35 (CuPy, bed-reader, and the other compiled dependencies need at most glibc 2.28), and `cupy-cuda13x[ctk]` without an installed toolkit (verified in a clean environment without the system toolkit); saved `fastlmmc` reference outputs; two-kernel warnings; standardizer migration; pre-release benchmark versions; the optimizer fix's result changes. | Documentation fixes requested by Carl. |

Combined acceptance at `f876ab3` (identical to `e5226a1` apart from `RELEASE_NOTES.md`, which is not packaged), against published bed-reader 1.3.0 and PySnpTools 1.1.0: canonical suite 255 tests; backend, dtype, and GPU pytest 55 passed with no skips; the three changed test modules 103 passed; strict docs; the direct and sdist-derived wheels identical, and both artifacts contain only tracked files; wheel and sdist in clean environments on Python 3.11 and 3.14 with all extras (smoke test and GPU float32 against CPU float64, max difference in log10 P 5.8e-6) and Python 3.15 core. (Correction: that wheel comparison built both wheels from the sdist, because a plain `uv build` builds its wheel from the sdist; fixed in `a8119bd`.)

Second round (review of `b0969b3`), November 29, 2026:

| Commit | Change | Status |
| --- | --- | --- |
| `45eba83` (`chat5-release-correctness`, integrated by fast-forward) | Restores the legacy `arange` grids (the `linspace` grid changed SNP-set p-values through the underidentified QQ fit and changed `RandomEffects`), keeps the latest-value and bracket fixes with index-based handling of repeated and NaN grid coordinates, and checks restored `FastLmmSet` jobs in `run_once` before any state changes. Independent check against 16a8faa and the published 1.0.0 with published dependencies: `snp_set` (score and LRT, with and without a background), all 13 `tests/inputs` `FastLmmSet` configurations, and one-kernel `single_snp` in float64, CPU float32, and GPU float32 are byte-identical to 16a8faa (against 1.0.0, only `EffectSize` rounding of 1e-13 differs). Two-kernel `single_snp` with a searched mixing differs only through the h2 pairing: mixing unchanged, `Nullh2` up to 2.6e-8, p-values up to 1.1e-7 relative. | Approved by Carl November 29. |
| `a8119bd` | CI, the release workflow, and `RELEASING.md` build the sdist and the wheel separately, so the comparison is between a wheel built from the checkout and one built from the sdist (byte-identical, also with simulated tempout output). | Requested by Carl. |
| `6033d4f` | Docs: mouse float32 accuracy remeasured (GPU float32 max 5.72e-4 in log10 P, 0.13% at rs13479446; CPU float32 2.70e-4; deterministic and unchanged by the fixes), the h2 pairing change, canonical-suite wording for `fastlmmc` and its third-party licenses, all-missing SNPs raising `ValueError` in PySnpTools' standardizers, GPU memory limits as measured (5,000, not 8,000, low-rank kernel SNPs at 50,000 individuals; native Linux out-of-memory untested), and LOCO `sid_index`. | Requested by Carl. |
| `d120bfe`, `9c8b571` | Records: the second round, its acceptance, deferred defects, `fastlmmc` licensing, and chat #5's account of the `RandomEffects` difference (corrected below). | Requested by Carl. |
| `ab73b25` (`chat6-objective-representation`, integrated by fast-forward) | `minimize1D` passes the objective's own result to SciPy and scalarizes only for its bookkeeping (`_scalar`), which restores 1.0.0's fitted `RandomEffects` tau under NumPy 1.x (below). Adds `TestRandomEffects` tests against an independent float64 REML reference, including the threshold case; they fail at `9c8b571` and pass at `ab73b25`. | Reviewed and approved by chat #7; integration approved by Carl November 29. |
| (this commit) | Records the two `RandomEffects` differences separately, describes the remaining NumPy 1.x p-value difference in the release notes, and says to match multiple-phenotype LOCO results on `SNP` and `Pheno`. | Requested by Carl. |

`RandomEffects` (`meta_analysis.RandomEffects`) with float32 effects under NumPy 1.x had two separate differences from 1.0.0. The end-to-end comparisons above did not exercise `RandomEffects`. Deferred defects are listed in `specs/todo.md`.

- Fitted-tau regression (a defect introduced in `0d86cbf`, present through `9c8b571`, and fixed in `ab73b25`; 1.1.0b1 and `16a8faa` did not have it): `minimize1D` scalarized the objective's value before SciPy saw it. With a one-element array, SciPy's later trial points are arrays, which under NumPy 1.x keep the objective's arithmetic in float64; with a scalar they ran in float32, so Brent's search converged to a different tau. With Python 3.11.17, NumPy 1.23.5, and SciPy 1.9.3, `9c8b571` fitted a different REML tau than 1.0.0 in 200 of 302 float32 cases, with p-values up to 29% different. In the threshold case found by chats #6 and #7, tau was 1940.71 instead of 1908.01, and p was 6.35e-8 instead of 4.92e-8, crossing the 5e-8 genome-wide threshold. Chat #5's earlier explanation (recorded in `9c8b571`) correctly described the second difference below but missed this one.
- Post-fit scalar promotion (accepted by Carl on November 29; still present after `ab73b25`): 1.0.0 sometimes returned tau as a one-element float64 array, while 1.1.0 always returns a `numpy.float64` scalar. Under NumPy 1.x promotion rules, the variance arithmetic after the fit (`ste * ste + tau` with float32 inputs) then runs in float32 instead of float64. At `ab73b25`, with the same dependencies, the fitted tau equals 1.0.0's in all 604 float32 cases (REML and ML) and all 600 float64 cases. The REML p-values differ in 200 of the 302 float32 cases, by up to 3.71009938111471e-5 (relative; the threshold case is 4.921064e-8 versus 4.921056e-8). ML and float64 results are identical. With NumPy 2.5.4 and SciPy 1.18.1, all of them are identical. Reproductions: `~/deldir/fastlmm-review5/optimizer_repro.py` and `~/deldir/fastlmm-1.1.0/compare/random_effects_vs_100.py` (`random_effects_9c8b571_vs_100.py` for the regression).

Combined acceptance at `6033d4f` against published bed-reader 1.3.0 and PySnpTools 1.1.0: canonical suite 258 tests; backend, dtype, and GPU pytest 55 passed with no skips; `fastlmm/util/test.py` and `test_snp_set.py` 29 passed with 13 subtests; strict docs; Ruff; wheel built from the checkout identical to the sdist-derived wheel, and both artifacts contain only tracked files; wheel and sdist in clean environments on Python 3.11 and 3.14 with all extras (GPU float32 against CPU float64, max difference in log10 P 5.8e-6) and Python 3.15 core.
