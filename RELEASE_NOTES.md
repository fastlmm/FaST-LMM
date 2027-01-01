# FaST-LMM release notes

## 1.1.1 (2027-01-01; changes since 1.1.0)

- **Thread safety in `heritability_spatial_correction`.** Initialize lazy kernel and
  phenotype subset metadata (`row`, `col`, `row_property`, `col_property`, including
  nested `SnpKernel.snpreader` metadata) on the main thread before dispatching work to
  a threaded `map_function`. This avoids a race in `pysnptools` 1.1.0
  `_PstSubset._run_once()` without loading matrix values or raising the minimum
  `pysnptools>=1.1.0` requirement.
- **Test reliability and dependency maintenance.** Use per-call trace file prefixes in
  `test_unqualified_worker_overrides_use_cpu64` so worker PID reuse cannot hide trace
  records ([#84](https://github.com/fastlmm/FaST-LMM/issues/84)); update locked
  development/notebook dependencies (`nbconvert 7.18.0` removing `bleach`,
  `sphinx-rtd-theme 3.1.1` + `docutils 0.23.2` on Python 3.13+, `cloudpickle 3.1.3`,
  `ruff 0.17.8`), GitHub Actions pins, and Dependabot configuration (separating
  minor/patch from major updates with a 7-day cooldown).

## 1.1.0 (2026-11-29; changes since 1.0.0)

Highlights:

- **GPU and float32 for single-kernel `single_snp`.** With `xp="cupy", dtype="float32"`,
  it ran over 10 times as fast on an NVIDIA RTX 3060 as the default CPU float64, and
  about 5 times as fast as CPU float32, on a synthetic dataset with 14,925 individuals
  and 100,000 SNPs (measured with the released FaST-LMM 1.1.0, PySnpTools 1.1.0, and
  bed-reader 1.3.0).
  Install with `pip install "fastlmm[cupy]"`. A 12 GB card handles about 20,000
  individuals with a full-rank kernel. See the GPU guide, including its CUDA 13
  requirements.
- **Faster CPU float32.** CPU float32 `single_snp` builds its kernel in float32 and runs
  its eigendecomposition and low-rank SVD with SciPy's float32 LAPACK drivers (NumPy's
  `linalg` computes float32 inputs in float64). At the same thread count it ran about
  2.6 times as fast as CPU float64. Float32 p-values differ slightly from float64 (on
  the synthetic dataset, up to 1.7e-3 in log10 P, with the same top SNPs). Float64
  results are unchanged.

Other changes:

- `single_snp` takes `xp` (`"numpy"` or `"cupy"`) and `dtype` (`"float32"` or
  `"float64"`). When omitted, the `ARRAY_MODULE` and `ARRAY_DTYPE` environment
  variables supply the defaults, then NumPy and float64. Workers inherit the settings,
  and `single_snp` restores the caller's environment afterward.
- Every other numerical function, including two-kernel `single_snp`, epistasis, and the
  predictors, warns and runs on the CPU in float64 if a GPU or float32 is requested. A
  cached model holding float32 or CuPy arrays raises `ValueError`; refit it in float64.
- GPU float64 emits PySnpTools' `GpuFloat64Warning`, because float64 can be much slower
  than float32 on consumer GPUs. With float32, covariate and phenotype values too large
  or too small for float32 raise `ValueError`.
- Fix `cache_file` with a supplied `h2` or `mixing`, and multiple phenotypes with a
  supplied `h2`. A supplied `h2` now takes precedence over a cached one, and a supplied
  `mixing` that disagrees with the cache raises `ValueError`. Caches also record their
  dtype, and a mismatch raises `ValueError`. Caches from 1.0 still work with float64.
- Remove the unused `standardize_unit_python` and `standardize_beta_python` from
  `fastlmm.util.standardizer`; they predate PySnpTools and standardized constant
  fractional SNPs to +/-1. Use PySnpTools' standardizers on a `SnpData` instead:
  `Unit().standardize(snpdata)` and `Beta(a, b).standardize(snpdata)` standardize
  `snpdata.val` in place and return the same `SnpData`, where the old functions took
  and returned a NumPy array. `standardize_unit_python(snps, returnStats=True)`
  returned `(snps, mean, std)`, two 1-D arrays with a zero deviation reported as 1.0;
  `Unit().standardize(snpdata, return_trained=True)` returns `(snpdata, trained)`,
  where `trained.stats` is one array with a row per SNP (mean, deviation) and a
  constant SNP's deviation is infinity. Constant SNPs still standardize to 0. Apply
  the same statistics to other data with `trained.standardize(other_snpdata)`. A SNP
  with no observed values, which the old functions set to 0 (with a NaN mean and
  deviation), raises `ValueError` in PySnpTools; remove such SNPs first.
- Fix a crash in heritability and mixing searches on nearly flat likelihoods, where
  SciPy's `brent` rejected a grid bracket with `ValueError`. When evaluating the
  likelihood again at a point gives a different value, the search now uses the
  latest value. The search grids are unchanged, and otherwise the searches return
  the same results as before, with one exception: with NumPy 1.x and float32
  effects, `fastlmm.association.meta_analysis.RandomEffects` fits the same `tau`
  but now always returns it as a scalar, where 1.0.0 sometimes returned a
  one-element array, so its REML p-values can differ by up to about 4e-5
  (relative). With NumPy 2 they are unchanged.
- Two-kernel `single_snp` now reports the `h2` from the same fit as the chosen
  mixing value. Before, when the likelihood was equally good at several nearby mixing
  values, it could report the `h2` from one of those fits and the mixing from
  another. In such cases `h2` and the p-values change slightly; in our tests, the
  mixing value was unchanged, `h2` changed by up to 3e-8, and p-values by up to
  about 1e-7 (relative).
- Stop bundling the legacy FaST-LMM C++ program (`fastlmmc`), which shrinks the wheel
  from about 9.5 MB (1.0.0) to 1.4 MB. Its only use was `FastLmmSet` autoselect, which
  `snp_set` never used.
  Autoselect kept only the `filenull` SNPs that best predict the phenotype
  (FaST-LMM-Select), which gives poor control of type I error
  ([Widmer et al. 2014](https://doi.org/10.1038/srep06874)); FaST-LMM's
  [publications](https://fastlmm.github.io/) already recommended
  linkage-disequilibrium-based pruning instead. `FastLmmSet` documented `autoselect`
  with a default of `True`, so autoselect ran whenever `filenull` was given without
  `autoselect`. To avoid silently changing the analysis, `FastLmmSet` now requires an
  explicit `autoselect` whenever `filenull` is given: `False` uses all SNPs in
  `filenull`, as before, while `True` or an omitted `autoselect` raises `ValueError`.
  Choose null SNPs without using the phenotype, for example by
  linkage-disequilibrium-based pruning, and pass them as `filenull`. Jobs saved by
  earlier versions are checked the same way when they run. Without `filenull`,
  `autoselect` is ignored, as before.
  `fastlmm.util.run_fastlmmc` is removed. FaST-LMM's canonical test suite and CI
  compare against saved `fastlmmc` reference outputs and do not run the executable
  (plain `pytest` also collects one older test that runs it).
  `fastlmmc` 2.08 (Apache License 2.0; its binaries also contain Intel oneMKL, Intel
  OpenMP, and zlib under their own licenses) stays in the repository's `external/fastlmmc`
  for regenerating those outputs and for a manual live comparison, which passed for
  this release.
- Require PySnpTools 1.1 and bed-reader 1.3. bed-reader now reads on the CPU only;
  PySnpTools copies the data to the GPU. The new `cupy` extra installs GPU support
  through PySnpTools.
- GPU support targets NVIDIA CUDA on x86-64 Windows and Linux, including WSL2. Python
  3.15 is CPU-only until CuPy supports it.
- New GPU guide, README section, and a float32 and GPU section in the main notebook. The
  notebook's deprecated LMM(select)+PCs section is replaced by a link to its last
  executed version.

## 1.0.0 (2026-11-14)

- Require Python 3.11.5 or later and support Python 3.11 through 3.15.
- Make HDF5 support optional. Existing HDF5 users must install
  `fastlmm[hdf5]`; install `fastlmm[hdf5,bgen]` for both optional formats.
  HDF5 and BGEN remain qualified on Python 3.11 through 3.14 while their
  Python 3.15 binary dependencies are unavailable.
- Refresh stable runtime and development dependencies, resolving the locked
  Pillow and Soup Sieve security findings. Declare bed-reader and tabulate as
  direct runtime dependencies.
- Expand installed-artifact checks and stable-interpreter CI qualification;
  retain the canonical integration suite rather than substituting incomplete
  pytest collection.
- Require bed-reader 1.2.0, PySnpTools 1.0.0, and fastlmmrslib 0.1.0 or later.
  PySnpTools 1.0 no longer needs `six`, so FaST-LMM no longer declares it.
- Support Windows ARM64 on Python 3.13 and later. Python 3.11 and 3.12 are not
  supported there because statsmodels publishes Windows ARM64 wheels only for
  Python 3.13 and later.
- Replace fastlmmclib with fastlmmrslib, a Rust implementation of Davies'
  algorithm, for SNP-set score-test p-values. A Davies fault now raises
  `ArithmeticError` instead of returning an out-of-range p-value.
- Refresh the saved outputs of the maintained notebooks, and make the
  SingleSnpScale examples use a temporary folder instead of `c:\deldir`.
- Deploy strict Sphinx builds through GitHub Pages artifacts. Remove tracked
  generated HTML after verifying the deployed pages and static assets.
- Require NumPy 2.3.5 or newer and SciPy 1.16.1 or newer on Python 3.14 while
  retaining compatible lower bounds on older Python versions.
- Support pandas 3 while excluding the next untested major release with
  `pandas<4`.
- Correct NumPy scalar conversions and the Matplotlib legend-handle access for
  current dependency releases.
- Migrate packaging to `uv_build`, add reproducible locked and lower-bound
  testing, and add isolated wheel and source-distribution checks.
- Add a tag-triggered PyPI Trusted Publishing workflow. Publication still
  requires explicit maintainer approval through the protected `pypi`
  environment.
