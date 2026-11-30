# Releasing FaST-LMM

This is the standing release process for FaST-LMM. Short-term release plans and
compatibility investigations belong in `specs/`; keep this file limited to the
process that should apply to every release.

The maintainer chooses the version and explicitly approves publication. A
release must be built from a clean commit on the repository's default branch,
and its `vX.Y.Z` tag must point to that exact commit.

Pre-releases (`aN`, `bN`, `rcN`) are the exception: the maintainer may tag them
on the development branch, so the release can be tried before it is merged into
`main`. The tag workflow builds, tests, and publishes the artifacts itself, so
the maintainer may start CI on the tagged commit and approve publication once the
tag workflow's tests pass, without waiting for the full CI matrix. A problem that
CI finds later ships in the next pre-release; never move a published tag. Final
releases still come from `main` after CI passes.

The default branch is `main`. Existing local clones should rename their
branch with `git branch -m master main`, fetch `origin`, and set the upstream
with `git branch --set-upstream-to=origin/main main`.

## Release order

Publish and verify required bed-reader, PySnpTools, and numerical-backend
releases before final FaST-LMM qualification. Update FaST-LMM's minimum
dependency versions to the first compatible published releases. When replacing
fastlmmclib with fastlmmrslib, qualify numerical behavior and fault handling
before changing the production backend.

Final qualification must install those prerequisites from PyPI, not from
sibling source checkouts, Git dependencies, or prereleases.

## One-time repository setup

- Configure a PyPI Trusted Publisher for the `fastlmm/FaST-LMM` repository,
  `.github/workflows/release.yml`, and a protected GitHub `pypi` environment.
- Require maintainer approval for the `pypi` environment and restrict it to
  version tags.
- Give the publish job only the permissions it needs, including
  `id-token: write`. Other jobs need only `contents: read`.
- Pin third-party GitHub Actions to reviewed full commit SHAs and pin `uv` to a
  reviewed version.
- Pass the distributions built and tested by CI to the publish job as an
  artifact. Never rebuild them in the publish job.

The release workflow must publish with PyPI Trusted Publishing and retain the
generated attestations. Do not store PyPI passwords or API tokens in the
repository or GitHub Actions.

## Prepare the release

1. Start from a clean release branch based on the current default branch.
2. Review open issues, pull requests, and dependency advisories for anything
   that affects the release.
3. Set the version in `pyproject.toml` and update the release notes with the
   release date, compatibility changes, deprecations, and user-visible fixes.
4. Confirm that the required published PySnpTools and numerical-backend versions
   install on every supported Python version and platform.
5. Confirm that dependency bounds and Python-version markers describe versions
   actually tested in CI. Exercise the declared direct minimums on the oldest
   and newest supported Python versions. Include the HDF5 extra when qualifying
   legacy HDF5 workflows:

   ```console
   uv venv --python 3.11 .minimum-311
   uv pip install --python .minimum-311/bin/python --resolution lowest-direct --editable ".[hdf5,bgen]"
   cd tests
   ../.minimum-311/bin/python test.py
   cd ..
   uv venv --python 3.14 .minimum-314
   uv pip install --python .minimum-314/bin/python --resolution lowest-direct --editable ".[hdf5,bgen]"
   cd tests
   ../.minimum-314/bin/python test.py
   cd ..
   ```
6. Regenerate and commit `uv.lock`, then verify it:

   ```console
   uv lock --check
   ```

7. Run the complete canonical test suite and all supported optional-dependency
   suites from the locked environment:

   ```console
   uv sync --frozen --all-extras
   cd tests
   uv run --frozen --no-sync python test.py
   cd ..
   ```

8. Run representative end-to-end association and inference tests. Investigate
   every change in numerical results, tolerances, ordering, dtypes, or result
   schemas before updating expected output.
9. Execute notebooks according to `tests/notebooks.toml` in clean environments
   and inspect their results. The policy records full runs, an explicit scaling
   example cutoff, and historical exclusions, based on saved manual execution
   evidence. Report the exact cells executed and omitted; cached output is not
   qualification. Never enable the heritability notebook's guarded full-study
   analysis automatically. Build the documentation from its sources and
   check links and examples. Create the locked Python 3.14 notebook environment
   with:

   ```console
   UV_PROJECT_ENVIRONMENT=.venv-notebook314 uv sync --python 3.14 --frozen --all-extras --group notebook
   fastlmm_docs_output="$(mktemp -d)"
   UV_PROJECT_ENVIRONMENT=.venv-notebook314 uv run --frozen --no-sync sphinx-build -W --keep-going -E -a -d /tmp/fastlmm-doctrees -b html doc/source "$fastlmm_docs_output"
   UV_PROJECT_ENVIRONMENT=.venv-notebook314 uv run --frozen --no-sync sphinx-build -W --keep-going -E -a -b linkcheck doc/source doc/build/linkcheck
   ```

   Documentation is deployed from the strict Sphinx build by the Pages artifact
   workflow. Generated HTML is not checked into Git. Verify the deployed index,
   search, API anchors, and static assets after changes to the deployment.

   The maintained public notebooks are the four linked from `README.md`.
   The core and 2021 notebooks run fully; heritability runs as written with its
   existing large-study guard disabled; scaling stops before "Larger Example".
   The core notebook's slow two-kernel LRT remains a release check even when
   it is too expensive for routine PR CI. Historical notebooks are preserved
   and reported as excluded, never as passing tests.
10. Build the source distribution and wheel without local source overrides.
    Build them separately: a plain `uv build` builds the wheel from the source
    distribution, not from the checkout. Then check that a wheel built from the
    source distribution is identical:

    ```console
    uv build --sdist --no-sources
    uv build --wheel --no-sources
    uv build --wheel --no-sources --out-dir sdist-dist dist/*.tar.gz
    cmp dist/*.whl sdist-dist/*.whl
    ```

11. Inspect both artifact manifests for required metadata, licenses, sample
    data, hashdown files, native executables, and package data. Confirm that
    development files, caches, notebooks, and generated output are absent unless
    intentionally distributed.
    `python tests/check_artifact_contents.py dist/*.whl dist/*.tar.gz` (also run
    by CI and the release workflow) fails on generated test output or any file
    not tracked by Git; the build backend does not read `.gitignore`.
12. Install and test the exact wheel and source distribution in clean
    environments on the oldest and newest supported Python versions, outside
    the source checkout and without the repository on `PYTHONPATH`.
13. Verify the installed numerical-backend native artifact on every supported
    operating-system and architecture combination.
14. Wait for all required CI jobs to pass on every supported operating system
    and Python version. Resolve warnings that indicate a compatibility,
    packaging, numerical, or security problem.
    Branch protection requires the PR to be up to date with `main` and to pass
    the `CI result` check, so CI does not run again after merging; it reruns
    monthly.

If the repository does not yet have the locked `uv` workflow assumed above,
finish that migration before releasing rather than substituting an unreviewed
release path.

## Python 3.15 qualification

Core Python 3.15 jobs must install published binary prerequisites, with neither
HDF5 nor BGEN installed. HDF5 and BGEN remain required optional-feature tests
on Python 3.11 through 3.14. Do not infer their Python 3.15 support from a core
suite pass. Qualify them separately when upstream binary support is available.

Local prerequisite artifacts can diagnose integration problems, but cannot
qualify a release. Choose and publish prerequisite versions before updating
FaST-LMM's dependency minimums and performing final Python 3.15 acceptance.

## Publish

Immediately before any publish step, re-read the open-work records: FaST-LMM's
`specs/todo.md` (shared by the FaST-LMM family of repositories), this
repository's `specs/` folder, and its open GitHub issues and pull requests.
Search them for FaST-LMM. Also search the code with `git grep -niE "todo0|cmk0"`
for release-blocking markers (`TODO0`, `TODO00`, ...; `cmk0` in older code);
plain `TODO` marks later work and needs only a skim. Give the maintainer a list
of every open item, each marked as included in this release or deferred, with
the reason. Do not publish until the maintainer has seen that list. Parallel
work may have added items after preparation started, so an earlier check does
not count.

1. Merge the reviewed release change into the default branch and confirm that
   it is clean and up to date.
2. Confirm that the version is not already present on PyPI and that the tag does
   not already exist.
3. Create and push an annotated tag at the release commit:

   ```console
   git tag -a vX.Y.Z -m "FaST-LMM X.Y.Z"
   git push origin vX.Y.Z
   ```

4. Verify that the tag workflow builds and tests the exact artifacts intended
   for publication.
5. Review the workflow summary and approve its protected `pypi` environment.
6. Confirm that PyPI received both the wheel and source distribution and that
   their attestations are present.
7. Create the matching GitHub release from the release notes.

## Verify the published release

- Install `fastlmm==X.Y.Z` and its dependencies from PyPI into a fresh
  environment with no sibling checkout on `PYTHONPATH`.
- Run representative association and inference smoke tests against the
  published artifacts on the oldest and newest supported Python versions.
- Run the relevant InstallTest scenarios.
- Build or deploy the website from its source repository and verify the rendered
  documentation, examples, downloads, and tutorial links.
- Close or update the issues and pull requests resolved by the release, linking
  to the published version or its CI evidence.

## Failed releases

Do not move or replace a published version tag, and do not upload different
files under an existing version. If a published release is unusable, yank it on
PyPI with a concise reason and publish a corrected version. Preserve the failed
release's tag and evidence for traceability.

TestPyPI may be used through a separate Trusted Publisher when a publishing
workflow itself needs qualification. It does not replace clean local artifact
tests or final testing against the real PyPI dependency ecosystem.
