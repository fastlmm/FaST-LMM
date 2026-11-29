"""Check that a FaST-LMM wheel and sdist contain no generated or untracked files.

Usage: python tests/check_artifact_contents.py WHEEL SDIST

Run it from the repository checkout that built the artifacts. The build backend
does not read .gitignore, so files that the tests write inside the package (for
example, fastlmm/inference/tests/tempout/) would otherwise be packaged.
"""

import subprocess
import sys
import tarfile
import zipfile
from pathlib import PurePosixPath

# Directories the test suites write into while running.
GENERATED_DIRECTORIES = ("tempout", ".working")
GENERATED_PREFIXES = (".work_directory",)
# Files that the build backend generates, not copied from the checkout. uv_build
# rewrites the sdist's pyproject.toml and keeps the checkout's copy as .orig.
BUILD_GENERATED = {"PKG-INFO", "pyproject.toml.orig"}


def main(wheel, sdist):
    tracked = set(
        subprocess.run(
            ["git", "ls-files", "-z"], capture_output=True, text=True, check=True
        ).stdout.split("\0")
    )
    problems = []
    with zipfile.ZipFile(wheel) as wheel_file:
        wheel_names = [
            name
            for name in wheel_file.namelist()
            if not name.endswith("/") and ".dist-info/" not in name
        ]
    with tarfile.open(sdist) as sdist_file:
        # Each sdist member starts with "<name>-<version>/".
        sdist_names = [
            member.name.split("/", 1)[1]
            for member in sdist_file.getmembers()
            if member.isfile() and "/" in member.name
        ]
    for label, names in (("wheel", wheel_names), ("sdist", sdist_names)):
        assert names, f"{label} lists no files"
        for name in names:
            parts = PurePosixPath(name).parts[:-1]
            if any(
                part in GENERATED_DIRECTORIES or part.startswith(GENERATED_PREFIXES)
                for part in parts
            ):
                problems.append(f"{label}: generated test output {name}")
            elif name not in tracked and name not in BUILD_GENERATED:
                problems.append(f"{label}: file not tracked by git {name}")
    if problems:
        print("\n".join(problems))
        print(f"{len(problems)} unexpected file(s) in the distributions")
        return 1
    print(f"wheel ({len(wheel_names)} files) and sdist ({len(sdist_names)} files) contain only tracked files")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2]))
