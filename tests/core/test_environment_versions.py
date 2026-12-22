"""
Checks that the installed libraries work together.

The Conda layer (pandas, NumPy) and the pip layer (SQLAlchemy, psycopg2) are installed
separately, so neither installer reports a mismatch. With an SQLAlchemy that is too old,
pandas ignores it and fails later with "'Engine' object has no attribute 'cursor'".
"""
import runpy
import sys
from importlib import metadata
from typing import Dict, List, Optional

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

# Do not import pandas, NumPy or SQLAlchemy here: if one is missing, the version check
# below must still run and report it.

# Optional pandas dependencies that this project needs. Everything pandas always requires
# is checked as well, without being listed.
PANDAS_EXTRAS = ("postgresql", "sql-other")
OPTIONAL_PACKAGES = {"sqlalchemy", "psycopg2"}

# Packages that may be installed under another name.
ALTERNATIVE_NAMES = {"psycopg2": ["psycopg2-binary"]}


def applicable_requirements(pandas_requires: List[str]) -> List[Requirement]:
    """Return the pandas requirements that apply to this project and platform."""
    applicable = []
    for requirement in map(Requirement, pandas_requires):
        marker = requirement.marker
        always = marker is None or marker.evaluate({"extra": ""})
        optional = canonicalize_name(requirement.name) in OPTIONAL_PACKAGES and any(
            marker is not None and marker.evaluate({"extra": extra}) for extra in PANDAS_EXTRAS
        )
        if always or optional:
            applicable.append(requirement)
    return applicable


def installed_version(package: str) -> Optional[str]:
    """Return the installed version of a package, or None if it is missing."""
    for name in [package, *ALTERNATIVE_NAMES.get(package, [])]:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return None


def find_version_problems(
    pandas_version: str, pandas_requires: List[str], installed: Dict[str, Optional[str]]
) -> List[str]:
    """Compare installed versions with the minimums pandas declares.

    Args:
        pandas_version: Version shown in the messages.
        pandas_requires: Requirement strings from the pandas package metadata.
        installed: Normalized package name -> installed version, or None if missing.

    Returns:
        One message per problem; an empty list if everything fits.
    """
    problems = set()
    for requirement in applicable_requirements(pandas_requires):
        version = installed.get(canonicalize_name(requirement.name))
        needed = f"pandas {pandas_version} requires {requirement.specifier}"
        if version is None:
            problems.add(f"{requirement.name} is not installed, but {needed}")
        elif not requirement.specifier.contains(version, prereleases=True):
            problems.add(f"{requirement.name} {version} is installed, but {needed}")
    return sorted(problems)


def test_pandas_reads_through_sqlalchemy_engine():
    """The call that broke graph creation: pandas must accept a SQLAlchemy engine."""
    import pandas as pd
    from sqlalchemy import create_engine

    engine = create_engine("sqlite://")
    expected = pd.DataFrame({"enc": ["US5CA12M", "US5CA13M"], "band": [5, 5]})

    expected.to_sql("encs", engine, index=False)
    result = pd.read_sql("SELECT enc, band FROM encs ORDER BY enc", engine)

    assert result["enc"].tolist() == expected["enc"].tolist()
    assert result["band"].tolist() == expected["band"].tolist()


def test_installed_packages_meet_pandas_minimums():
    requires = metadata.requires("pandas")
    names = {canonicalize_name(r.name) for r in applicable_requirements(requires)}
    problems = find_version_problems(
        metadata.version("pandas"), requires, {name: installed_version(name) for name in names}
    )
    assert not problems, "\n".join(problems)


def test_check_covers_the_packages_this_project_needs():
    """If pandas renames or drops an extra, the check above must not pass by checking nothing."""
    covered = {
        canonicalize_name(r.name) for r in applicable_requirements(metadata.requires("pandas"))
    }
    assert OPTIONAL_PACKAGES | {"numpy", "python-dateutil"} <= covered


class TestFindVersionProblems:
    REQUIRES = [
        'numpy>=2.0.2; python_version >= "3"',
        'SQLAlchemy>=2.0.42; extra == "postgresql"',
        'psycopg2>=2.9.10; extra == "postgresql"',
        'SQLAlchemy>=2.0.42; extra == "sql-other"',
        'matplotlib>=3.9.3; extra == "plot"',
    ]

    def problems(self, **changes):
        installed = {"numpy": "2.4.6", "sqlalchemy": "2.0.42", "psycopg2": "2.9.10", **changes}
        return find_version_problems("3.1.2", self.REQUIRES, installed)

    def test_exact_minimum_is_accepted(self):
        assert self.problems() == []

    def test_old_version_names_package_installed_and_required(self):
        assert self.problems(sqlalchemy="2.0.41") == [
            "SQLAlchemy 2.0.41 is installed, but pandas 3.1.2 requires >=2.0.42"
        ]

    def test_missing_package_is_reported(self):
        assert self.problems(psycopg2=None) == [
            "psycopg2 is not installed, but pandas 3.1.2 requires >=2.9.10"
        ]

    def test_package_pandas_always_requires_is_checked(self):
        requires = ["python-dateutil>=2.9.0"]
        assert find_version_problems("3.1.2", requires, {"python-dateutil": "2.8.2"}) == [
            "python-dateutil 2.8.2 is installed, but pandas 3.1.2 requires >=2.9.0"
        ]

    @pytest.mark.parametrize("marker", ['extra == "plot"', 'python_version < "3"'])
    def test_requirement_that_does_not_apply_is_ignored(self, marker):
        requires = [f"numpy>=99; {marker}"]
        installed = {"numpy": "2.4.6", "sqlalchemy": None, "psycopg2": None}
        assert find_version_problems("3.1.2", requires, installed) == []


@pytest.mark.parametrize("module, name", [("sqlalchemy", "SQLAlchemy"), ("numpy", "numpy")])
def test_missing_package_is_reported_even_if_it_cannot_be_imported(monkeypatch, module, name):
    """The version check must still run when the package it should report is absent."""
    real_version = metadata.version

    def version(distribution):
        if distribution.lower() == module:
            raise metadata.PackageNotFoundError(distribution)
        return real_version(distribution)

    for loaded in [m for m in sys.modules if m.split(".")[0] in (module, "pandas")]:
        monkeypatch.delitem(sys.modules, loaded)
    monkeypatch.setitem(sys.modules, module, None)  # makes "import <module>" fail
    monkeypatch.setattr(metadata, "version", version)

    checks = runpy.run_path(__file__)
    with pytest.raises(AssertionError, match=f"{name} is not installed, but pandas"):
        checks["test_installed_packages_meet_pandas_minimums"]()
