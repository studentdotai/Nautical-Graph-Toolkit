#!/usr/bin/env python3
# Copyright (C) 2024-2025 Viktor Kolbasov <contact@studentdotai.com>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.


"""The source distribution holds the chart snapshots and what the unit tests need, and nothing private.

It is built from a temporary copy of the project that also contains decoy private files.
"""

import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from tests._snapshots import snapshot_hashes

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SNAPSHOTS = "tests/data/snapshots/"
DECOYS = [
    ".env", "config/.env", "scripts/.env", "tests/.env", "PERMIT.TXT", "config/PERMIT.TXT", "data/PERMIT.TXT",
    SNAPSHOTS + ".env", SNAPSHOTS + "PERMIT.TXT", SNAPSHOTS + "s57/PERMIT.TXT", SNAPSHOTS + "s57/US5OAKFF/USERPERMIT.txt",
    # S-63 charts have the same file names as S-57 charts
    SNAPSHOTS + "s57/GB5X01SW/GB5X01SW.000", SNAPSHOTS + "s57/US5OAKFF/GB5X01SW.001",
]


@pytest.fixture(scope="module")
def packaged(tmp_path_factory):
    """{path inside the source distribution: content}"""
    project = tmp_path_factory.mktemp("sdist") / "project"
    project.mkdir()
    ignore = shutil.ignore_patterns("__pycache__", "*.egg-info", "test_output", "logs", ".env")
    for folder in ("src", "scripts", "tests", "config"):
        shutil.copytree(PROJECT_ROOT / folder, project / folder, ignore=ignore)
    for name in ("setup.py", "MANIFEST.in", "README.md", "LICENSE.md", "THIRD_PARTY_LICENSES.md", "environment.yml",
                 "requirements.in", "requirements.txt", "pytest.ini"):
        shutil.copy2(PROJECT_ROOT / name, project / name)
    for name in DECOYS:
        (project / name).parent.mkdir(parents=True, exist_ok=True)
        (project / name).write_text("decoy-secret")

    subprocess.run([sys.executable, "setup.py", "-q", "sdist", "--formats=tar"], cwd=project, check=True,
                   capture_output=True, timeout=120)
    [archive] = (project / "dist").glob("*.tar")
    with tarfile.open(archive) as tar:
        return {m.name.split("/", 1)[1]: tar.extractfile(m).read() for m in tar if m.isfile()}


def test_snapshot_folder_holds_exactly_the_expected_files(packaged):
    found = {name.removeprefix(SNAPSHOTS) for name in packaged if name.startswith(SNAPSHOTS)}
    assert found == {*snapshot_hashes(), "manifest.json", "README.md"}


def test_files_needed_by_the_unit_tests_are_included(packaged):
    needed = {"pytest.ini", "config/workflow_config.yml", "config/test_config.yml", "tests/conftest.py",
              "tests/_snapshots.py", "scripts/make_snapshots.py"}
    assert needed <= set(packaged)


def test_licence_note_covers_the_charts(packaged):
    note = packaged["THIRD_PARTY_LICENSES.md"].decode()
    for text in (SNAPSHOTS, "US5OAKFF", "US5OAKFG", "NOAA Office of Coast Survey", "public domain", "Not for navigation"):
        assert text in note, text


def test_private_files_are_left_out(packaged):
    assert not [name for name in packaged if Path(name).name == ".env" or "permit" in name.lower()]
    assert not [name for name, content in packaged.items()
                if b"decoy-secret" in content and not name.endswith("test_source_distribution.py")]
