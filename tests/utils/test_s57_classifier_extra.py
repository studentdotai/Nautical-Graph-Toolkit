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

"""Additional unit tests for S57Classifier: CSV loading, learned multipliers, static file generation."""

import csv

import pytest

from nautical_graph_toolkit.utils.s57_classification import NavClass, S57Classifier

HEADER = ["Acronym", "NavClassValue", "NavClassName", "Category", "RiskMultiplier",
          "BufferMeters", "IsTraversable", "Description"]


def _write_csv(path, rows, header=HEADER):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return str(path)


@pytest.fixture
def clf():
    return S57Classifier()


class TestCsvLoading:
    def test_roundtrip_via_generated_csv(self, tmp_path):
        out = tmp_path / "cls.csv"
        S57Classifier._generate_csv(str(out))
        custom = S57Classifier(csv_path=str(out))
        default = S57Classifier()
        assert set(custom._classification_db) == set(default._classification_db)
        a = next(iter(default._classification_db))
        assert custom.get_classification(a)["nav_class"] == default.get_classification(a)["nav_class"]
        assert custom.get_cost_factor(a) == pytest.approx(default.get_cost_factor(a))

    def test_custom_rows_override_default(self, tmp_path):
        p = _write_csv(tmp_path / "c.csv", [[" wrecks ", 3, "DANGEROUS", "hazard", 9.0, 50, True, "my wreck"]])
        c = S57Classifier(csv_path=p)
        info = c.get_classification("WRECKS")
        assert info["nav_class"] == NavClass.DANGEROUS and info["buffer_meters"] == 50.0
        assert c.get_classification("OBSTRN") is None  # defaults are not merged in

    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            S57Classifier(csv_path=str(tmp_path / "nope.csv"))

    def test_missing_header_fields(self, tmp_path):
        p = _write_csv(tmp_path / "c.csv", [["A", 1]], header=["Acronym", "NavClassValue"])
        with pytest.raises(ValueError, match="missing required fields"):
            S57Classifier(csv_path=p)

    def test_invalid_nav_class_value(self, tmp_path):
        p = _write_csv(tmp_path / "c.csv", [["A", 99, "x", "cat", 1.0, 0, True, "d"]])
        with pytest.raises(ValueError, match="row 2"):
            S57Classifier(csv_path=p)

    def test_unparseable_number(self, tmp_path):
        p = _write_csv(tmp_path / "c.csv", [["A", 1, "x", "cat", "abc", 0, True, "d"]])
        with pytest.raises(ValueError, match="row 2"):
            S57Classifier(csv_path=p)

    def test_empty_csv(self, tmp_path):
        p = _write_csv(tmp_path / "c.csv", [])
        with pytest.raises(ValueError, match="empty"):
            S57Classifier(csv_path=p)


class TestLearnedMultipliers:
    def _acr(self, clf):
        return next(a for a, e in clf._DEFAULT_CLASSIFICATION_DB.items() if e[0] != NavClass.DANGEROUS)

    def test_import_overrides_and_exports(self, clf):
        a = self._acr(clf)
        clf.import_learned_multipliers({a.lower(): 7.5, "NOTREAL": 2.0})
        assert clf.export_learned_multipliers() == {a: 7.5}
        assert clf.get_classification(a)["risk_multiplier"] == 7.5
        assert clf.get_cost_factor(a) == 7.5

    def test_import_does_not_mutate_defaults(self, clf):
        a = self._acr(clf)
        before = S57Classifier._DEFAULT_CLASSIFICATION_DB[a][2]
        clf.import_learned_multipliers({a: before + 100})
        assert S57Classifier._DEFAULT_CLASSIFICATION_DB[a][2] == before
        assert S57Classifier().get_classification(a)["risk_multiplier"] == before

    def test_save_and_load_yaml(self, clf, tmp_path):
        a = self._acr(clf)
        clf.import_learned_multipliers({a: 3.25})
        path = tmp_path / "m.yml"
        clf.save_learned_multipliers(str(path))
        fresh = S57Classifier()
        assert fresh.export_learned_multipliers() == {}
        fresh.load_learned_multipliers(str(path))
        assert fresh.export_learned_multipliers() == {a: 3.25}

    def test_load_yaml_without_multipliers_is_noop(self, clf, tmp_path):
        path = tmp_path / "m.yml"
        path.write_text("source: x\n")
        clf.load_learned_multipliers(str(path))
        assert clf.export_learned_multipliers() == {}


class TestCostFactorAndLookup:
    def test_unknown_object_is_neutral(self, clf):
        assert clf.get_cost_factor("ZZZZZZ") == 1.0
        assert clf.get_nav_class("ZZZZZZ") == NavClass.INFORMATIONAL
        assert clf.is_traversable("ZZZZZZ") is True

    def test_dangerous_is_infinite(self, clf):
        a = next(a for a, e in clf._DEFAULT_CLASSIFICATION_DB.items() if e[0] == NavClass.DANGEROUS)
        assert clf.get_cost_factor(a) == float("inf")
        assert clf.is_traversable(a) is False

    def test_lowercase_lookup(self, clf):
        a = next(iter(clf._DEFAULT_CLASSIFICATION_DB))
        assert clf.get_classification(a.lower())["acronym"] == a


class TestStaticFiles:
    def test_generate_static_files(self, tmp_path):
        csv_p, txt_p = tmp_path / "c.csv", tmp_path / "s.txt"
        S57Classifier.generate_static_files(str(csv_p), str(txt_p))
        with open(csv_p, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == len(S57Classifier._DEFAULT_CLASSIFICATION_DB)
        assert [r["NavClassValue"] for r in rows] == sorted((r["NavClassValue"] for r in rows), key=int)
        text = txt_p.read_text(encoding="utf-8")
        assert text.startswith("S-57 Navigation Classification Summary")
        for nc in NavClass:
            if any(e[0] == nc for e in S57Classifier._DEFAULT_CLASSIFICATION_DB.values()):
                assert f"{nc.name} (Class {nc.value})" in text


class TestDefaultDbKeys:
    def test_all_default_keys_are_uppercase(self):
        bad = [k for k in S57Classifier._DEFAULT_CLASSIFICATION_DB if k != k.upper()]
        assert bad == []

    @pytest.mark.parametrize("acronym", ["BRGARE", "brgare", "LOKARE", "PRTARE", "BUNSTA"])
    def test_previously_lowercase_entries_reachable(self, acronym):
        # Regression: weights.py looks layers up with ``layer_name.upper()``.
        assert S57Classifier().get_classification(acronym) is not None

    def test_bridge_area_is_impassable(self):
        c = S57Classifier()
        assert c.is_traversable("BRGARE") is False
        assert c.get_cost_factor("BRGARE") == float("inf")

    def test_learned_multiplier_for_formerly_lowercase_entry(self):
        c = S57Classifier()
        c.import_learned_multipliers({"lokare": 12.0})
        assert c.export_learned_multipliers() == {"LOKARE": 12.0}


class TestCsvNumberCheckStory107:
    """STORY-107 (decision 6): risk multipliers and buffers must be finite and not negative."""

    @pytest.mark.parametrize("field", ["RiskMultiplier", "BufferMeters"])
    @pytest.mark.parametrize("value", ["nan", "inf", "-inf", "-5"])
    def test_invalid_number_is_rejected_with_row_and_field(self, tmp_path, field, value):
        row = {"Acronym": "LOKARE", "NavClassValue": 2, "NavClassName": "CAUTION", "Category": "c",
               "RiskMultiplier": 3.0, "BufferMeters": 10, "IsTraversable": True, "Description": "d"}
        row[field] = value
        good = ["WRECKS", 3, "DANGEROUS", "hazard", 9.0, 50, False, "w"]
        p = _write_csv(tmp_path / "c.csv", [good, [row[h] for h in HEADER]])
        with pytest.raises(ValueError, match=rf"row 3.*{field}"):
            S57Classifier(csv_path=p)

    def test_zero_is_accepted(self, tmp_path):
        p = _write_csv(tmp_path / "c.csv", [["LOKARE", 0, "INFORMATIONAL", "c", 0, 0, True, "d"]])
        info = S57Classifier(csv_path=p).get_classification("LOKARE")
        assert info["risk_multiplier"] == 0.0 and info["buffer_meters"] == 0.0

    def test_rejected_file_leaves_default_classes_unchanged(self, tmp_path):
        before = dict(S57Classifier._DEFAULT_CLASSIFICATION_DB)
        p = _write_csv(tmp_path / "c.csv", [["BRGARE", 3, "DANGEROUS", "s", "nan", 0, False, "d"]])
        with pytest.raises(ValueError):
            S57Classifier(csv_path=p)
        assert S57Classifier._DEFAULT_CLASSIFICATION_DB == before
        assert S57Classifier().get_classification("BRGARE")["risk_multiplier"] == 100.0

    def test_all_default_classes_meet_the_rule(self):
        import math
        for acronym, entry in S57Classifier._DEFAULT_CLASSIFICATION_DB.items():
            for value in entry[2:4]:
                assert math.isfinite(value) and value >= 0, acronym
