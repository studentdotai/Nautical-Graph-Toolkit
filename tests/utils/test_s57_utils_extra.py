"""Additional unit tests for utils.s57_utils (lookups, property conversion, NOAA cache/validation).

No network access: NoaaDatabase is pointed at tmp_path so the package data dir is never touched.
"""

import logging
from datetime import datetime

import pandas as pd
import pytest

from nautical_graph_toolkit.utils.s57_utils import NoaaChart, NoaaDatabase, S57Utils


@pytest.fixture(scope="module")
def s57():
    return S57Utils()


class TestLookups:
    def test_attribute_name_case_insensitive(self, s57):
        assert s57.get_attribute_name("NATSUR") == s57.get_attribute_name("natsur")
        assert s57.get_attribute_name("NATSUR")

    def test_attribute_name_unknown(self, s57, caplog):
        with caplog.at_level(logging.WARNING):
            assert s57.get_attribute_name("ZZZZZZ") is None
        assert "not found" in caplog.text

    def test_attribute_type_and_by_type(self, s57):
        t = s57.get_attribute_type("NATSUR")
        assert t in {"E", "L", "I", "F", "S", "A"}
        assert "natsur" in s57.get_attributes_by_type(t)
        assert s57.get_attribute_type("ZZZZZZ") is None
        assert s57.get_attributes_by_type("?") == []

    def test_object_class_name(self, s57):
        assert s57.get_object_class_name("SOUNDG")
        assert s57.get_object_class_name("nope99") is None

    def test_frames_exposed(self, s57):
        assert not s57.get_objects_df().empty
        assert not s57.get_properties_df().empty

    def test_missing_csv_raises(self, tmp_path, monkeypatch):
        monkeypatch.setattr(S57Utils, "_s57_attributes_df", None)
        monkeypatch.setattr(S57Utils, "_s57_objects_df", None)
        inst = S57Utils.__new__(S57Utils)
        inst._data_dir = tmp_path
        with pytest.raises(FileNotFoundError):
            inst._load_attributes_df()
        with pytest.raises(FileNotFoundError):
            inst._load_objects_df()

    def test_missing_properties_csv_raises(self, tmp_path, monkeypatch):
        monkeypatch.setattr(S57Utils, "_s57_properties_df", None)
        inst = S57Utils.__new__(S57Utils)
        inst._data_dir = tmp_path
        with pytest.raises(FileNotFoundError):
            inst._load_properties_df()

    def test_malformed_properties_csv_reraises(self, tmp_path, monkeypatch):
        monkeypatch.setattr(S57Utils, "_s57_properties_df", None)
        (tmp_path / "s57attributes.csv").write_text("wrong,cols\n1,2\n")
        (tmp_path / "s57expectedinput.csv").write_text("Code,ID\n1,1\n")
        inst = S57Utils.__new__(S57Utils)
        inst._data_dir = tmp_path
        with pytest.raises(ValueError):
            inst._load_properties_df()


class TestParseStringValue:
    def test_complex(self):
        assert S57Utils._parse_s57_string_value("(1:4,1)") == "4,1"

    def test_plain(self):
        assert S57Utils._parse_s57_string_value("4,1") == "4,1"


class TestPropertiesConvert:
    """Pick real enumerated rows from the shipped tables rather than hard-coding meanings."""

    @pytest.fixture(scope="class")
    def enum_case(self, s57):
        df = s57.get_properties_df()
        e = df[df["Attributetype"] == "E"]
        acr = e["Acronym"].iloc[0]
        rows = e[e["Acronym"] == acr]
        return acr, int(rows["ID"].iloc[0]), rows["Meaning"].iloc[0], rows

    def test_none_and_empty(self, s57):
        assert s57.s57_properties_convert("NATSUR", None) is None
        assert s57.s57_properties_convert("NATSUR", []) is None
        assert s57.s57_properties_convert("NATSUR", -2147483648) is None

    def test_unknown_acronym_returns_input(self, s57):
        assert s57.s57_properties_convert("NOPE99", 5) == 5

    def test_free_text_passthrough(self, s57, monkeypatch):
        # The shipped table has no type-S rows with expected-input IDs, so inject one.
        df = pd.concat([s57.get_properties_df(),
                        pd.DataFrame([{"Acronym": "OBJNAM", "Attributetype": "S", "ID": 1, "Meaning": "x"}])])
        monkeypatch.setattr(S57Utils, "_s57_properties_df", df)
        assert s57.s57_properties_convert("OBJNAM", "free text") == "free text"

    def test_single_int(self, s57, enum_case):
        acr, id_, meaning, _ = enum_case
        assert s57.s57_properties_convert(acr, id_) == meaning
        assert s57.s57_properties_convert(acr.lower(), id_) == meaning
        assert s57.s57_properties_convert(acr, id_, prop_mixed=True) == f"{meaning} ({id_})"

    def test_string_and_list_forms(self, s57, enum_case):
        acr, id_, meaning, rows = enum_case
        assert s57.s57_properties_convert(acr, str(id_)) == meaning
        assert s57.s57_properties_convert(acr, [id_]) == meaning
        ids = [int(x) for x in rows["ID"].iloc[:2]]
        if len(ids) == 2:
            out = s57.s57_properties_convert(acr, ",".join(map(str, ids)))
            assert isinstance(out, list) and len(out) == 2
            assert s57.s57_properties_convert(acr, [f"{ids[0]},{ids[1]}"]) == out

    def test_complex_string_form(self, s57, enum_case):
        acr, id_, meaning, _ = enum_case
        assert s57.s57_properties_convert(acr, f"(1:{id_})") == meaning

    def test_unknown_id_and_non_numeric(self, s57, enum_case):
        acr, *_ = enum_case
        assert s57.s57_properties_convert(acr, 99999) == "99999"
        assert s57.s57_properties_convert(acr, "abc", debug=True) == "abc"

    def test_empty_string_returns_input(self, s57, enum_case):
        acr, *_ = enum_case
        assert s57.s57_properties_convert(acr, "") == ""

    def test_unhandled_type_passthrough(self, s57, enum_case):
        acr, *_ = enum_case
        d = {"a": 1}
        assert s57.s57_properties_convert(acr, d) is d

    def test_plain_integer_attribute_returned_unconverted(self, s57):
        df = s57.get_properties_df()
        ints = df[df["Attributetype"].isin(["I", "F"])]
        if ints.empty:
            pytest.skip("no I/F attributes with expected-input rows")
        acr = ints["Acronym"].iloc[0]
        assert s57.s57_properties_convert(acr, 7) == 7


class TestNoaaChart:
    def _rec(self, **kw):
        base = {"ENC_Name": "US5CA11M", "Edition": 3, "Update": 1,
                "Update_Application_Date": "01/31/2024", "Issue_Date": "02/15/2024", "CGDs": "11"}
        base.update(kw)
        return base

    def test_parses_us_dates(self):
        c = NoaaChart.model_validate(self._rec())
        assert c.issue_date == datetime(2024, 2, 15)
        assert c.enc_name == "US5CA11M"

    def test_datetime_passthrough(self):
        c = NoaaChart.model_validate(self._rec(Issue_Date=datetime(2020, 1, 1)))
        assert c.issue_date == datetime(2020, 1, 1)

    def test_bad_date_becomes_none_then_fails_required_field(self):
        with pytest.raises(Exception):
            NoaaChart.model_validate(self._rec(Issue_Date="not a date"))

    def test_cgds_optional(self):
        rec = self._rec()
        rec.pop("CGDs")
        assert NoaaChart.model_validate(rec).cgds is None


class TestNoaaDatabase:
    @pytest.fixture
    def db(self, tmp_path):
        d = NoaaDatabase.__new__(NoaaDatabase)  # skip __init__: it mkdirs the package data dir
        d._data_dir = tmp_path
        d.df = None
        d.url = "http://invalid.invalid"
        return d

    @pytest.fixture
    def frame(self):
        df = pd.DataFrame({
            "Num": [1, 2],
            "ENC_Name": ["US5CA11M", "BAD"],
            "Edition": [3, 1], "Update": [1, 0],
            "Update_Application_Date": ["01/31/2024", "garbage"],
            "Issue_Date": ["02/15/2024", "garbage"],
            "CGDs": ["11", "11"],
        }).set_index("Num")
        return df

    def test_init_sets_up_session(self, tmp_path, monkeypatch):
        monkeypatch.setattr("nautical_graph_toolkit.utils.s57_utils.Path.mkdir", lambda *a, **k: None)
        d = NoaaDatabase()
        assert "User-Agent" in d.session.headers
        assert d.df is None

    def test_save_and_load_cache(self, db, frame):
        db.df = frame
        db.save_to_csv()
        assert (db._data_dir / "noaa_database.csv").exists()
        db.save_to_csv("custom")
        assert (db._data_dir / "custom.csv").exists()
        db.df = None
        loaded = db.get_dataframe()
        assert list(loaded["ENC_Name"]) == ["US5CA11M", "BAD"]

    def test_save_io_error_reraises(self, db, frame, monkeypatch):
        db.df = frame
        monkeypatch.setattr(pd.DataFrame, "to_csv", lambda *a, **k: (_ for _ in ()).throw(IOError("disk")))
        with pytest.raises(IOError):
            db.save_to_csv()

    def test_corrupt_cache_falls_through_to_scrape(self, db, frame, monkeypatch):
        (db._data_dir / "noaa_database.csv").write_text("no,num,column\n1,2,3\n")
        monkeypatch.setattr(db, "_scrape_enc_data", lambda: setattr(db, "df", frame))
        assert db.get_dataframe() is frame

    def test_force_refresh_scrapes(self, db, frame, monkeypatch):
        db.df = frame
        db.save_to_csv()
        called = []
        monkeypatch.setattr(db, "_scrape_enc_data", lambda: called.append(1) or setattr(db, "df", frame))
        db.get_dataframe(force_refresh=True)
        assert called == [1]

    def test_get_charts_skips_invalid_rows(self, db, frame, monkeypatch):
        monkeypatch.setattr(db, "get_dataframe", lambda force_refresh=False: frame)
        charts = db.get_charts()
        assert [c.enc_name for c in charts] == ["US5CA11M"]
        out = db.get_charts(as_dataframe=True)
        assert list(out["enc_name"]) == ["US5CA11M"]

    def test_get_charts_none_dataframe(self, db, monkeypatch):
        monkeypatch.setattr(db, "get_dataframe", lambda force_refresh=False: None)
        assert db.get_charts() == []
        assert db.get_charts(as_dataframe=True).empty

    def test_get_charts_all_invalid_dataframe(self, db, frame, monkeypatch):
        monkeypatch.setattr(db, "get_dataframe", lambda force_refresh=False: frame.iloc[[1]])
        assert db.get_charts(as_dataframe=True).empty
