"""Unit tests for utils.logging_utils."""

import io
import logging
import sys

import pytest

from nautical_graph_toolkit.utils import logging_utils as lu

ASCII_KEYS = {"OK", "FAIL", "WARN", "INFO", "ARROW"}


class _Stream:
    def __init__(self, encoding):
        self.encoding = encoding


class TestStatusIcons:
    def test_windows_forces_ascii(self, monkeypatch):
        monkeypatch.setattr(lu.os, "name", "nt")
        icons = lu.get_status_icons()
        assert set(icons) == ASCII_KEYS
        assert icons["OK"] == "[+]"

    def test_utf8_terminal_gets_unicode(self, monkeypatch):
        monkeypatch.setattr(lu.os, "name", "posix")
        monkeypatch.setattr(sys, "stdout", _Stream("utf-8"))
        assert lu.get_status_icons()["OK"] == "✓"

    def test_ascii_terminal_falls_back(self, monkeypatch):
        monkeypatch.setattr(lu.os, "name", "posix")
        monkeypatch.setattr(sys, "stdout", _Stream("ascii"))
        assert lu.get_status_icons()["FAIL"] == "[x]"

    def test_no_stdout_falls_back(self, monkeypatch):
        monkeypatch.setattr(lu.os, "name", "posix")
        monkeypatch.setattr(sys, "stdout", None)
        assert lu.get_status_icons()["WARN"] == "[!]"

    def test_module_constant(self):
        assert set(lu.ICONS) == ASCII_KEYS


def _record(msg="héllo ✓"):
    return logging.LogRecord("t", logging.INFO, __file__, 1, msg, None, None)


class TestSafeStreamHandler:
    def test_normal_emit(self):
        s = io.StringIO()
        h = lu.SafeStreamHandler(s)
        h.emit(_record("plain"))
        assert s.getvalue() == "plain\n"

    def test_unicode_error_is_replaced(self):
        raw = io.BytesIO()
        s = io.TextIOWrapper(raw, encoding="ascii", errors="strict")
        h = lu.SafeStreamHandler(s)
        h.emit(_record("ok ✓"))
        s.flush()
        assert raw.getvalue() == b"ok ?\n"

    def test_unrecoverable_error_goes_to_handle_error(self, monkeypatch):
        class Boom(io.StringIO):
            def write(self, _):
                raise OSError("closed")

        h = lu.SafeStreamHandler(Boom())
        seen = []
        monkeypatch.setattr(h, "handleError", lambda r: seen.append(r))
        h.emit(_record("x"))
        assert len(seen) == 1

    def test_fallback_failure_goes_to_handle_error(self, monkeypatch):
        class Bad(io.StringIO):
            encoding = "ascii"

            def write(self, _):
                raise UnicodeEncodeError("ascii", "x", 0, 1, "nope")

        h = lu.SafeStreamHandler(Bad())
        seen = []
        monkeypatch.setattr(h, "handleError", lambda r: seen.append(r))
        h.emit(_record("x"))
        assert len(seen) == 1


class TestGetSafeLogger:
    @pytest.fixture(autouse=True)
    def _cleanup(self):
        yield
        logging.getLogger("ngt.test.logger").handlers.clear()

    def test_default_handler_and_level(self):
        lg = lu.get_safe_logger("ngt.test.logger", level=logging.DEBUG)
        assert lg.level == logging.DEBUG
        assert len(lg.handlers) == 1
        assert isinstance(lg.handlers[0], lu.SafeStreamHandler)

    def test_replaces_existing_handlers_and_accepts_custom(self):
        lu.get_safe_logger("ngt.test.logger")
        custom = logging.NullHandler()
        lg = lu.get_safe_logger("ngt.test.logger", handler=custom)
        assert lg.handlers == [custom]
