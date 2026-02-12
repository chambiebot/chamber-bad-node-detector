"""Tests for the Xid error decoder."""

import pytest

from chamber_node_detector.xid_decoder import (
    XidSeverity,
    XidInfo,
    XID_DATABASE,
    decode_xid,
    decode_xid_strict,
    get_severity,
    is_fatal,
    requires_rma,
    affects_training,
    get_all_codes,
    get_codes_by_severity,
    get_fatal_codes,
    get_rma_codes,
    analyze_xid_errors,
    XidAnalysis,
)


class TestXidDatabase:
    """Tests for the Xid database completeness."""

    REQUIRED_CODES = [13, 31, 32, 38, 43, 45, 48, 56, 61, 62, 63, 64, 68, 69, 73, 74, 79, 119]

    def test_all_required_codes_present(self):
        for code in self.REQUIRED_CODES:
            assert code in XID_DATABASE, f"Xid {code} missing from database"

    def test_all_entries_have_required_fields(self):
        for code, info in XID_DATABASE.items():
            assert info.code == code
            assert info.name
            assert isinstance(info.severity, XidSeverity)
            assert info.description
            assert info.root_cause
            assert info.recommended_action

    def test_database_size(self):
        assert len(XID_DATABASE) == 18

    def test_to_dict_all_entries(self):
        for code, info in XID_DATABASE.items():
            d = info.to_dict()
            assert d["code"] == code
            assert d["severity"] in ("critical", "high", "medium", "low", "info")
            assert "description" in d
            assert "recommended_action" in d


class TestDecodeXid:
    def test_decode_known_code(self):
        info = decode_xid(79)
        assert info is not None
        assert info.code == 79
        assert info.name == "GPU Fell Off the Bus"
        assert info.severity == XidSeverity.CRITICAL

    def test_decode_unknown_code(self):
        assert decode_xid(999) is None

    def test_decode_xid_13(self):
        info = decode_xid(13)
        assert info is not None
        assert info.severity == XidSeverity.HIGH
        assert info.requires_reset is True

    def test_decode_xid_48(self):
        info = decode_xid(48)
        assert info is not None
        assert info.severity == XidSeverity.CRITICAL
        assert info.requires_rma is True

    def test_decode_xid_56_low_severity(self):
        info = decode_xid(56)
        assert info is not None
        assert info.severity == XidSeverity.LOW
        assert info.affects_training is False

    def test_decode_xid_62_medium(self):
        info = decode_xid(62)
        assert info is not None
        assert info.severity == XidSeverity.MEDIUM
        assert info.requires_reset is False

    def test_decode_xid_119(self):
        info = decode_xid(119)
        assert info is not None
        assert info.severity == XidSeverity.HIGH


class TestDecodeXidStrict:
    def test_known_code(self):
        info = decode_xid_strict(79)
        assert info.code == 79

    def test_unknown_code_raises(self):
        with pytest.raises(ValueError, match="Unknown Xid"):
            decode_xid_strict(999)


class TestGetSeverity:
    def test_critical_codes(self):
        for code in [31, 32, 38, 43, 45, 48, 61, 79]:
            assert get_severity(code) == XidSeverity.CRITICAL

    def test_high_codes(self):
        for code in [13, 63, 69, 73, 74, 119]:
            assert get_severity(code) == XidSeverity.HIGH

    def test_medium_codes(self):
        for code in [62, 64]:
            assert get_severity(code) == XidSeverity.MEDIUM

    def test_low_codes(self):
        for code in [56, 68]:
            assert get_severity(code) == XidSeverity.LOW

    def test_unknown_returns_info(self):
        assert get_severity(999) == XidSeverity.INFO


class TestIsFatal:
    def test_fatal_codes(self):
        assert is_fatal(79) is True
        assert is_fatal(48) is True
        assert is_fatal(31) is True
        assert is_fatal(43) is True

    def test_non_fatal_codes(self):
        assert is_fatal(62) is False
        assert is_fatal(64) is False
        assert is_fatal(56) is False

    def test_unknown_code(self):
        assert is_fatal(999) is False


class TestRequiresRma:
    def test_rma_codes(self):
        assert requires_rma(48) is True
        assert requires_rma(79) is True

    def test_non_rma_codes(self):
        assert requires_rma(13) is False
        assert requires_rma(62) is False

    def test_unknown_code(self):
        assert requires_rma(999) is False


class TestAffectsTraining:
    def test_training_affecting(self):
        assert affects_training(79) is True
        assert affects_training(48) is True
        assert affects_training(13) is True

    def test_non_training_affecting(self):
        assert affects_training(56) is False
        assert affects_training(68) is False
        assert affects_training(62) is False

    def test_unknown_assumed_affecting(self):
        assert affects_training(999) is True


class TestGetCodes:
    def test_get_all_codes(self):
        codes = get_all_codes()
        assert len(codes) == 18
        assert codes == sorted(codes)

    def test_get_codes_by_severity_critical(self):
        codes = get_codes_by_severity(XidSeverity.CRITICAL)
        assert 79 in codes
        assert 48 in codes
        assert 56 not in codes

    def test_get_fatal_codes(self):
        codes = get_fatal_codes()
        assert 79 in codes
        assert 62 not in codes

    def test_get_rma_codes(self):
        codes = get_rma_codes()
        assert 48 in codes
        assert 79 in codes
        assert len(codes) >= 2


class TestAnalyzeXidErrors:
    def test_empty_errors(self):
        result = analyze_xid_errors({})
        assert result.worst_severity == XidSeverity.INFO
        assert result.fatal_count == 0
        assert result.rma_recommended is False
        assert "No Xid errors" in result.summary

    def test_single_critical(self):
        result = analyze_xid_errors({79: 1})
        assert result.worst_severity == XidSeverity.CRITICAL
        assert result.fatal_count == 1
        assert result.rma_recommended is True
        assert len(result.decoded_errors) == 1

    def test_multiple_errors(self):
        result = analyze_xid_errors({13: 3, 62: 1, 79: 1})
        assert result.worst_severity == XidSeverity.CRITICAL
        assert result.rma_recommended is True
        assert len(result.decoded_errors) == 3
        assert "5 Xid error(s)" in result.summary
        assert "3 unique code(s)" in result.summary

    def test_medium_only(self):
        result = analyze_xid_errors({62: 2, 64: 1})
        assert result.worst_severity == XidSeverity.MEDIUM
        assert result.fatal_count == 0
        assert result.rma_recommended is False

    def test_unknown_code_handled(self):
        result = analyze_xid_errors({999: 1})
        assert len(result.decoded_errors) == 1
        assert result.decoded_errors[0]["name"] == "Unknown"

    def test_to_dict(self):
        result = analyze_xid_errors({48: 2, 79: 1})
        d = result.to_dict()
        assert d["worst_severity"] == "critical"
        assert d["fatal_count"] == 3
        assert d["rma_recommended"] is True
        assert len(d["decoded_errors"]) == 2

    def test_fatal_count_sums_correctly(self):
        result = analyze_xid_errors({79: 3, 48: 2})
        assert result.fatal_count == 5
