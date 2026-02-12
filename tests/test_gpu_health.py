"""Tests for GPU health checks."""

import pytest
from unittest.mock import patch, MagicMock

from chamber_node_detector.gpu_health import (
    GPUInfo,
    GPUHealthStatus,
    evaluate_gpu_health,
    classify_xid_severity,
    parse_xid_errors,
    _safe_float,
    _safe_int,
    CRITICAL_XIDS,
    HIGH_XIDS,
    MEDIUM_XIDS,
    XID_DESCRIPTIONS,
    check_nvidia_smi_responsive,
    get_gpu_count,
    query_gpu_info,
    get_recent_xid_errors,
    run_gpu_health_check,
)


class TestSafeFloat:
    def test_normal_value(self):
        assert _safe_float("72.5") == 72.5

    def test_value_with_units(self):
        assert _safe_float("300.5 W") == 300.5

    def test_na_value(self):
        assert _safe_float("[N/A]") == 0.0

    def test_not_supported(self):
        assert _safe_float("[Not Supported]") == 0.0

    def test_empty(self):
        assert _safe_float("") == 0.0

    def test_none(self):
        assert _safe_float(None) == 0.0

    def test_custom_default(self):
        assert _safe_float("[N/A]", -1.0) == -1.0


class TestSafeInt:
    def test_normal_value(self):
        assert _safe_int("42") == 42

    def test_na_value(self):
        assert _safe_int("[N/A]") == 0

    def test_empty(self):
        assert _safe_int("") == 0

    def test_none(self):
        assert _safe_int(None) == 0


class TestXidClassification:
    def test_critical_xids(self):
        for xid in CRITICAL_XIDS:
            assert classify_xid_severity(xid) == "critical"

    def test_high_xids(self):
        for xid in HIGH_XIDS:
            assert classify_xid_severity(xid) == "high"

    def test_medium_xids(self):
        for xid in MEDIUM_XIDS:
            assert classify_xid_severity(xid) == "medium"

    def test_unknown_xid(self):
        assert classify_xid_severity(999) == "low"

    def test_all_critical_xids_have_descriptions(self):
        for xid in CRITICAL_XIDS:
            assert xid in XID_DESCRIPTIONS

    def test_xid_79_is_critical(self):
        assert classify_xid_severity(79) == "critical"

    def test_xid_48_is_critical(self):
        assert classify_xid_severity(48) == "critical"

    def test_xid_95_is_critical(self):
        assert classify_xid_severity(95) == "critical"


class TestParseXidErrors:
    def test_parse_single_xid(self):
        dmesg = "NVRM: Xid (PCI:0000:3b:00): 79, pid=1234, GPU has fallen off the bus"
        result = parse_xid_errors(dmesg)
        assert 79 in result
        assert result[79] == 1

    def test_parse_multiple_xids(self):
        dmesg = (
            "NVRM: Xid (PCI:0000:3b:00): 48, ECC error\n"
            "NVRM: Xid (PCI:0000:3b:00): 48, ECC error\n"
            "NVRM: Xid (PCI:0000:3b:00): 79, GPU fell off bus\n"
        )
        result = parse_xid_errors(dmesg)
        assert result[48] == 2
        assert result[79] == 1

    def test_parse_no_xids(self):
        dmesg = "Normal kernel log output with no Xid errors"
        result = parse_xid_errors(dmesg)
        assert result == {}

    def test_parse_empty(self):
        result = parse_xid_errors("")
        assert result == {}


class TestEvaluateGPUHealth:
    def _make_gpu(self, **kwargs) -> GPUInfo:
        defaults = {
            "gpu_id": 0,
            "name": "NVIDIA A100-SXM4-80GB",
            "temperature_gpu": 65.0,
            "power_draw": 250.0,
            "power_limit": 400.0,
            "clock_sm": 1410,
            "clock_sm_max": 1410,
            "utilization_gpu": 95.0,
            "pcie_link_width": 16,
            "pcie_link_width_max": 16,
            "pcie_link_gen": 4,
            "pcie_link_gen_max": 4,
        }
        defaults.update(kwargs)
        return GPUInfo(**defaults)

    def test_healthy_gpu(self):
        gpu = self._make_gpu()
        result = evaluate_gpu_health(gpu)
        assert result.status == GPUHealthStatus.HEALTHY
        assert len(result.issues) == 0

    def test_uncorrectable_ecc_critical(self):
        gpu = self._make_gpu(ecc_dbe_volatile=1)
        result = evaluate_gpu_health(gpu)
        assert result.status == GPUHealthStatus.CRITICAL
        assert any("Uncorrectable ECC" in i for i in result.issues)

    def test_high_correctable_ecc_degraded(self):
        gpu = self._make_gpu(ecc_sbe_volatile=150)
        result = evaluate_gpu_health(gpu)
        assert result.status == GPUHealthStatus.DEGRADED
        assert any("correctable ECC" in i for i in result.issues)

    def test_critical_temperature(self):
        gpu = self._make_gpu(temperature_gpu=92.0)
        result = evaluate_gpu_health(gpu)
        assert result.status == GPUHealthStatus.CRITICAL
        assert any("critical" in i.lower() and "temperature" in i.lower() for i in result.issues)

    def test_high_temperature(self):
        gpu = self._make_gpu(temperature_gpu=87.0)
        result = evaluate_gpu_health(gpu)
        assert result.status == GPUHealthStatus.UNHEALTHY

    def test_elevated_temperature(self):
        gpu = self._make_gpu(temperature_gpu=81.0)
        result = evaluate_gpu_health(gpu)
        assert result.status == GPUHealthStatus.DEGRADED

    def test_power_near_limit(self):
        gpu = self._make_gpu(power_draw=390.0, power_limit=400.0)
        result = evaluate_gpu_health(gpu)
        assert result.status == GPUHealthStatus.DEGRADED
        assert any("Power" in i for i in result.issues)

    def test_clock_throttled(self):
        gpu = self._make_gpu(clock_sm=800, clock_sm_max=1410, utilization_gpu=90.0)
        result = evaluate_gpu_health(gpu)
        assert result.status == GPUHealthStatus.DEGRADED
        assert any("throttled" in i.lower() for i in result.issues)

    def test_hw_throttle_reasons(self):
        gpu = self._make_gpu(throttle_reasons=["hw_thermal_slowdown"])
        result = evaluate_gpu_health(gpu)
        assert result.status == GPUHealthStatus.UNHEALTHY

    def test_pcie_width_degraded(self):
        gpu = self._make_gpu(pcie_link_width=8, pcie_link_width_max=16)
        result = evaluate_gpu_health(gpu)
        assert result.status == GPUHealthStatus.DEGRADED
        assert any("PCIe link width" in i for i in result.issues)

    def test_pcie_gen_degraded(self):
        gpu = self._make_gpu(pcie_link_gen=3, pcie_link_gen_max=4)
        result = evaluate_gpu_health(gpu)
        assert result.status == GPUHealthStatus.DEGRADED

    def test_retired_pages_dbe(self):
        gpu = self._make_gpu(retired_pages_dbe=5)
        result = evaluate_gpu_health(gpu)
        assert result.status == GPUHealthStatus.UNHEALTHY

    def test_xid_critical(self):
        gpu = self._make_gpu()
        xid_errors = {79: 1}
        result = evaluate_gpu_health(gpu, xid_errors)
        assert result.status == GPUHealthStatus.CRITICAL
        assert 79 in result.xid_errors

    def test_xid_high(self):
        gpu = self._make_gpu()
        xid_errors = {13: 2}
        result = evaluate_gpu_health(gpu, xid_errors)
        assert result.status == GPUHealthStatus.UNHEALTHY

    def test_xid_medium(self):
        gpu = self._make_gpu()
        xid_errors = {64: 1}
        result = evaluate_gpu_health(gpu, xid_errors)
        assert result.status == GPUHealthStatus.DEGRADED

    def test_multiple_issues_worst_wins(self):
        """When multiple issues present, worst severity should win."""
        gpu = self._make_gpu(
            temperature_gpu=82.0,  # DEGRADED
            ecc_dbe_volatile=1,    # CRITICAL
        )
        result = evaluate_gpu_health(gpu)
        assert result.status == GPUHealthStatus.CRITICAL
        assert len(result.issues) >= 2

    def test_to_dict(self):
        gpu = self._make_gpu()
        result = evaluate_gpu_health(gpu)
        d = result.to_dict()
        assert "gpu_id" in d
        assert "status" in d
        assert d["status"] == "healthy"
        assert "issues" in d


class TestNvidiaSmiCommands:
    @patch("chamber_node_detector.gpu_health._run_cmd")
    def test_check_responsive_success(self, mock_cmd):
        mock_cmd.return_value = "1"
        assert check_nvidia_smi_responsive() is True

    @patch("chamber_node_detector.gpu_health._run_cmd")
    def test_check_responsive_failure(self, mock_cmd):
        mock_cmd.return_value = None
        assert check_nvidia_smi_responsive() is False

    @patch("chamber_node_detector.gpu_health._run_cmd")
    def test_get_gpu_count(self, mock_cmd):
        mock_cmd.return_value = "8"
        assert get_gpu_count() == 8

    @patch("chamber_node_detector.gpu_health._run_cmd")
    def test_get_gpu_count_failure(self, mock_cmd):
        mock_cmd.return_value = None
        assert get_gpu_count() == 0

    @patch("chamber_node_detector.gpu_health._run_cmd")
    def test_query_gpu_info_parses_csv(self, mock_cmd):
        # 29 fields
        csv_line = (
            "0, NVIDIA A100-SXM4-80GB, GPU-abc-123, "
            "65, 50, 250.00, 400.00, "
            "1410, 1410, 1215, 1215, "
            "95, 50, 40000, 81920, "
            "0, 0, 0, 0, "
            "0, 0, "
            "4, 16, 4, 16, "
            "Not Active, Not Active, Not Active, "
            "[N/A]"
        )
        mock_cmd.return_value = csv_line
        gpus = query_gpu_info()
        assert len(gpus) == 1
        assert gpus[0].gpu_id == 0
        assert gpus[0].name == "NVIDIA A100-SXM4-80GB"
        assert gpus[0].temperature_gpu == 65.0
        assert gpus[0].pcie_link_width == 16

    @patch("chamber_node_detector.gpu_health._run_cmd")
    def test_query_gpu_info_failure(self, mock_cmd):
        mock_cmd.return_value = None
        assert query_gpu_info() == []


class TestRunGPUHealthCheck:
    @patch("chamber_node_detector.gpu_health.get_recent_xid_errors")
    @patch("chamber_node_detector.gpu_health.query_gpu_info")
    @patch("chamber_node_detector.gpu_health.check_nvidia_smi_responsive")
    def test_full_check_healthy(self, mock_responsive, mock_query, mock_xid):
        mock_responsive.return_value = True
        mock_query.return_value = [
            GPUInfo(gpu_id=0, name="A100", temperature_gpu=65, clock_sm=1410, clock_sm_max=1410,
                    pcie_link_width=16, pcie_link_width_max=16, pcie_link_gen=4, pcie_link_gen_max=4)
        ]
        mock_xid.return_value = {}
        result = run_gpu_health_check()
        assert len(result) == 1
        assert result[0].status == GPUHealthStatus.HEALTHY

    @patch("chamber_node_detector.gpu_health.check_nvidia_smi_responsive")
    def test_full_check_unresponsive(self, mock_responsive):
        mock_responsive.return_value = False
        result = run_gpu_health_check()
        assert len(result) == 1
        assert result[0].status == GPUHealthStatus.UNREACHABLE
