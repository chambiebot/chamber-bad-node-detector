"""Tests for the anomaly scorer."""

import pytest

from chamber_node_detector.anomaly_scorer import (
    HealthScore,
    score_category,
    score_gpu_health,
    score_node_health,
    score_network_health,
    score_straggler,
    compute_health_score,
)
from chamber_node_detector.gpu_health import GPUInfo, GPUHealthStatus
from chamber_node_detector.node_health import NodeHealthInfo, NodeHealthStatus
from chamber_node_detector.network_health import (
    NetworkHealthInfo,
    NetworkHealthStatus,
    NVLinkInfo,
)
from chamber_node_detector.straggler_detector import StragglerReport


class TestScoreCategory:
    def test_healthy(self):
        assert score_category(85) == "healthy"
        assert score_category(100) == "healthy"
        assert score_category(80) == "healthy"

    def test_degraded(self):
        assert score_category(65) == "degraded"
        assert score_category(79) == "degraded"
        assert score_category(60) == "degraded"

    def test_unhealthy(self):
        assert score_category(45) == "unhealthy"
        assert score_category(30) == "unhealthy"

    def test_critical(self):
        assert score_category(20) == "critical"
        assert score_category(0) == "critical"
        assert score_category(29) == "critical"


class TestScoreGPUHealth:
    def _make_gpu(self, **kwargs) -> GPUInfo:
        defaults = {
            "gpu_id": 0,
            "temperature_gpu": 65.0,
            "ecc_dbe_volatile": 0,
            "ecc_sbe_volatile": 0,
            "pcie_link_width": 16,
            "pcie_link_width_max": 16,
            "pcie_link_gen": 4,
            "pcie_link_gen_max": 4,
        }
        defaults.update(kwargs)
        return GPUInfo(**defaults)

    def test_healthy_gpu_score_100(self):
        gpus = [self._make_gpu()]
        score, _, issues = score_gpu_health(gpus)
        assert score == 100.0
        assert len(issues) == 0

    def test_no_gpus_score_0(self):
        score, _, issues = score_gpu_health([])
        assert score == 0.0
        assert len(issues) > 0

    def test_uncorrectable_ecc_heavy_penalty(self):
        gpus = [self._make_gpu(ecc_dbe_volatile=2)]
        score, _, issues = score_gpu_health(gpus)
        assert score <= 70  # 30-point ECC penalty
        assert any("uncorrectable" in i.lower() for i in issues)

    def test_high_temp_penalty(self):
        gpus = [self._make_gpu(temperature_gpu=92.0)]
        score, _, _ = score_gpu_health(gpus)
        assert score < 100.0

    def test_pcie_degraded_penalty(self):
        gpus = [self._make_gpu(pcie_link_width=8, pcie_link_width_max=16)]
        score, _, issues = score_gpu_health(gpus)
        assert score < 100.0
        assert any("PCIe" in i for i in issues)

    def test_unreachable_gpu_score_0(self):
        gpus = [GPUInfo(gpu_id=0, status=GPUHealthStatus.UNREACHABLE)]
        score, _, _ = score_gpu_health(gpus)
        assert score == 0.0

    def test_multiple_gpus_averaged(self):
        gpus = [
            self._make_gpu(gpu_id=0, temperature_gpu=92.0),
            self._make_gpu(gpu_id=1, temperature_gpu=65.0),
        ]
        score, _, _ = score_gpu_health(gpus)
        # Penalty averaged across 2 GPUs
        assert 50 < score < 100


class TestScoreNodeHealth:
    def test_healthy_node_score_100(self):
        node = NodeHealthInfo(status=NodeHealthStatus.HEALTHY, kubelet_healthy=True,
                              device_plugin_healthy=True)
        score, _, _ = score_node_health(node)
        assert score == 100.0

    def test_critical_node_low_score(self):
        node = NodeHealthInfo(
            status=NodeHealthStatus.CRITICAL,
            kubelet_healthy=False,
            device_plugin_healthy=False,
            issues=["Node not ready"],
        )
        score, _, _ = score_node_health(node)
        assert score < 30

    def test_degraded_node(self):
        node = NodeHealthInfo(status=NodeHealthStatus.DEGRADED,
                              kubelet_healthy=True, device_plugin_healthy=True)
        score, _, _ = score_node_health(node)
        assert score == 80.0


class TestScoreNetworkHealth:
    def test_healthy_network_score_100(self):
        network = NetworkHealthInfo(status=NetworkHealthStatus.HEALTHY)
        score, _, _ = score_network_health(network)
        assert score == 100.0

    def test_critical_network(self):
        network = NetworkHealthInfo(status=NetworkHealthStatus.CRITICAL)
        score, _, _ = score_network_health(network)
        assert score < 50

    def test_nvlink_errors_penalty(self):
        network = NetworkHealthInfo(
            status=NetworkHealthStatus.HEALTHY,
            nvlink_info=[NVLinkInfo(gpu_id=0, crc_flit_errors=10)],
        )
        score, _, _ = score_network_health(network)
        assert score < 100.0


class TestScoreStraggler:
    def test_no_reports(self):
        score, _, _ = score_straggler([])
        assert score == 100.0

    def test_straggler_detected(self):
        reports = [StragglerReport(
            is_straggler=True,
            node_id="node1",
            gpu_id=0,
            slowdown_pct=30.0,
        )]
        score, _, issues = score_straggler(reports)
        assert score < 100.0
        assert len(issues) > 0

    def test_no_straggler(self):
        reports = [StragglerReport(is_straggler=False)]
        score, _, _ = score_straggler(reports)
        assert score == 100.0


class TestComputeHealthScore:
    def test_all_healthy(self):
        gpus = [GPUInfo(gpu_id=0, temperature_gpu=65.0, pcie_link_width=16,
                        pcie_link_width_max=16, pcie_link_gen=4, pcie_link_gen_max=4)]
        node = NodeHealthInfo(status=NodeHealthStatus.HEALTHY, kubelet_healthy=True,
                              device_plugin_healthy=True)
        network = NetworkHealthInfo(status=NetworkHealthStatus.HEALTHY)

        score = compute_health_score(gpus, node, network)
        assert score.overall_score == 100.0
        assert score.category == "healthy"
        assert len(score.all_issues) == 0

    def test_gpu_critical_drops_score(self):
        gpus = [GPUInfo(gpu_id=0, ecc_dbe_volatile=5, temperature_gpu=92.0,
                        pcie_link_width=16, pcie_link_width_max=16)]
        node = NodeHealthInfo(status=NodeHealthStatus.HEALTHY, kubelet_healthy=True,
                              device_plugin_healthy=True)
        network = NetworkHealthInfo(status=NetworkHealthStatus.HEALTHY)

        score = compute_health_score(gpus, node, network)
        assert score.overall_score < 100
        assert score.gpu_score < 100

    def test_score_has_breakdown(self):
        gpus = [GPUInfo(gpu_id=0, temperature_gpu=65.0, pcie_link_width=16,
                        pcie_link_width_max=16)]
        node = NodeHealthInfo(status=NodeHealthStatus.HEALTHY, kubelet_healthy=True,
                              device_plugin_healthy=True)
        network = NetworkHealthInfo(status=NetworkHealthStatus.HEALTHY)

        score = compute_health_score(gpus, node, network)
        assert "gpu" in score.breakdown
        assert "node" in score.breakdown
        assert "network" in score.breakdown

    def test_to_dict(self):
        score = HealthScore(
            overall_score=75.5,
            gpu_score=70.0,
            node_score=100.0,
            network_score=80.0,
            node_name="test-node",
            category="degraded",
        )
        d = score.to_dict()
        assert d["overall_score"] == 75.5
        assert d["category"] == "degraded"
        assert d["node_name"] == "test-node"
