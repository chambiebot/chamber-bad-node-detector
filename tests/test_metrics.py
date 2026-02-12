"""Tests for Prometheus metrics endpoint."""

import pytest

from chamber_node_detector.metrics import generate_metrics, _format_metric
from chamber_node_detector.anomaly_scorer import HealthScore
from chamber_node_detector.gpu_health import GPUInfo, GPUHealthStatus


class TestFormatMetric:
    def test_simple_gauge(self):
        output = _format_metric("test_metric", "A test metric", "gauge", [({}, 42.0)])
        assert "# HELP test_metric A test metric" in output
        assert "# TYPE test_metric gauge" in output
        assert "test_metric 42.0" in output

    def test_labeled_metric(self):
        output = _format_metric(
            "test_metric", "Help", "gauge",
            [({"node": "gpu-01", "gpu_id": "0"}, 65.0)],
        )
        assert 'gpu_id="0"' in output
        assert 'node="gpu-01"' in output
        assert "65.0" in output

    def test_multiple_samples(self):
        samples = [
            ({"gpu_id": "0"}, 65.0),
            ({"gpu_id": "1"}, 70.0),
        ]
        output = _format_metric("temp", "Temperature", "gauge", samples)
        assert output.count("temp{") == 2


class TestGenerateMetrics:
    def _make_score(self, **kwargs) -> HealthScore:
        defaults = {
            "overall_score": 85.0,
            "gpu_score": 90.0,
            "node_score": 80.0,
            "network_score": 95.0,
            "straggler_score": 100.0,
            "node_name": "gpu-node-01",
            "category": "healthy",
            "all_issues": [],
        }
        defaults.update(kwargs)
        return HealthScore(**defaults)

    def _make_gpu(self, gpu_id=0, **kwargs) -> GPUInfo:
        defaults = {
            "gpu_id": gpu_id,
            "name": "NVIDIA A100-SXM4-80GB",
            "uuid": f"GPU-abc-{gpu_id}",
            "temperature_gpu": 65.0,
            "power_draw": 250.0,
            "power_limit": 400.0,
            "clock_sm": 1410,
            "clock_sm_max": 1410,
            "utilization_gpu": 95.0,
            "memory_used_mb": 40000.0,
            "memory_total_mb": 81920.0,
            "ecc_sbe_volatile": 0,
            "ecc_dbe_volatile": 0,
            "pcie_link_width": 16,
            "pcie_link_width_max": 16,
        }
        defaults.update(kwargs)
        return GPUInfo(**defaults)

    def test_metrics_with_score_and_gpus(self):
        score = self._make_score()
        gpus = [self._make_gpu(0), self._make_gpu(1)]
        output = generate_metrics(score, gpus, node_name="gpu-node-01")

        assert "chamber_node_health_score" in output
        assert "chamber_gpu_temperature_celsius" in output
        assert "chamber_gpu_power_draw_watts" in output
        assert "chamber_gpu_ecc_sbe_total" in output
        assert "chamber_gpu_ecc_dbe_total" in output
        assert "chamber_gpu_clock_sm_mhz" in output
        assert "chamber_gpu_utilization_percent" in output
        assert "chamber_gpu_memory_used_bytes" in output
        assert "chamber_gpu_pcie_link_width" in output
        assert "chamber_bad_node_detector_info" in output

    def test_metrics_without_score(self):
        gpus = [self._make_gpu(0)]
        output = generate_metrics(None, gpus, node_name="node-1")
        # Should still have GPU metrics
        assert "chamber_gpu_temperature_celsius" in output
        # But no node health score
        assert "chamber_node_health_score" not in output

    def test_metrics_without_gpus(self):
        score = self._make_score()
        output = generate_metrics(score, [], node_name="node-1")
        assert "chamber_node_health_score" in output
        assert "chamber_gpu_temperature_celsius" not in output

    def test_metrics_empty(self):
        output = generate_metrics(None, [])
        # Should still have build info
        assert "chamber_bad_node_detector_info" in output

    def test_health_category_numeric(self):
        score = self._make_score(category="critical")
        output = generate_metrics(score, [], node_name="node-1")
        assert "chamber_node_health_category" in output
        # critical = 3
        assert "3" in output

    def test_component_scores(self):
        score = self._make_score()
        output = generate_metrics(score, [], node_name="node-1")
        assert "chamber_node_component_health_score" in output
        assert 'component="gpu"' in output
        assert 'component="network"' in output

    def test_issues_count(self):
        score = self._make_score(all_issues=["Issue 1", "Issue 2"])
        output = generate_metrics(score, [], node_name="node-1")
        assert "chamber_node_issues_total" in output

    def test_version_in_build_info(self):
        output = generate_metrics(None, [])
        assert 'version="2.0.0"' in output

    def test_multiple_gpus(self):
        score = self._make_score()
        gpus = [self._make_gpu(i) for i in range(4)]
        output = generate_metrics(score, gpus, node_name="node-1")
        # Should have 4 temperature entries
        assert output.count("chamber_gpu_temperature_celsius{") == 4

    def test_gpu_labels(self):
        gpus = [self._make_gpu(0, name="A100", uuid="GPU-123")]
        output = generate_metrics(None, gpus, node_name="node-1")
        assert 'gpu_name="A100"' in output
        assert 'gpu_uuid="GPU-123"' in output
