"""Tests for the health collector daemon."""

import pytest
from unittest.mock import patch, MagicMock
import time

from chamber_node_detector.collector import (
    CollectorConfig,
    HealthCollector,
)
from chamber_node_detector.gpu_health import GPUInfo, GPUHealthStatus
from chamber_node_detector.node_health import NodeHealthInfo, NodeHealthStatus
from chamber_node_detector.network_health import NetworkHealthInfo, NetworkHealthStatus
from chamber_node_detector.remediation import RemediationConfig


class TestCollectorConfig:
    def test_default_config(self):
        config = CollectorConfig()
        assert config.check_interval == 30
        assert config.history_size == 1000

    @patch.dict("os.environ", {
        "CHECK_INTERVAL": "15",
        "HISTORY_SIZE": "500",
        "REMEDIATION_ENABLED": "true",
        "HEALTH_SCORE_CORDON_THRESHOLD": "50",
        "HEALTH_SCORE_DRAIN_THRESHOLD": "20",
        "ALERT_WEBHOOK_URL": "https://hooks.slack.com/test",
        "CHAMBER_API_URL": "https://api.test.usechamber.io",
        "LOG_LEVEL": "DEBUG",
    })
    def test_from_env(self):
        config = CollectorConfig.from_env()
        assert config.check_interval == 15
        assert config.history_size == 500
        assert config.remediation is not None
        assert config.remediation.enabled is True
        assert config.remediation.cordon_threshold == 50.0
        assert config.remediation.drain_threshold == 20.0
        assert config.remediation.alert_webhook_url == "https://hooks.slack.com/test"
        assert config.log_level == "DEBUG"


class TestHealthCollector:
    def _make_collector(self) -> HealthCollector:
        config = CollectorConfig(
            check_interval=1,
            remediation=RemediationConfig(enabled=False),
        )
        return HealthCollector(config)

    @patch("chamber_node_detector.collector.run_network_health_check")
    @patch("chamber_node_detector.collector.run_node_health_check")
    @patch("chamber_node_detector.collector.run_gpu_health_check")
    def test_run_check(self, mock_gpu, mock_node, mock_network):
        mock_gpu.return_value = [
            GPUInfo(gpu_id=0, temperature_gpu=65.0, pcie_link_width=16,
                    pcie_link_width_max=16, pcie_link_gen=4, pcie_link_gen_max=4)
        ]
        mock_node.return_value = NodeHealthInfo(
            node_name="test-node",
            status=NodeHealthStatus.HEALTHY,
            kubelet_healthy=True,
            device_plugin_healthy=True,
        )
        mock_network.return_value = NetworkHealthInfo(status=NetworkHealthStatus.HEALTHY)

        collector = self._make_collector()
        score = collector.run_check()

        assert score.overall_score == 100.0
        assert score.category == "healthy"
        assert collector.latest_score is not None
        assert len(collector.latest_gpus) == 1

    @patch("chamber_node_detector.collector.run_network_health_check")
    @patch("chamber_node_detector.collector.run_node_health_check")
    @patch("chamber_node_detector.collector.run_gpu_health_check")
    def test_history_accumulates(self, mock_gpu, mock_node, mock_network):
        mock_gpu.return_value = [GPUInfo(gpu_id=0, temperature_gpu=65.0,
                                         pcie_link_width=16, pcie_link_width_max=16)]
        mock_node.return_value = NodeHealthInfo(
            status=NodeHealthStatus.HEALTHY, kubelet_healthy=True, device_plugin_healthy=True)
        mock_network.return_value = NetworkHealthInfo(status=NetworkHealthStatus.HEALTHY)

        collector = self._make_collector()
        collector.run_check()
        collector.run_check()
        collector.run_check()

        history = collector.get_history()
        assert len(history) == 3

    @patch("chamber_node_detector.collector.run_network_health_check")
    @patch("chamber_node_detector.collector.run_node_health_check")
    @patch("chamber_node_detector.collector.run_gpu_health_check")
    def test_start_stop(self, mock_gpu, mock_node, mock_network):
        mock_gpu.return_value = [GPUInfo(gpu_id=0, temperature_gpu=65.0,
                                         pcie_link_width=16, pcie_link_width_max=16)]
        mock_node.return_value = NodeHealthInfo(
            status=NodeHealthStatus.HEALTHY, kubelet_healthy=True, device_plugin_healthy=True)
        mock_network.return_value = NetworkHealthInfo(status=NetworkHealthStatus.HEALTHY)

        collector = self._make_collector()
        collector.start()
        assert collector._running is True
        time.sleep(0.1)
        collector.stop()
        assert collector._running is False

    def test_get_alerts_empty(self):
        collector = self._make_collector()
        assert collector.get_alerts() == []
