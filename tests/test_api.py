"""Tests for the FastAPI endpoints."""

import pytest
from unittest.mock import patch, MagicMock

from fastapi.testclient import TestClient

from chamber_node_detector.api import app, set_collector
from chamber_node_detector.collector import CollectorConfig, HealthCollector
from chamber_node_detector.gpu_health import GPUInfo, GPUHealthStatus
from chamber_node_detector.node_health import NodeHealthInfo, NodeHealthStatus
from chamber_node_detector.network_health import NetworkHealthInfo, NetworkHealthStatus
from chamber_node_detector.anomaly_scorer import HealthScore
from chamber_node_detector.remediation import RemediationConfig


@pytest.fixture
def mock_collector():
    """Create a mock collector with test data."""
    config = CollectorConfig(
        check_interval=30,
        remediation=RemediationConfig(enabled=False),
    )
    collector = HealthCollector(config)

    # Manually set test data
    collector._latest_gpus = [
        GPUInfo(gpu_id=0, name="A100", temperature_gpu=65.0,
                status=GPUHealthStatus.HEALTHY,
                pcie_link_width=16, pcie_link_width_max=16),
        GPUInfo(gpu_id=1, name="A100", temperature_gpu=70.0,
                status=GPUHealthStatus.HEALTHY,
                pcie_link_width=16, pcie_link_width_max=16),
    ]
    collector._latest_node = NodeHealthInfo(
        node_name="test-node",
        status=NodeHealthStatus.HEALTHY,
        kubelet_healthy=True,
        device_plugin_healthy=True,
    )
    collector._latest_network = NetworkHealthInfo(
        status=NetworkHealthStatus.HEALTHY,
    )
    collector._latest_score = HealthScore(
        overall_score=95.0,
        gpu_score=100.0,
        node_score=100.0,
        network_score=100.0,
        node_name="test-node",
        category="healthy",
    )

    set_collector(collector)
    return collector


@pytest.fixture
def client(mock_collector):
    """Create a test client."""
    return TestClient(app)


class TestHealthEndpoint:
    def test_health_check(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["service"] == "chamber-bad-node-detector"


class TestStatusEndpoint:
    def test_get_status(self, client):
        response = client.get("/api/v1/status")
        assert response.status_code == 200
        data = response.json()
        assert "health_score" in data
        assert "gpus" in data
        assert "node" in data
        assert "network" in data
        assert data["health_score"]["overall_score"] == 95.0

    def test_get_status_with_gpus(self, client):
        response = client.get("/api/v1/status")
        data = response.json()
        assert len(data["gpus"]) == 2
        assert data["gpus"][0]["name"] == "A100"

    def test_get_status_initializing(self, client, mock_collector):
        mock_collector._latest_score = None
        response = client.get("/api/v1/status")
        data = response.json()
        assert data["status"] == "initializing"


class TestGPUStatusEndpoint:
    def test_get_gpu_status(self, client):
        response = client.get("/api/v1/status/0")
        assert response.status_code == 200
        data = response.json()
        assert data["gpu"]["gpu_id"] == 0

    def test_get_gpu_status_second(self, client):
        response = client.get("/api/v1/status/1")
        assert response.status_code == 200
        data = response.json()
        assert data["gpu"]["gpu_id"] == 1

    def test_get_gpu_status_not_found(self, client):
        response = client.get("/api/v1/status/99")
        assert response.status_code == 404


class TestHistoryEndpoint:
    def test_get_history_empty(self, client):
        response = client.get("/api/v1/history")
        assert response.status_code == 200
        data = response.json()
        assert "history" in data
        assert "count" in data

    def test_get_history_with_limit(self, client):
        response = client.get("/api/v1/history?limit=10")
        assert response.status_code == 200


class TestAlertsEndpoint:
    def test_get_alerts_empty(self, client):
        response = client.get("/api/v1/alerts")
        assert response.status_code == 200
        data = response.json()
        assert "alerts" in data
        assert "remediation_history" in data


class TestCheckEndpoint:
    @patch("chamber_node_detector.collector.run_network_health_check")
    @patch("chamber_node_detector.collector.run_node_health_check")
    @patch("chamber_node_detector.collector.run_gpu_health_check")
    def test_trigger_check(self, mock_gpu, mock_node, mock_network, client):
        mock_gpu.return_value = [
            GPUInfo(gpu_id=0, temperature_gpu=65.0,
                    pcie_link_width=16, pcie_link_width_max=16,
                    pcie_link_gen=4, pcie_link_gen_max=4)
        ]
        mock_node.return_value = NodeHealthInfo(
            status=NodeHealthStatus.HEALTHY, kubelet_healthy=True, device_plugin_healthy=True)
        mock_network.return_value = NetworkHealthInfo(status=NetworkHealthStatus.HEALTHY)

        response = client.post("/api/v1/check")
        assert response.status_code == 200
        data = response.json()
        assert "health_score" in data
        assert data["message"] == "Health check completed"
