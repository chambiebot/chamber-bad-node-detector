"""Tests for Kubernetes node health checks."""

import pytest
from unittest.mock import patch

from chamber_node_detector.node_health import (
    NodeCondition,
    NodeHealthInfo,
    NodeHealthStatus,
    evaluate_node_health,
    get_node_name,
    count_recent_oom_kills,
)


class TestNodeCondition:
    def test_to_dict(self):
        cond = NodeCondition(
            condition_type="Ready",
            status="True",
            reason="KubeletReady",
            message="kubelet is posting ready status",
        )
        d = cond.to_dict()
        assert d["type"] == "Ready"
        assert d["status"] == "True"


class TestEvaluateNodeHealth:
    def _make_node(self, **kwargs) -> NodeHealthInfo:
        defaults = {
            "node_name": "gpu-node-01",
            "kubelet_healthy": True,
            "device_plugin_healthy": True,
            "gpu_capacity": 8,
            "gpu_allocatable": 8,
            "memory_pressure": False,
            "disk_pressure": False,
            "pid_pressure": False,
            "pod_evictions_recent": 0,
            "oom_kills_recent": 0,
        }
        defaults.update(kwargs)
        return NodeHealthInfo(**defaults)

    def test_healthy_node(self):
        node = self._make_node()
        result = evaluate_node_health(node)
        assert result.status == NodeHealthStatus.HEALTHY
        assert len(result.issues) == 0

    def test_node_not_ready(self):
        node = self._make_node(conditions=[
            NodeCondition("Ready", "False", "KubeletNotReady", "node not ready"),
        ])
        result = evaluate_node_health(node)
        assert result.status == NodeHealthStatus.CRITICAL

    def test_memory_pressure(self):
        node = self._make_node(memory_pressure=True)
        result = evaluate_node_health(node)
        assert result.status == NodeHealthStatus.UNHEALTHY
        assert any("memory" in i.lower() for i in result.issues)

    def test_disk_pressure(self):
        node = self._make_node(disk_pressure=True)
        result = evaluate_node_health(node)
        assert result.status == NodeHealthStatus.DEGRADED

    def test_pid_pressure(self):
        node = self._make_node(pid_pressure=True)
        result = evaluate_node_health(node)
        assert result.status == NodeHealthStatus.DEGRADED

    def test_kubelet_unhealthy(self):
        node = self._make_node(kubelet_healthy=False)
        result = evaluate_node_health(node)
        assert result.status == NodeHealthStatus.UNHEALTHY

    def test_device_plugin_unhealthy(self):
        node = self._make_node(device_plugin_healthy=False)
        result = evaluate_node_health(node)
        assert result.status == NodeHealthStatus.UNHEALTHY

    def test_gpu_allocatable_mismatch(self):
        node = self._make_node(gpu_capacity=8, gpu_allocatable=6)
        result = evaluate_node_health(node)
        assert result.status == NodeHealthStatus.DEGRADED
        assert any("allocatable" in i.lower() for i in result.issues)

    def test_high_oom_kills(self):
        node = self._make_node(oom_kills_recent=10)
        result = evaluate_node_health(node)
        assert result.status == NodeHealthStatus.DEGRADED

    def test_frequent_evictions(self):
        node = self._make_node(pod_evictions_recent=5)
        result = evaluate_node_health(node)
        assert result.status == NodeHealthStatus.DEGRADED

    def test_multiple_issues(self):
        node = self._make_node(
            kubelet_healthy=False,
            memory_pressure=True,
        )
        result = evaluate_node_health(node)
        assert result.status == NodeHealthStatus.UNHEALTHY
        assert len(result.issues) >= 2

    def test_to_dict(self):
        node = self._make_node()
        result = evaluate_node_health(node)
        d = result.to_dict()
        assert "node_name" in d
        assert "status" in d
        assert d["status"] == "healthy"


class TestGetNodeName:
    @patch.dict("os.environ", {"NODE_NAME": "gpu-node-42"})
    def test_from_env(self):
        assert get_node_name() == "gpu-node-42"

    @patch.dict("os.environ", {}, clear=True)
    @patch.dict("os.environ", {"HOSTNAME": "test-host"})
    def test_from_hostname(self):
        name = get_node_name()
        assert name == "test-host"


class TestCountOOMKills:
    def test_count_oom(self):
        dmesg = (
            "Out of memory: Killed process 1234\n"
            "Normal log line\n"
            "Out of memory: Killed process 5678\n"
        )
        assert count_recent_oom_kills(dmesg) == 2

    def test_no_oom(self):
        assert count_recent_oom_kills("Normal log output") == 0

    def test_empty(self):
        assert count_recent_oom_kills("") == 0
