"""Kubernetes node health checks.

Checks node conditions, kubelet status, NVIDIA device plugin health,
and pod eviction patterns.
"""

from __future__ import annotations

import logging
import os
import subprocess
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

logger = logging.getLogger(__name__)


class NodeHealthStatus(str, Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    CRITICAL = "critical"


@dataclass
class NodeCondition:
    """A single Kubernetes node condition."""

    condition_type: str
    status: str  # "True", "False", "Unknown"
    reason: str = ""
    message: str = ""

    def to_dict(self) -> dict:
        return {
            "type": self.condition_type,
            "status": self.status,
            "reason": self.reason,
            "message": self.message,
        }


@dataclass
class NodeHealthInfo:
    """Health information for the Kubernetes node."""

    node_name: str = ""
    conditions: list[NodeCondition] = field(default_factory=list)
    kubelet_healthy: bool = True
    device_plugin_healthy: bool = True
    gpu_allocatable: int = 0
    gpu_capacity: int = 0
    memory_pressure: bool = False
    disk_pressure: bool = False
    pid_pressure: bool = False
    pod_evictions_recent: int = 0
    oom_kills_recent: int = 0
    status: NodeHealthStatus = NodeHealthStatus.HEALTHY
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "node_name": self.node_name,
            "conditions": [c.to_dict() for c in self.conditions],
            "kubelet_healthy": self.kubelet_healthy,
            "device_plugin_healthy": self.device_plugin_healthy,
            "gpu_allocatable": self.gpu_allocatable,
            "gpu_capacity": self.gpu_capacity,
            "memory_pressure": self.memory_pressure,
            "disk_pressure": self.disk_pressure,
            "pid_pressure": self.pid_pressure,
            "pod_evictions_recent": self.pod_evictions_recent,
            "oom_kills_recent": self.oom_kills_recent,
            "status": self.status.value,
            "issues": self.issues,
        }


def _run_cmd(cmd: list[str], timeout: int = 10) -> Optional[str]:
    """Run a command and return stdout, or None on failure."""
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if result.returncode != 0:
            return None
        return result.stdout.strip()
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return None


def get_node_name() -> str:
    """Get the current node name from environment or hostname."""
    return os.environ.get("NODE_NAME", os.environ.get("HOSTNAME", "unknown"))


def check_kubelet_health() -> bool:
    """Check if kubelet is healthy by querying its healthz endpoint."""
    result = _run_cmd([
        "curl", "-s", "--max-time", "5",
        "http://localhost:10248/healthz",
    ])
    return result is not None and result.strip() == "ok"


def get_node_conditions() -> list[NodeCondition]:
    """Get node conditions via kubectl (if available in-cluster)."""
    node_name = get_node_name()
    result = _run_cmd([
        "kubectl", "get", "node", node_name,
        "-o", "jsonpath={.status.conditions[*]}",
    ])
    if result is None:
        return []

    # Parse conditions from kubectl output
    conditions = []
    try:
        import json
        # kubectl jsonpath returns the conditions array
        result_json = _run_cmd([
            "kubectl", "get", "node", node_name,
            "-o", "json",
        ])
        if result_json:
            data = json.loads(result_json)
            for cond in data.get("status", {}).get("conditions", []):
                conditions.append(NodeCondition(
                    condition_type=cond.get("type", ""),
                    status=cond.get("status", "Unknown"),
                    reason=cond.get("reason", ""),
                    message=cond.get("message", ""),
                ))
    except (json.JSONDecodeError, KeyError):
        pass

    return conditions


def get_gpu_allocatable() -> tuple[int, int]:
    """Get GPU capacity and allocatable count from node status.

    Returns (capacity, allocatable).
    """
    node_name = get_node_name()
    result = _run_cmd([
        "kubectl", "get", "node", node_name,
        "-o", "jsonpath={.status.capacity.nvidia\\.com/gpu},{.status.allocatable.nvidia\\.com/gpu}",
    ])
    if result is None:
        return 0, 0

    parts = result.split(",")
    try:
        capacity = int(parts[0]) if parts[0] else 0
        allocatable = int(parts[1]) if len(parts) > 1 and parts[1] else 0
        return capacity, allocatable
    except (ValueError, IndexError):
        return 0, 0


def count_recent_oom_kills(dmesg_output: Optional[str] = None) -> int:
    """Count recent OOM kills from dmesg."""
    if dmesg_output is None:
        dmesg_output = _run_cmd(["dmesg", "-T"])
    if not dmesg_output:
        return 0
    return dmesg_output.lower().count("out of memory")


def count_recent_evictions() -> int:
    """Count recent pod evictions on this node."""
    node_name = get_node_name()
    result = _run_cmd([
        "kubectl", "get", "events",
        "--field-selector", f"reason=Evicted,involvedObject.name={node_name}",
        "-o", "jsonpath={.items}",
    ])
    if result is None:
        return 0
    try:
        import json
        items = json.loads(result)
        return len(items) if isinstance(items, list) else 0
    except (json.JSONDecodeError, TypeError):
        return 0


def check_device_plugin_health() -> bool:
    """Check if NVIDIA device plugin pod is running on this node."""
    node_name = get_node_name()
    result = _run_cmd([
        "kubectl", "get", "pods", "-n", "kube-system",
        "-l", "app=nvidia-device-plugin",
        "--field-selector", f"spec.nodeName={node_name},status.phase=Running",
        "-o", "jsonpath={.items[0].status.phase}",
    ])
    return result is not None and result.strip() == "Running"


def evaluate_node_health(info: NodeHealthInfo) -> NodeHealthInfo:
    """Evaluate node health and set status + issues."""
    issues = []
    severity = NodeHealthStatus.HEALTHY

    # Check node conditions
    for cond in info.conditions:
        if cond.condition_type == "Ready" and cond.status != "True":
            issues.append(f"Node NotReady: {cond.reason} — {cond.message}")
            severity = NodeHealthStatus.CRITICAL

    if info.memory_pressure:
        issues.append("Node under memory pressure")
        if severity == NodeHealthStatus.HEALTHY:
            severity = NodeHealthStatus.UNHEALTHY

    if info.disk_pressure:
        issues.append("Node under disk pressure")
        if severity == NodeHealthStatus.HEALTHY:
            severity = NodeHealthStatus.DEGRADED

    if info.pid_pressure:
        issues.append("Node under PID pressure")
        if severity == NodeHealthStatus.HEALTHY:
            severity = NodeHealthStatus.DEGRADED

    # Check kubelet
    if not info.kubelet_healthy:
        issues.append("Kubelet health check failed")
        if severity != NodeHealthStatus.CRITICAL:
            severity = NodeHealthStatus.UNHEALTHY

    # Check device plugin
    if not info.device_plugin_healthy:
        issues.append("NVIDIA device plugin not running")
        if severity in (NodeHealthStatus.HEALTHY, NodeHealthStatus.DEGRADED):
            severity = NodeHealthStatus.UNHEALTHY

    # Check GPU allocatable vs capacity
    if info.gpu_capacity > 0 and info.gpu_allocatable < info.gpu_capacity:
        issues.append(
            f"GPU allocatable ({info.gpu_allocatable}) < capacity ({info.gpu_capacity})"
        )
        if severity == NodeHealthStatus.HEALTHY:
            severity = NodeHealthStatus.DEGRADED

    # Check OOM kills
    if info.oom_kills_recent > 5:
        issues.append(f"High OOM kill count: {info.oom_kills_recent}")
        if severity == NodeHealthStatus.HEALTHY:
            severity = NodeHealthStatus.DEGRADED

    # Check evictions
    if info.pod_evictions_recent > 3:
        issues.append(f"Frequent pod evictions: {info.pod_evictions_recent}")
        if severity == NodeHealthStatus.HEALTHY:
            severity = NodeHealthStatus.DEGRADED

    info.status = severity
    info.issues = issues
    return info


def run_node_health_check() -> NodeHealthInfo:
    """Run a full node health check."""
    info = NodeHealthInfo(node_name=get_node_name())

    info.kubelet_healthy = check_kubelet_health()
    info.conditions = get_node_conditions()

    for cond in info.conditions:
        if cond.condition_type == "MemoryPressure" and cond.status == "True":
            info.memory_pressure = True
        elif cond.condition_type == "DiskPressure" and cond.status == "True":
            info.disk_pressure = True
        elif cond.condition_type == "PIDPressure" and cond.status == "True":
            info.pid_pressure = True

    info.gpu_capacity, info.gpu_allocatable = get_gpu_allocatable()
    info.device_plugin_healthy = check_device_plugin_health()
    info.oom_kills_recent = count_recent_oom_kills()
    info.pod_evictions_recent = count_recent_evictions()

    return evaluate_node_health(info)
