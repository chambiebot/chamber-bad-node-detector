"""Anomaly scorer: combines all health signals into a 0-100 score per node.

Score breakdown:
  - 80-100: Healthy
  - 60-79:  Degraded
  - 30-59:  Unhealthy
  - 0-29:   Critical
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from chamber_node_detector.gpu_health import GPUHealthStatus, GPUInfo
from chamber_node_detector.network_health import NetworkHealthInfo, NetworkHealthStatus
from chamber_node_detector.node_health import NodeHealthInfo, NodeHealthStatus
from chamber_node_detector.straggler_detector import StragglerReport

logger = logging.getLogger(__name__)

# Weights for each signal category (must sum to 100)
WEIGHT_ECC = 30
WEIGHT_XID = 25
WEIGHT_NVIDIA_SMI = 15
WEIGHT_TEMPERATURE = 10
WEIGHT_NVLINK = 8
WEIGHT_PCIE = 5
WEIGHT_NETWORK = 5
WEIGHT_THROTTLE = 2


@dataclass
class HealthScore:
    """Composite health score for a node."""

    overall_score: float = 100.0
    gpu_score: float = 100.0
    node_score: float = 100.0
    network_score: float = 100.0
    straggler_score: float = 100.0
    timestamp: float = field(default_factory=time.time)
    node_name: str = ""
    category: str = "healthy"  # healthy, degraded, unhealthy, critical
    breakdown: dict = field(default_factory=dict)
    all_issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "overall_score": round(self.overall_score, 1),
            "gpu_score": round(self.gpu_score, 1),
            "node_score": round(self.node_score, 1),
            "network_score": round(self.network_score, 1),
            "straggler_score": round(self.straggler_score, 1),
            "timestamp": self.timestamp,
            "node_name": self.node_name,
            "category": self.category,
            "breakdown": self.breakdown,
            "issues": self.all_issues,
        }


def score_category(score: float) -> str:
    """Convert a numeric score to a category."""
    if score >= 80:
        return "healthy"
    if score >= 60:
        return "degraded"
    if score >= 30:
        return "unhealthy"
    return "critical"


def score_gpu_health(gpus: list[GPUInfo]) -> tuple[float, dict, list[str]]:
    """Score GPU health from 0-100.

    Returns (score, breakdown_dict, issues_list).
    """
    if not gpus:
        return 0.0, {"reason": "no GPUs detected"}, ["No GPUs detected"]

    # Check if GPUs are unreachable
    if any(g.status == GPUHealthStatus.UNREACHABLE for g in gpus):
        return 0.0, {"reason": "nvidia-smi unresponsive"}, ["nvidia-smi unresponsive"]

    score = 100.0
    breakdown = {}
    issues = []

    for gpu in gpus:
        gpu_penalties = {}

        # ECC errors (weight: 30)
        if gpu.ecc_dbe_volatile > 0:
            penalty = min(WEIGHT_ECC, gpu.ecc_dbe_volatile * WEIGHT_ECC)
            gpu_penalties["ecc_uncorrectable"] = penalty
            issues.append(f"GPU {gpu.gpu_id}: uncorrectable ECC errors ({gpu.ecc_dbe_volatile})")

        if gpu.ecc_sbe_volatile > 100:
            penalty = min(WEIGHT_ECC * 0.3, (gpu.ecc_sbe_volatile / 100) * 5)
            gpu_penalties["ecc_correctable_high"] = penalty
            issues.append(f"GPU {gpu.gpu_id}: high correctable ECC errors ({gpu.ecc_sbe_volatile})")

        # Xid errors (weight: 25)
        for xid in gpu.xid_errors:
            from chamber_node_detector.gpu_health import classify_xid_severity, CRITICAL_XIDS, HIGH_XIDS
            sev = classify_xid_severity(xid)
            if sev == "critical":
                gpu_penalties["xid_critical"] = WEIGHT_XID
            elif sev == "high":
                gpu_penalties["xid_high"] = gpu_penalties.get("xid_high", 0) + WEIGHT_XID * 0.5
            elif sev == "medium":
                gpu_penalties["xid_medium"] = gpu_penalties.get("xid_medium", 0) + WEIGHT_XID * 0.2

        # Temperature (weight: 10)
        if gpu.temperature_gpu >= 90:
            gpu_penalties["temp_critical"] = WEIGHT_TEMPERATURE
            issues.append(f"GPU {gpu.gpu_id}: critical temperature ({gpu.temperature_gpu}°C)")
        elif gpu.temperature_gpu >= 85:
            gpu_penalties["temp_high"] = WEIGHT_TEMPERATURE * 0.7
            issues.append(f"GPU {gpu.gpu_id}: high temperature ({gpu.temperature_gpu}°C)")
        elif gpu.temperature_gpu >= 80:
            gpu_penalties["temp_elevated"] = WEIGHT_TEMPERATURE * 0.3

        # PCIe (weight: 5)
        if gpu.pcie_link_width_max > 0 and gpu.pcie_link_width < gpu.pcie_link_width_max:
            ratio = gpu.pcie_link_width / gpu.pcie_link_width_max
            gpu_penalties["pcie_width"] = WEIGHT_PCIE * (1 - ratio)
            issues.append(
                f"GPU {gpu.gpu_id}: PCIe width degraded x{gpu.pcie_link_width}/{gpu.pcie_link_width_max}"
            )

        if gpu.pcie_link_gen_max > 0 and gpu.pcie_link_gen < gpu.pcie_link_gen_max:
            gpu_penalties["pcie_gen"] = WEIGHT_PCIE * 0.5
            issues.append(
                f"GPU {gpu.gpu_id}: PCIe gen degraded {gpu.pcie_link_gen}/{gpu.pcie_link_gen_max}"
            )

        # Throttling (weight: 2)
        if gpu.throttle_reasons:
            hw_throttle = any(
                r in ("hw_thermal_slowdown", "hw_power_brake_slowdown")
                for r in gpu.throttle_reasons
            )
            if hw_throttle:
                gpu_penalties["hw_throttle"] = WEIGHT_THROTTLE
                issues.append(f"GPU {gpu.gpu_id}: hardware throttling active")

        total_penalty = sum(gpu_penalties.values())
        breakdown[f"gpu_{gpu.gpu_id}"] = gpu_penalties
        score -= total_penalty / len(gpus)  # Average across GPUs

    return max(0.0, score), breakdown, issues


def score_node_health(node: NodeHealthInfo) -> tuple[float, dict, list[str]]:
    """Score K8s node health from 0-100."""
    score = 100.0
    breakdown = {}
    issues = list(node.issues)

    status_penalties = {
        NodeHealthStatus.HEALTHY: 0,
        NodeHealthStatus.DEGRADED: 20,
        NodeHealthStatus.UNHEALTHY: 50,
        NodeHealthStatus.CRITICAL: 80,
    }
    penalty = status_penalties.get(node.status, 0)
    if penalty > 0:
        breakdown["node_status"] = penalty
        score -= penalty

    if not node.kubelet_healthy:
        breakdown["kubelet"] = 30
        score -= 30

    if not node.device_plugin_healthy:
        breakdown["device_plugin"] = 20
        score -= 20

    return max(0.0, score), breakdown, issues


def score_network_health(network: NetworkHealthInfo) -> tuple[float, dict, list[str]]:
    """Score network health from 0-100."""
    score = 100.0
    breakdown = {}
    issues = list(network.issues)

    status_penalties = {
        NetworkHealthStatus.HEALTHY: 0,
        NetworkHealthStatus.DEGRADED: 15,
        NetworkHealthStatus.UNHEALTHY: 40,
        NetworkHealthStatus.CRITICAL: 70,
    }
    penalty = status_penalties.get(network.status, 0)
    if penalty > 0:
        breakdown["network_status"] = penalty
        score -= penalty

    # NVLink errors
    for nvlink in network.nvlink_info:
        total_errors = (
            nvlink.crc_flit_errors + nvlink.crc_data_errors
            + nvlink.replay_errors + nvlink.recovery_errors
        )
        if total_errors > 0:
            nvlink_penalty = min(30, total_errors * 2)
            breakdown[f"nvlink_gpu_{nvlink.gpu_id}"] = nvlink_penalty
            score -= nvlink_penalty

    return max(0.0, score), breakdown, issues


def score_straggler(reports: list[StragglerReport]) -> tuple[float, dict, list[str]]:
    """Score straggler status from 0-100."""
    if not reports:
        return 100.0, {}, []

    score = 100.0
    breakdown = {}
    issues = []

    for report in reports:
        if report.is_straggler:
            penalty = min(50, report.slowdown_pct * 2)
            key = f"{report.node_id}:gpu{report.gpu_id}"
            breakdown[key] = penalty
            score -= penalty
            issues.append(
                f"Straggler detected: {key} is {report.slowdown_pct:.1f}% slower than peers"
            )

    return max(0.0, score), breakdown, issues


def compute_health_score(
    gpus: list[GPUInfo],
    node: NodeHealthInfo,
    network: NetworkHealthInfo,
    straggler_reports: list[StragglerReport] | None = None,
) -> HealthScore:
    """Compute composite health score combining all signals.

    The overall score is a weighted combination:
    - GPU health: 50%
    - Node health: 20%
    - Network health: 20%
    - Straggler: 10%
    """
    gpu_score, gpu_breakdown, gpu_issues = score_gpu_health(gpus)
    node_score, node_breakdown, node_issues = score_node_health(node)
    net_score, net_breakdown, net_issues = score_network_health(network)
    strag_score, strag_breakdown, strag_issues = score_straggler(straggler_reports or [])

    overall = (
        gpu_score * 0.50
        + node_score * 0.20
        + net_score * 0.20
        + strag_score * 0.10
    )

    all_issues = gpu_issues + node_issues + net_issues + strag_issues

    return HealthScore(
        overall_score=overall,
        gpu_score=gpu_score,
        node_score=node_score,
        network_score=net_score,
        straggler_score=strag_score,
        node_name=node.node_name,
        category=score_category(overall),
        breakdown={
            "gpu": gpu_breakdown,
            "node": node_breakdown,
            "network": net_breakdown,
            "straggler": strag_breakdown,
        },
        all_issues=all_issues,
    )
