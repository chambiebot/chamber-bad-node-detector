"""Fleet-wide GPU health analyzer.

Analyzes health data across an entire fleet of GPU nodes to identify
systemic issues: bad GPU batches, rack-level cooling problems,
correlated failures, and fleet-wide trends.
"""

from __future__ import annotations

import logging
import statistics
from collections import defaultdict
from dataclasses import dataclass, field

from chamber_node_detector.anomaly_scorer import HealthScore

logger = logging.getLogger(__name__)


@dataclass
class NodeSnapshot:
    """Health snapshot for a single node at a point in time."""

    node_name: str
    health_score: float
    gpu_score: float
    network_score: float
    gpu_temperatures: list[float] = field(default_factory=list)
    ecc_sbe_total: int = 0
    ecc_dbe_total: int = 0
    xid_codes: list[int] = field(default_factory=list)
    gpu_model: str = ""
    gpu_serial_prefix: str = ""  # First 8 chars of GPU serial for batch identification
    rack_id: str = ""
    is_cordoned: bool = False


@dataclass
class FleetIssue:
    """A systemic issue detected across the fleet."""

    issue_type: str  # "bad_batch", "rack_cooling", "correlated_xid", "widespread_ecc", "fleet_degradation"
    severity: str  # "critical", "high", "medium", "low"
    affected_nodes: list[str]
    description: str
    evidence: dict = field(default_factory=dict)
    recommended_action: str = ""

    def to_dict(self) -> dict:
        return {
            "issue_type": self.issue_type,
            "severity": self.severity,
            "affected_nodes": self.affected_nodes,
            "affected_count": len(self.affected_nodes),
            "description": self.description,
            "evidence": self.evidence,
            "recommended_action": self.recommended_action,
        }


@dataclass
class FleetReport:
    """Complete fleet analysis report."""

    total_nodes: int = 0
    healthy_nodes: int = 0
    degraded_nodes: int = 0
    unhealthy_nodes: int = 0
    critical_nodes: int = 0
    fleet_health_score: float = 100.0
    issues: list[FleetIssue] = field(default_factory=list)
    node_rankings: list[dict] = field(default_factory=list)  # sorted worst-first
    rack_summary: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "total_nodes": self.total_nodes,
            "healthy_nodes": self.healthy_nodes,
            "degraded_nodes": self.degraded_nodes,
            "unhealthy_nodes": self.unhealthy_nodes,
            "critical_nodes": self.critical_nodes,
            "fleet_health_score": round(self.fleet_health_score, 1),
            "issues": [i.to_dict() for i in self.issues],
            "issue_count": len(self.issues),
            "node_rankings": self.node_rankings[:20],  # top 20 worst
            "rack_summary": self.rack_summary,
        }


class FleetAnalyzer:
    """Analyzes health across an entire GPU fleet."""

    def __init__(
        self,
        thermal_outlier_threshold: float = 5.0,
        rack_unhealthy_ratio: float = 0.3,
        batch_failure_threshold: int = 3,
        ecc_fleet_threshold: float = 0.1,
    ):
        self.thermal_outlier_threshold = thermal_outlier_threshold
        self.rack_unhealthy_ratio = rack_unhealthy_ratio
        self.batch_failure_threshold = batch_failure_threshold
        self.ecc_fleet_threshold = ecc_fleet_threshold

        self._snapshots: dict[str, NodeSnapshot] = {}

    def update_node(self, snapshot: NodeSnapshot) -> None:
        """Update or add a node snapshot."""
        self._snapshots[snapshot.node_name] = snapshot

    def remove_node(self, node_name: str) -> None:
        """Remove a node from tracking."""
        self._snapshots.pop(node_name, None)

    def analyze(self) -> FleetReport:
        """Run full fleet analysis and return a report."""
        if not self._snapshots:
            return FleetReport()

        report = FleetReport(total_nodes=len(self._snapshots))
        nodes = list(self._snapshots.values())

        # Count by category
        for node in nodes:
            if node.health_score >= 80:
                report.healthy_nodes += 1
            elif node.health_score >= 60:
                report.degraded_nodes += 1
            elif node.health_score >= 30:
                report.unhealthy_nodes += 1
            else:
                report.critical_nodes += 1

        # Fleet average score
        scores = [n.health_score for n in nodes]
        report.fleet_health_score = statistics.mean(scores) if scores else 100.0

        # Node rankings (worst first)
        ranked = sorted(nodes, key=lambda n: n.health_score)
        report.node_rankings = [
            {
                "node_name": n.node_name,
                "health_score": round(n.health_score, 1),
                "rack_id": n.rack_id,
                "gpu_model": n.gpu_model,
                "is_cordoned": n.is_cordoned,
            }
            for n in ranked
        ]

        # Run detectors
        report.issues.extend(self._detect_rack_issues(nodes))
        report.issues.extend(self._detect_batch_issues(nodes))
        report.issues.extend(self._detect_correlated_xids(nodes))
        report.issues.extend(self._detect_fleet_ecc(nodes))
        report.issues.extend(self._detect_thermal_outliers(nodes))
        report.issues.extend(self._detect_fleet_degradation(nodes))

        # Rack summary
        report.rack_summary = self._build_rack_summary(nodes)

        return report

    def _detect_rack_issues(self, nodes: list[NodeSnapshot]) -> list[FleetIssue]:
        """Detect rack-level problems (e.g., cooling failure)."""
        issues = []

        # Group by rack
        racks: dict[str, list[NodeSnapshot]] = defaultdict(list)
        for n in nodes:
            if n.rack_id:
                racks[n.rack_id].append(n)

        for rack_id, rack_nodes in racks.items():
            if len(rack_nodes) < 2:
                continue

            unhealthy = [n for n in rack_nodes if n.health_score < 60]
            ratio = len(unhealthy) / len(rack_nodes)

            if ratio >= self.rack_unhealthy_ratio:
                # Check if it's thermal
                temps = []
                for n in rack_nodes:
                    temps.extend(n.gpu_temperatures)

                avg_rack_temp = statistics.mean(temps) if temps else 0
                all_temps = []
                for n in nodes:
                    all_temps.extend(n.gpu_temperatures)
                avg_fleet_temp = statistics.mean(all_temps) if all_temps else 0

                is_thermal = avg_rack_temp > avg_fleet_temp + 5

                issue_type = "rack_cooling" if is_thermal else "rack_failure"
                description = (
                    f"Rack {rack_id}: {len(unhealthy)}/{len(rack_nodes)} nodes unhealthy"
                )
                if is_thermal:
                    description += f" (avg temp {avg_rack_temp:.1f}°C vs fleet {avg_fleet_temp:.1f}°C)"

                issues.append(FleetIssue(
                    issue_type=issue_type,
                    severity="high" if ratio >= 0.5 else "medium",
                    affected_nodes=[n.node_name for n in unhealthy],
                    description=description,
                    evidence={
                        "rack_id": rack_id,
                        "unhealthy_ratio": round(ratio, 2),
                        "avg_rack_temp": round(avg_rack_temp, 1) if temps else None,
                        "avg_fleet_temp": round(avg_fleet_temp, 1) if all_temps else None,
                    },
                    recommended_action=(
                        f"Investigate rack {rack_id} cooling infrastructure. "
                        "Check CRAC units, airflow, and rack door sensors."
                        if is_thermal else
                        f"Investigate rack {rack_id} for power or network issues. "
                        "Check PDU, ToR switch, and cabling."
                    ),
                ))

        return issues

    def _detect_batch_issues(self, nodes: list[NodeSnapshot]) -> list[FleetIssue]:
        """Detect bad GPU batches based on serial number prefix clustering."""
        issues = []

        # Group by serial prefix
        batches: dict[str, list[NodeSnapshot]] = defaultdict(list)
        for n in nodes:
            if n.gpu_serial_prefix:
                batches[n.gpu_serial_prefix].append(n)

        for prefix, batch_nodes in batches.items():
            if len(batch_nodes) < self.batch_failure_threshold:
                continue

            failing = [n for n in batch_nodes if n.health_score < 60]
            if len(failing) >= self.batch_failure_threshold:
                issues.append(FleetIssue(
                    issue_type="bad_batch",
                    severity="high",
                    affected_nodes=[n.node_name for n in failing],
                    description=(
                        f"Potential bad GPU batch (serial prefix {prefix}): "
                        f"{len(failing)}/{len(batch_nodes)} GPUs unhealthy"
                    ),
                    evidence={
                        "serial_prefix": prefix,
                        "batch_size": len(batch_nodes),
                        "failing_count": len(failing),
                        "failure_rate": round(len(failing) / len(batch_nodes), 2),
                    },
                    recommended_action=(
                        f"Contact NVIDIA support about potential batch defect. "
                        f"Serial prefix: {prefix}. "
                        f"Proactively inspect remaining GPUs from this batch."
                    ),
                ))

        return issues

    def _detect_correlated_xids(self, nodes: list[NodeSnapshot]) -> list[FleetIssue]:
        """Detect correlated Xid errors across the fleet."""
        issues = []

        xid_to_nodes: dict[int, list[str]] = defaultdict(list)
        for n in nodes:
            for xid in n.xid_codes:
                xid_to_nodes[xid].append(n.node_name)

        for xid, affected in xid_to_nodes.items():
            # If same Xid appears on many nodes, it may be systemic
            ratio = len(affected) / len(nodes)
            if len(affected) >= 3 and ratio >= 0.1:
                issues.append(FleetIssue(
                    issue_type="correlated_xid",
                    severity="high" if ratio >= 0.3 else "medium",
                    affected_nodes=affected,
                    description=(
                        f"Xid {xid} occurring on {len(affected)} nodes ({ratio:.0%} of fleet). "
                        "May indicate systemic driver or firmware issue."
                    ),
                    evidence={
                        "xid_code": xid,
                        "affected_count": len(affected),
                        "fleet_ratio": round(ratio, 2),
                    },
                    recommended_action=(
                        f"Investigate Xid {xid} fleet-wide. "
                        "Check for common driver version, firmware version, or workload pattern. "
                        "Consider fleet-wide driver/firmware update."
                    ),
                ))

        return issues

    def _detect_fleet_ecc(self, nodes: list[NodeSnapshot]) -> list[FleetIssue]:
        """Detect widespread ECC errors across the fleet."""
        issues = []

        nodes_with_dbe = [n for n in nodes if n.ecc_dbe_total > 0]
        ratio = len(nodes_with_dbe) / len(nodes) if nodes else 0

        if ratio >= self.ecc_fleet_threshold and len(nodes_with_dbe) >= 2:
            issues.append(FleetIssue(
                issue_type="widespread_ecc",
                severity="critical" if ratio >= 0.3 else "high",
                affected_nodes=[n.node_name for n in nodes_with_dbe],
                description=(
                    f"Uncorrectable ECC errors on {len(nodes_with_dbe)} nodes "
                    f"({ratio:.0%} of fleet)"
                ),
                evidence={
                    "affected_count": len(nodes_with_dbe),
                    "fleet_ratio": round(ratio, 2),
                    "total_dbe": sum(n.ecc_dbe_total for n in nodes_with_dbe),
                },
                recommended_action=(
                    "Widespread ECC errors may indicate environmental issue "
                    "(power quality, cosmic ray exposure at altitude) or bad GPU batch. "
                    "Prioritize RMA for GPUs with highest DBE counts."
                ),
            ))

        return issues

    def _detect_thermal_outliers(self, nodes: list[NodeSnapshot]) -> list[FleetIssue]:
        """Detect nodes with temperatures significantly above fleet average."""
        issues = []

        # Compute per-node average temperature
        node_temps: dict[str, float] = {}
        for n in nodes:
            if n.gpu_temperatures:
                node_temps[n.node_name] = statistics.mean(n.gpu_temperatures)

        if len(node_temps) < 3:
            return issues

        all_avgs = list(node_temps.values())
        fleet_mean = statistics.mean(all_avgs)
        fleet_stdev = statistics.stdev(all_avgs) if len(all_avgs) > 1 else 0

        outliers = []
        for name, temp in node_temps.items():
            if temp > fleet_mean + self.thermal_outlier_threshold:
                outliers.append(name)

        if outliers:
            issues.append(FleetIssue(
                issue_type="thermal_outlier",
                severity="medium",
                affected_nodes=outliers,
                description=(
                    f"{len(outliers)} node(s) running >{self.thermal_outlier_threshold}°C "
                    f"above fleet average ({fleet_mean:.1f}°C)"
                ),
                evidence={
                    "fleet_mean_temp": round(fleet_mean, 1),
                    "fleet_stdev_temp": round(fleet_stdev, 1),
                    "outlier_temps": {
                        name: round(node_temps[name], 1) for name in outliers
                    },
                },
                recommended_action=(
                    "Check airflow, fan health, and thermal paste on outlier nodes. "
                    "Verify datacenter cooling in the affected area."
                ),
            ))

        return issues

    def _detect_fleet_degradation(self, nodes: list[NodeSnapshot]) -> list[FleetIssue]:
        """Detect overall fleet degradation."""
        issues = []

        if not nodes:
            return issues

        scores = [n.health_score for n in nodes]
        avg = statistics.mean(scores)

        if avg < 60:
            issues.append(FleetIssue(
                issue_type="fleet_degradation",
                severity="critical",
                affected_nodes=[n.node_name for n in nodes if n.health_score < 60],
                description=f"Fleet average health score is {avg:.1f}/100 (critical)",
                evidence={
                    "fleet_avg_score": round(avg, 1),
                    "min_score": round(min(scores), 1),
                    "max_score": round(max(scores), 1),
                },
                recommended_action=(
                    "Fleet-wide health is critically low. "
                    "Prioritize maintenance on worst nodes. "
                    "Investigate common factors (driver version, firmware, workload)."
                ),
            ))

        return issues

    def _build_rack_summary(self, nodes: list[NodeSnapshot]) -> dict:
        """Build per-rack summary statistics."""
        racks: dict[str, list[NodeSnapshot]] = defaultdict(list)
        for n in nodes:
            rack = n.rack_id or "unknown"
            racks[rack].append(n)

        summary = {}
        for rack_id, rack_nodes in racks.items():
            scores = [n.health_score for n in rack_nodes]
            temps = []
            for n in rack_nodes:
                temps.extend(n.gpu_temperatures)

            summary[rack_id] = {
                "node_count": len(rack_nodes),
                "avg_health_score": round(statistics.mean(scores), 1),
                "min_health_score": round(min(scores), 1),
                "avg_temperature": round(statistics.mean(temps), 1) if temps else None,
                "unhealthy_count": sum(1 for n in rack_nodes if n.health_score < 60),
            }

        return summary

    def get_node_count(self) -> int:
        """Get the number of tracked nodes."""
        return len(self._snapshots)

    def get_worst_nodes(self, limit: int = 10) -> list[NodeSnapshot]:
        """Get the N worst nodes by health score."""
        ranked = sorted(self._snapshots.values(), key=lambda n: n.health_score)
        return ranked[:limit]

    def clear(self) -> None:
        """Clear all tracked data."""
        self._snapshots.clear()
