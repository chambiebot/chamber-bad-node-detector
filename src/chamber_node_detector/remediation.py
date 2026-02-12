"""Automated remediation actions for unhealthy GPU nodes.

Actions: cordon node, drain workloads, send alerts, create tickets.
"""

from __future__ import annotations

import json
import logging
import subprocess
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import httpx

from chamber_node_detector.anomaly_scorer import HealthScore

logger = logging.getLogger(__name__)


class RemediationAction(str, Enum):
    CORDON = "cordon"
    DRAIN = "drain"
    ALERT = "alert"
    UNCORDON = "uncordon"


@dataclass
class RemediationConfig:
    """Configuration for automated remediation."""

    enabled: bool = False
    cordon_threshold: float = 60.0
    drain_threshold: float = 30.0
    alert_webhook_url: str = ""
    chamber_api_url: str = "https://api.usechamber.io"
    chamber_api_key: str = ""
    drain_grace_period: int = 300
    dry_run: bool = True


@dataclass
class RemediationEvent:
    """Record of a remediation action taken."""

    action: RemediationAction
    node_name: str
    health_score: float
    reason: str
    timestamp: float = field(default_factory=time.time)
    success: bool = False
    error: str = ""

    def to_dict(self) -> dict:
        return {
            "action": self.action.value,
            "node_name": self.node_name,
            "health_score": round(self.health_score, 1),
            "reason": self.reason,
            "timestamp": self.timestamp,
            "success": self.success,
            "error": self.error,
        }


class RemediationEngine:
    """Executes remediation actions based on health scores."""

    def __init__(self, config: RemediationConfig):
        self.config = config
        self.history: list[RemediationEvent] = []
        self._cordoned_nodes: set[str] = set()

    def evaluate_and_act(self, score: HealthScore) -> list[RemediationEvent]:
        """Evaluate health score and take appropriate actions."""
        if not self.config.enabled:
            return []

        events = []

        # Alert on any non-healthy status
        if score.category != "healthy" and self.config.alert_webhook_url:
            event = self._send_alert(score)
            events.append(event)

        # Cordon if below threshold
        if (
            score.overall_score < self.config.cordon_threshold
            and score.node_name not in self._cordoned_nodes
        ):
            event = self._cordon_node(score)
            events.append(event)
            if event.success:
                self._cordoned_nodes.add(score.node_name)

        # Drain if critical
        if score.overall_score < self.config.drain_threshold:
            event = self._drain_node(score)
            events.append(event)

        # Uncordon if recovered
        if (
            score.overall_score >= self.config.cordon_threshold + 10
            and score.node_name in self._cordoned_nodes
        ):
            event = self._uncordon_node(score)
            events.append(event)
            if event.success:
                self._cordoned_nodes.discard(score.node_name)

        # Report to Chamber API
        if self.config.chamber_api_key:
            self._report_to_chamber(score)

        self.history.extend(events)
        return events

    def _cordon_node(self, score: HealthScore) -> RemediationEvent:
        """Cordon a node to prevent new pod scheduling."""
        event = RemediationEvent(
            action=RemediationAction.CORDON,
            node_name=score.node_name,
            health_score=score.overall_score,
            reason=f"Health score {score.overall_score:.1f} below cordon threshold {self.config.cordon_threshold}",
        )

        if self.config.dry_run:
            logger.info("[DRY RUN] Would cordon node %s", score.node_name)
            event.success = True
            return event

        try:
            result = subprocess.run(
                ["kubectl", "cordon", score.node_name],
                capture_output=True, text=True, timeout=30,
            )
            event.success = result.returncode == 0
            if not event.success:
                event.error = result.stderr.strip()
            else:
                logger.warning("Cordoned node %s (score: %.1f)", score.node_name, score.overall_score)
        except Exception as e:
            event.error = str(e)

        return event

    def _uncordon_node(self, score: HealthScore) -> RemediationEvent:
        """Uncordon a recovered node."""
        event = RemediationEvent(
            action=RemediationAction.UNCORDON,
            node_name=score.node_name,
            health_score=score.overall_score,
            reason=f"Health score {score.overall_score:.1f} recovered above threshold",
        )

        if self.config.dry_run:
            logger.info("[DRY RUN] Would uncordon node %s", score.node_name)
            event.success = True
            return event

        try:
            result = subprocess.run(
                ["kubectl", "uncordon", score.node_name],
                capture_output=True, text=True, timeout=30,
            )
            event.success = result.returncode == 0
            if not event.success:
                event.error = result.stderr.strip()
            else:
                logger.info("Uncordoned node %s (score: %.1f)", score.node_name, score.overall_score)
        except Exception as e:
            event.error = str(e)

        return event

    def _drain_node(self, score: HealthScore) -> RemediationEvent:
        """Drain all workloads from a node."""
        event = RemediationEvent(
            action=RemediationAction.DRAIN,
            node_name=score.node_name,
            health_score=score.overall_score,
            reason=f"Health score {score.overall_score:.1f} below drain threshold {self.config.drain_threshold}",
        )

        if self.config.dry_run:
            logger.info("[DRY RUN] Would drain node %s", score.node_name)
            event.success = True
            return event

        try:
            result = subprocess.run(
                [
                    "kubectl", "drain", score.node_name,
                    "--ignore-daemonsets",
                    "--delete-emptydir-data",
                    f"--grace-period={self.config.drain_grace_period}",
                    "--force",
                ],
                capture_output=True, text=True, timeout=self.config.drain_grace_period + 60,
            )
            event.success = result.returncode == 0
            if not event.success:
                event.error = result.stderr.strip()
            else:
                logger.warning("Drained node %s (score: %.1f)", score.node_name, score.overall_score)
        except Exception as e:
            event.error = str(e)

        return event

    def _send_alert(self, score: HealthScore) -> RemediationEvent:
        """Send an alert webhook (Slack, PagerDuty, etc.)."""
        event = RemediationEvent(
            action=RemediationAction.ALERT,
            node_name=score.node_name,
            health_score=score.overall_score,
            reason=f"Node health {score.category}: score {score.overall_score:.1f}",
        )

        if not self.config.alert_webhook_url:
            event.error = "No webhook URL configured"
            return event

        payload = {
            "text": (
                f":warning: *Chamber Bad Node Detector Alert*\n"
                f"*Node:* `{score.node_name}`\n"
                f"*Health Score:* {score.overall_score:.1f}/100 ({score.category})\n"
                f"*Issues:*\n" + "\n".join(f"  - {i}" for i in score.all_issues[:10])
            ),
            "node_name": score.node_name,
            "health_score": score.overall_score,
            "category": score.category,
            "issues": score.all_issues,
        }

        if self.config.dry_run:
            logger.info("[DRY RUN] Would send alert for node %s", score.node_name)
            event.success = True
            return event

        try:
            resp = httpx.post(
                self.config.alert_webhook_url,
                json=payload,
                timeout=10.0,
            )
            event.success = resp.status_code < 300
            if not event.success:
                event.error = f"Webhook returned {resp.status_code}"
        except Exception as e:
            event.error = str(e)

        return event

    def _report_to_chamber(self, score: HealthScore) -> None:
        """Report health data to Chamber API."""
        if self.config.dry_run:
            return

        try:
            httpx.post(
                f"{self.config.chamber_api_url}/v1/node-health",
                json=score.to_dict(),
                headers={"Authorization": f"Bearer {self.config.chamber_api_key}"},
                timeout=10.0,
            )
        except Exception as e:
            logger.error("Failed to report to Chamber API: %s", e)

    def get_history(self, limit: int = 100) -> list[dict]:
        """Get recent remediation history."""
        return [e.to_dict() for e in self.history[-limit:]]
