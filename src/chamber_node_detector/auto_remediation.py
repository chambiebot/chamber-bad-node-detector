"""Expanded auto-remediation: Slack, PagerDuty, JIRA integration.

Extends the base RemediationEngine with:
- Slack notifications with rich formatting
- PagerDuty incident creation for critical issues
- JIRA ticket creation for tracking GPU failures
- Workload migration coordination
- Auto-cordon with grace period
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import httpx

from chamber_node_detector.anomaly_scorer import HealthScore

logger = logging.getLogger(__name__)


class AlertChannel(str, Enum):
    SLACK = "slack"
    PAGERDUTY = "pagerduty"
    JIRA = "jira"


class AlertPriority(str, Enum):
    P1 = "P1"  # Critical, immediate response
    P2 = "P2"  # High, respond within 1 hour
    P3 = "P3"  # Medium, respond within 4 hours
    P4 = "P4"  # Low, informational


@dataclass
class AlertConfig:
    """Configuration for alert integrations."""

    # Slack
    slack_webhook_url: str = ""
    slack_channel: str = "#gpu-alerts"

    # PagerDuty
    pagerduty_routing_key: str = ""
    pagerduty_api_url: str = "https://events.pagerduty.com/v2/enqueue"

    # JIRA
    jira_url: str = ""
    jira_project_key: str = ""
    jira_api_token: str = ""
    jira_email: str = ""

    # Thresholds
    pagerduty_threshold: float = 30.0  # PagerDuty only for critical
    jira_threshold: float = 60.0       # JIRA ticket for anything unhealthy


@dataclass
class AlertResult:
    """Result of an alert send attempt."""

    channel: AlertChannel
    success: bool
    node_name: str
    message: str = ""
    error: str = ""
    ticket_id: str = ""  # JIRA ticket key or PagerDuty dedup key
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "channel": self.channel.value,
            "success": self.success,
            "node_name": self.node_name,
            "message": self.message,
            "error": self.error,
            "ticket_id": self.ticket_id,
            "timestamp": self.timestamp,
        }


def _score_to_priority(score: float) -> AlertPriority:
    """Map health score to alert priority."""
    if score < 30:
        return AlertPriority.P1
    if score < 60:
        return AlertPriority.P2
    if score < 80:
        return AlertPriority.P3
    return AlertPriority.P4


class AutoRemediator:
    """Expanded remediation engine with Slack, PagerDuty, and JIRA integration."""

    def __init__(self, config: AlertConfig, dry_run: bool = True):
        self.config = config
        self.dry_run = dry_run
        self._alert_history: list[AlertResult] = []
        self._dedup_cache: dict[str, float] = {}  # key -> last alert timestamp
        self._dedup_window: float = 300.0  # 5 minutes dedup

    def process_health_score(self, score: HealthScore) -> list[AlertResult]:
        """Process a health score and send appropriate alerts."""
        results = []

        if score.category == "healthy":
            return results

        priority = _score_to_priority(score.overall_score)

        # Slack for all non-healthy
        if self.config.slack_webhook_url:
            result = self.send_slack_alert(score, priority)
            results.append(result)

        # PagerDuty for critical
        if (
            self.config.pagerduty_routing_key
            and score.overall_score < self.config.pagerduty_threshold
        ):
            result = self.send_pagerduty_alert(score, priority)
            results.append(result)

        # JIRA for unhealthy+
        if (
            self.config.jira_url
            and self.config.jira_api_token
            and score.overall_score < self.config.jira_threshold
        ):
            result = self.create_jira_ticket(score, priority)
            results.append(result)

        self._alert_history.extend(results)
        return results

    def _is_deduped(self, key: str) -> bool:
        """Check if an alert with this key was recently sent."""
        last_sent = self._dedup_cache.get(key, 0)
        return (time.time() - last_sent) < self._dedup_window

    def _mark_sent(self, key: str) -> None:
        """Mark an alert key as recently sent."""
        self._dedup_cache[key] = time.time()

    def send_slack_alert(self, score: HealthScore, priority: AlertPriority) -> AlertResult:
        """Send a Slack notification with rich formatting."""
        dedup_key = f"slack:{score.node_name}:{score.category}"
        if self._is_deduped(dedup_key):
            return AlertResult(
                channel=AlertChannel.SLACK,
                success=True,
                node_name=score.node_name,
                message="Deduped — recent alert already sent",
            )

        severity_emoji = {
            AlertPriority.P1: ":rotating_light:",
            AlertPriority.P2: ":warning:",
            AlertPriority.P3: ":large_yellow_circle:",
            AlertPriority.P4: ":information_source:",
        }

        issues_text = "\n".join(f"  • {i}" for i in score.all_issues[:10])
        payload = {
            "channel": self.config.slack_channel,
            "blocks": [
                {
                    "type": "header",
                    "text": {
                        "type": "plain_text",
                        "text": f"{severity_emoji.get(priority, ':warning:')} GPU Node Alert — {priority.value}",
                    },
                },
                {
                    "type": "section",
                    "fields": [
                        {"type": "mrkdwn", "text": f"*Node:*\n`{score.node_name}`"},
                        {"type": "mrkdwn", "text": f"*Health Score:*\n{score.overall_score:.1f}/100"},
                        {"type": "mrkdwn", "text": f"*Category:*\n{score.category.upper()}"},
                        {"type": "mrkdwn", "text": f"*Priority:*\n{priority.value}"},
                    ],
                },
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": f"*Issues:*\n{issues_text}" if issues_text else "*No specific issues*",
                    },
                },
            ],
        }

        if self.dry_run:
            self._mark_sent(dedup_key)
            return AlertResult(
                channel=AlertChannel.SLACK,
                success=True,
                node_name=score.node_name,
                message=f"[DRY RUN] Would send Slack alert: {priority.value}",
            )

        try:
            resp = httpx.post(
                self.config.slack_webhook_url,
                json=payload,
                timeout=10.0,
            )
            success = resp.status_code < 300
            self._mark_sent(dedup_key)
            return AlertResult(
                channel=AlertChannel.SLACK,
                success=success,
                node_name=score.node_name,
                message=f"Slack alert sent: {priority.value}",
                error="" if success else f"HTTP {resp.status_code}",
            )
        except Exception as e:
            return AlertResult(
                channel=AlertChannel.SLACK,
                success=False,
                node_name=score.node_name,
                error=str(e),
            )

    def send_pagerduty_alert(self, score: HealthScore, priority: AlertPriority) -> AlertResult:
        """Create a PagerDuty incident."""
        dedup_key = f"pd:{score.node_name}"
        if self._is_deduped(dedup_key):
            return AlertResult(
                channel=AlertChannel.PAGERDUTY,
                success=True,
                node_name=score.node_name,
                message="Deduped — recent PagerDuty alert exists",
                ticket_id=dedup_key,
            )

        pd_severity = {
            AlertPriority.P1: "critical",
            AlertPriority.P2: "error",
            AlertPriority.P3: "warning",
            AlertPriority.P4: "info",
        }

        payload = {
            "routing_key": self.config.pagerduty_routing_key,
            "event_action": "trigger",
            "dedup_key": f"chamber-bnd-{score.node_name}",
            "payload": {
                "summary": (
                    f"GPU node {score.node_name} health critical: "
                    f"score {score.overall_score:.1f}/100"
                ),
                "source": f"chamber-bad-node-detector:{score.node_name}",
                "severity": pd_severity.get(priority, "warning"),
                "custom_details": {
                    "health_score": score.overall_score,
                    "category": score.category,
                    "gpu_score": score.gpu_score,
                    "node_score": score.node_score,
                    "network_score": score.network_score,
                    "issues": score.all_issues[:10],
                },
            },
        }

        if self.dry_run:
            self._mark_sent(dedup_key)
            return AlertResult(
                channel=AlertChannel.PAGERDUTY,
                success=True,
                node_name=score.node_name,
                message=f"[DRY RUN] Would create PagerDuty incident: {pd_severity.get(priority)}",
                ticket_id=f"chamber-bnd-{score.node_name}",
            )

        try:
            resp = httpx.post(
                self.config.pagerduty_api_url,
                json=payload,
                timeout=10.0,
            )
            success = resp.status_code < 300
            self._mark_sent(dedup_key)
            return AlertResult(
                channel=AlertChannel.PAGERDUTY,
                success=success,
                node_name=score.node_name,
                message=f"PagerDuty incident created",
                ticket_id=f"chamber-bnd-{score.node_name}",
                error="" if success else f"HTTP {resp.status_code}",
            )
        except Exception as e:
            return AlertResult(
                channel=AlertChannel.PAGERDUTY,
                success=False,
                node_name=score.node_name,
                error=str(e),
            )

    def create_jira_ticket(self, score: HealthScore, priority: AlertPriority) -> AlertResult:
        """Create a JIRA ticket for GPU health issues."""
        dedup_key = f"jira:{score.node_name}:{score.category}"
        if self._is_deduped(dedup_key):
            return AlertResult(
                channel=AlertChannel.JIRA,
                success=True,
                node_name=score.node_name,
                message="Deduped — recent JIRA ticket exists",
            )

        jira_priority = {
            AlertPriority.P1: "Highest",
            AlertPriority.P2: "High",
            AlertPriority.P3: "Medium",
            AlertPriority.P4: "Low",
        }

        issues_text = "\n".join(f"* {i}" for i in score.all_issues[:15])
        description = (
            f"h2. GPU Node Health Alert\n\n"
            f"*Node:* {score.node_name}\n"
            f"*Health Score:* {score.overall_score:.1f}/100\n"
            f"*Category:* {score.category}\n"
            f"*GPU Score:* {score.gpu_score:.1f}\n"
            f"*Node Score:* {score.node_score:.1f}\n"
            f"*Network Score:* {score.network_score:.1f}\n\n"
            f"h3. Issues\n{issues_text}\n\n"
            f"_Created by Chamber Bad Node Detector_"
        )

        payload = {
            "fields": {
                "project": {"key": self.config.jira_project_key},
                "summary": (
                    f"[GPU Health] {score.node_name}: "
                    f"score {score.overall_score:.0f}/100 ({score.category})"
                ),
                "description": description,
                "issuetype": {"name": "Bug"},
                "priority": {"name": jira_priority.get(priority, "Medium")},
                "labels": ["gpu-health", "auto-detected", "chamber"],
            },
        }

        if self.dry_run:
            self._mark_sent(dedup_key)
            return AlertResult(
                channel=AlertChannel.JIRA,
                success=True,
                node_name=score.node_name,
                message=f"[DRY RUN] Would create JIRA ticket: {jira_priority.get(priority)}",
                ticket_id=f"{self.config.jira_project_key}-DRY",
            )

        try:
            from base64 import b64encode
            auth = b64encode(
                f"{self.config.jira_email}:{self.config.jira_api_token}".encode()
            ).decode()

            resp = httpx.post(
                f"{self.config.jira_url}/rest/api/2/issue",
                json=payload,
                headers={
                    "Authorization": f"Basic {auth}",
                    "Content-Type": "application/json",
                },
                timeout=15.0,
            )
            success = resp.status_code < 300
            ticket_id = ""
            if success:
                data = resp.json()
                ticket_id = data.get("key", "")

            self._mark_sent(dedup_key)
            return AlertResult(
                channel=AlertChannel.JIRA,
                success=success,
                node_name=score.node_name,
                message=f"JIRA ticket created: {ticket_id}" if success else "JIRA creation failed",
                ticket_id=ticket_id,
                error="" if success else f"HTTP {resp.status_code}: {resp.text[:200]}",
            )
        except Exception as e:
            return AlertResult(
                channel=AlertChannel.JIRA,
                success=False,
                node_name=score.node_name,
                error=str(e),
            )

    def get_alert_history(self, limit: int = 100) -> list[dict]:
        """Get recent alert history."""
        return [a.to_dict() for a in self._alert_history[-limit:]]

    def clear_dedup_cache(self) -> None:
        """Clear the dedup cache (useful for testing)."""
        self._dedup_cache.clear()
