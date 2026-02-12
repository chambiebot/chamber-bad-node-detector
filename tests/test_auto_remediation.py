"""Tests for the auto-remediation module."""

import pytest
import time

from chamber_node_detector.auto_remediation import (
    AutoRemediator,
    AlertConfig,
    AlertChannel,
    AlertPriority,
    AlertResult,
    _score_to_priority,
)
from chamber_node_detector.anomaly_scorer import HealthScore


class TestScoreToPriority:
    def test_critical_score(self):
        assert _score_to_priority(15.0) == AlertPriority.P1

    def test_unhealthy_score(self):
        assert _score_to_priority(45.0) == AlertPriority.P2

    def test_degraded_score(self):
        assert _score_to_priority(65.0) == AlertPriority.P3

    def test_healthy_score(self):
        assert _score_to_priority(90.0) == AlertPriority.P4

    def test_boundary_30(self):
        assert _score_to_priority(30.0) == AlertPriority.P2

    def test_boundary_60(self):
        assert _score_to_priority(60.0) == AlertPriority.P3

    def test_boundary_80(self):
        assert _score_to_priority(80.0) == AlertPriority.P4


class TestAlertResult:
    def test_to_dict(self):
        result = AlertResult(
            channel=AlertChannel.SLACK,
            success=True,
            node_name="gpu-node-01",
            message="Alert sent",
            ticket_id="JIRA-123",
        )
        d = result.to_dict()
        assert d["channel"] == "slack"
        assert d["success"] is True
        assert d["node_name"] == "gpu-node-01"
        assert d["ticket_id"] == "JIRA-123"


class TestAutoRemediator:
    def _make_config(self, **kwargs) -> AlertConfig:
        defaults = {
            "slack_webhook_url": "https://hooks.slack.com/test",
            "pagerduty_routing_key": "test-key",
            "jira_url": "https://test.atlassian.net",
            "jira_api_token": "test-token",
            "jira_email": "test@example.com",
            "jira_project_key": "GPU",
        }
        defaults.update(kwargs)
        return AlertConfig(**defaults)

    def _make_score(self, **kwargs) -> HealthScore:
        defaults = {
            "overall_score": 80.0,
            "node_name": "gpu-node-01",
            "category": "healthy",
            "all_issues": [],
            "gpu_score": 90.0,
            "node_score": 85.0,
            "network_score": 95.0,
        }
        defaults.update(kwargs)
        return HealthScore(**defaults)

    def test_healthy_no_alerts(self):
        config = self._make_config()
        remediator = AutoRemediator(config, dry_run=True)
        score = self._make_score(overall_score=90.0, category="healthy")
        results = remediator.process_health_score(score)
        assert len(results) == 0

    def test_degraded_sends_slack_only(self):
        config = self._make_config(
            pagerduty_routing_key="",
            jira_url="",
            jira_api_token="",
        )
        remediator = AutoRemediator(config, dry_run=True)
        score = self._make_score(
            overall_score=65.0,
            category="degraded",
            all_issues=["Temperature elevated"],
        )
        results = remediator.process_health_score(score)
        assert len(results) == 1
        assert results[0].channel == AlertChannel.SLACK
        assert results[0].success is True

    def test_critical_sends_all_channels(self):
        config = self._make_config()
        remediator = AutoRemediator(config, dry_run=True)
        score = self._make_score(
            overall_score=15.0,
            category="critical",
            all_issues=["GPU fell off the bus"],
        )
        results = remediator.process_health_score(score)
        channels = {r.channel for r in results}
        assert AlertChannel.SLACK in channels
        assert AlertChannel.PAGERDUTY in channels
        assert AlertChannel.JIRA in channels

    def test_unhealthy_sends_slack_and_jira(self):
        config = self._make_config(pagerduty_routing_key="")  # no PD
        remediator = AutoRemediator(config, dry_run=True)
        score = self._make_score(
            overall_score=45.0,
            category="unhealthy",
            all_issues=["ECC errors"],
        )
        results = remediator.process_health_score(score)
        channels = {r.channel for r in results}
        assert AlertChannel.SLACK in channels
        assert AlertChannel.JIRA in channels
        assert AlertChannel.PAGERDUTY not in channels

    def test_dry_run_slack(self):
        config = self._make_config()
        remediator = AutoRemediator(config, dry_run=True)
        score = self._make_score(overall_score=50.0, category="unhealthy")
        result = remediator.send_slack_alert(score, AlertPriority.P2)
        assert result.success is True
        assert "DRY RUN" in result.message

    def test_dry_run_pagerduty(self):
        config = self._make_config()
        remediator = AutoRemediator(config, dry_run=True)
        score = self._make_score(overall_score=20.0, category="critical")
        result = remediator.send_pagerduty_alert(score, AlertPriority.P1)
        assert result.success is True
        assert "DRY RUN" in result.message
        assert result.ticket_id != ""

    def test_dry_run_jira(self):
        config = self._make_config()
        remediator = AutoRemediator(config, dry_run=True)
        score = self._make_score(overall_score=40.0, category="unhealthy")
        result = remediator.create_jira_ticket(score, AlertPriority.P2)
        assert result.success is True
        assert "DRY RUN" in result.message

    def test_deduplication(self):
        config = self._make_config()
        remediator = AutoRemediator(config, dry_run=True)
        score = self._make_score(
            overall_score=50.0,
            category="unhealthy",
            all_issues=["Issue"],
        )

        # First call sends
        result1 = remediator.send_slack_alert(score, AlertPriority.P2)
        assert "DRY RUN" in result1.message

        # Second call is deduped
        result2 = remediator.send_slack_alert(score, AlertPriority.P2)
        assert "Deduped" in result2.message

    def test_dedup_different_nodes(self):
        config = self._make_config()
        remediator = AutoRemediator(config, dry_run=True)

        score1 = self._make_score(node_name="node-1", overall_score=50.0, category="unhealthy")
        score2 = self._make_score(node_name="node-2", overall_score=50.0, category="unhealthy")

        result1 = remediator.send_slack_alert(score1, AlertPriority.P2)
        result2 = remediator.send_slack_alert(score2, AlertPriority.P2)

        # Different nodes should not be deduped
        assert "DRY RUN" in result1.message
        assert "DRY RUN" in result2.message

    def test_clear_dedup_cache(self):
        config = self._make_config()
        remediator = AutoRemediator(config, dry_run=True)
        score = self._make_score(overall_score=50.0, category="unhealthy")

        remediator.send_slack_alert(score, AlertPriority.P2)
        remediator.clear_dedup_cache()

        # After clearing, should send again
        result = remediator.send_slack_alert(score, AlertPriority.P2)
        assert "DRY RUN" in result.message

    def test_alert_history(self):
        config = self._make_config()
        remediator = AutoRemediator(config, dry_run=True)
        score = self._make_score(
            overall_score=15.0,
            category="critical",
            all_issues=["Critical failure"],
        )
        remediator.process_health_score(score)
        history = remediator.get_alert_history()
        assert len(history) >= 1
        assert all(isinstance(h, dict) for h in history)

    def test_no_slack_without_webhook(self):
        config = self._make_config(slack_webhook_url="")
        remediator = AutoRemediator(config, dry_run=True)
        score = self._make_score(overall_score=50.0, category="unhealthy")
        results = remediator.process_health_score(score)
        slack_results = [r for r in results if r.channel == AlertChannel.SLACK]
        assert len(slack_results) == 0

    def test_no_pagerduty_without_key(self):
        config = self._make_config(pagerduty_routing_key="")
        remediator = AutoRemediator(config, dry_run=True)
        score = self._make_score(overall_score=15.0, category="critical")
        results = remediator.process_health_score(score)
        pd_results = [r for r in results if r.channel == AlertChannel.PAGERDUTY]
        assert len(pd_results) == 0

    def test_no_jira_without_url(self):
        config = self._make_config(jira_url="", jira_api_token="")
        remediator = AutoRemediator(config, dry_run=True)
        score = self._make_score(overall_score=40.0, category="unhealthy")
        results = remediator.process_health_score(score)
        jira_results = [r for r in results if r.channel == AlertChannel.JIRA]
        assert len(jira_results) == 0

    def test_pagerduty_only_below_threshold(self):
        config = self._make_config(pagerduty_threshold=30.0)
        remediator = AutoRemediator(config, dry_run=True)

        # Score above PD threshold — no PD alert
        score = self._make_score(overall_score=45.0, category="unhealthy")
        results = remediator.process_health_score(score)
        pd_results = [r for r in results if r.channel == AlertChannel.PAGERDUTY]
        assert len(pd_results) == 0

    def test_jira_only_below_threshold(self):
        config = self._make_config(
            jira_threshold=60.0,
            pagerduty_routing_key="",
        )
        remediator = AutoRemediator(config, dry_run=True)

        # Score above JIRA threshold — no JIRA ticket
        score = self._make_score(overall_score=65.0, category="degraded")
        results = remediator.process_health_score(score)
        jira_results = [r for r in results if r.channel == AlertChannel.JIRA]
        assert len(jira_results) == 0
