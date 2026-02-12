"""Tests for the remediation engine."""

import pytest
from unittest.mock import patch, MagicMock

from chamber_node_detector.remediation import (
    RemediationAction,
    RemediationConfig,
    RemediationEvent,
    RemediationEngine,
)
from chamber_node_detector.anomaly_scorer import HealthScore


class TestRemediationEvent:
    def test_to_dict(self):
        event = RemediationEvent(
            action=RemediationAction.CORDON,
            node_name="gpu-node-01",
            health_score=45.0,
            reason="Below threshold",
            success=True,
        )
        d = event.to_dict()
        assert d["action"] == "cordon"
        assert d["node_name"] == "gpu-node-01"
        assert d["health_score"] == 45.0
        assert d["success"] is True


class TestRemediationEngine:
    def _make_config(self, **kwargs) -> RemediationConfig:
        defaults = {
            "enabled": True,
            "dry_run": True,
            "cordon_threshold": 60.0,
            "drain_threshold": 30.0,
            "alert_webhook_url": "https://hooks.slack.com/test",
        }
        defaults.update(kwargs)
        return RemediationConfig(**defaults)

    def _make_score(self, **kwargs) -> HealthScore:
        defaults = {
            "overall_score": 80.0,
            "node_name": "gpu-node-01",
            "category": "healthy",
            "all_issues": [],
        }
        defaults.update(kwargs)
        return HealthScore(**defaults)

    def test_disabled_no_action(self):
        config = self._make_config(enabled=False)
        engine = RemediationEngine(config)
        score = self._make_score(overall_score=10.0)
        events = engine.evaluate_and_act(score)
        assert len(events) == 0

    def test_healthy_no_remediation(self):
        config = self._make_config()
        engine = RemediationEngine(config)
        score = self._make_score(overall_score=90.0)
        events = engine.evaluate_and_act(score)
        assert len(events) == 0

    def test_degraded_sends_alert(self):
        config = self._make_config()
        engine = RemediationEngine(config)
        score = self._make_score(
            overall_score=65.0,
            category="degraded",
            all_issues=["Temperature elevated"],
        )
        events = engine.evaluate_and_act(score)
        # Should only alert, not cordon (65 > 60)
        assert any(e.action == RemediationAction.ALERT for e in events)
        assert not any(e.action == RemediationAction.CORDON for e in events)

    def test_unhealthy_cordons_node(self):
        config = self._make_config()
        engine = RemediationEngine(config)
        score = self._make_score(
            overall_score=45.0,
            category="unhealthy",
            all_issues=["ECC errors detected"],
        )
        events = engine.evaluate_and_act(score)
        assert any(e.action == RemediationAction.CORDON for e in events)
        assert any(e.action == RemediationAction.ALERT for e in events)

    def test_critical_drains_node(self):
        config = self._make_config()
        engine = RemediationEngine(config)
        score = self._make_score(
            overall_score=15.0,
            category="critical",
            all_issues=["GPU fell off the bus"],
        )
        events = engine.evaluate_and_act(score)
        assert any(e.action == RemediationAction.CORDON for e in events)
        assert any(e.action == RemediationAction.DRAIN for e in events)

    def test_cordon_only_once(self):
        config = self._make_config()
        engine = RemediationEngine(config)
        score = self._make_score(overall_score=45.0, category="unhealthy")

        events1 = engine.evaluate_and_act(score)
        cordon_events1 = [e for e in events1 if e.action == RemediationAction.CORDON]
        assert len(cordon_events1) == 1

        events2 = engine.evaluate_and_act(score)
        cordon_events2 = [e for e in events2 if e.action == RemediationAction.CORDON]
        assert len(cordon_events2) == 0  # Already cordoned

    def test_uncordon_on_recovery(self):
        config = self._make_config()
        engine = RemediationEngine(config)

        # First cordon
        bad_score = self._make_score(overall_score=45.0, category="unhealthy")
        engine.evaluate_and_act(bad_score)

        # Then recover
        good_score = self._make_score(overall_score=85.0, category="healthy")
        events = engine.evaluate_and_act(good_score)
        assert any(e.action == RemediationAction.UNCORDON for e in events)

    def test_dry_run_success(self):
        config = self._make_config(dry_run=True)
        engine = RemediationEngine(config)
        score = self._make_score(overall_score=25.0, category="critical")
        events = engine.evaluate_and_act(score)
        # Dry run should succeed without actually running kubectl
        for e in events:
            if e.action in (RemediationAction.CORDON, RemediationAction.DRAIN, RemediationAction.ALERT):
                assert e.success is True

    def test_no_alert_without_webhook(self):
        config = self._make_config(alert_webhook_url="")
        engine = RemediationEngine(config)
        score = self._make_score(overall_score=65.0, category="degraded")
        events = engine.evaluate_and_act(score)
        alert_events = [e for e in events if e.action == RemediationAction.ALERT]
        for e in alert_events:
            assert "No webhook URL" in e.error

    def test_history_tracking(self):
        config = self._make_config()
        engine = RemediationEngine(config)
        score = self._make_score(overall_score=45.0, category="unhealthy")
        engine.evaluate_and_act(score)
        history = engine.get_history()
        assert len(history) > 0
        assert all(isinstance(h, dict) for h in history)
