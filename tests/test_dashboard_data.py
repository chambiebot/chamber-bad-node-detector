"""Tests for dashboard data generation."""

import time

import pytest

from chamber_node_detector.fleet_analyzer import FleetAnalyzer, NodeSnapshot
from chamber_node_detector.historical_tracker import HistoricalTracker
from chamber_node_detector.maintenance_scheduler import (
    MaintenanceScheduler,
    MaintenanceWindow,
)
from chamber_node_detector.predictive_failure import PredictiveFailureDetector
from chamber_node_detector.dashboard_data import (
    generate_dashboard_payload,
    generate_failure_timeline,
    generate_fleet_heatmap,
    generate_maintenance_calendar,
    generate_risk_scores,
)


def _build_fleet_analyzer(num_nodes: int = 5) -> FleetAnalyzer:
    analyzer = FleetAnalyzer()
    for i in range(num_nodes):
        score = 95.0 - i * 15  # 95, 80, 65, 50, 35
        analyzer.update_node(NodeSnapshot(
            node_name=f"node-{i}",
            health_score=score,
            gpu_score=score,
            network_score=90.0,
            gpu_temperatures=[65.0 + i * 5],
            ecc_sbe_total=i * 10,
            ecc_dbe_total=1 if i >= 3 else 0,
            gpu_model="A100",
            rack_id=f"rack-{i // 2}",
        ))
    return analyzer


def _build_tracker_with_data(num_nodes: int = 5) -> HistoricalTracker:
    tracker = HistoricalTracker(min_samples=5)
    base = time.time() - 3600 * 24
    for n in range(num_nodes):
        node = f"node-{n}"
        for i in range(30):
            ts = base + i * 1800
            tracker.record_gpu_snapshot(
                node, 0,
                temperature=65.0 + i * 0.3 * (n + 1),
                ecc_sbe=i * (n + 1),
                ecc_dbe=0,
                power_draw=250.0,
                clock_sm=1500 - i * 3 * (n + 1),
                timestamp=ts,
            )
    return tracker


class TestFleetHeatmap:
    def test_basic_heatmap(self):
        analyzer = _build_fleet_analyzer()
        heatmap = generate_fleet_heatmap(analyzer)
        assert heatmap["type"] == "fleet_heatmap"
        assert heatmap["total_nodes"] == 5
        assert len(heatmap["nodes"]) == 5
        assert "summary" in heatmap
        assert heatmap["summary"]["healthy"] >= 0

    def test_node_colors(self):
        analyzer = _build_fleet_analyzer()
        heatmap = generate_fleet_heatmap(analyzer)
        colors_found = set()
        for node in heatmap["nodes"]:
            assert "color" in node
            assert node["color"] in ("green", "yellow", "orange", "red")
            colors_found.add(node["color"])
        # With scores 95, 80, 65, 50, 35 we should see multiple colors
        assert len(colors_found) >= 2

    def test_empty_fleet(self):
        analyzer = FleetAnalyzer()
        heatmap = generate_fleet_heatmap(analyzer)
        assert heatmap["total_nodes"] == 0
        assert len(heatmap["nodes"]) == 0

    def test_has_rack_summary(self):
        analyzer = _build_fleet_analyzer()
        heatmap = generate_fleet_heatmap(analyzer)
        assert "rack_summary" in heatmap


class TestFailureTimeline:
    def test_basic_timeline(self):
        tracker = _build_tracker_with_data()
        detector = PredictiveFailureDetector(tracker)
        timeline = generate_failure_timeline(detector)
        assert timeline["type"] == "failure_timeline"
        assert "events" in timeline
        assert "horizon_hours" in timeline

    def test_events_sorted_chronologically(self):
        tracker = _build_tracker_with_data()
        detector = PredictiveFailureDetector(tracker)
        timeline = generate_failure_timeline(detector)
        events = timeline["events"]
        for i in range(len(events) - 1):
            assert events[i]["predicted_failure_time"] <= events[i + 1]["predicted_failure_time"]

    def test_horizon_filter(self):
        tracker = _build_tracker_with_data()
        detector = PredictiveFailureDetector(tracker)
        # Very short horizon
        timeline = generate_failure_timeline(detector, horizon_hours=0.01)
        # Should have very few or no events
        assert timeline["total_predicted_failures"] <= len(tracker.get_tracked_nodes())

    def test_event_structure(self):
        tracker = _build_tracker_with_data()
        detector = PredictiveFailureDetector(tracker)
        timeline = generate_failure_timeline(detector, horizon_hours=168)
        if timeline["events"]:
            event = timeline["events"][0]
            assert "node_name" in event
            assert "gpu_id" in event
            assert "predicted_failure_time" in event
            assert "hours_from_now" in event
            assert "failure_mode" in event
            assert "risk_level" in event


class TestRiskScores:
    def test_basic_risk_scores(self):
        analyzer = _build_fleet_analyzer()
        tracker = _build_tracker_with_data()
        detector = PredictiveFailureDetector(tracker)
        scores = generate_risk_scores(detector, analyzer)
        assert scores["type"] == "risk_scores"
        assert scores["total_nodes"] >= 1
        assert "nodes" in scores

    def test_sorted_by_risk(self):
        analyzer = _build_fleet_analyzer()
        tracker = _build_tracker_with_data()
        detector = PredictiveFailureDetector(tracker)
        scores = generate_risk_scores(detector, analyzer)
        nodes = scores["nodes"]
        for i in range(len(nodes) - 1):
            assert nodes[i]["composite_risk_score"] >= nodes[i + 1]["composite_risk_score"]

    def test_node_structure(self):
        analyzer = _build_fleet_analyzer()
        tracker = _build_tracker_with_data()
        detector = PredictiveFailureDetector(tracker)
        scores = generate_risk_scores(detector, analyzer)
        if scores["nodes"]:
            node = scores["nodes"][0]
            assert "node_name" in node
            assert "current_health_score" in node
            assert "predictive_risk" in node
            assert "composite_risk_score" in node
            assert "risk_level" in node


class TestMaintenanceCalendar:
    def test_basic_calendar(self):
        tracker = _build_tracker_with_data()
        detector = PredictiveFailureDetector(tracker)
        scheduler = MaintenanceScheduler(detector)
        calendar = generate_maintenance_calendar(scheduler)
        assert calendar["type"] == "maintenance_calendar"
        assert "days" in calendar
        assert "windows" in calendar
        assert "total_tasks" in calendar

    def test_tasks_grouped_by_day(self):
        tracker = _build_tracker_with_data()
        detector = PredictiveFailureDetector(tracker)
        scheduler = MaintenanceScheduler(detector)
        calendar = generate_maintenance_calendar(scheduler)
        for day, tasks in calendar["days"].items():
            # Day should be YYYY-MM-DD format
            assert len(day) == 10
            assert day[4] == "-"
            assert isinstance(tasks, list)
            for task in tasks:
                assert "node_name" in task
                assert "priority" in task
                assert "scheduled_time_iso" in task


class TestDashboardPayload:
    def test_full_payload(self):
        analyzer = _build_fleet_analyzer()
        tracker = _build_tracker_with_data()
        payload = generate_dashboard_payload(analyzer, tracker)
        assert payload["version"] == "3.0.0"
        assert "heatmap" in payload
        assert "failure_timeline" in payload
        assert "risk_scores" in payload
        assert "maintenance_calendar" in payload

    def test_payload_with_explicit_components(self):
        analyzer = _build_fleet_analyzer()
        tracker = _build_tracker_with_data()
        detector = PredictiveFailureDetector(tracker)
        scheduler = MaintenanceScheduler(detector)
        payload = generate_dashboard_payload(
            analyzer, tracker,
            detector=detector,
            scheduler=scheduler,
        )
        assert payload["version"] == "3.0.0"
        assert payload["heatmap"]["type"] == "fleet_heatmap"
        assert payload["failure_timeline"]["type"] == "failure_timeline"
        assert payload["risk_scores"]["type"] == "risk_scores"
        assert payload["maintenance_calendar"]["type"] == "maintenance_calendar"

    def test_payload_generated_at(self):
        analyzer = _build_fleet_analyzer()
        tracker = _build_tracker_with_data()
        before = time.time()
        payload = generate_dashboard_payload(analyzer, tracker)
        after = time.time()
        assert before <= payload["generated_at"] <= after
