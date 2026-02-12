"""Tests for the historical health tracker."""

import pytest
import time

from chamber_node_detector.historical_tracker import (
    HistoricalTracker,
    TrendDirection,
    TrendAnalysis,
    MetricSample,
    NodeHealthHistory,
    _compute_slope,
    _classify_trend,
)


class TestComputeSlope:
    def test_flat_data(self):
        samples = [MetricSample(timestamp=i * 3600, value=50.0) for i in range(10)]
        assert abs(_compute_slope(samples)) < 0.01

    def test_increasing_data(self):
        # 1 unit increase per hour
        samples = [MetricSample(timestamp=i * 3600, value=float(i)) for i in range(10)]
        slope = _compute_slope(samples)
        assert abs(slope - 1.0) < 0.01

    def test_decreasing_data(self):
        samples = [MetricSample(timestamp=i * 3600, value=100.0 - float(i)) for i in range(10)]
        slope = _compute_slope(samples)
        assert slope < -0.5

    def test_single_sample(self):
        assert _compute_slope([MetricSample(timestamp=0, value=1.0)]) == 0.0

    def test_empty_samples(self):
        assert _compute_slope([]) == 0.0

    def test_same_timestamp(self):
        samples = [MetricSample(timestamp=100, value=v) for v in [1.0, 2.0, 3.0]]
        assert _compute_slope(samples) == 0.0


class TestClassifyTrend:
    def test_stable(self):
        assert _classify_trend(0.1, "temperature", 0.5, 2.0) == TrendDirection.STABLE

    def test_degrading(self):
        assert _classify_trend(1.0, "temperature", 0.5, 2.0) == TrendDirection.DEGRADING

    def test_rapidly_degrading(self):
        assert _classify_trend(3.0, "temperature", 0.5, 2.0) == TrendDirection.RAPIDLY_DEGRADING

    def test_improving(self):
        assert _classify_trend(-1.0, "temperature", 0.5, 2.0) == TrendDirection.IMPROVING


class TestHistoricalTracker:
    def _make_tracker(self, **kwargs):
        defaults = {"window_size": 500, "min_samples": 5}
        defaults.update(kwargs)
        return HistoricalTracker(**defaults)

    def test_record_and_retrieve(self):
        tracker = self._make_tracker()
        base_ts = 1000000.0
        for i in range(10):
            tracker.record("node-1", 0, "temperature", 65.0 + i * 0.1, base_ts + i * 60)

        history = tracker.get_metric_history("node-1", 0, "temperature")
        assert len(history) == 10
        assert history[0]["value"] == 65.0
        assert history[-1]["value"] == pytest.approx(65.9, 0.01)

    def test_record_gpu_snapshot(self):
        tracker = self._make_tracker()
        tracker.record_gpu_snapshot(
            "node-1", 0,
            temperature=72.0,
            ecc_sbe=5,
            ecc_dbe=0,
            power_draw=250.0,
            clock_sm=1410,
            xid_count=0,
            timestamp=1000000.0,
        )
        history = tracker.get_metric_history("node-1", 0, "temperature")
        assert len(history) == 1
        assert history[0]["value"] == 72.0

    def test_analyze_stable_temperature(self):
        tracker = self._make_tracker()
        base_ts = 1000000.0
        for i in range(20):
            tracker.record("node-1", 0, "temperature", 65.0, base_ts + i * 3600)

        trend = tracker.analyze_metric("node-1", 0, "temperature")
        assert trend is not None
        assert trend.direction == TrendDirection.STABLE
        assert trend.metric_name == "temperature"

    def test_analyze_increasing_temperature(self):
        tracker = self._make_tracker()
        base_ts = 1000000.0
        # Temperature increasing by 2°C per hour
        for i in range(20):
            tracker.record("node-1", 0, "temperature", 65.0 + i * 2.0, base_ts + i * 3600)

        trend = tracker.analyze_metric("node-1", 0, "temperature")
        assert trend is not None
        assert trend.direction in (TrendDirection.DEGRADING, TrendDirection.RAPIDLY_DEGRADING)
        assert trend.slope > 1.0
        assert trend.alert_message != ""

    def test_analyze_increasing_ecc_errors(self):
        tracker = self._make_tracker()
        base_ts = 1000000.0
        for i in range(20):
            tracker.record("node-1", 0, "ecc_sbe", float(i * 5), base_ts + i * 3600)

        trend = tracker.analyze_metric("node-1", 0, "ecc_sbe")
        assert trend is not None
        assert trend.direction in (TrendDirection.DEGRADING, TrendDirection.RAPIDLY_DEGRADING)

    def test_analyze_insufficient_data(self):
        tracker = self._make_tracker(min_samples=10)
        for i in range(5):
            tracker.record("node-1", 0, "temperature", 65.0, 1000000.0 + i * 60)

        trend = tracker.analyze_metric("node-1", 0, "temperature")
        assert trend is None

    def test_analyze_nonexistent_metric(self):
        tracker = self._make_tracker()
        assert tracker.analyze_metric("node-1", 0, "nonexistent") is None

    def test_analyze_node_stable(self):
        tracker = self._make_tracker()
        base_ts = 1000000.0
        for i in range(20):
            tracker.record_gpu_snapshot(
                "node-1", 0,
                temperature=65.0,
                ecc_sbe=0,
                ecc_dbe=0,
                power_draw=250.0,
                clock_sm=1410,
                timestamp=base_ts + i * 3600,
            )

        result = tracker.analyze_node("node-1")
        assert result.node_name == "node-1"
        assert result.overall_trend == TrendDirection.STABLE
        assert len(result.degrading_metrics) == 0

    def test_analyze_node_degrading(self):
        tracker = self._make_tracker()
        base_ts = 1000000.0
        for i in range(20):
            tracker.record_gpu_snapshot(
                "node-1", 0,
                temperature=65.0 + i * 3.0,  # rapidly degrading
                ecc_sbe=i * 20,               # rapidly degrading
                ecc_dbe=0,
                power_draw=250.0,
                clock_sm=1410,
                timestamp=base_ts + i * 3600,
            )

        result = tracker.analyze_node("node-1")
        assert result.overall_trend in (TrendDirection.DEGRADING, TrendDirection.RAPIDLY_DEGRADING)
        assert len(result.degrading_metrics) >= 1
        assert result.recommendation != ""

    def test_analyze_node_no_data(self):
        tracker = self._make_tracker()
        result = tracker.analyze_node("nonexistent")
        assert result.overall_trend == TrendDirection.STABLE
        assert "Insufficient data" in result.recommendation

    def test_get_tracked_nodes(self):
        tracker = self._make_tracker()
        tracker.record("node-1", 0, "temperature", 65.0)
        tracker.record("node-2", 0, "temperature", 70.0)
        tracker.record("node-1", 1, "temperature", 66.0)

        nodes = tracker.get_tracked_nodes()
        assert nodes == ["node-1", "node-2"]

    def test_clear_node(self):
        tracker = self._make_tracker()
        tracker.record("node-1", 0, "temperature", 65.0)
        tracker.record("node-2", 0, "temperature", 70.0)

        tracker.clear_node("node-1")
        assert "node-1" not in tracker.get_tracked_nodes()
        assert "node-2" in tracker.get_tracked_nodes()

    def test_clear_all(self):
        tracker = self._make_tracker()
        tracker.record("node-1", 0, "temperature", 65.0)
        tracker.record("node-2", 0, "temperature", 70.0)

        tracker.clear_all()
        assert tracker.get_tracked_nodes() == []

    def test_window_size_respected(self):
        tracker = self._make_tracker(window_size=10)
        for i in range(20):
            tracker.record("node-1", 0, "temperature", float(i), float(i))

        history = tracker.get_metric_history("node-1", 0, "temperature")
        assert len(history) == 10
        assert history[0]["value"] == 10.0  # oldest kept

    def test_metric_history_limit(self):
        tracker = self._make_tracker()
        for i in range(50):
            tracker.record("node-1", 0, "temperature", float(i), float(i))

        history = tracker.get_metric_history("node-1", 0, "temperature", limit=5)
        assert len(history) == 5

    def test_trend_analysis_to_dict(self):
        analysis = TrendAnalysis(
            metric_name="temperature",
            direction=TrendDirection.DEGRADING,
            current_value=85.0,
            mean_value=75.0,
            slope=2.5,
            samples=20,
            time_span_hours=10.0,
            alert_message="Temperature rising",
        )
        d = analysis.to_dict()
        assert d["metric_name"] == "temperature"
        assert d["direction"] == "degrading"
        assert d["current_value"] == 85.0
        assert d["slope"] == 2.5

    def test_node_health_history_to_dict(self):
        history = NodeHealthHistory(
            node_name="node-1",
            overall_trend=TrendDirection.DEGRADING,
            degrading_metrics=["gpu0:temperature"],
            recommendation="Schedule maintenance",
        )
        d = history.to_dict()
        assert d["node_name"] == "node-1"
        assert d["overall_trend"] == "degrading"
        assert len(d["degrading_metrics"]) == 1

    def test_decreasing_clock_detected_as_degrading(self):
        tracker = self._make_tracker()
        base_ts = 1000000.0
        for i in range(20):
            tracker.record("node-1", 0, "clock_sm", 1410.0 - i * 50.0, base_ts + i * 3600)

        trend = tracker.analyze_metric("node-1", 0, "clock_sm")
        assert trend is not None
        assert trend.direction in (TrendDirection.DEGRADING, TrendDirection.RAPIDLY_DEGRADING)

    def test_single_degrading_metric_recommendation(self):
        tracker = self._make_tracker()
        base_ts = 1000000.0
        # Only temperature is degrading, everything else stable
        for i in range(20):
            tracker.record("node-1", 0, "temperature", 65.0 + i * 3.0, base_ts + i * 3600)
            tracker.record("node-1", 0, "ecc_sbe", 0.0, base_ts + i * 3600)
            tracker.record("node-1", 0, "power_draw", 250.0, base_ts + i * 3600)

        result = tracker.analyze_node("node-1")
        assert result.overall_trend == TrendDirection.DEGRADING or result.overall_trend == TrendDirection.RAPIDLY_DEGRADING
        assert "Monitor closely" in result.recommendation or "maintenance" in result.recommendation.lower()
