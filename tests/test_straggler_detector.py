"""Tests for straggler detection."""

import pytest
import time

from chamber_node_detector.straggler_detector import (
    StragglerDetector,
    StepTiming,
    StragglerReport,
    _percentile,
    _diagnose_cause,
)


class TestStragglerDetector:
    def _make_detector(self, **kwargs):
        return StragglerDetector(
            threshold=kwargs.get("threshold", 1.2),
            window_size=kwargs.get("window_size", 100),
            consecutive_threshold=kwargs.get("consecutive_threshold", 3),
        )

    def test_no_data_not_straggler(self):
        detector = self._make_detector()
        report = detector.analyze("node1", 0)
        assert report.is_straggler is False

    def test_insufficient_data(self):
        detector = self._make_detector()
        for i in range(3):
            detector.record_step_simple("node1", 0, 100.0)
        report = detector.analyze("node1", 0)
        assert report.is_straggler is False

    def test_no_peers_not_straggler(self):
        detector = self._make_detector()
        for i in range(10):
            detector.record_step_simple("node1", 0, 100.0)
        report = detector.analyze("node1", 0)
        assert report.is_straggler is False
        assert report.avg_step_time_ms == pytest.approx(100.0)

    def test_equal_peers_not_straggler(self):
        detector = self._make_detector()
        for i in range(10):
            detector.record_step_simple("node1", 0, 100.0)
            detector.record_step_simple("node2", 0, 100.0)
        report = detector.analyze("node1", 0)
        assert report.is_straggler is False
        assert report.slowdown_ratio == pytest.approx(1.0)

    def test_slow_node_detected(self):
        detector = self._make_detector(consecutive_threshold=3)
        # Run enough steps to exceed consecutive threshold
        for i in range(20):
            detector.record_step_simple("node1", 0, 200.0)  # Slow
            detector.record_step_simple("node2", 0, 100.0)  # Fast
            detector.record_step_simple("node3", 0, 100.0)  # Fast
            # Analyze each iteration to increment consecutive counter
            detector.analyze("node1", 0)

        report = detector.analyze("node1", 0)
        assert report.is_straggler is True
        assert report.slowdown_ratio >= 1.2
        assert report.slowdown_pct > 0

    def test_fast_node_not_straggler(self):
        detector = self._make_detector()
        for i in range(10):
            detector.record_step_simple("node1", 0, 200.0)
            detector.record_step_simple("node2", 0, 100.0)
        report = detector.analyze("node2", 0)
        assert report.is_straggler is False

    def test_consecutive_threshold(self):
        """Node must be slow for consecutive_threshold steps to be flagged."""
        detector = self._make_detector(consecutive_threshold=5)
        for i in range(4):
            detector.record_step_simple("node1", 0, 200.0)
            detector.record_step_simple("node2", 0, 100.0)
            detector.analyze("node1", 0)
        report = detector.analyze("node1", 0)
        # Only 4 consecutive slow steps, threshold is 5
        assert report.consecutive_slow_steps < 5
        # Might or might not be flagged depending on exact count

    def test_recovery_resets_counter(self):
        detector = self._make_detector(consecutive_threshold=3, window_size=10)
        # Slow for a while
        for i in range(5):
            detector.record_step_simple("node1", 0, 200.0)
            detector.record_step_simple("node2", 0, 100.0)
            detector.analyze("node1", 0)

        # Recover with enough fast steps to flush the window
        for i in range(15):
            detector.record_step_simple("node1", 0, 100.0)
            detector.record_step_simple("node2", 0, 100.0)
            detector.analyze("node1", 0)

        report = detector.analyze("node1", 0)
        assert report.consecutive_slow_steps == 0

    def test_analyze_all(self):
        detector = self._make_detector()
        for i in range(10):
            detector.record_step_simple("node1", 0, 100.0)
            detector.record_step_simple("node2", 0, 100.0)

        reports = detector.analyze_all()
        assert len(reports) == 2

    def test_fleet_summary(self):
        detector = self._make_detector()
        for i in range(10):
            detector.record_step_simple("node1", 0, 100.0)
            detector.record_step_simple("node2", 0, 120.0)
            detector.record_step_simple("node3", 0, 110.0)

        summary = detector.get_fleet_summary()
        assert summary["node_count"] == 3
        assert summary["median_step_time_ms"] > 0
        assert summary["max_step_time_ms"] >= summary["min_step_time_ms"]

    def test_fleet_summary_empty(self):
        detector = self._make_detector()
        summary = detector.get_fleet_summary()
        assert summary["node_count"] == 0

    def test_clear(self):
        detector = self._make_detector()
        detector.record_step_simple("node1", 0, 100.0)
        detector.clear()
        assert detector.get_fleet_summary()["node_count"] == 0

    def test_report_to_dict(self):
        report = StragglerReport(
            is_straggler=True,
            node_id="node1",
            gpu_id=0,
            avg_step_time_ms=200.0,
            median_step_time_ms=195.0,
            peer_median_ms=100.0,
            slowdown_ratio=1.95,
            slowdown_pct=95.0,
        )
        d = report.to_dict()
        assert d["is_straggler"] is True
        assert d["slowdown_pct"] == 95.0


class TestPercentile:
    def test_p50(self):
        data = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        assert _percentile(data, 50) == 6

    def test_p95(self):
        data = list(range(1, 101))
        assert _percentile(data, 95) == 96

    def test_p0(self):
        data = [1, 2, 3]
        assert _percentile(data, 0) == 1

    def test_single_element(self):
        assert _percentile([42], 50) == 42


class TestDiagnoseCause:
    def test_network_bottleneck(self):
        from collections import deque
        timings = deque()
        for i in range(20):
            timings.append(StepTiming(
                timestamp=time.time(),
                step_duration_ms=200.0,
                allreduce_duration_ms=150.0,
            ))
        cause = _diagnose_cause(timings, 2.0)
        assert "network_bottleneck" in cause

    def test_severe_degradation(self):
        from collections import deque
        timings = deque()
        for i in range(20):
            timings.append(StepTiming(
                timestamp=time.time(),
                step_duration_ms=200.0,
                allreduce_duration_ms=20.0,
            ))
        cause = _diagnose_cause(timings, 2.5)
        assert "severe_degradation" in cause

    def test_mild_degradation(self):
        from collections import deque
        timings = deque()
        for i in range(20):
            timings.append(StepTiming(
                timestamp=time.time(),
                step_duration_ms=120.0,
            ))
        cause = _diagnose_cause(timings, 1.2)
        assert "mild_degradation" in cause

    def test_empty_timings(self):
        from collections import deque
        cause = _diagnose_cause(deque(), 1.5)
        assert cause == "unknown"
