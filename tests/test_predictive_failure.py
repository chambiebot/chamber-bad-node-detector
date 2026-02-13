"""Tests for predictive failure detection."""

import time

import pytest

from chamber_node_detector.historical_tracker import HistoricalTracker
from chamber_node_detector.predictive_failure import (
    FAILURE_THRESHOLDS,
    FailurePrediction,
    GPUFailureForecast,
    NodeFailureForecast,
    PredictiveFailureDetector,
    RiskLevel,
    _classify_risk,
    _compute_linear_regression,
    _estimate_time_to_threshold,
    _max_risk,
    _risk_priority,
)


class TestLinearRegression:
    def test_flat_line(self):
        """No trend → slope ≈ 0."""
        tracker = HistoricalTracker(min_samples=5)
        base = time.time() - 3600 * 10
        for i in range(20):
            tracker.record("node1", 0, "temperature", 70.0, base + i * 600)
        samples = list(tracker._metrics["node1:gpu0:temperature"])
        slope, intercept, r2 = _compute_linear_regression(samples)
        assert abs(slope) < 0.01

    def test_increasing_trend(self):
        """Linearly increasing values → positive slope."""
        tracker = HistoricalTracker(min_samples=5)
        base = time.time() - 3600 * 10
        for i in range(20):
            # 70°C + 1°C per hour
            tracker.record("node1", 0, "temperature", 70.0 + i * 0.5, base + i * 3600)
        samples = list(tracker._metrics["node1:gpu0:temperature"])
        slope, intercept, r2 = _compute_linear_regression(samples)
        assert slope > 0.4  # ~0.5°C/hr
        assert r2 > 0.99

    def test_decreasing_trend(self):
        tracker = HistoricalTracker(min_samples=5)
        base = time.time() - 3600 * 10
        for i in range(20):
            tracker.record("node1", 0, "clock_sm", 1500.0 - i * 10, base + i * 3600)
        samples = list(tracker._metrics["node1:gpu0:clock_sm"])
        slope, _, r2 = _compute_linear_regression(samples)
        assert slope < -9  # ~-10 MHz/hr
        assert r2 > 0.99

    def test_insufficient_samples(self):
        from chamber_node_detector.historical_tracker import MetricSample
        slope, intercept, r2 = _compute_linear_regression([])
        assert slope == 0.0
        slope, intercept, r2 = _compute_linear_regression(
            [MetricSample(timestamp=1.0, value=50.0)]
        )
        assert slope == 0.0


class TestTimeToThreshold:
    def test_increasing_toward_threshold(self):
        hours = _estimate_time_to_threshold(70.0, 2.0, 90.0, "temperature")
        assert hours is not None
        assert abs(hours - 10.0) < 0.01

    def test_not_trending_toward_failure(self):
        hours = _estimate_time_to_threshold(70.0, -1.0, 90.0, "temperature")
        assert hours is None

    def test_already_past_threshold(self):
        hours = _estimate_time_to_threshold(95.0, 2.0, 90.0, "temperature")
        assert hours == 0.0

    def test_clock_decreasing(self):
        # Clock dropping from 1500 toward 750 (50% threshold × 1500)
        hours = _estimate_time_to_threshold(1200.0, -50.0, 750.0, "clock_sm")
        assert hours is not None
        assert abs(hours - 9.0) < 0.01

    def test_clock_stable(self):
        hours = _estimate_time_to_threshold(1500.0, 0.0, 750.0, "clock_sm")
        assert hours is None


class TestRiskClassification:
    def test_none_is_low(self):
        assert _classify_risk(None) == RiskLevel.LOW

    def test_imminent(self):
        assert _classify_risk(0.0) == RiskLevel.IMMINENT
        assert _classify_risk(-1.0) == RiskLevel.IMMINENT

    def test_critical(self):
        assert _classify_risk(3.0) == RiskLevel.CRITICAL

    def test_high(self):
        assert _classify_risk(12.0) == RiskLevel.HIGH

    def test_moderate(self):
        assert _classify_risk(48.0) == RiskLevel.MODERATE

    def test_low(self):
        assert _classify_risk(100.0) == RiskLevel.LOW

    def test_max_risk(self):
        assert _max_risk(RiskLevel.LOW, RiskLevel.HIGH) == RiskLevel.HIGH
        assert _max_risk(RiskLevel.CRITICAL, RiskLevel.MODERATE) == RiskLevel.CRITICAL


class TestPredictiveFailureDetector:
    def _create_detector_with_data(
        self,
        metric: str = "temperature",
        start_value: float = 70.0,
        slope_per_sample: float = 0.5,
        num_samples: int = 30,
        sample_interval_seconds: float = 600,  # 10 min
    ) -> PredictiveFailureDetector:
        tracker = HistoricalTracker(min_samples=5)
        base = time.time() - num_samples * sample_interval_seconds
        for i in range(num_samples):
            value = start_value + i * slope_per_sample
            tracker.record("node1", 0, metric, value, base + i * sample_interval_seconds)
        return PredictiveFailureDetector(tracker)

    def test_predict_metric_temperature_rising(self):
        detector = self._create_detector_with_data(
            metric="temperature", start_value=70.0, slope_per_sample=0.5,
            num_samples=30, sample_interval_seconds=600,
        )
        pred = detector.predict_metric("node1", 0, "temperature")
        assert pred is not None
        assert pred.slope_per_hour > 0
        assert pred.estimated_hours_to_failure is not None
        assert pred.risk_level != RiskLevel.LOW

    def test_predict_metric_stable(self):
        detector = self._create_detector_with_data(
            metric="temperature", start_value=65.0, slope_per_sample=0.0,
            num_samples=30, sample_interval_seconds=600,
        )
        pred = detector.predict_metric("node1", 0, "temperature")
        assert pred is not None
        assert pred.estimated_hours_to_failure is None
        assert pred.risk_level == RiskLevel.LOW

    def test_predict_metric_ecc_increasing(self):
        detector = self._create_detector_with_data(
            metric="ecc_sbe", start_value=0.0, slope_per_sample=5.0,
            num_samples=30, sample_interval_seconds=600,
        )
        pred = detector.predict_metric("node1", 0, "ecc_sbe")
        assert pred is not None
        assert pred.slope_per_hour > 0
        assert pred.estimated_hours_to_failure is not None

    def test_predict_metric_insufficient_data(self):
        tracker = HistoricalTracker(min_samples=10)
        tracker.record("node1", 0, "temperature", 70.0, time.time())
        detector = PredictiveFailureDetector(tracker)
        pred = detector.predict_metric("node1", 0, "temperature")
        assert pred is None

    def test_predict_gpu(self):
        tracker = HistoricalTracker(min_samples=5)
        base = time.time() - 3600 * 24
        for i in range(50):
            ts = base + i * 1800  # every 30 min
            tracker.record_gpu_snapshot(
                "node1", 0,
                temperature=70.0 + i * 0.3,
                ecc_sbe=i * 2,
                ecc_dbe=0,
                power_draw=250.0,
                clock_sm=1500 - i * 5,
                timestamp=ts,
            )
        detector = PredictiveFailureDetector(tracker)
        forecast = detector.predict_gpu("node1", 0)
        assert isinstance(forecast, GPUFailureForecast)
        assert len(forecast.predictions) > 0
        assert forecast.overall_risk != RiskLevel.LOW

    def test_predict_node(self):
        tracker = HistoricalTracker(min_samples=5)
        base = time.time() - 3600 * 24
        for gpu_id in range(4):
            for i in range(30):
                ts = base + i * 1800
                tracker.record_gpu_snapshot(
                    "node1", gpu_id,
                    temperature=70.0 + i * 0.2,
                    ecc_sbe=i,
                    ecc_dbe=0,
                    power_draw=250.0,
                    clock_sm=1500,
                    timestamp=ts,
                )
        detector = PredictiveFailureDetector(tracker)
        forecast = detector.predict_node("node1")
        assert isinstance(forecast, NodeFailureForecast)
        assert len(forecast.gpu_forecasts) == 4

    def test_predict_fleet(self):
        tracker = HistoricalTracker(min_samples=5)
        base = time.time() - 3600 * 24
        for node_idx in range(3):
            node = f"node{node_idx}"
            for i in range(20):
                ts = base + i * 1800
                tracker.record_gpu_snapshot(
                    node, 0,
                    temperature=70.0 + i * 0.5 * (node_idx + 1),
                    ecc_sbe=i * (node_idx + 1),
                    ecc_dbe=0,
                    power_draw=250.0,
                    clock_sm=1500,
                    timestamp=ts,
                )
        detector = PredictiveFailureDetector(tracker)
        forecasts = detector.predict_fleet()
        assert len(forecasts) == 3
        # Should be sorted worst-first by risk priority
        for i in range(len(forecasts) - 1):
            assert _risk_priority(forecasts[i].overall_risk) >= _risk_priority(
                forecasts[i + 1].overall_risk
            )

    def test_serialization(self):
        detector = self._create_detector_with_data(
            metric="temperature", start_value=75.0, slope_per_sample=0.5,
            num_samples=30, sample_interval_seconds=600,
        )
        pred = detector.predict_metric("node1", 0, "temperature")
        assert pred is not None
        d = pred.to_dict()
        assert "node_name" in d
        assert "risk_level" in d
        assert isinstance(d["risk_level"], str)

        forecast = detector.predict_gpu("node1", 0)
        fd = forecast.to_dict()
        assert "predictions" in fd
        assert "overall_risk" in fd

        node_forecast = detector.predict_node("node1")
        nd = node_forecast.to_dict()
        assert "gpu_forecasts" in nd
