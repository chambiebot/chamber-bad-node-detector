"""Predictive GPU failure detection.

Uses linear regression on historical health data (ECC error rates, thermal creep,
clock speed decay) to estimate time-to-failure for each GPU. Enables proactive
maintenance before failures impact training jobs.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum

from chamber_node_detector.historical_tracker import HistoricalTracker, MetricSample

logger = logging.getLogger(__name__)

# Failure thresholds — when a metric hits these, the GPU is considered failed
FAILURE_THRESHOLDS = {
    "temperature": 90.0,       # °C — thermal shutdown territory
    "ecc_sbe": 500.0,          # cumulative correctable ECC errors
    "ecc_dbe": 1.0,            # any uncorrectable ECC = failure
    "clock_sm": 0.5,           # ratio of current/max — below 50% is failure
    "power_draw": 1.05,        # ratio of draw/limit — above 105% = failure
    "xid_count": 20.0,         # cumulative Xid errors
}

# Minimum hours of data needed for a meaningful prediction
MIN_PREDICTION_HOURS = 1.0
MIN_SAMPLES_FOR_PREDICTION = 10


class RiskLevel(str, Enum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    CRITICAL = "critical"
    IMMINENT = "imminent"


@dataclass
class FailurePrediction:
    """Predicted failure for a single GPU metric."""

    node_name: str
    gpu_id: int
    metric: str
    current_value: float
    threshold: float
    slope_per_hour: float
    estimated_hours_to_failure: float | None  # None = not trending toward failure
    risk_level: RiskLevel
    confidence: float  # 0.0-1.0 based on data quality
    samples_used: int
    data_span_hours: float

    def to_dict(self) -> dict:
        return {
            "node_name": self.node_name,
            "gpu_id": self.gpu_id,
            "metric": self.metric,
            "current_value": round(self.current_value, 2),
            "threshold": self.threshold,
            "slope_per_hour": round(self.slope_per_hour, 4),
            "estimated_hours_to_failure": (
                round(self.estimated_hours_to_failure, 1)
                if self.estimated_hours_to_failure is not None
                else None
            ),
            "risk_level": self.risk_level.value,
            "confidence": round(self.confidence, 2),
            "samples_used": self.samples_used,
            "data_span_hours": round(self.data_span_hours, 2),
        }


@dataclass
class GPUFailureForecast:
    """Complete failure forecast for a single GPU."""

    node_name: str
    gpu_id: int
    predictions: list[FailurePrediction] = field(default_factory=list)
    overall_risk: RiskLevel = RiskLevel.LOW
    earliest_failure_hours: float | None = None
    dominant_failure_mode: str = ""
    recommendation: str = ""

    def to_dict(self) -> dict:
        return {
            "node_name": self.node_name,
            "gpu_id": self.gpu_id,
            "predictions": [p.to_dict() for p in self.predictions],
            "overall_risk": self.overall_risk.value,
            "earliest_failure_hours": (
                round(self.earliest_failure_hours, 1)
                if self.earliest_failure_hours is not None
                else None
            ),
            "dominant_failure_mode": self.dominant_failure_mode,
            "recommendation": self.recommendation,
        }


@dataclass
class NodeFailureForecast:
    """Complete failure forecast for a node (all GPUs)."""

    node_name: str
    gpu_forecasts: list[GPUFailureForecast] = field(default_factory=list)
    overall_risk: RiskLevel = RiskLevel.LOW
    earliest_failure_hours: float | None = None
    gpus_at_risk: int = 0

    def to_dict(self) -> dict:
        return {
            "node_name": self.node_name,
            "gpu_forecasts": [g.to_dict() for g in self.gpu_forecasts],
            "overall_risk": self.overall_risk.value,
            "earliest_failure_hours": (
                round(self.earliest_failure_hours, 1)
                if self.earliest_failure_hours is not None
                else None
            ),
            "gpus_at_risk": self.gpus_at_risk,
        }


def _compute_linear_regression(samples: list[MetricSample]) -> tuple[float, float, float]:
    """Compute linear regression on samples.

    Returns (slope_per_hour, intercept, r_squared).
    """
    if len(samples) < 2:
        return 0.0, 0.0, 0.0

    t0 = samples[0].timestamp
    times = [(s.timestamp - t0) / 3600.0 for s in samples]
    values = [s.value for s in samples]

    n = len(samples)
    sum_t = sum(times)
    sum_v = sum(values)
    sum_tv = sum(t * v for t, v in zip(times, values))
    sum_tt = sum(t * t for t in times)

    denom = n * sum_tt - sum_t * sum_t
    if abs(denom) < 1e-12:
        return 0.0, sum_v / n if n else 0.0, 0.0

    slope = (n * sum_tv - sum_t * sum_v) / denom
    intercept = (sum_v - slope * sum_t) / n

    # R-squared
    mean_v = sum_v / n
    ss_tot = sum((v - mean_v) ** 2 for v in values)
    ss_res = sum((v - (slope * t + intercept)) ** 2 for t, v in zip(times, values))
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

    return slope, intercept, max(0.0, r_squared)


def _estimate_time_to_threshold(
    current_value: float,
    slope_per_hour: float,
    threshold: float,
    metric: str,
) -> float | None:
    """Estimate hours until a metric reaches its failure threshold.

    Returns None if the metric is not trending toward the threshold.
    """
    # For clock_sm, failure is when value drops below threshold
    if metric == "clock_sm":
        if slope_per_hour >= 0:
            return None  # not degrading
        remaining = current_value - threshold
        if remaining <= 0:
            return 0.0  # already past threshold
        return remaining / abs(slope_per_hour)

    # For all other metrics, failure is when value exceeds threshold
    if slope_per_hour <= 0:
        return None  # not trending toward failure
    remaining = threshold - current_value
    if remaining <= 0:
        return 0.0  # already past threshold
    return remaining / slope_per_hour


def _classify_risk(hours_to_failure: float | None) -> RiskLevel:
    """Classify risk based on estimated hours to failure."""
    if hours_to_failure is None:
        return RiskLevel.LOW
    if hours_to_failure <= 0:
        return RiskLevel.IMMINENT
    if hours_to_failure <= 6:
        return RiskLevel.CRITICAL
    if hours_to_failure <= 24:
        return RiskLevel.HIGH
    if hours_to_failure <= 72:
        return RiskLevel.MODERATE
    return RiskLevel.LOW


def _risk_priority(risk: RiskLevel) -> int:
    """Numeric priority for sorting (higher = worse)."""
    return {
        RiskLevel.LOW: 0,
        RiskLevel.MODERATE: 1,
        RiskLevel.HIGH: 2,
        RiskLevel.CRITICAL: 3,
        RiskLevel.IMMINENT: 4,
    }[risk]


def _max_risk(a: RiskLevel, b: RiskLevel) -> RiskLevel:
    return a if _risk_priority(a) >= _risk_priority(b) else b


class PredictiveFailureDetector:
    """Predicts GPU failures using linear regression on historical metrics."""

    def __init__(self, tracker: HistoricalTracker):
        self.tracker = tracker

    def predict_metric(
        self,
        node_name: str,
        gpu_id: int,
        metric: str,
    ) -> FailurePrediction | None:
        """Predict failure for a single metric on a single GPU."""
        key = self.tracker._key(node_name, gpu_id, metric)
        samples_deque = self.tracker._metrics.get(key)
        if not samples_deque or len(samples_deque) < MIN_SAMPLES_FOR_PREDICTION:
            return None

        samples = list(samples_deque)
        time_span_hours = (samples[-1].timestamp - samples[0].timestamp) / 3600.0
        if time_span_hours < MIN_PREDICTION_HOURS:
            return None

        slope, intercept, r_squared = _compute_linear_regression(samples)
        current_value = samples[-1].value
        threshold = FAILURE_THRESHOLDS.get(metric)
        if threshold is None:
            return None

        # For clock_sm, convert threshold from ratio to absolute using max observed
        actual_threshold = threshold
        if metric == "clock_sm":
            max_clock = max(s.value for s in samples)
            actual_threshold = max_clock * threshold if max_clock > 0 else 0

        hours_to_failure = _estimate_time_to_threshold(
            current_value, slope, actual_threshold, metric
        )
        risk = _classify_risk(hours_to_failure)

        # Confidence based on R², sample count, and data span
        sample_confidence = min(1.0, len(samples) / 50.0)
        span_confidence = min(1.0, time_span_hours / 24.0)
        confidence = r_squared * 0.5 + sample_confidence * 0.3 + span_confidence * 0.2

        return FailurePrediction(
            node_name=node_name,
            gpu_id=gpu_id,
            metric=metric,
            current_value=current_value,
            threshold=actual_threshold,
            slope_per_hour=slope,
            estimated_hours_to_failure=hours_to_failure,
            risk_level=risk,
            confidence=confidence,
            samples_used=len(samples),
            data_span_hours=time_span_hours,
        )

    def predict_gpu(self, node_name: str, gpu_id: int) -> GPUFailureForecast:
        """Predict failures across all metrics for a single GPU."""
        forecast = GPUFailureForecast(node_name=node_name, gpu_id=gpu_id)

        metrics = ["temperature", "ecc_sbe", "ecc_dbe", "clock_sm", "xid_count"]
        for metric in metrics:
            pred = self.predict_metric(node_name, gpu_id, metric)
            if pred is not None:
                forecast.predictions.append(pred)
                forecast.overall_risk = _max_risk(forecast.overall_risk, pred.risk_level)

                if pred.estimated_hours_to_failure is not None:
                    if (
                        forecast.earliest_failure_hours is None
                        or pred.estimated_hours_to_failure < forecast.earliest_failure_hours
                    ):
                        forecast.earliest_failure_hours = pred.estimated_hours_to_failure
                        forecast.dominant_failure_mode = metric

        # Generate recommendation
        if forecast.overall_risk == RiskLevel.IMMINENT:
            forecast.recommendation = (
                f"URGENT: GPU {gpu_id} failure imminent via {forecast.dominant_failure_mode}. "
                "Drain workloads and cordon node immediately."
            )
        elif forecast.overall_risk == RiskLevel.CRITICAL:
            hours = forecast.earliest_failure_hours or 0
            forecast.recommendation = (
                f"GPU {gpu_id} predicted to fail within {hours:.0f}h "
                f"({forecast.dominant_failure_mode}). "
                "Schedule maintenance within the next maintenance window."
            )
        elif forecast.overall_risk == RiskLevel.HIGH:
            hours = forecast.earliest_failure_hours or 0
            forecast.recommendation = (
                f"GPU {gpu_id} showing degradation trend ({forecast.dominant_failure_mode}). "
                f"Estimated {hours:.0f}h to failure. Plan maintenance within 24h."
            )
        elif forecast.overall_risk == RiskLevel.MODERATE:
            forecast.recommendation = (
                f"GPU {gpu_id} has moderate degradation trend. Monitor closely."
            )
        else:
            forecast.recommendation = f"GPU {gpu_id} health trend is stable."

        return forecast

    def predict_node(self, node_name: str) -> NodeFailureForecast:
        """Predict failures for all GPUs on a node."""
        forecast = NodeFailureForecast(node_name=node_name)

        # Discover GPU IDs from tracker keys
        gpu_ids = set()
        prefix = f"{node_name}:gpu"
        for key in self.tracker._metrics:
            if key.startswith(prefix):
                parts = key.split(":", 2)
                if len(parts) >= 2:
                    try:
                        gid = int(parts[1].replace("gpu", ""))
                        gpu_ids.add(gid)
                    except ValueError:
                        pass

        for gpu_id in sorted(gpu_ids):
            gpu_forecast = self.predict_gpu(node_name, gpu_id)
            forecast.gpu_forecasts.append(gpu_forecast)
            forecast.overall_risk = _max_risk(forecast.overall_risk, gpu_forecast.overall_risk)

            if gpu_forecast.overall_risk != RiskLevel.LOW:
                forecast.gpus_at_risk += 1

            if gpu_forecast.earliest_failure_hours is not None:
                if (
                    forecast.earliest_failure_hours is None
                    or gpu_forecast.earliest_failure_hours < forecast.earliest_failure_hours
                ):
                    forecast.earliest_failure_hours = gpu_forecast.earliest_failure_hours

        return forecast

    def predict_fleet(self, node_names: list[str] | None = None) -> list[NodeFailureForecast]:
        """Predict failures across the fleet."""
        if node_names is None:
            node_names = self.tracker.get_tracked_nodes()

        forecasts = []
        for name in node_names:
            forecast = self.predict_node(name)
            forecasts.append(forecast)

        # Sort by risk (worst first)
        forecasts.sort(key=lambda f: _risk_priority(f.overall_risk), reverse=True)
        return forecasts
