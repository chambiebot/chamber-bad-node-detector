"""Historical node health tracker.

Tracks node health metrics over time to detect degradation trends:
- Increasing ECC error rates
- Thermal creep (rising baseline temperature)
- Increasing Xid error frequency
- NVLink error rate changes
"""

from __future__ import annotations

import logging
import statistics
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger(__name__)

DEFAULT_WINDOW_SIZE = 500
DEFAULT_TREND_MIN_SAMPLES = 10


class TrendDirection(str, Enum):
    IMPROVING = "improving"
    STABLE = "stable"
    DEGRADING = "degrading"
    RAPIDLY_DEGRADING = "rapidly_degrading"


@dataclass
class MetricSample:
    """A single metric sample with timestamp."""

    timestamp: float
    value: float
    node_name: str = ""
    gpu_id: int = 0


@dataclass
class TrendAnalysis:
    """Result of trend analysis for a single metric."""

    metric_name: str
    direction: TrendDirection
    current_value: float
    mean_value: float
    slope: float  # units per hour
    samples: int
    time_span_hours: float
    alert_message: str = ""

    def to_dict(self) -> dict:
        return {
            "metric_name": self.metric_name,
            "direction": self.direction.value,
            "current_value": round(self.current_value, 2),
            "mean_value": round(self.mean_value, 2),
            "slope": round(self.slope, 4),
            "samples": self.samples,
            "time_span_hours": round(self.time_span_hours, 2),
            "alert_message": self.alert_message,
        }


@dataclass
class NodeHealthHistory:
    """Complete health history and trends for a node."""

    node_name: str
    trends: list[TrendAnalysis] = field(default_factory=list)
    degrading_metrics: list[str] = field(default_factory=list)
    overall_trend: TrendDirection = TrendDirection.STABLE
    recommendation: str = ""

    def to_dict(self) -> dict:
        return {
            "node_name": self.node_name,
            "trends": [t.to_dict() for t in self.trends],
            "degrading_metrics": self.degrading_metrics,
            "overall_trend": self.overall_trend.value,
            "recommendation": self.recommendation,
        }


def _compute_slope(samples: list[MetricSample]) -> float:
    """Compute slope (value change per hour) using least squares regression.

    Returns 0.0 if insufficient data or no time span.
    """
    if len(samples) < 2:
        return 0.0

    t0 = samples[0].timestamp
    times_hours = [(s.timestamp - t0) / 3600.0 for s in samples]
    values = [s.value for s in samples]

    time_span = times_hours[-1] - times_hours[0]
    if time_span <= 0:
        return 0.0

    n = len(samples)
    sum_t = sum(times_hours)
    sum_v = sum(values)
    sum_tv = sum(t * v for t, v in zip(times_hours, values))
    sum_tt = sum(t * t for t in times_hours)

    denom = n * sum_tt - sum_t * sum_t
    if abs(denom) < 1e-12:
        return 0.0

    return (n * sum_tv - sum_t * sum_v) / denom


def _classify_trend(
    slope: float,
    metric_name: str,
    threshold_degrading: float,
    threshold_rapid: float,
) -> TrendDirection:
    """Classify trend direction based on slope and thresholds."""
    if slope > threshold_rapid:
        return TrendDirection.RAPIDLY_DEGRADING
    if slope > threshold_degrading:
        return TrendDirection.DEGRADING
    if slope < -threshold_degrading:
        return TrendDirection.IMPROVING
    return TrendDirection.STABLE


class HistoricalTracker:
    """Tracks node health metrics over time and detects degradation trends."""

    def __init__(
        self,
        window_size: int = DEFAULT_WINDOW_SIZE,
        min_samples: int = DEFAULT_TREND_MIN_SAMPLES,
    ):
        self.window_size = window_size
        self.min_samples = min_samples

        # node:gpu:metric -> deque of MetricSample
        self._metrics: dict[str, deque[MetricSample]] = {}

    def _key(self, node_name: str, gpu_id: int, metric: str) -> str:
        return f"{node_name}:gpu{gpu_id}:{metric}"

    def record(
        self,
        node_name: str,
        gpu_id: int,
        metric: str,
        value: float,
        timestamp: float | None = None,
    ) -> None:
        """Record a metric sample."""
        key = self._key(node_name, gpu_id, metric)
        if key not in self._metrics:
            self._metrics[key] = deque(maxlen=self.window_size)
        self._metrics[key].append(MetricSample(
            timestamp=timestamp or time.time(),
            value=value,
            node_name=node_name,
            gpu_id=gpu_id,
        ))

    def record_gpu_snapshot(
        self,
        node_name: str,
        gpu_id: int,
        temperature: float,
        ecc_sbe: int,
        ecc_dbe: int,
        power_draw: float,
        clock_sm: int,
        xid_count: int = 0,
        timestamp: float | None = None,
    ) -> None:
        """Record a full GPU health snapshot (convenience method)."""
        ts = timestamp or time.time()
        self.record(node_name, gpu_id, "temperature", temperature, ts)
        self.record(node_name, gpu_id, "ecc_sbe", float(ecc_sbe), ts)
        self.record(node_name, gpu_id, "ecc_dbe", float(ecc_dbe), ts)
        self.record(node_name, gpu_id, "power_draw", power_draw, ts)
        self.record(node_name, gpu_id, "clock_sm", float(clock_sm), ts)
        if xid_count > 0:
            self.record(node_name, gpu_id, "xid_count", float(xid_count), ts)

    def analyze_metric(
        self,
        node_name: str,
        gpu_id: int,
        metric: str,
    ) -> TrendAnalysis | None:
        """Analyze trend for a specific metric. Returns None if insufficient data."""
        key = self._key(node_name, gpu_id, metric)
        samples = self._metrics.get(key)
        if not samples or len(samples) < self.min_samples:
            return None

        sample_list = list(samples)
        values = [s.value for s in sample_list]
        current = values[-1]
        mean_val = statistics.mean(values)
        slope = _compute_slope(sample_list)
        time_span = (sample_list[-1].timestamp - sample_list[0].timestamp) / 3600.0

        # Metric-specific thresholds (per hour)
        thresholds = {
            "temperature": (0.5, 2.0),       # 0.5°C/hr = degrading, 2°C/hr = rapid
            "ecc_sbe": (1.0, 10.0),           # 1 SBE/hr = degrading
            "ecc_dbe": (0.1, 1.0),            # any DBE increase is concerning
            "power_draw": (5.0, 20.0),        # 5W/hr drift
            "clock_sm": (-10.0, -50.0),       # clock dropping is negative = bad
            "xid_count": (0.5, 2.0),          # xid frequency
        }
        deg_threshold, rapid_threshold = thresholds.get(metric, (1.0, 5.0))

        # For clock_sm, a negative slope is degrading
        effective_slope = slope
        if metric == "clock_sm":
            effective_slope = -slope
            deg_threshold = abs(deg_threshold)
            rapid_threshold = abs(rapid_threshold)

        direction = _classify_trend(effective_slope, metric, deg_threshold, rapid_threshold)

        alert_msg = ""
        if direction == TrendDirection.RAPIDLY_DEGRADING:
            alert_msg = f"{metric} is rapidly degrading: slope={slope:.2f}/hr over {time_span:.1f}h"
        elif direction == TrendDirection.DEGRADING:
            alert_msg = f"{metric} is degrading: slope={slope:.2f}/hr over {time_span:.1f}h"

        return TrendAnalysis(
            metric_name=metric,
            direction=direction,
            current_value=current,
            mean_value=mean_val,
            slope=slope,
            samples=len(sample_list),
            time_span_hours=time_span,
            alert_message=alert_msg,
        )

    def analyze_node(self, node_name: str) -> NodeHealthHistory:
        """Analyze all metrics for a node and produce a health history report."""
        history = NodeHealthHistory(node_name=node_name)

        # Find all GPU IDs and metrics for this node
        node_keys = [k for k in self._metrics if k.startswith(f"{node_name}:")]
        seen_metrics = set()

        for key in node_keys:
            # key format: node_name:gpuN:metric
            parts = key.split(":", 2)
            if len(parts) < 3:
                continue
            gpu_str = parts[1]  # "gpuN"
            metric = parts[2]
            gpu_id = int(gpu_str.replace("gpu", ""))

            metric_key = f"gpu{gpu_id}:{metric}"
            if metric_key in seen_metrics:
                continue
            seen_metrics.add(metric_key)

            trend = self.analyze_metric(node_name, gpu_id, metric)
            if trend is not None:
                history.trends.append(trend)
                if trend.direction in (TrendDirection.DEGRADING, TrendDirection.RAPIDLY_DEGRADING):
                    history.degrading_metrics.append(f"gpu{gpu_id}:{metric}")

        # Determine overall trend
        if not history.trends:
            history.overall_trend = TrendDirection.STABLE
            history.recommendation = "Insufficient data for trend analysis"
            return history

        rapid_count = sum(
            1 for t in history.trends if t.direction == TrendDirection.RAPIDLY_DEGRADING
        )
        degrading_count = sum(
            1 for t in history.trends if t.direction == TrendDirection.DEGRADING
        )

        if rapid_count > 0:
            history.overall_trend = TrendDirection.RAPIDLY_DEGRADING
            history.recommendation = (
                f"URGENT: {rapid_count} metric(s) rapidly degrading. "
                "Schedule immediate maintenance. Cordon node to prevent new workloads."
            )
        elif degrading_count >= 2:
            history.overall_trend = TrendDirection.DEGRADING
            history.recommendation = (
                f"{degrading_count} metric(s) showing degradation trend. "
                "Schedule proactive maintenance within 24-48 hours."
            )
        elif degrading_count == 1:
            history.overall_trend = TrendDirection.DEGRADING
            history.recommendation = (
                f"1 metric showing degradation: {history.degrading_metrics[0]}. "
                "Monitor closely, schedule maintenance if trend continues."
            )
        else:
            improving = sum(
                1 for t in history.trends if t.direction == TrendDirection.IMPROVING
            )
            if improving > 0:
                history.overall_trend = TrendDirection.IMPROVING
                history.recommendation = "Node health is improving."
            else:
                history.overall_trend = TrendDirection.STABLE
                history.recommendation = "Node health is stable. No action needed."

        return history

    def get_metric_history(
        self,
        node_name: str,
        gpu_id: int,
        metric: str,
        limit: int = 100,
    ) -> list[dict]:
        """Get raw metric history as list of {timestamp, value} dicts."""
        key = self._key(node_name, gpu_id, metric)
        samples = self._metrics.get(key)
        if not samples:
            return []
        recent = list(samples)[-limit:]
        return [{"timestamp": s.timestamp, "value": s.value} for s in recent]

    def get_tracked_nodes(self) -> list[str]:
        """Get list of all tracked node names."""
        nodes = set()
        for key in self._metrics:
            node_name = key.split(":")[0]
            nodes.add(node_name)
        return sorted(nodes)

    def clear_node(self, node_name: str) -> None:
        """Clear all history for a node."""
        keys_to_remove = [k for k in self._metrics if k.startswith(f"{node_name}:")]
        for k in keys_to_remove:
            del self._metrics[k]

    def clear_all(self) -> None:
        """Clear all tracked history."""
        self._metrics.clear()
