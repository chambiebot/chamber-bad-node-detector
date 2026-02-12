"""Straggler detection for distributed GPU training.

Detects slow GPUs by comparing allreduce times, step completion times,
and GPU utilization patterns across nodes.
"""

from __future__ import annotations

import logging
import statistics
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# Default: flag if >20% slower than median
DEFAULT_STRAGGLER_THRESHOLD = 1.2
# Window size for rolling metrics
DEFAULT_WINDOW_SIZE = 100


@dataclass
class StepTiming:
    """Timing data for a single training step."""

    timestamp: float
    step_duration_ms: float
    allreduce_duration_ms: float = 0.0
    compute_duration_ms: float = 0.0
    gpu_id: int = 0
    node_id: str = ""


@dataclass
class StragglerReport:
    """Report of straggler detection analysis."""

    is_straggler: bool = False
    node_id: str = ""
    gpu_id: int = 0
    avg_step_time_ms: float = 0.0
    median_step_time_ms: float = 0.0
    p95_step_time_ms: float = 0.0
    peer_median_ms: float = 0.0
    slowdown_ratio: float = 1.0
    slowdown_pct: float = 0.0
    consecutive_slow_steps: int = 0
    probable_cause: str = ""

    def to_dict(self) -> dict:
        return {
            "is_straggler": self.is_straggler,
            "node_id": self.node_id,
            "gpu_id": self.gpu_id,
            "avg_step_time_ms": round(self.avg_step_time_ms, 2),
            "median_step_time_ms": round(self.median_step_time_ms, 2),
            "p95_step_time_ms": round(self.p95_step_time_ms, 2),
            "peer_median_ms": round(self.peer_median_ms, 2),
            "slowdown_ratio": round(self.slowdown_ratio, 3),
            "slowdown_pct": round(self.slowdown_pct, 1),
            "consecutive_slow_steps": self.consecutive_slow_steps,
            "probable_cause": self.probable_cause,
        }


class StragglerDetector:
    """Detects straggler GPUs in distributed training.

    Maintains a sliding window of step timings per GPU/node and compares
    against peer performance to identify consistently slow nodes.
    """

    def __init__(
        self,
        threshold: float = DEFAULT_STRAGGLER_THRESHOLD,
        window_size: int = DEFAULT_WINDOW_SIZE,
        consecutive_threshold: int = 10,
    ):
        self.threshold = threshold
        self.window_size = window_size
        self.consecutive_threshold = consecutive_threshold

        # node_id -> deque of StepTiming
        self._timings: dict[str, deque[StepTiming]] = {}
        # node_id -> consecutive slow step count
        self._consecutive_slow: dict[str, int] = {}

    def record_step(self, timing: StepTiming) -> None:
        """Record a step timing for a node/GPU."""
        key = f"{timing.node_id}:{timing.gpu_id}"
        if key not in self._timings:
            self._timings[key] = deque(maxlen=self.window_size)
            self._consecutive_slow[key] = 0
        self._timings[key].append(timing)

    def record_step_simple(
        self,
        node_id: str,
        gpu_id: int,
        step_duration_ms: float,
        allreduce_duration_ms: float = 0.0,
    ) -> None:
        """Simplified step recording."""
        timing = StepTiming(
            timestamp=time.time(),
            step_duration_ms=step_duration_ms,
            allreduce_duration_ms=allreduce_duration_ms,
            gpu_id=gpu_id,
            node_id=node_id,
        )
        self.record_step(timing)

    def analyze(self, node_id: str, gpu_id: int) -> StragglerReport:
        """Analyze if a specific GPU/node is a straggler."""
        key = f"{node_id}:{gpu_id}"
        report = StragglerReport(node_id=node_id, gpu_id=gpu_id)

        if key not in self._timings or len(self._timings[key]) < 5:
            return report

        # Get this node's timings
        my_times = [t.step_duration_ms for t in self._timings[key]]
        report.avg_step_time_ms = statistics.mean(my_times)
        report.median_step_time_ms = statistics.median(my_times)
        report.p95_step_time_ms = _percentile(my_times, 95)

        # Get peer timings
        peer_medians = []
        for peer_key, peer_timings in self._timings.items():
            if peer_key == key or len(peer_timings) < 5:
                continue
            peer_times = [t.step_duration_ms for t in peer_timings]
            peer_medians.append(statistics.median(peer_times))

        if not peer_medians:
            return report

        report.peer_median_ms = statistics.median(peer_medians)

        if report.peer_median_ms > 0:
            report.slowdown_ratio = report.median_step_time_ms / report.peer_median_ms
            report.slowdown_pct = (report.slowdown_ratio - 1.0) * 100.0

        # Check if straggler
        if report.slowdown_ratio >= self.threshold:
            self._consecutive_slow[key] = self._consecutive_slow.get(key, 0) + 1
        else:
            self._consecutive_slow[key] = 0

        report.consecutive_slow_steps = self._consecutive_slow.get(key, 0)
        report.is_straggler = (
            report.slowdown_ratio >= self.threshold
            and report.consecutive_slow_steps >= self.consecutive_threshold
        )

        if report.is_straggler:
            report.probable_cause = _diagnose_cause(
                self._timings[key], report.slowdown_ratio
            )

        return report

    def analyze_all(self) -> list[StragglerReport]:
        """Analyze all tracked nodes/GPUs for stragglers."""
        reports = []
        for key in self._timings:
            node_id, gpu_id = key.rsplit(":", 1)
            report = self.analyze(node_id, int(gpu_id))
            reports.append(report)
        return reports

    def get_fleet_summary(self) -> dict:
        """Get summary statistics across all tracked nodes."""
        all_medians = {}
        for key, timings in self._timings.items():
            if len(timings) >= 5:
                times = [t.step_duration_ms for t in timings]
                all_medians[key] = statistics.median(times)

        if not all_medians:
            return {"node_count": 0, "straggler_count": 0}

        reports = self.analyze_all()
        straggler_count = sum(1 for r in reports if r.is_straggler)

        return {
            "node_count": len(all_medians),
            "straggler_count": straggler_count,
            "median_step_time_ms": round(statistics.median(all_medians.values()), 2),
            "max_step_time_ms": round(max(all_medians.values()), 2),
            "min_step_time_ms": round(min(all_medians.values()), 2),
            "step_time_stddev_ms": round(
                statistics.stdev(all_medians.values()), 2
            ) if len(all_medians) > 1 else 0.0,
        }

    def clear(self) -> None:
        """Clear all recorded timings."""
        self._timings.clear()
        self._consecutive_slow.clear()


def _percentile(data: list[float], pct: int) -> float:
    """Calculate percentile of a list."""
    sorted_data = sorted(data)
    idx = int(len(sorted_data) * pct / 100)
    idx = min(idx, len(sorted_data) - 1)
    return sorted_data[idx]


def _diagnose_cause(timings: deque[StepTiming], slowdown_ratio: float) -> str:
    """Attempt to diagnose the cause of straggler behavior."""
    if not timings:
        return "unknown"

    recent = list(timings)[-20:]

    # Check if allreduce is the bottleneck
    allreduce_ratios = []
    for t in recent:
        if t.step_duration_ms > 0 and t.allreduce_duration_ms > 0:
            allreduce_ratios.append(t.allreduce_duration_ms / t.step_duration_ms)

    if allreduce_ratios and statistics.mean(allreduce_ratios) > 0.5:
        return "network_bottleneck: allreduce taking >50% of step time"

    if slowdown_ratio > 2.0:
        return "severe_degradation: >2x slower than peers, likely hardware issue"

    if slowdown_ratio > 1.5:
        return "significant_degradation: >1.5x slower, possible thermal throttling or ECC errors"

    return "mild_degradation: slightly slower than peers"
