"""Preventive maintenance scheduler.

Schedules maintenance windows based on predicted GPU failures, minimizing
disruption to training jobs. Considers failure urgency, fleet capacity,
and configurable maintenance windows.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum

from chamber_node_detector.predictive_failure import (
    NodeFailureForecast,
    PredictiveFailureDetector,
    RiskLevel,
    _risk_priority,
)

logger = logging.getLogger(__name__)


class MaintenancePriority(str, Enum):
    EMERGENCY = "emergency"    # Do it now, failure imminent
    URGENT = "urgent"          # Within next maintenance window
    PLANNED = "planned"        # Schedule in next 24-48h
    DEFERRED = "deferred"      # Can wait for regular cycle


class MaintenanceAction(str, Enum):
    CORDON = "cordon"                  # Prevent new workloads
    DRAIN = "drain"                    # Evacuate running workloads
    REBOOT = "reboot"                  # Node reboot
    GPU_RESET = "gpu_reset"            # nvidia-smi -r
    FIRMWARE_UPDATE = "firmware_update"
    HARDWARE_INSPECTION = "hardware_inspection"
    RMA = "rma"                        # Return for replacement


@dataclass
class MaintenanceWindow:
    """A configured maintenance window."""

    name: str
    start_hour: int      # 0-23 UTC
    end_hour: int        # 0-23 UTC
    days_of_week: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4, 5, 6])  # 0=Mon

    def contains_hour(self, hour: int, day_of_week: int) -> bool:
        if day_of_week not in self.days_of_week:
            return False
        if self.start_hour <= self.end_hour:
            return self.start_hour <= hour < self.end_hour
        # Wraps midnight
        return hour >= self.start_hour or hour < self.end_hour

    def next_window_timestamp(self, from_timestamp: float) -> float:
        """Find the next window start from the given timestamp."""
        import datetime
        dt = datetime.datetime.fromtimestamp(from_timestamp, tz=datetime.timezone.utc)
        for offset_days in range(8):  # check up to 7 days ahead
            candidate = dt + datetime.timedelta(days=offset_days)
            candidate = candidate.replace(
                hour=self.start_hour, minute=0, second=0, microsecond=0
            )
            if candidate.timestamp() > from_timestamp and candidate.weekday() in self.days_of_week:
                return candidate.timestamp()
        # Fallback: 24h from now
        return from_timestamp + 86400

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "start_hour": self.start_hour,
            "end_hour": self.end_hour,
            "days_of_week": self.days_of_week,
        }


@dataclass
class MaintenanceTask:
    """A scheduled maintenance task for a node."""

    node_name: str
    gpu_ids: list[int]
    priority: MaintenancePriority
    actions: list[MaintenanceAction]
    reason: str
    predicted_failure_hours: float | None
    risk_level: RiskLevel
    scheduled_timestamp: float | None = None  # When to perform
    window_name: str = ""
    estimated_duration_minutes: int = 30

    def to_dict(self) -> dict:
        return {
            "node_name": self.node_name,
            "gpu_ids": self.gpu_ids,
            "priority": self.priority.value,
            "actions": [a.value for a in self.actions],
            "reason": self.reason,
            "predicted_failure_hours": (
                round(self.predicted_failure_hours, 1)
                if self.predicted_failure_hours is not None
                else None
            ),
            "risk_level": self.risk_level.value,
            "scheduled_timestamp": self.scheduled_timestamp,
            "window_name": self.window_name,
            "estimated_duration_minutes": self.estimated_duration_minutes,
        }


@dataclass
class MaintenanceSchedule:
    """Complete maintenance schedule for the fleet."""

    tasks: list[MaintenanceTask] = field(default_factory=list)
    generated_at: float = field(default_factory=time.time)
    total_nodes_affected: int = 0
    emergency_count: int = 0
    urgent_count: int = 0
    planned_count: int = 0

    def to_dict(self) -> dict:
        return {
            "tasks": [t.to_dict() for t in self.tasks],
            "generated_at": self.generated_at,
            "total_nodes_affected": self.total_nodes_affected,
            "emergency_count": self.emergency_count,
            "urgent_count": self.urgent_count,
            "planned_count": self.planned_count,
        }


def _determine_priority(risk: RiskLevel, hours: float | None) -> MaintenancePriority:
    """Map risk level and time-to-failure to maintenance priority."""
    if risk == RiskLevel.IMMINENT:
        return MaintenancePriority.EMERGENCY
    if risk == RiskLevel.CRITICAL:
        return MaintenancePriority.URGENT
    if risk == RiskLevel.HIGH:
        return MaintenancePriority.PLANNED
    if risk == RiskLevel.MODERATE:
        return MaintenancePriority.DEFERRED
    return MaintenancePriority.DEFERRED


def _determine_actions(
    risk: RiskLevel,
    dominant_mode: str,
) -> list[MaintenanceAction]:
    """Determine maintenance actions based on failure mode and severity."""
    actions: list[MaintenanceAction] = []

    if risk in (RiskLevel.IMMINENT, RiskLevel.CRITICAL):
        actions.append(MaintenanceAction.CORDON)
        actions.append(MaintenanceAction.DRAIN)

    if dominant_mode == "temperature":
        actions.append(MaintenanceAction.HARDWARE_INSPECTION)
    elif dominant_mode in ("ecc_sbe", "ecc_dbe"):
        if risk in (RiskLevel.IMMINENT, RiskLevel.CRITICAL):
            actions.append(MaintenanceAction.RMA)
        else:
            actions.append(MaintenanceAction.GPU_RESET)
    elif dominant_mode == "clock_sm":
        actions.append(MaintenanceAction.GPU_RESET)
        if risk in (RiskLevel.IMMINENT, RiskLevel.CRITICAL):
            actions.append(MaintenanceAction.FIRMWARE_UPDATE)
    elif dominant_mode == "xid_count":
        actions.append(MaintenanceAction.GPU_RESET)
        actions.append(MaintenanceAction.REBOOT)

    if not actions:
        actions.append(MaintenanceAction.HARDWARE_INSPECTION)

    return actions


def _estimate_duration(actions: list[MaintenanceAction]) -> int:
    """Estimate maintenance duration in minutes."""
    durations = {
        MaintenanceAction.CORDON: 1,
        MaintenanceAction.DRAIN: 15,
        MaintenanceAction.REBOOT: 10,
        MaintenanceAction.GPU_RESET: 5,
        MaintenanceAction.FIRMWARE_UPDATE: 30,
        MaintenanceAction.HARDWARE_INSPECTION: 60,
        MaintenanceAction.RMA: 120,
    }
    return sum(durations.get(a, 15) for a in actions)


class MaintenanceScheduler:
    """Schedules preventive maintenance based on failure predictions."""

    def __init__(
        self,
        detector: PredictiveFailureDetector,
        windows: list[MaintenanceWindow] | None = None,
        max_concurrent_maintenance: int = 2,
    ):
        self.detector = detector
        self.windows = windows or [
            MaintenanceWindow(name="default_night", start_hour=2, end_hour=6),
        ]
        self.max_concurrent = max_concurrent_maintenance

    def generate_schedule(
        self,
        node_names: list[str] | None = None,
        now: float | None = None,
    ) -> MaintenanceSchedule:
        """Generate a maintenance schedule from failure predictions."""
        now = now or time.time()
        forecasts = self.detector.predict_fleet(node_names)
        schedule = MaintenanceSchedule(generated_at=now)

        tasks: list[MaintenanceTask] = []

        for node_forecast in forecasts:
            if node_forecast.overall_risk == RiskLevel.LOW:
                continue

            # Collect at-risk GPUs
            at_risk_gpus: list[int] = []
            worst_risk = RiskLevel.LOW
            worst_hours: float | None = None
            dominant_mode = ""

            for gpu in node_forecast.gpu_forecasts:
                if gpu.overall_risk != RiskLevel.LOW:
                    at_risk_gpus.append(gpu.gpu_id)
                    if _risk_priority(gpu.overall_risk) > _risk_priority(worst_risk):
                        worst_risk = gpu.overall_risk
                        worst_hours = gpu.earliest_failure_hours
                        dominant_mode = gpu.dominant_failure_mode

            if not at_risk_gpus:
                continue

            priority = _determine_priority(worst_risk, worst_hours)
            actions = _determine_actions(worst_risk, dominant_mode)

            # Schedule timestamp
            if priority == MaintenancePriority.EMERGENCY:
                scheduled_ts = now  # immediately
                window_name = "emergency"
            elif priority == MaintenancePriority.URGENT:
                # Next available window
                scheduled_ts = min(w.next_window_timestamp(now) for w in self.windows)
                window_name = self._find_window_name(scheduled_ts)
            else:
                # Find a window within the allowed timeframe
                scheduled_ts = min(w.next_window_timestamp(now) for w in self.windows)
                window_name = self._find_window_name(scheduled_ts)

            reason = self._build_reason(node_forecast, dominant_mode, worst_hours)

            task = MaintenanceTask(
                node_name=node_forecast.node_name,
                gpu_ids=at_risk_gpus,
                priority=priority,
                actions=actions,
                reason=reason,
                predicted_failure_hours=worst_hours,
                risk_level=worst_risk,
                scheduled_timestamp=scheduled_ts,
                window_name=window_name,
                estimated_duration_minutes=_estimate_duration(actions),
            )
            tasks.append(task)

        # Sort: emergency first, then urgent, then by failure time
        tasks.sort(key=lambda t: (
            -_priority_sort(t.priority),
            t.predicted_failure_hours if t.predicted_failure_hours is not None else 9999,
        ))

        # Stagger non-emergency tasks to respect max_concurrent
        self._stagger_tasks(tasks, now)

        schedule.tasks = tasks
        schedule.total_nodes_affected = len(set(t.node_name for t in tasks))
        schedule.emergency_count = sum(1 for t in tasks if t.priority == MaintenancePriority.EMERGENCY)
        schedule.urgent_count = sum(1 for t in tasks if t.priority == MaintenancePriority.URGENT)
        schedule.planned_count = sum(1 for t in tasks if t.priority == MaintenancePriority.PLANNED)

        return schedule

    def _find_window_name(self, timestamp: float) -> str:
        """Find which maintenance window a timestamp falls into."""
        import datetime
        dt = datetime.datetime.fromtimestamp(timestamp, tz=datetime.timezone.utc)
        for w in self.windows:
            if w.contains_hour(dt.hour, dt.weekday()):
                return w.name
        return self.windows[0].name if self.windows else "default"

    def _build_reason(
        self,
        forecast: NodeFailureForecast,
        dominant_mode: str,
        hours: float | None,
    ) -> str:
        mode_descriptions = {
            "temperature": "thermal degradation",
            "ecc_sbe": "increasing correctable ECC errors",
            "ecc_dbe": "uncorrectable ECC errors detected",
            "clock_sm": "clock speed decay",
            "xid_count": "increasing Xid error frequency",
        }
        mode_desc = mode_descriptions.get(dominant_mode, dominant_mode)
        gpu_str = ", ".join(f"GPU {g}" for g in sorted(
            gf.gpu_id for gf in forecast.gpu_forecasts if gf.overall_risk != RiskLevel.LOW
        ))

        if hours is not None and hours < 1:
            return f"Imminent failure on {gpu_str}: {mode_desc}"
        elif hours is not None:
            return f"Predicted failure in {hours:.0f}h on {gpu_str}: {mode_desc}"
        return f"Degradation detected on {gpu_str}: {mode_desc}"

    def _stagger_tasks(self, tasks: list[MaintenanceTask], now: float) -> None:
        """Stagger non-emergency tasks so no more than max_concurrent run at once."""
        if len(tasks) <= self.max_concurrent:
            return

        # Group by scheduled time window; stagger within windows
        concurrent_at: dict[float, int] = {}
        for task in tasks:
            if task.priority == MaintenancePriority.EMERGENCY:
                continue  # emergencies aren't staggered
            ts = task.scheduled_timestamp or now
            count = concurrent_at.get(ts, 0)
            if count >= self.max_concurrent:
                # Push to next slot (offset by estimated duration)
                offset = (count // self.max_concurrent) * task.estimated_duration_minutes * 60
                task.scheduled_timestamp = ts + offset
            concurrent_at[ts] = count + 1


def _priority_sort(p: MaintenancePriority) -> int:
    return {
        MaintenancePriority.EMERGENCY: 4,
        MaintenancePriority.URGENT: 3,
        MaintenancePriority.PLANNED: 2,
        MaintenancePriority.DEFERRED: 1,
    }[p]
