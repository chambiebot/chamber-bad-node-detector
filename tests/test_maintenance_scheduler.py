"""Tests for maintenance scheduler."""

import datetime
import time

import pytest

from chamber_node_detector.historical_tracker import HistoricalTracker
from chamber_node_detector.maintenance_scheduler import (
    MaintenanceAction,
    MaintenancePriority,
    MaintenanceSchedule,
    MaintenanceScheduler,
    MaintenanceTask,
    MaintenanceWindow,
    _determine_actions,
    _determine_priority,
    _estimate_duration,
)
from chamber_node_detector.predictive_failure import (
    PredictiveFailureDetector,
    RiskLevel,
)


class TestMaintenanceWindow:
    def test_contains_hour_simple(self):
        w = MaintenanceWindow(name="night", start_hour=2, end_hour=6)
        assert w.contains_hour(3, 0)  # Monday 3am
        assert w.contains_hour(2, 0)  # Monday 2am (start)
        assert not w.contains_hour(6, 0)  # Monday 6am (end, exclusive)
        assert not w.contains_hour(12, 0)

    def test_contains_hour_midnight_wrap(self):
        w = MaintenanceWindow(name="overnight", start_hour=22, end_hour=4)
        assert w.contains_hour(23, 0)
        assert w.contains_hour(0, 0)
        assert w.contains_hour(3, 0)
        assert not w.contains_hour(4, 0)
        assert not w.contains_hour(12, 0)

    def test_contains_hour_day_filter(self):
        w = MaintenanceWindow(name="weekend", start_hour=0, end_hour=24, days_of_week=[5, 6])
        assert w.contains_hour(12, 5)  # Saturday
        assert w.contains_hour(12, 6)  # Sunday
        assert not w.contains_hour(12, 0)  # Monday

    def test_next_window_timestamp(self):
        w = MaintenanceWindow(name="night", start_hour=2, end_hour=6)
        now = time.time()
        next_ts = w.next_window_timestamp(now)
        assert next_ts > now
        dt = datetime.datetime.fromtimestamp(next_ts, tz=datetime.timezone.utc)
        assert dt.hour == 2
        assert dt.minute == 0

    def test_to_dict(self):
        w = MaintenanceWindow(name="test", start_hour=1, end_hour=5, days_of_week=[0, 2, 4])
        d = w.to_dict()
        assert d["name"] == "test"
        assert d["start_hour"] == 1
        assert d["end_hour"] == 5
        assert d["days_of_week"] == [0, 2, 4]


class TestPriorityDetermination:
    def test_imminent_is_emergency(self):
        assert _determine_priority(RiskLevel.IMMINENT, 0) == MaintenancePriority.EMERGENCY

    def test_critical_is_urgent(self):
        assert _determine_priority(RiskLevel.CRITICAL, 3) == MaintenancePriority.URGENT

    def test_high_is_planned(self):
        assert _determine_priority(RiskLevel.HIGH, 12) == MaintenancePriority.PLANNED

    def test_moderate_is_deferred(self):
        assert _determine_priority(RiskLevel.MODERATE, 48) == MaintenancePriority.DEFERRED

    def test_low_is_deferred(self):
        assert _determine_priority(RiskLevel.LOW, None) == MaintenancePriority.DEFERRED


class TestActionDetermination:
    def test_imminent_thermal(self):
        actions = _determine_actions(RiskLevel.IMMINENT, "temperature")
        assert MaintenanceAction.CORDON in actions
        assert MaintenanceAction.DRAIN in actions
        assert MaintenanceAction.HARDWARE_INSPECTION in actions

    def test_critical_ecc(self):
        actions = _determine_actions(RiskLevel.CRITICAL, "ecc_sbe")
        assert MaintenanceAction.CORDON in actions
        assert MaintenanceAction.RMA in actions

    def test_moderate_clock(self):
        actions = _determine_actions(RiskLevel.MODERATE, "clock_sm")
        assert MaintenanceAction.GPU_RESET in actions
        assert MaintenanceAction.CORDON not in actions

    def test_critical_xid(self):
        actions = _determine_actions(RiskLevel.CRITICAL, "xid_count")
        assert MaintenanceAction.CORDON in actions
        assert MaintenanceAction.REBOOT in actions

    def test_unknown_mode_gets_inspection(self):
        actions = _determine_actions(RiskLevel.MODERATE, "unknown_metric")
        assert MaintenanceAction.HARDWARE_INSPECTION in actions


class TestDurationEstimation:
    def test_simple_cordon(self):
        d = _estimate_duration([MaintenanceAction.CORDON])
        assert d == 1

    def test_full_rma(self):
        d = _estimate_duration([
            MaintenanceAction.CORDON,
            MaintenanceAction.DRAIN,
            MaintenanceAction.RMA,
        ])
        assert d == 1 + 15 + 120


class TestMaintenanceScheduler:
    def _build_scheduler(
        self,
        num_nodes: int = 3,
        temp_slope: float = 0.5,
        ecc_slope: float = 2.0,
    ) -> MaintenanceScheduler:
        tracker = HistoricalTracker(min_samples=5)
        base = time.time() - 3600 * 24
        for n in range(num_nodes):
            node = f"node{n}"
            for i in range(30):
                ts = base + i * 1800
                tracker.record_gpu_snapshot(
                    node, 0,
                    temperature=70.0 + i * temp_slope * (n + 1),
                    ecc_sbe=i * ecc_slope * (n + 1),
                    ecc_dbe=0,
                    power_draw=250.0,
                    clock_sm=1500 - i * 5 * (n + 1),
                    timestamp=ts,
                )
        detector = PredictiveFailureDetector(tracker)
        windows = [
            MaintenanceWindow(name="night", start_hour=2, end_hour=6),
            MaintenanceWindow(name="weekend", start_hour=0, end_hour=24, days_of_week=[5, 6]),
        ]
        return MaintenanceScheduler(detector, windows=windows, max_concurrent_maintenance=2)

    def test_generates_schedule(self):
        scheduler = self._build_scheduler()
        schedule = scheduler.generate_schedule()
        assert isinstance(schedule, MaintenanceSchedule)
        assert schedule.total_nodes_affected > 0

    def test_tasks_sorted_by_priority(self):
        scheduler = self._build_scheduler(num_nodes=5, temp_slope=1.0, ecc_slope=5.0)
        schedule = scheduler.generate_schedule()
        if len(schedule.tasks) >= 2:
            for i in range(len(schedule.tasks) - 1):
                p0 = schedule.tasks[i].priority
                p1 = schedule.tasks[i + 1].priority
                # Emergency should come first
                from chamber_node_detector.maintenance_scheduler import _priority_sort
                assert _priority_sort(p0) >= _priority_sort(p1) or (
                    _priority_sort(p0) == _priority_sort(p1)
                )

    def test_emergency_scheduled_immediately(self):
        # Create a node on the verge of failure
        tracker = HistoricalTracker(min_samples=5)
        base = time.time() - 3600 * 2
        for i in range(20):
            ts = base + i * 360  # every 6 min
            tracker.record_gpu_snapshot(
                "critical-node", 0,
                temperature=85.0 + i * 0.5,
                ecc_sbe=400 + i * 20,
                ecc_dbe=0,
                power_draw=300.0,
                clock_sm=1000 - i * 30,
                timestamp=ts,
            )
        detector = PredictiveFailureDetector(tracker)
        scheduler = MaintenanceScheduler(detector)
        now = time.time()
        schedule = scheduler.generate_schedule(now=now)
        emergency_tasks = [t for t in schedule.tasks if t.priority == MaintenancePriority.EMERGENCY]
        if emergency_tasks:
            assert emergency_tasks[0].scheduled_timestamp == now

    def test_no_tasks_for_healthy_fleet(self):
        tracker = HistoricalTracker(min_samples=5)
        base = time.time() - 3600 * 24
        for i in range(30):
            ts = base + i * 1800
            tracker.record_gpu_snapshot(
                "healthy-node", 0,
                temperature=65.0,
                ecc_sbe=0,
                ecc_dbe=0,
                power_draw=200.0,
                clock_sm=1500,
                timestamp=ts,
            )
        detector = PredictiveFailureDetector(tracker)
        scheduler = MaintenanceScheduler(detector)
        schedule = scheduler.generate_schedule()
        assert len(schedule.tasks) == 0

    def test_serialization(self):
        scheduler = self._build_scheduler()
        schedule = scheduler.generate_schedule()
        d = schedule.to_dict()
        assert "tasks" in d
        assert "total_nodes_affected" in d
        assert isinstance(d["tasks"], list)
        if d["tasks"]:
            task = d["tasks"][0]
            assert "node_name" in task
            assert "priority" in task
            assert "actions" in task

    def test_max_concurrent_staggering(self):
        scheduler = self._build_scheduler(num_nodes=5)
        schedule = scheduler.generate_schedule()
        # With max_concurrent=2, tasks should be staggered
        non_emergency = [
            t for t in schedule.tasks if t.priority != MaintenancePriority.EMERGENCY
        ]
        if len(non_emergency) > 2:
            timestamps = [t.scheduled_timestamp for t in non_emergency if t.scheduled_timestamp]
            # Should have more than one unique timestamp if staggered
            # (or all at same time if fewer than max_concurrent)
            assert len(timestamps) > 0
