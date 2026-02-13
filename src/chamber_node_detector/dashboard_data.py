"""Dashboard data generator.

Produces dashboard-ready JSON payloads: fleet health heatmap, failure timeline,
per-node risk scores, and maintenance calendar. Designed for consumption by
the Chamber dashboard at app.usechamber.io.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from chamber_node_detector.fleet_analyzer import FleetAnalyzer, FleetReport
from chamber_node_detector.historical_tracker import HistoricalTracker, TrendDirection
from chamber_node_detector.maintenance_scheduler import (
    MaintenanceSchedule,
    MaintenanceScheduler,
)
from chamber_node_detector.predictive_failure import (
    PredictiveFailureDetector,
    RiskLevel,
    _risk_priority,
)


def generate_fleet_heatmap(
    fleet_analyzer: FleetAnalyzer,
) -> dict:
    """Generate a fleet health heatmap.

    Returns a grid of nodes with health scores and status colors,
    suitable for rendering as a heatmap visualization.
    """
    report = fleet_analyzer.analyze()
    nodes = []

    for ranking in report.node_rankings:
        score = ranking["health_score"]
        if score >= 80:
            color = "green"
            status = "healthy"
        elif score >= 60:
            color = "yellow"
            status = "degraded"
        elif score >= 30:
            color = "orange"
            status = "unhealthy"
        else:
            color = "red"
            status = "critical"

        nodes.append({
            "node_name": ranking["node_name"],
            "health_score": score,
            "status": status,
            "color": color,
            "rack_id": ranking.get("rack_id", ""),
            "gpu_model": ranking.get("gpu_model", ""),
            "is_cordoned": ranking.get("is_cordoned", False),
        })

    return {
        "type": "fleet_heatmap",
        "generated_at": time.time(),
        "fleet_health_score": report.fleet_health_score,
        "total_nodes": report.total_nodes,
        "summary": {
            "healthy": report.healthy_nodes,
            "degraded": report.degraded_nodes,
            "unhealthy": report.unhealthy_nodes,
            "critical": report.critical_nodes,
        },
        "nodes": nodes,
        "rack_summary": report.rack_summary,
    }


def generate_failure_timeline(
    detector: PredictiveFailureDetector,
    node_names: list[str] | None = None,
    horizon_hours: float = 72.0,
) -> dict:
    """Generate a failure timeline showing predicted failure events.

    Returns a chronological list of predicted failures within the horizon,
    suitable for rendering as a timeline visualization.
    """
    forecasts = detector.predict_fleet(node_names)

    events = []
    now = time.time()

    for node_forecast in forecasts:
        for gpu_forecast in node_forecast.gpu_forecasts:
            if gpu_forecast.earliest_failure_hours is None:
                continue
            if gpu_forecast.earliest_failure_hours > horizon_hours:
                continue

            predicted_at = now + gpu_forecast.earliest_failure_hours * 3600

            events.append({
                "node_name": node_forecast.node_name,
                "gpu_id": gpu_forecast.gpu_id,
                "predicted_failure_time": predicted_at,
                "hours_from_now": round(gpu_forecast.earliest_failure_hours, 1),
                "failure_mode": gpu_forecast.dominant_failure_mode,
                "risk_level": gpu_forecast.overall_risk.value,
                "recommendation": gpu_forecast.recommendation,
            })

    # Sort by predicted failure time
    events.sort(key=lambda e: e["predicted_failure_time"])

    return {
        "type": "failure_timeline",
        "generated_at": now,
        "horizon_hours": horizon_hours,
        "total_predicted_failures": len(events),
        "events": events,
    }


def generate_risk_scores(
    detector: PredictiveFailureDetector,
    fleet_analyzer: FleetAnalyzer,
    node_names: list[str] | None = None,
) -> dict:
    """Generate per-node risk scores combining current health + predictive risk.

    Returns a ranked list of nodes by composite risk score.
    """
    forecasts = detector.predict_fleet(node_names)
    report = fleet_analyzer.analyze()

    # Build lookup of current health scores
    health_lookup: dict[str, float] = {}
    for ranking in report.node_rankings:
        health_lookup[ranking["node_name"]] = ranking["health_score"]

    scored_nodes = []
    for node_forecast in forecasts:
        current_health = health_lookup.get(node_forecast.node_name, 100.0)
        predictive_risk = _risk_priority(node_forecast.overall_risk) * 25  # 0-100 scale

        # Composite: 60% current health (inverted), 40% predictive risk
        composite_risk = (100 - current_health) * 0.6 + predictive_risk * 0.4

        scored_nodes.append({
            "node_name": node_forecast.node_name,
            "current_health_score": round(current_health, 1),
            "predictive_risk": round(predictive_risk, 1),
            "composite_risk_score": round(composite_risk, 1),
            "risk_level": node_forecast.overall_risk.value,
            "gpus_at_risk": node_forecast.gpus_at_risk,
            "earliest_failure_hours": (
                round(node_forecast.earliest_failure_hours, 1)
                if node_forecast.earliest_failure_hours is not None
                else None
            ),
        })

    # Sort by composite risk (highest first)
    scored_nodes.sort(key=lambda n: n["composite_risk_score"], reverse=True)

    return {
        "type": "risk_scores",
        "generated_at": time.time(),
        "total_nodes": len(scored_nodes),
        "nodes_at_risk": sum(1 for n in scored_nodes if n["risk_level"] != "low"),
        "nodes": scored_nodes,
    }


def generate_maintenance_calendar(
    scheduler: MaintenanceScheduler,
    node_names: list[str] | None = None,
) -> dict:
    """Generate a maintenance calendar from the scheduler.

    Returns scheduled maintenance tasks organized by day, suitable for
    rendering as a calendar view.
    """
    import datetime

    now = time.time()
    schedule = scheduler.generate_schedule(node_names, now=now)

    # Group tasks by date
    days: dict[str, list[dict]] = {}
    for task in schedule.tasks:
        ts = task.scheduled_timestamp or now
        dt = datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc)
        day_key = dt.strftime("%Y-%m-%d")

        if day_key not in days:
            days[day_key] = []

        days[day_key].append({
            "node_name": task.node_name,
            "gpu_ids": task.gpu_ids,
            "priority": task.priority.value,
            "actions": [a.value for a in task.actions],
            "reason": task.reason,
            "scheduled_time": ts,
            "scheduled_time_iso": dt.isoformat(),
            "window_name": task.window_name,
            "duration_minutes": task.estimated_duration_minutes,
            "risk_level": task.risk_level.value,
        })

    return {
        "type": "maintenance_calendar",
        "generated_at": now,
        "total_tasks": len(schedule.tasks),
        "emergency_count": schedule.emergency_count,
        "urgent_count": schedule.urgent_count,
        "planned_count": schedule.planned_count,
        "nodes_affected": schedule.total_nodes_affected,
        "days": days,
        "windows": [w.to_dict() for w in scheduler.windows],
    }


def generate_dashboard_payload(
    fleet_analyzer: FleetAnalyzer,
    tracker: HistoricalTracker,
    detector: PredictiveFailureDetector | None = None,
    scheduler: MaintenanceScheduler | None = None,
) -> dict:
    """Generate a complete dashboard payload combining all views.

    This is the main entry point for the Chamber dashboard API.
    """
    if detector is None:
        detector = PredictiveFailureDetector(tracker)
    if scheduler is None:
        scheduler = MaintenanceScheduler(detector)

    return {
        "version": "3.0.0",
        "generated_at": time.time(),
        "heatmap": generate_fleet_heatmap(fleet_analyzer),
        "failure_timeline": generate_failure_timeline(detector),
        "risk_scores": generate_risk_scores(detector, fleet_analyzer),
        "maintenance_calendar": generate_maintenance_calendar(scheduler),
    }
