"""FastAPI endpoints for health status, history, alerts, and Prometheus metrics."""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse

from chamber_node_detector.collector import CollectorConfig, HealthCollector
from chamber_node_detector.metrics import generate_metrics

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Chamber Bad Node Detector",
    description="GPU node health monitoring and automated remediation",
    version="2.0.0",
)

# Global collector instance — initialized at startup
_collector: Optional[HealthCollector] = None


def get_collector() -> HealthCollector:
    """Get the global collector instance."""
    global _collector
    if _collector is None:
        config = CollectorConfig.from_env()
        _collector = HealthCollector(config)
        _collector.start()
    return _collector


def set_collector(collector: HealthCollector) -> None:
    """Set the global collector (for testing)."""
    global _collector
    _collector = collector


@app.on_event("startup")
async def startup():
    """Start the health collector on app startup."""
    get_collector()


@app.on_event("shutdown")
async def shutdown():
    """Stop the health collector on app shutdown."""
    global _collector
    if _collector:
        _collector.stop()
        _collector = None


@app.get("/health")
async def health_check():
    """Service health check endpoint."""
    return {"status": "ok", "service": "chamber-bad-node-detector"}


@app.get("/api/v1/status")
async def get_status():
    """Get current health status of all GPUs on this node."""
    collector = get_collector()
    score = collector.latest_score

    if score is None:
        return {
            "status": "initializing",
            "message": "First health check not yet complete",
        }

    gpus = collector.latest_gpus
    node = collector.latest_node
    network = collector.latest_network

    return {
        "health_score": score.to_dict(),
        "gpus": [g.to_dict() for g in gpus],
        "node": node.to_dict() if node else None,
        "network": network.to_dict() if network else None,
    }


@app.get("/api/v1/status/{gpu_id}")
async def get_gpu_status(gpu_id: int):
    """Get health status for a specific GPU."""
    collector = get_collector()
    gpus = collector.latest_gpus

    for gpu in gpus:
        if gpu.gpu_id == gpu_id:
            return {"gpu": gpu.to_dict()}

    raise HTTPException(status_code=404, detail=f"GPU {gpu_id} not found")


@app.get("/api/v1/history")
async def get_history(limit: int = 100):
    """Get historical health scores."""
    collector = get_collector()
    history = collector.get_history(limit=limit)
    return {"history": history, "count": len(history)}


@app.get("/api/v1/alerts")
async def get_alerts(limit: int = 100):
    """Get active and recent alerts."""
    collector = get_collector()
    alerts = collector.get_alerts(limit=limit)
    remediation_history = collector.remediation_engine.get_history(limit=limit)
    return {
        "alerts": alerts,
        "remediation_history": remediation_history,
        "count": len(alerts),
    }


@app.post("/api/v1/check")
async def trigger_check():
    """Trigger an immediate health check."""
    collector = get_collector()
    score = collector.run_check()
    return {
        "message": "Health check completed",
        "health_score": score.to_dict(),
    }


@app.get("/metrics", response_class=PlainTextResponse)
async def prometheus_metrics():
    """Prometheus metrics endpoint for scraping by Chamber monitoring stack."""
    collector = get_collector()
    score = collector.latest_score
    gpus = collector.latest_gpus
    node_name = ""
    if collector.latest_node:
        node_name = collector.latest_node.node_name
    return generate_metrics(score, gpus, node_name=node_name)
