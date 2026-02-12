"""Daemon collector that runs health checks periodically and reports results.

This is the main loop that ties together all health check modules.
"""

from __future__ import annotations

import logging
import os
import signal
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

from chamber_node_detector.anomaly_scorer import HealthScore, compute_health_score
from chamber_node_detector.gpu_health import GPUInfo, run_gpu_health_check
from chamber_node_detector.network_health import NetworkHealthInfo, run_network_health_check
from chamber_node_detector.node_health import NodeHealthInfo, run_node_health_check
from chamber_node_detector.remediation import RemediationConfig, RemediationEngine
from chamber_node_detector.straggler_detector import StragglerDetector

logger = logging.getLogger(__name__)


@dataclass
class CollectorConfig:
    """Configuration for the health check collector."""

    check_interval: int = 30
    history_size: int = 1000
    remediation: RemediationConfig | None = None
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> CollectorConfig:
        """Create config from environment variables."""
        remediation = RemediationConfig(
            enabled=os.environ.get("REMEDIATION_ENABLED", "false").lower() == "true",
            cordon_threshold=float(os.environ.get("HEALTH_SCORE_CORDON_THRESHOLD", "60")),
            drain_threshold=float(os.environ.get("HEALTH_SCORE_DRAIN_THRESHOLD", "30")),
            alert_webhook_url=os.environ.get("ALERT_WEBHOOK_URL", ""),
            chamber_api_url=os.environ.get("CHAMBER_API_URL", "https://api.usechamber.io"),
            chamber_api_key=os.environ.get("CHAMBER_API_KEY", ""),
            dry_run=os.environ.get("DRY_RUN", "true").lower() == "true",
        )

        return cls(
            check_interval=int(os.environ.get("CHECK_INTERVAL", "30")),
            history_size=int(os.environ.get("HISTORY_SIZE", "1000")),
            remediation=remediation,
            log_level=os.environ.get("LOG_LEVEL", "INFO"),
        )


class HealthCollector:
    """Main collector daemon that orchestrates health checks."""

    def __init__(self, config: CollectorConfig):
        self.config = config
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        # Health check results
        self._latest_gpus: list[GPUInfo] = []
        self._latest_node: Optional[NodeHealthInfo] = None
        self._latest_network: Optional[NetworkHealthInfo] = None
        self._latest_score: Optional[HealthScore] = None

        # History
        self._score_history: deque[HealthScore] = deque(maxlen=config.history_size)
        self._alert_history: list[dict] = []

        # Components
        self.straggler_detector = StragglerDetector()
        self.remediation_engine = RemediationEngine(
            config.remediation or RemediationConfig()
        )

    def run_check(self) -> HealthScore:
        """Run a single health check cycle."""
        logger.debug("Running health check cycle")

        gpus = run_gpu_health_check()
        node = run_node_health_check()
        network = run_network_health_check()

        straggler_reports = self.straggler_detector.analyze_all()

        score = compute_health_score(gpus, node, network, straggler_reports)

        with self._lock:
            self._latest_gpus = gpus
            self._latest_node = node
            self._latest_network = network
            self._latest_score = score
            self._score_history.append(score)

        logger.info(
            "Health check complete: score=%.1f (%s), issues=%d",
            score.overall_score,
            score.category,
            len(score.all_issues),
        )

        # Run remediation
        events = self.remediation_engine.evaluate_and_act(score)
        if events:
            self._alert_history.extend(e.to_dict() for e in events)

        return score

    def start(self) -> None:
        """Start the collector daemon in a background thread."""
        if self._running:
            return

        self._running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        logger.info(
            "Health collector started (interval=%ds)", self.config.check_interval
        )

    def stop(self) -> None:
        """Stop the collector daemon."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=10)
            self._thread = None
        logger.info("Health collector stopped")

    def _run_loop(self) -> None:
        """Main collection loop."""
        while self._running:
            try:
                self.run_check()
            except Exception:
                logger.exception("Error during health check")
            time.sleep(self.config.check_interval)

    @property
    def latest_score(self) -> Optional[HealthScore]:
        with self._lock:
            return self._latest_score

    @property
    def latest_gpus(self) -> list[GPUInfo]:
        with self._lock:
            return list(self._latest_gpus)

    @property
    def latest_node(self) -> Optional[NodeHealthInfo]:
        with self._lock:
            return self._latest_node

    @property
    def latest_network(self) -> Optional[NetworkHealthInfo]:
        with self._lock:
            return self._latest_network

    def get_history(self, limit: int = 100) -> list[dict]:
        """Get recent health score history."""
        with self._lock:
            recent = list(self._score_history)[-limit:]
        return [s.to_dict() for s in recent]

    def get_alerts(self, limit: int = 100) -> list[dict]:
        """Get recent alerts."""
        return self._alert_history[-limit:]
