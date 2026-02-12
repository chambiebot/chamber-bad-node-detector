# Chamber Bad Node Detector

Automated GPU node health monitoring and bad node detection for Kubernetes GPU clusters. Pairs with the [Chamber agent](https://usechamber.io) to detect unhealthy GPU nodes before they cause training failures.

## What It Does

Runs as a DaemonSet on every GPU node, continuously checking:

- **GPU Health** — ECC errors (correctable/uncorrectable), temperature, power, clock throttling, Xid errors, PCIe link status
- **Node Health** — K8s node conditions, kubelet status, NVIDIA device plugin, OOM kills, pod evictions
- **Network Health** — InfiniBand port status, error counters, NVLink errors, RDMA/GPUDirect availability
- **Straggler Detection** — Identifies GPUs that are consistently slower than peers in distributed training

All signals are combined into a **health score (0-100)** per node. When the score drops below configurable thresholds, the detector can automatically cordon/drain the node and send alerts.

## Quick Start

```bash
# Install
pip install -e .

# Run the API server
uvicorn chamber_node_detector.api:app --host 0.0.0.0 --port 8000

# Check health
curl http://localhost:8000/api/v1/status
```

## Kubernetes Deployment

```bash
# Create namespace
kubectl create namespace chamber

# Deploy DaemonSet
kubectl apply -f k8s/daemonset.yaml
```

## Configuration

| Environment Variable | Default | Description |
|---------------------|---------|-------------|
| `CHECK_INTERVAL` | 30 | Health check interval (seconds) |
| `REMEDIATION_ENABLED` | false | Enable auto-remediation |
| `DRY_RUN` | true | Log actions without executing |
| `HEALTH_SCORE_CORDON_THRESHOLD` | 60 | Score below which to cordon node |
| `HEALTH_SCORE_DRAIN_THRESHOLD` | 30 | Score below which to drain node |
| `ALERT_WEBHOOK_URL` | | Slack/PagerDuty webhook URL |
| `CHAMBER_API_URL` | https://api.usechamber.io | Chamber API endpoint |
| `CHAMBER_API_KEY` | | Chamber API key |
| `LOG_LEVEL` | INFO | Logging level |

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Service liveness check |
| `/api/v1/status` | GET | Current health of all GPUs |
| `/api/v1/status/{gpu_id}` | GET | Health for specific GPU |
| `/api/v1/history` | GET | Historical health scores |
| `/api/v1/alerts` | GET | Recent alerts and remediation |
| `/api/v1/check` | POST | Trigger immediate health check |

## Health Score Breakdown

| Category | Score | Action |
|----------|-------|--------|
| Healthy | 80-100 | No action |
| Degraded | 60-79 | Increase monitoring, alert |
| Unhealthy | 30-59 | Cordon node, drain non-critical |
| Critical | 0-29 | Cordon, drain all, page on-call |

## Development

```bash
pip install -e ".[dev]"
pytest
```

## License

MIT — Chamber (usechamber.io)
