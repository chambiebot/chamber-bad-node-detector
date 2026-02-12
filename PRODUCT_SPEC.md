# Chamber Bad Node Detector — Product Specification

## Overview

The Bad Node Detector is a companion component to Chamber's Kubernetes agent (`oci://public.ecr.aws/chamber/chamber-agent-chart`). It runs as a DaemonSet on every GPU node in the customer's cluster, continuously monitoring GPU and node health, computing a composite health score, and taking automated remediation actions when issues are detected.

## Integration with Chamber Agent

```
┌──────────────────────────────────────────────────────────────────┐
│                     Customer K8s Cluster                         │
│                                                                  │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐       │
│  │  GPU Node 1  │    │  GPU Node 2  │    │  GPU Node N  │       │
│  │              │    │              │    │              │       │
│  │ ┌──────────┐ │    │ ┌──────────┐ │    │ ┌──────────┐ │       │
│  │ │ Bad Node │ │    │ │ Bad Node │ │    │ │ Bad Node │ │       │
│  │ │ Detector │ │    │ │ Detector │ │    │ │ Detector │ │       │
│  │ │(DaemonSet)│ │    │ │(DaemonSet)│ │    │ │(DaemonSet)│ │       │
│  │ └─────┬────┘ │    │ └─────┬────┘ │    │ └─────┬────┘ │       │
│  │       │      │    │       │      │    │       │      │       │
│  │       ▼      │    │       ▼      │    │       ▼      │       │
│  │  nvidia-smi  │    │  nvidia-smi  │    │  nvidia-smi  │       │
│  │  DCGM        │    │  DCGM        │    │  DCGM        │       │
│  │  ibstat       │    │  ibstat       │    │  ibstat       │       │
│  └──────────────┘    └──────────────┘    └──────────────┘       │
│          │                   │                   │              │
│          └───────────┬───────┘───────────────────┘              │
│                      ▼                                          │
│            ┌──────────────────┐                                  │
│            │  Chamber Agent   │                                  │
│            │  (Helm Chart)    │                                  │
│            └────────┬─────────┘                                  │
│                     │                                            │
└─────────────────────┼────────────────────────────────────────────┘
                      │ HTTPS
                      ▼
              ┌──────────────┐
              │ Chamber API  │
              │ app.usechamber│
              │     .io      │
              └──────────────┘
```

## How It Works

### 1. Data Collection (every 30 seconds)
The detector daemon runs periodic health checks on each GPU node:

- **GPU Health** — nvidia-smi / DCGM queries for ECC errors, temperature, power, clock speeds, Xid errors
- **Node Health** — K8s node conditions, kubelet status, device plugin health
- **Network Health** — InfiniBand link status, NVLink error counters, RDMA connectivity
- **Straggler Detection** — Tracks allreduce timing from NCCL logs to detect slow GPUs

### 2. Anomaly Scoring
All signals are combined into a single **health score (0-100)** per node:

- 80-100: Healthy
- 60-79: Degraded (increase monitoring, alert)
- 30-59: Unhealthy (cordon node, drain non-critical)
- 0-29: Critical (cordon, drain all, page on-call)

### 3. Automated Remediation
Based on health score and specific failure signals:

- **Cordon** — Mark node as unschedulable (`kubectl cordon`)
- **Drain** — Evict running pods gracefully (`kubectl drain --grace-period=300`)
- **Alert** — Send webhook/Slack notification to ops team
- **Report** — Post health data to Chamber API for fleet-wide visibility

### 4. Fleet-Wide Visibility
Chamber aggregates health scores across all nodes in the customer's cluster:

- Dashboard showing per-node health scores over time
- Trending analysis (is node X degrading over weeks?)
- Cluster-wide health summary
- Recommendations for hardware replacement

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `GET /health` | GET | Detector service health |
| `GET /api/v1/status` | GET | Current health status of all GPUs on this node |
| `GET /api/v1/status/{gpu_id}` | GET | Health status for a specific GPU |
| `GET /api/v1/history` | GET | Historical health scores |
| `GET /api/v1/alerts` | GET | Active and recent alerts |
| `POST /api/v1/check` | POST | Trigger an immediate health check |

## Deployment

Deployed as a Kubernetes DaemonSet with:
- `hostPID: true` — access to host nvidia-smi and dmesg
- `hostNetwork: true` — access to InfiniBand interfaces
- Node selector: `nvidia.com/gpu.present: "true"` (only GPU nodes)
- Tolerations for GPU taints
- Volume mounts for `/dev`, `/proc`, `/var/log` (read-only)

## Configuration

Environment variables:
- `CHAMBER_API_URL` — Chamber backend URL (default: `https://api.usechamber.io`)
- `CHAMBER_API_KEY` — API key for reporting
- `CHECK_INTERVAL` — Health check interval in seconds (default: 30)
- `REMEDIATION_ENABLED` — Enable auto-remediation (default: false)
- `HEALTH_SCORE_CORDON_THRESHOLD` — Score below which to cordon (default: 60)
- `HEALTH_SCORE_DRAIN_THRESHOLD` — Score below which to drain (default: 30)
- `ALERT_WEBHOOK_URL` — Webhook URL for alerts (Slack, PagerDuty, etc.)
- `LOG_LEVEL` — Logging level (default: INFO)
