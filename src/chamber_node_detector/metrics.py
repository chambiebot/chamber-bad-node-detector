"""Prometheus metrics endpoint for Chamber Bad Node Detector.

Exposes health scores and GPU metrics in Prometheus text exposition format
so Chamber's monitoring stack can scrape node health data.
"""

from __future__ import annotations

import time
from typing import Optional

from chamber_node_detector.anomaly_scorer import HealthScore
from chamber_node_detector.gpu_health import GPUInfo


def _format_metric(name: str, help_text: str, metric_type: str, samples: list[tuple[dict, float]]) -> str:
    """Format a single metric family in Prometheus text format."""
    lines = [
        f"# HELP {name} {help_text}",
        f"# TYPE {name} {metric_type}",
    ]
    for labels, value in samples:
        if labels:
            label_str = ",".join(f'{k}="{v}"' for k, v in sorted(labels.items()))
            lines.append(f"{name}{{{label_str}}} {value}")
        else:
            lines.append(f"{name} {value}")
    return "\n".join(lines)


def generate_metrics(
    score: Optional[HealthScore],
    gpus: list[GPUInfo],
    node_name: str = "",
) -> str:
    """Generate Prometheus-format metrics string.

    Metrics exposed:
    - chamber_node_health_score: Overall health score 0-100
    - chamber_gpu_health_score: Per-component health scores
    - chamber_gpu_temperature_celsius: GPU temperature
    - chamber_gpu_power_draw_watts: GPU power draw
    - chamber_gpu_ecc_errors_total: ECC error counts
    - chamber_gpu_clock_mhz: GPU clock speed
    - chamber_gpu_utilization_percent: GPU utilization
    - chamber_gpu_memory_used_bytes: GPU memory used
    - chamber_gpu_pcie_link_width: PCIe link width
    - chamber_node_issues_total: Number of active issues
    """
    sections = []

    # Node-level health score
    if score is not None:
        node_labels = {"node": node_name or score.node_name}
        sections.append(_format_metric(
            "chamber_node_health_score",
            "Overall node health score from 0 (critical) to 100 (healthy)",
            "gauge",
            [(node_labels, round(score.overall_score, 1))],
        ))

        # Component scores
        component_samples = [
            ({**node_labels, "component": "gpu"}, round(score.gpu_score, 1)),
            ({**node_labels, "component": "node"}, round(score.node_score, 1)),
            ({**node_labels, "component": "network"}, round(score.network_score, 1)),
            ({**node_labels, "component": "straggler"}, round(score.straggler_score, 1)),
        ]
        sections.append(_format_metric(
            "chamber_node_component_health_score",
            "Per-component health score",
            "gauge",
            component_samples,
        ))

        # Issue count
        sections.append(_format_metric(
            "chamber_node_issues_total",
            "Number of active health issues on this node",
            "gauge",
            [(node_labels, len(score.all_issues))],
        ))

        # Health category as numeric (for alerting)
        category_map = {"healthy": 0, "degraded": 1, "unhealthy": 2, "critical": 3}
        sections.append(_format_metric(
            "chamber_node_health_category",
            "Health category as numeric: 0=healthy, 1=degraded, 2=unhealthy, 3=critical",
            "gauge",
            [(node_labels, category_map.get(score.category, 0))],
        ))

    # Per-GPU metrics
    if gpus:
        temp_samples = []
        power_samples = []
        ecc_sbe_samples = []
        ecc_dbe_samples = []
        clock_samples = []
        util_samples = []
        mem_samples = []
        pcie_samples = []

        for gpu in gpus:
            gpu_labels = {
                "node": node_name,
                "gpu_id": str(gpu.gpu_id),
                "gpu_name": gpu.name,
                "gpu_uuid": gpu.uuid,
            }

            temp_samples.append((gpu_labels, gpu.temperature_gpu))
            power_samples.append((gpu_labels, gpu.power_draw))
            ecc_sbe_samples.append((gpu_labels, gpu.ecc_sbe_volatile))
            ecc_dbe_samples.append((gpu_labels, gpu.ecc_dbe_volatile))
            clock_samples.append((gpu_labels, gpu.clock_sm))
            util_samples.append((gpu_labels, gpu.utilization_gpu))
            mem_samples.append((gpu_labels, gpu.memory_used_mb * 1048576))  # MB to bytes
            pcie_samples.append((gpu_labels, gpu.pcie_link_width))

        sections.append(_format_metric(
            "chamber_gpu_temperature_celsius",
            "GPU temperature in degrees Celsius",
            "gauge",
            temp_samples,
        ))
        sections.append(_format_metric(
            "chamber_gpu_power_draw_watts",
            "GPU power draw in watts",
            "gauge",
            power_samples,
        ))
        sections.append(_format_metric(
            "chamber_gpu_ecc_sbe_total",
            "GPU correctable (single-bit) ECC errors volatile count",
            "counter",
            ecc_sbe_samples,
        ))
        sections.append(_format_metric(
            "chamber_gpu_ecc_dbe_total",
            "GPU uncorrectable (double-bit) ECC errors volatile count",
            "counter",
            ecc_dbe_samples,
        ))
        sections.append(_format_metric(
            "chamber_gpu_clock_sm_mhz",
            "GPU SM clock speed in MHz",
            "gauge",
            clock_samples,
        ))
        sections.append(_format_metric(
            "chamber_gpu_utilization_percent",
            "GPU compute utilization percentage",
            "gauge",
            util_samples,
        ))
        sections.append(_format_metric(
            "chamber_gpu_memory_used_bytes",
            "GPU memory used in bytes",
            "gauge",
            mem_samples,
        ))
        sections.append(_format_metric(
            "chamber_gpu_pcie_link_width",
            "Current PCIe link width",
            "gauge",
            pcie_samples,
        ))

    # Build info
    from chamber_node_detector import __version__
    sections.append(_format_metric(
        "chamber_bad_node_detector_info",
        "Build information for Chamber Bad Node Detector",
        "gauge",
        [({"version": __version__}, 1)],
    ))

    return "\n\n".join(sections) + "\n"
