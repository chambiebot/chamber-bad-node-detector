"""Network health checks for GPU clusters.

Checks InfiniBand/RDMA status, NVLink connectivity, and NCCL health.
"""

from __future__ import annotations

import logging
import re
import subprocess
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

logger = logging.getLogger(__name__)


class NetworkHealthStatus(str, Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    CRITICAL = "critical"


@dataclass
class IBPortInfo:
    """InfiniBand port information."""

    device: str = ""
    port: int = 1
    state: str = ""  # "Active", "Down", "Init"
    physical_state: str = ""  # "LinkUp", "Polling", "Disabled"
    rate: str = ""  # e.g., "200 Gb/sec"
    link_layer: str = ""  # "InfiniBand" or "Ethernet"

    def to_dict(self) -> dict:
        return {
            "device": self.device,
            "port": self.port,
            "state": self.state,
            "physical_state": self.physical_state,
            "rate": self.rate,
            "link_layer": self.link_layer,
        }


@dataclass
class IBErrorCounters:
    """InfiniBand error counters from perfquery."""

    symbol_errors: int = 0
    link_error_recovery: int = 0
    link_downed: int = 0
    port_rcv_errors: int = 0
    port_rcv_remote_physical_errors: int = 0
    port_rcv_switch_relay_errors: int = 0
    port_xmit_discards: int = 0
    port_xmit_constraint_errors: int = 0
    port_rcv_constraint_errors: int = 0
    excessive_buffer_overrun_errors: int = 0
    vl15_dropped: int = 0

    def to_dict(self) -> dict:
        return {
            "symbol_errors": self.symbol_errors,
            "link_error_recovery": self.link_error_recovery,
            "link_downed": self.link_downed,
            "port_rcv_errors": self.port_rcv_errors,
            "port_rcv_remote_physical_errors": self.port_rcv_remote_physical_errors,
            "port_xmit_discards": self.port_xmit_discards,
            "excessive_buffer_overrun_errors": self.excessive_buffer_overrun_errors,
        }

    def has_errors(self) -> bool:
        return any([
            self.symbol_errors > 0,
            self.link_error_recovery > 0,
            self.link_downed > 0,
            self.port_rcv_errors > 0,
            self.excessive_buffer_overrun_errors > 0,
        ])


@dataclass
class NVLinkInfo:
    """NVLink status for a GPU."""

    gpu_id: int = 0
    link_count: int = 0
    active_links: int = 0
    crc_flit_errors: int = 0
    crc_data_errors: int = 0
    replay_errors: int = 0
    recovery_errors: int = 0

    def to_dict(self) -> dict:
        return {
            "gpu_id": self.gpu_id,
            "link_count": self.link_count,
            "active_links": self.active_links,
            "crc_flit_errors": self.crc_flit_errors,
            "crc_data_errors": self.crc_data_errors,
            "replay_errors": self.replay_errors,
            "recovery_errors": self.recovery_errors,
        }


@dataclass
class NetworkHealthInfo:
    """Combined network health information."""

    ib_ports: list[IBPortInfo] = field(default_factory=list)
    ib_errors: list[IBErrorCounters] = field(default_factory=list)
    nvlink_info: list[NVLinkInfo] = field(default_factory=list)
    rdma_available: bool = False
    gpudirect_available: bool = False
    status: NetworkHealthStatus = NetworkHealthStatus.HEALTHY
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "ib_ports": [p.to_dict() for p in self.ib_ports],
            "ib_errors": [e.to_dict() for e in self.ib_errors],
            "nvlink_info": [n.to_dict() for n in self.nvlink_info],
            "rdma_available": self.rdma_available,
            "gpudirect_available": self.gpudirect_available,
            "status": self.status.value,
            "issues": self.issues,
        }


def _run_cmd(cmd: list[str], timeout: int = 10) -> Optional[str]:
    """Run a command and return stdout, or None on failure."""
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if result.returncode != 0:
            return None
        return result.stdout.strip()
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return None


def parse_ibstat_output(output: str) -> list[IBPortInfo]:
    """Parse ibstat output into structured port info."""
    ports = []
    current_device = ""
    current_port = IBPortInfo()
    in_port = False

    for line in output.split("\n"):
        line = line.strip()

        # Device header: "CA 'mlx5_0'"
        device_match = re.match(r"CA '(\S+)'", line)
        if device_match:
            current_device = device_match.group(1)
            continue

        # Port header: "Port 1:"
        port_match = re.match(r"Port (\d+):", line)
        if port_match:
            if in_port and current_port.device:
                ports.append(current_port)
            current_port = IBPortInfo(device=current_device, port=int(port_match.group(1)))
            in_port = True
            continue

        if in_port:
            if line.startswith("State:"):
                current_port.state = line.split(":", 1)[1].strip()
            elif line.startswith("Physical state:"):
                current_port.physical_state = line.split(":", 1)[1].strip()
            elif line.startswith("Rate:"):
                current_port.rate = line.split(":", 1)[1].strip()
            elif line.startswith("Link layer:"):
                current_port.link_layer = line.split(":", 1)[1].strip()

    if in_port and current_port.device:
        ports.append(current_port)

    return ports


def check_ib_status() -> list[IBPortInfo]:
    """Check InfiniBand port status using ibstat."""
    output = _run_cmd(["ibstat"])
    if output is None:
        return []
    return parse_ibstat_output(output)


def parse_perfquery_output(output: str) -> IBErrorCounters:
    """Parse perfquery output into error counters."""
    counters = IBErrorCounters()

    counter_map = {
        "SymbolErrorCounter": "symbol_errors",
        "LinkErrorRecoveryCounter": "link_error_recovery",
        "LinkDownedCounter": "link_downed",
        "PortRcvErrors": "port_rcv_errors",
        "PortRcvRemotePhysicalErrors": "port_rcv_remote_physical_errors",
        "PortRcvSwitchRelayErrors": "port_rcv_switch_relay_errors",
        "PortXmitDiscards": "port_xmit_discards",
        "PortXmitConstraintErrors": "port_xmit_constraint_errors",
        "PortRcvConstraintErrors": "port_rcv_constraint_errors",
        "ExcessiveBufferOverrunErrors": "excessive_buffer_overrun_errors",
        "VL15Dropped": "vl15_dropped",
    }

    for line in output.split("\n"):
        for key, attr in counter_map.items():
            if key in line:
                parts = line.split(":")
                if len(parts) >= 2:
                    try:
                        # Strip dots used as alignment padding and whitespace
                        raw = parts[-1].strip().strip(".")
                        val = int(raw)
                        setattr(counters, attr, val)
                    except ValueError:
                        pass
                break

    return counters


def check_ib_errors() -> list[IBErrorCounters]:
    """Check InfiniBand error counters using perfquery."""
    output = _run_cmd(["perfquery"])
    if output is None:
        return []
    return [parse_perfquery_output(output)]


def parse_nvlink_errors(output: str) -> list[NVLinkInfo]:
    """Parse nvidia-smi nvlink error output."""
    nvlinks = []
    current_gpu = -1
    current_info = NVLinkInfo()

    for line in output.split("\n"):
        gpu_match = re.match(r"GPU (\d+):", line)
        if gpu_match:
            if current_gpu >= 0:
                nvlinks.append(current_info)
            current_gpu = int(gpu_match.group(1))
            current_info = NVLinkInfo(gpu_id=current_gpu)
            continue

        if "CRC Flit" in line:
            parts = line.strip().split(":")
            if len(parts) >= 2:
                try:
                    current_info.crc_flit_errors += int(parts[-1].strip())
                except ValueError:
                    pass
        elif "CRC Data" in line:
            parts = line.strip().split(":")
            if len(parts) >= 2:
                try:
                    current_info.crc_data_errors += int(parts[-1].strip())
                except ValueError:
                    pass
        elif "Replay" in line and "Error" in line:
            parts = line.strip().split(":")
            if len(parts) >= 2:
                try:
                    current_info.replay_errors += int(parts[-1].strip())
                except ValueError:
                    pass
        elif "Recovery" in line and "Error" in line:
            parts = line.strip().split(":")
            if len(parts) >= 2:
                try:
                    current_info.recovery_errors += int(parts[-1].strip())
                except ValueError:
                    pass

    if current_gpu >= 0:
        nvlinks.append(current_info)

    return nvlinks


def check_nvlink_status() -> list[NVLinkInfo]:
    """Check NVLink error counters."""
    output = _run_cmd(["nvidia-smi", "nvlink", "-e"])
    if output is None:
        return []
    return parse_nvlink_errors(output)


def check_rdma_available() -> bool:
    """Check if RDMA devices are available."""
    output = _run_cmd(["rdma", "link", "show"])
    return output is not None and len(output) > 0


def check_gpudirect_available() -> bool:
    """Check if GPUDirect RDMA is available."""
    import os
    return os.path.exists("/sys/kernel/mm/memory_peers/nv_mem")


def evaluate_network_health(info: NetworkHealthInfo) -> NetworkHealthInfo:
    """Evaluate network health and set status + issues."""
    issues = []
    severity = NetworkHealthStatus.HEALTHY

    # Check IB ports
    for port in info.ib_ports:
        if port.state != "Active":
            issues.append(f"IB port {port.device}:{port.port} state: {port.state}")
            severity = NetworkHealthStatus.CRITICAL
        elif port.physical_state != "LinkUp":
            issues.append(
                f"IB port {port.device}:{port.port} physical state: {port.physical_state}"
            )
            if severity == NetworkHealthStatus.HEALTHY:
                severity = NetworkHealthStatus.UNHEALTHY

    # Check IB errors
    for errors in info.ib_errors:
        if errors.link_downed > 0:
            issues.append(f"IB link downed events: {errors.link_downed}")
            if severity in (NetworkHealthStatus.HEALTHY, NetworkHealthStatus.DEGRADED):
                severity = NetworkHealthStatus.UNHEALTHY
        if errors.symbol_errors > 0:
            issues.append(f"IB symbol errors: {errors.symbol_errors}")
            if severity == NetworkHealthStatus.HEALTHY:
                severity = NetworkHealthStatus.DEGRADED
        if errors.port_rcv_errors > 0:
            issues.append(f"IB port receive errors: {errors.port_rcv_errors}")
            if severity == NetworkHealthStatus.HEALTHY:
                severity = NetworkHealthStatus.DEGRADED
        if errors.excessive_buffer_overrun_errors > 0:
            issues.append(f"IB excessive buffer overrun: {errors.excessive_buffer_overrun_errors}")
            if severity == NetworkHealthStatus.HEALTHY:
                severity = NetworkHealthStatus.DEGRADED

    # Check NVLink
    for nvlink in info.nvlink_info:
        total_errors = (
            nvlink.crc_flit_errors
            + nvlink.crc_data_errors
            + nvlink.replay_errors
            + nvlink.recovery_errors
        )
        if total_errors > 0:
            issues.append(
                f"GPU {nvlink.gpu_id} NVLink errors: "
                f"CRC flit={nvlink.crc_flit_errors}, "
                f"CRC data={nvlink.crc_data_errors}, "
                f"replay={nvlink.replay_errors}, "
                f"recovery={nvlink.recovery_errors}"
            )
            if severity == NetworkHealthStatus.HEALTHY:
                severity = NetworkHealthStatus.DEGRADED
            if nvlink.recovery_errors > 0 and severity != NetworkHealthStatus.CRITICAL:
                severity = NetworkHealthStatus.UNHEALTHY

    info.status = severity
    info.issues = issues
    return info


def run_network_health_check() -> NetworkHealthInfo:
    """Run a full network health check."""
    info = NetworkHealthInfo()

    info.ib_ports = check_ib_status()
    info.ib_errors = check_ib_errors()
    info.nvlink_info = check_nvlink_status()
    info.rdma_available = check_rdma_available()
    info.gpudirect_available = check_gpudirect_available()

    return evaluate_network_health(info)
