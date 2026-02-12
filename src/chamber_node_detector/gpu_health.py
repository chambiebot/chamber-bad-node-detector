"""GPU health checks via nvidia-smi and DCGM.

Checks ECC errors, temperature, power draw, clock speed, Xid errors,
and overall GPU responsiveness.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

logger = logging.getLogger(__name__)

# Xid error severity classification
CRITICAL_XIDS = {31, 32, 38, 43, 45, 48, 61, 79, 95}
HIGH_XIDS = {13, 69, 94}
MEDIUM_XIDS = {62, 63, 64, 92}

XID_DESCRIPTIONS = {
    13: "Graphics Engine Exception",
    31: "GPU memory page fault",
    32: "Invalid/Corrupted push buffer",
    38: "Driver firmware error",
    43: "GPU stopped processing",
    45: "Preemptive cleanup for hung GPU",
    48: "Double-bit ECC error",
    61: "Internal firmware error",
    62: "ECC row remapping event",
    63: "ECC page retirement (double-bit)",
    64: "ECC page retirement (single-bit)",
    69: "Graphics engine class error",
    79: "GPU fell off the bus",
    92: "High single-bit ECC rate",
    94: "Contained ECC error",
    95: "Uncontained ECC error",
}


class GPUHealthStatus(str, Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    CRITICAL = "critical"
    UNREACHABLE = "unreachable"


@dataclass
class GPUInfo:
    """Health information for a single GPU."""

    gpu_id: int
    name: str = ""
    uuid: str = ""
    temperature_gpu: float = 0.0
    temperature_memory: float = 0.0
    power_draw: float = 0.0
    power_limit: float = 0.0
    clock_sm: int = 0
    clock_sm_max: int = 0
    clock_mem: int = 0
    clock_mem_max: int = 0
    utilization_gpu: float = 0.0
    utilization_memory: float = 0.0
    memory_used_mb: float = 0.0
    memory_total_mb: float = 0.0
    ecc_sbe_volatile: int = 0
    ecc_dbe_volatile: int = 0
    ecc_sbe_aggregate: int = 0
    ecc_dbe_aggregate: int = 0
    retired_pages_sbe: int = 0
    retired_pages_dbe: int = 0
    pcie_link_gen: int = 0
    pcie_link_width: int = 0
    pcie_link_gen_max: int = 0
    pcie_link_width_max: int = 0
    throttle_reasons: list[str] = field(default_factory=list)
    fan_speed: Optional[float] = None
    xid_errors: list[int] = field(default_factory=list)
    status: GPUHealthStatus = GPUHealthStatus.HEALTHY
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "gpu_id": self.gpu_id,
            "name": self.name,
            "uuid": self.uuid,
            "temperature_gpu": self.temperature_gpu,
            "temperature_memory": self.temperature_memory,
            "power_draw": self.power_draw,
            "power_limit": self.power_limit,
            "clock_sm": self.clock_sm,
            "clock_sm_max": self.clock_sm_max,
            "clock_mem": self.clock_mem,
            "clock_mem_max": self.clock_mem_max,
            "utilization_gpu": self.utilization_gpu,
            "utilization_memory": self.utilization_memory,
            "memory_used_mb": self.memory_used_mb,
            "memory_total_mb": self.memory_total_mb,
            "ecc_sbe_volatile": self.ecc_sbe_volatile,
            "ecc_dbe_volatile": self.ecc_dbe_volatile,
            "ecc_sbe_aggregate": self.ecc_sbe_aggregate,
            "ecc_dbe_aggregate": self.ecc_dbe_aggregate,
            "retired_pages_sbe": self.retired_pages_sbe,
            "retired_pages_dbe": self.retired_pages_dbe,
            "pcie_link_gen": self.pcie_link_gen,
            "pcie_link_width": self.pcie_link_width,
            "pcie_link_gen_max": self.pcie_link_gen_max,
            "pcie_link_width_max": self.pcie_link_width_max,
            "throttle_reasons": self.throttle_reasons,
            "fan_speed": self.fan_speed,
            "xid_errors": self.xid_errors,
            "status": self.status.value,
            "issues": self.issues,
        }


def _run_cmd(cmd: list[str], timeout: int = 15) -> Optional[str]:
    """Run a command and return stdout, or None on failure."""
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if result.returncode != 0:
            logger.warning("Command %s failed: %s", cmd, result.stderr.strip())
            return None
        return result.stdout.strip()
    except subprocess.TimeoutExpired:
        logger.error("Command %s timed out after %ds", cmd, timeout)
        return None
    except FileNotFoundError:
        logger.error("Command not found: %s", cmd[0])
        return None


def _safe_float(value: str, default: float = 0.0) -> float:
    """Parse a float from nvidia-smi output, handling [N/A] and similar."""
    if not value or value.strip() in ("[N/A]", "N/A", "[Not Supported]", "Not Supported", ""):
        return default
    try:
        return float(value.strip().split()[0])
    except (ValueError, IndexError):
        return default


def _safe_int(value: str, default: int = 0) -> int:
    """Parse an int from nvidia-smi output."""
    if not value or value.strip() in ("[N/A]", "N/A", "[Not Supported]", "Not Supported", ""):
        return default
    try:
        return int(value.strip().split()[0])
    except (ValueError, IndexError):
        return default


def check_nvidia_smi_responsive() -> bool:
    """Check if nvidia-smi responds within timeout. Hung GPU = no response."""
    result = _run_cmd(["nvidia-smi", "--query-gpu=count", "--format=csv,noheader"], timeout=10)
    return result is not None


def get_gpu_count() -> int:
    """Get number of GPUs in this node."""
    result = _run_cmd(["nvidia-smi", "--query-gpu=count", "--format=csv,noheader"])
    if result is None:
        return 0
    lines = result.strip().split("\n")
    return _safe_int(lines[0]) if lines else 0


_QUERY_FIELDS = ",".join([
    "index",
    "name",
    "uuid",
    "temperature.gpu",
    "temperature.memory",
    "power.draw",
    "power.limit",
    "clocks.current.sm",
    "clocks.max.sm",
    "clocks.current.memory",
    "clocks.max.memory",
    "utilization.gpu",
    "utilization.memory",
    "memory.used",
    "memory.total",
    "ecc.errors.corrected.volatile.total",
    "ecc.errors.uncorrected.volatile.total",
    "ecc.errors.corrected.aggregate.total",
    "ecc.errors.uncorrected.aggregate.total",
    "retired_pages.single_bit_ecc.count",
    "retired_pages.double_bit.count",
    "pcie.link.gen.current",
    "pcie.link.width.current",
    "pcie.link.gen.max",
    "pcie.link.width.max",
    "clocks_throttle_reasons.hw_thermal_slowdown",
    "clocks_throttle_reasons.hw_power_brake_slowdown",
    "clocks_throttle_reasons.sw_power_cap",
    "fan.speed",
])


def query_gpu_info() -> list[GPUInfo]:
    """Query all GPU info via nvidia-smi in a single call."""
    result = _run_cmd([
        "nvidia-smi",
        f"--query-gpu={_QUERY_FIELDS}",
        "--format=csv,noheader,nounits",
    ])
    if result is None:
        return []

    gpus = []
    for line in result.strip().split("\n"):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 29:
            continue

        throttle_reasons = []
        if parts[25].strip().lower() == "active":
            throttle_reasons.append("hw_thermal_slowdown")
        if parts[26].strip().lower() == "active":
            throttle_reasons.append("hw_power_brake_slowdown")
        if parts[27].strip().lower() == "active":
            throttle_reasons.append("sw_power_cap")

        gpu = GPUInfo(
            gpu_id=_safe_int(parts[0]),
            name=parts[1],
            uuid=parts[2],
            temperature_gpu=_safe_float(parts[3]),
            temperature_memory=_safe_float(parts[4]),
            power_draw=_safe_float(parts[5]),
            power_limit=_safe_float(parts[6]),
            clock_sm=_safe_int(parts[7]),
            clock_sm_max=_safe_int(parts[8]),
            clock_mem=_safe_int(parts[9]),
            clock_mem_max=_safe_int(parts[10]),
            utilization_gpu=_safe_float(parts[11]),
            utilization_memory=_safe_float(parts[12]),
            memory_used_mb=_safe_float(parts[13]),
            memory_total_mb=_safe_float(parts[14]),
            ecc_sbe_volatile=_safe_int(parts[15]),
            ecc_dbe_volatile=_safe_int(parts[16]),
            ecc_sbe_aggregate=_safe_int(parts[17]),
            ecc_dbe_aggregate=_safe_int(parts[18]),
            retired_pages_sbe=_safe_int(parts[19]),
            retired_pages_dbe=_safe_int(parts[20]),
            pcie_link_gen=_safe_int(parts[21]),
            pcie_link_width=_safe_int(parts[22]),
            pcie_link_gen_max=_safe_int(parts[23]),
            pcie_link_width_max=_safe_int(parts[24]),
            throttle_reasons=throttle_reasons,
            fan_speed=_safe_float(parts[28]) if parts[28].strip() not in ("[N/A]", "N/A", "[Not Supported]") else None,
        )
        gpus.append(gpu)

    return gpus


_XID_PATTERN = re.compile(r"NVRM: Xid \(PCI:\S+\): (\d+),")


def parse_xid_errors(dmesg_output: str, since_seconds: int = 3600) -> dict[int, list[int]]:
    """Parse Xid errors from dmesg output.

    Returns dict mapping GPU PCI bus ID (simplified to index) to list of Xid codes.
    For simplicity, we return a flat mapping of Xid code -> count.
    """
    xid_counts: dict[int, int] = {}
    for match in _XID_PATTERN.finditer(dmesg_output):
        xid = int(match.group(1))
        xid_counts[xid] = xid_counts.get(xid, 0) + 1
    return xid_counts


def get_recent_xid_errors() -> dict[int, int]:
    """Get Xid errors from dmesg."""
    result = _run_cmd(["dmesg", "--time-format=iso", "-l", "err,warn"])
    if result is None:
        # Fallback without time format
        result = _run_cmd(["dmesg"])
        if result is None:
            return {}
    return parse_xid_errors(result)


def classify_xid_severity(xid: int) -> str:
    """Classify an Xid error code by severity."""
    if xid in CRITICAL_XIDS:
        return "critical"
    if xid in HIGH_XIDS:
        return "high"
    if xid in MEDIUM_XIDS:
        return "medium"
    return "low"


def evaluate_gpu_health(gpu: GPUInfo, xid_errors: dict[int, int] | None = None) -> GPUInfo:
    """Evaluate health of a single GPU and set status + issues."""
    issues = []
    severity = GPUHealthStatus.HEALTHY

    # Check ECC errors
    if gpu.ecc_dbe_volatile > 0:
        issues.append(f"Uncorrectable ECC errors (volatile): {gpu.ecc_dbe_volatile}")
        severity = GPUHealthStatus.CRITICAL

    if gpu.ecc_dbe_aggregate > 0:
        issues.append(f"Uncorrectable ECC errors (aggregate): {gpu.ecc_dbe_aggregate}")
        if severity != GPUHealthStatus.CRITICAL:
            severity = GPUHealthStatus.UNHEALTHY

    if gpu.ecc_sbe_volatile > 100:
        issues.append(f"High correctable ECC errors (volatile): {gpu.ecc_sbe_volatile}")
        if severity == GPUHealthStatus.HEALTHY:
            severity = GPUHealthStatus.DEGRADED

    # Check temperature
    if gpu.temperature_gpu >= 90:
        issues.append(f"GPU temperature critical: {gpu.temperature_gpu}°C")
        severity = GPUHealthStatus.CRITICAL
    elif gpu.temperature_gpu >= 85:
        issues.append(f"GPU temperature high: {gpu.temperature_gpu}°C")
        if severity == GPUHealthStatus.HEALTHY:
            severity = GPUHealthStatus.UNHEALTHY
    elif gpu.temperature_gpu >= 80:
        issues.append(f"GPU temperature elevated: {gpu.temperature_gpu}°C")
        if severity == GPUHealthStatus.HEALTHY:
            severity = GPUHealthStatus.DEGRADED

    # Check power
    if gpu.power_limit > 0 and gpu.power_draw > gpu.power_limit * 0.95:
        issues.append(f"Power draw near limit: {gpu.power_draw}W / {gpu.power_limit}W")
        if severity == GPUHealthStatus.HEALTHY:
            severity = GPUHealthStatus.DEGRADED

    # Check clock throttling
    if gpu.clock_sm_max > 0 and gpu.clock_sm < gpu.clock_sm_max * 0.7 and gpu.utilization_gpu > 50:
        issues.append(
            f"SM clock throttled: {gpu.clock_sm} MHz (max: {gpu.clock_sm_max} MHz)"
        )
        if severity == GPUHealthStatus.HEALTHY:
            severity = GPUHealthStatus.DEGRADED

    if gpu.throttle_reasons:
        for reason in gpu.throttle_reasons:
            if reason in ("hw_thermal_slowdown", "hw_power_brake_slowdown"):
                issues.append(f"Hardware throttling active: {reason}")
                if severity in (GPUHealthStatus.HEALTHY, GPUHealthStatus.DEGRADED):
                    severity = GPUHealthStatus.UNHEALTHY

    # Check PCIe link
    if gpu.pcie_link_width_max > 0 and gpu.pcie_link_width < gpu.pcie_link_width_max:
        issues.append(
            f"PCIe link width degraded: x{gpu.pcie_link_width} (max: x{gpu.pcie_link_width_max})"
        )
        if severity == GPUHealthStatus.HEALTHY:
            severity = GPUHealthStatus.DEGRADED

    if gpu.pcie_link_gen_max > 0 and gpu.pcie_link_gen < gpu.pcie_link_gen_max:
        issues.append(
            f"PCIe link gen degraded: Gen{gpu.pcie_link_gen} (max: Gen{gpu.pcie_link_gen_max})"
        )
        if severity == GPUHealthStatus.HEALTHY:
            severity = GPUHealthStatus.DEGRADED

    # Check retired pages
    if gpu.retired_pages_dbe > 0:
        issues.append(f"Retired pages (double-bit ECC): {gpu.retired_pages_dbe}")
        if severity in (GPUHealthStatus.HEALTHY, GPUHealthStatus.DEGRADED):
            severity = GPUHealthStatus.UNHEALTHY

    # Check Xid errors
    if xid_errors:
        gpu_xids = []
        for xid, count in xid_errors.items():
            xid_sev = classify_xid_severity(xid)
            desc = XID_DESCRIPTIONS.get(xid, "Unknown")
            gpu_xids.append(xid)
            issues.append(f"Xid {xid} ({desc}): {count} occurrences [{xid_sev}]")
            if xid_sev == "critical":
                severity = GPUHealthStatus.CRITICAL
            elif xid_sev == "high" and severity not in (GPUHealthStatus.CRITICAL,):
                severity = GPUHealthStatus.UNHEALTHY
            elif xid_sev == "medium" and severity == GPUHealthStatus.HEALTHY:
                severity = GPUHealthStatus.DEGRADED
        gpu.xid_errors = gpu_xids

    gpu.status = severity
    gpu.issues = issues
    return gpu


def run_gpu_health_check() -> list[GPUInfo]:
    """Run a full GPU health check and return results for all GPUs."""
    if not check_nvidia_smi_responsive():
        logger.error("nvidia-smi is not responsive — GPUs may be hung")
        return [GPUInfo(gpu_id=0, status=GPUHealthStatus.UNREACHABLE,
                        issues=["nvidia-smi not responsive"])]

    gpus = query_gpu_info()
    if not gpus:
        logger.warning("No GPUs found via nvidia-smi")
        return []

    xid_errors = get_recent_xid_errors()

    for gpu in gpus:
        evaluate_gpu_health(gpu, xid_errors)

    return gpus
