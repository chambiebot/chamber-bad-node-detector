"""Comprehensive NVIDIA Xid error decoder.

Decodes all known Xid error codes with severity, detailed description,
root cause analysis, and recommended remediation actions.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class XidSeverity(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"


@dataclass
class XidInfo:
    """Complete information about an Xid error code."""

    code: int
    name: str
    severity: XidSeverity
    description: str
    root_cause: str
    recommended_action: str
    requires_reset: bool = False
    requires_rma: bool = False
    affects_training: bool = True

    def to_dict(self) -> dict:
        return {
            "code": self.code,
            "name": self.name,
            "severity": self.severity.value,
            "description": self.description,
            "root_cause": self.root_cause,
            "recommended_action": self.recommended_action,
            "requires_reset": self.requires_reset,
            "requires_rma": self.requires_rma,
            "affects_training": self.affects_training,
        }


# Complete Xid error database
XID_DATABASE: dict[int, XidInfo] = {
    13: XidInfo(
        code=13,
        name="Graphics Engine Exception",
        severity=XidSeverity.HIGH,
        description="Graphics engine exception on the GPU. Indicates the GPU encountered an error during shader/compute execution.",
        root_cause="Application bug, driver bug, GPU hardware fault, or memory corruption. Often caused by out-of-bounds memory access in CUDA kernels.",
        recommended_action="Check application for illegal memory accesses using compute-sanitizer. If persistent across applications, run GPU diagnostics (dcgmi diag -r 3). May indicate failing GPU if recurring.",
        requires_reset=True,
        affects_training=True,
    ),
    31: XidInfo(
        code=31,
        name="GPU Memory Page Fault",
        severity=XidSeverity.CRITICAL,
        description="GPU memory page fault — the GPU attempted to access invalid memory. Fatal error requiring GPU reset.",
        root_cause="Illegal memory access by application, driver bug, or physical memory corruption on the GPU.",
        recommended_action="Immediately drain workloads. Run DCGM diagnostics. Check for ECC errors. If recurring, RMA the GPU.",
        requires_reset=True,
        requires_rma=False,
        affects_training=True,
    ),
    32: XidInfo(
        code=32,
        name="Invalid/Corrupted Push Buffer",
        severity=XidSeverity.CRITICAL,
        description="Invalid or corrupted push buffer stream. The command buffer sent to the GPU was malformed or corrupted in transit.",
        root_cause="PCIe bus errors, system memory corruption, driver bug, or GPU memory corruption. Can indicate failing PCIe link or system RAM issues.",
        recommended_action="Check PCIe link health (lspci -vv). Run memtest on system RAM. Check for PCIe AER errors in dmesg. Reseat GPU if physical access available.",
        requires_reset=True,
        affects_training=True,
    ),
    38: XidInfo(
        code=38,
        name="Driver Firmware Error",
        severity=XidSeverity.CRITICAL,
        description="Driver firmware error — communication failure between the GPU driver and GPU firmware.",
        root_cause="GPU firmware crash, driver-firmware version incompatibility, hardware fault, or power delivery issue.",
        recommended_action="Update NVIDIA driver and GPU firmware (VBIOS). If persists after update, check power supply and PCIe slot. Run dcgmi diag. Consider RMA if persistent.",
        requires_reset=True,
        requires_rma=False,
        affects_training=True,
    ),
    43: XidInfo(
        code=43,
        name="GPU Stopped Processing",
        severity=XidSeverity.CRITICAL,
        description="GPU stopped processing — the GPU is no longer responding to commands. This is a hang/timeout error.",
        root_cause="GPU hang due to hardware fault, infinite loop in shader, thermal throttling causing timeout, or NVLink failure on multi-GPU systems.",
        recommended_action="Check GPU temperature and power. Run dcgmi diag -r 3. Check for thermal throttling. If recurring, cordon node and schedule RMA.",
        requires_reset=True,
        affects_training=True,
    ),
    45: XidInfo(
        code=45,
        name="Preemptive Cleanup for Hung GPU",
        severity=XidSeverity.CRITICAL,
        description="Preemptive cleanup initiated because the GPU appears to be hung. Driver is attempting recovery.",
        root_cause="GPU hang detected by the driver watchdog. Usually follows or accompanies Xid 43. Hardware fault or severe thermal issue.",
        recommended_action="Same as Xid 43 — check thermals, power, and run diagnostics. This is the driver's attempt to recover from a hung GPU.",
        requires_reset=True,
        affects_training=True,
    ),
    48: XidInfo(
        code=48,
        name="Double-Bit ECC Error",
        severity=XidSeverity.CRITICAL,
        description="Uncorrectable double-bit ECC error in GPU memory. Data corruption has occurred and cannot be corrected.",
        root_cause="Physical defect in GPU memory (HBM). Memory cell degradation over time, cosmic ray bit flip, or manufacturing defect.",
        recommended_action="Immediately drain workloads — data corruption is occurring. Check retired page count. If retired pages are high or DBE count is increasing, RMA the GPU. Run dcgmi diag -r 3.",
        requires_reset=True,
        requires_rma=True,
        affects_training=True,
    ),
    56: XidInfo(
        code=56,
        name="Display Engine Error",
        severity=XidSeverity.LOW,
        description="Display engine error. Typically irrelevant for headless compute/ML workloads.",
        root_cause="Display driver error, usually related to video output or display configuration.",
        recommended_action="Ignore for headless GPU compute nodes. If seen on display-connected GPUs, update display driver.",
        requires_reset=False,
        affects_training=False,
    ),
    61: XidInfo(
        code=61,
        name="Internal Firmware Error",
        severity=XidSeverity.CRITICAL,
        description="Internal firmware error — a fatal error occurred within the GPU's internal firmware (GSP or PMU).",
        root_cause="GPU firmware crash, possibly due to hardware fault, power glitch, or firmware bug.",
        recommended_action="Update GPU firmware and driver. If persists, check power delivery, reseat GPU. RMA if recurring after firmware update.",
        requires_reset=True,
        requires_rma=False,
        affects_training=True,
    ),
    62: XidInfo(
        code=62,
        name="ECC Row Remapping Event",
        severity=XidSeverity.MEDIUM,
        description="Row remapping event — the GPU has remapped a memory row to a spare row due to ECC errors. This is a proactive repair mechanism.",
        root_cause="Accumulation of correctable ECC errors in a specific memory row triggered automatic row remapping. Memory is degrading but still functional.",
        recommended_action="Monitor — row remapping is a normal repair mechanism. Track remapping frequency. If remapping events are frequent (>2 per week), schedule GPU replacement. No immediate action required.",
        requires_reset=False,
        affects_training=False,
    ),
    63: XidInfo(
        code=63,
        name="ECC Page Retirement (Double-Bit)",
        severity=XidSeverity.HIGH,
        description="Memory page retired due to double-bit (uncorrectable) ECC error. The GPU has permanently taken a memory page out of service.",
        root_cause="Persistent uncorrectable memory errors in a specific memory page. Physical defect in HBM.",
        recommended_action="Track retired page count. If retired pages exceed threshold (>60 pages), schedule GPU replacement/RMA. Check with nvidia-smi -q -d RETIRED_PAGES.",
        requires_reset=False,
        requires_rma=False,
        affects_training=True,
    ),
    64: XidInfo(
        code=64,
        name="ECC Page Retirement (Single-Bit)",
        severity=XidSeverity.MEDIUM,
        description="Memory page retired due to excessive single-bit (correctable) ECC errors. The GPU has taken a degraded memory page out of service.",
        root_cause="Accumulation of correctable errors in a memory page exceeding threshold. Early sign of memory degradation.",
        recommended_action="Monitor retired page count. This is less severe than Xid 63 but indicates aging memory. Plan GPU replacement if trend continues.",
        requires_reset=False,
        affects_training=False,
    ),
    68: XidInfo(
        code=68,
        name="Video Processor Exception",
        severity=XidSeverity.LOW,
        description="Video processor (NVDEC/NVENC) exception. Error in the GPU's hardware video encoder/decoder.",
        root_cause="Video processing hardware fault or driver bug. Irrelevant for pure compute/ML workloads.",
        recommended_action="Ignore for ML/HPC workloads. If video encoding/decoding is used, update driver and firmware.",
        requires_reset=False,
        affects_training=False,
    ),
    69: XidInfo(
        code=69,
        name="Graphics Engine Class Error",
        severity=XidSeverity.HIGH,
        description="Graphics engine class error — error in a specific class of GPU engine operations.",
        root_cause="GPU hardware fault in compute engine, possible memory subsystem issue, or driver bug.",
        recommended_action="Run dcgmi diag -r 3 to isolate the failing component. Check for accompanying ECC errors. If recurring, drain and diagnose.",
        requires_reset=True,
        affects_training=True,
    ),
    73: XidInfo(
        code=73,
        name="NVLink Error",
        severity=XidSeverity.HIGH,
        description="NVLink error — communication failure on the NVLink interconnect between GPUs.",
        root_cause="NVLink hardware fault, cable/bridge issue, or signal integrity degradation. Can be caused by overheating NVLink bridges.",
        recommended_action="Check NVLink error counters (nvidia-smi nvlink -e). If errors are increasing, check NVLink bridge temperatures. Reseat NVLink bridges if physical access available. May require node maintenance.",
        requires_reset=True,
        affects_training=True,
    ),
    74: XidInfo(
        code=74,
        name="NVLink Minion Error",
        severity=XidSeverity.HIGH,
        description="NVLink minion (link controller) error. The NVLink link management firmware encountered an error.",
        root_cause="NVLink firmware error, hardware fault in NVLink controller, or link training failure.",
        recommended_action="Check NVLink status and error counters. May require GPU reset or node reboot. If persistent, inspect NVLink hardware.",
        requires_reset=True,
        affects_training=True,
    ),
    79: XidInfo(
        code=79,
        name="GPU Fell Off the Bus",
        severity=XidSeverity.CRITICAL,
        description="GPU has fallen off the PCIe bus — the GPU is no longer visible to the system. This is one of the most severe GPU errors.",
        root_cause="PCIe link failure, power delivery failure, GPU hardware fault, or motherboard/riser issue. Can be caused by overheating, loose PCIe connection, or PSU issues.",
        recommended_action="IMMEDIATE ACTION: Cordon node, drain all workloads. GPU requires physical intervention — reseat GPU, check PCIe slot, check power cables. Node reboot required. If recurring, RMA GPU and inspect PCIe slot/riser.",
        requires_reset=True,
        requires_rma=True,
        affects_training=True,
    ),
    119: XidInfo(
        code=119,
        name="GSP Error",
        severity=XidSeverity.HIGH,
        description="GPU System Processor (GSP) error — the on-GPU microprocessor that handles driver-firmware communication encountered an error.",
        root_cause="GSP firmware crash, potentially caused by hardware fault, power glitch, or firmware bug. GSP is used in newer driver architectures.",
        recommended_action="Update to latest driver with GSP firmware fixes. If persistent, run dcgmi diag. May require GPU reset or node reboot.",
        requires_reset=True,
        affects_training=True,
    ),
}


def decode_xid(code: int) -> XidInfo | None:
    """Decode a single Xid error code. Returns None if code is unknown."""
    return XID_DATABASE.get(code)


def decode_xid_strict(code: int) -> XidInfo:
    """Decode an Xid error code, raising ValueError if unknown."""
    info = XID_DATABASE.get(code)
    if info is None:
        raise ValueError(f"Unknown Xid error code: {code}")
    return info


def get_severity(code: int) -> XidSeverity:
    """Get the severity of an Xid error code."""
    info = XID_DATABASE.get(code)
    if info is None:
        return XidSeverity.INFO
    return info.severity


def is_fatal(code: int) -> bool:
    """Check if an Xid error code indicates a fatal GPU error requiring reset."""
    info = XID_DATABASE.get(code)
    if info is None:
        return False
    return info.requires_reset


def requires_rma(code: int) -> bool:
    """Check if an Xid error code typically indicates need for GPU RMA."""
    info = XID_DATABASE.get(code)
    if info is None:
        return False
    return info.requires_rma


def affects_training(code: int) -> bool:
    """Check if an Xid error code affects ML training workloads."""
    info = XID_DATABASE.get(code)
    if info is None:
        return True  # Unknown codes assumed to affect training
    return info.affects_training


def get_all_codes() -> list[int]:
    """Get all known Xid error codes."""
    return sorted(XID_DATABASE.keys())


def get_codes_by_severity(severity: XidSeverity) -> list[int]:
    """Get all Xid codes matching a specific severity level."""
    return sorted(
        code for code, info in XID_DATABASE.items() if info.severity == severity
    )


def get_fatal_codes() -> list[int]:
    """Get all Xid codes that are fatal (require GPU reset)."""
    return sorted(
        code for code, info in XID_DATABASE.items() if info.requires_reset
    )


def get_rma_codes() -> list[int]:
    """Get all Xid codes that typically require RMA."""
    return sorted(
        code for code, info in XID_DATABASE.items() if info.requires_rma
    )


@dataclass
class XidAnalysis:
    """Analysis result for a set of Xid errors observed on a node."""

    xid_counts: dict[int, int]
    worst_severity: XidSeverity
    fatal_count: int
    rma_recommended: bool
    decoded_errors: list[dict]
    summary: str

    def to_dict(self) -> dict:
        return {
            "xid_counts": self.xid_counts,
            "worst_severity": self.worst_severity.value,
            "fatal_count": self.fatal_count,
            "rma_recommended": self.rma_recommended,
            "decoded_errors": self.decoded_errors,
            "summary": self.summary,
        }


_SEVERITY_ORDER = {
    XidSeverity.INFO: 0,
    XidSeverity.LOW: 1,
    XidSeverity.MEDIUM: 2,
    XidSeverity.HIGH: 3,
    XidSeverity.CRITICAL: 4,
}


def analyze_xid_errors(xid_counts: dict[int, int]) -> XidAnalysis:
    """Analyze a set of Xid errors and produce a comprehensive report.

    Args:
        xid_counts: mapping of Xid code -> occurrence count
    """
    if not xid_counts:
        return XidAnalysis(
            xid_counts={},
            worst_severity=XidSeverity.INFO,
            fatal_count=0,
            rma_recommended=False,
            decoded_errors=[],
            summary="No Xid errors detected",
        )

    worst = XidSeverity.INFO
    fatal_count = 0
    rma_needed = False
    decoded = []

    for code, count in sorted(xid_counts.items()):
        info = decode_xid(code)
        if info is None:
            decoded.append({
                "code": code,
                "count": count,
                "name": "Unknown",
                "severity": "info",
                "description": f"Unknown Xid error code {code}",
                "recommended_action": "Investigate — unrecognized Xid code",
            })
            continue

        entry = info.to_dict()
        entry["count"] = count
        decoded.append(entry)

        if _SEVERITY_ORDER.get(info.severity, 0) > _SEVERITY_ORDER.get(worst, 0):
            worst = info.severity

        if info.requires_reset:
            fatal_count += count

        if info.requires_rma:
            rma_needed = True

    # Build summary
    total_errors = sum(xid_counts.values())
    unique_codes = len(xid_counts)
    summary_parts = [
        f"{total_errors} Xid error(s) across {unique_codes} unique code(s).",
        f"Worst severity: {worst.value}.",
    ]
    if fatal_count > 0:
        summary_parts.append(f"{fatal_count} fatal error(s) requiring GPU reset.")
    if rma_needed:
        summary_parts.append("RMA recommended for affected GPU(s).")

    return XidAnalysis(
        xid_counts=dict(xid_counts),
        worst_severity=worst,
        fatal_count=fatal_count,
        rma_recommended=rma_needed,
        decoded_errors=decoded,
        summary=" ".join(summary_parts),
    )
