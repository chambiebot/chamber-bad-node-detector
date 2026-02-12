# GPU Node Failure Modes — Comprehensive Research

**Purpose:** Inform the design of Chamber's Bad Node Detector
**Last Updated:** 2025

---

## 1. Hardware Failures

### 1.1 GPU Memory ECC Errors

GPU HBM uses Error-Correcting Code (ECC) memory. Errors fall into two categories:

**Correctable (SRAM/DRAM single-bit errors):**
- Single-bit flips detected and corrected by hardware
- Logged via DCGM field `DCGM_FI_DEV_ECC_SBE_VOL_TOTAL` (volatile) and `DCGM_FI_DEV_ECC_SBE_AGG_TOTAL` (aggregate/lifetime)
- Low rates are normal; increasing rates signal degrading memory
- Threshold: >10 correctable errors/hour warrants monitoring; >100/hour is concerning

**Uncorrectable (multi-bit errors):**
- Cannot be silently corrected; causes data corruption or crash
- DCGM field: `DCGM_FI_DEV_ECC_DBE_VOL_TOTAL` / `DCGM_FI_DEV_ECC_DBE_AGG_TOTAL`
- **Any uncorrectable ECC error is a critical event** — the GPU should be taken out of service
- On A100/H100, uncorrectable errors trigger row remapping (limited budget of ~40 remappable rows)
- DCGM fields: `DCGM_FI_DEV_ROW_REMAP_PENDING`, `DCGM_FI_DEV_ROW_REMAP_FAILURE`
- When remapping budget exhausted, GPU must be RMA'd

**Detection:**
- `nvidia-smi -q -d ECC` — shows current ECC counts
- `nvidia-smi --query-gpu=ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.total --format=csv`
- DCGM health check watches: `DCGM_HEALTH_WATCH_MEM`

### 1.2 NVLink Errors

NVLink provides high-bandwidth GPU-to-GPU interconnect (600 GB/s on A100, 900 GB/s on H100).

**Failure modes:**
- CRC errors on NVLink lanes — indicates cable/connector degradation
- NVLink link down — complete loss of a link, falls back to PCIe (10-20x slower)
- Bandwidth degradation — partial link failures reduce effective bandwidth
- Replay errors — retransmissions due to data corruption on the link

**Detection:**
- `nvidia-smi nvlink -s` — NVLink status for all GPUs
- `nvidia-smi nvlink -e` — NVLink error counters
- DCGM fields: `DCGM_FI_DEV_NVLINK_CRC_FLIT_ERROR_COUNT_TOTAL`, `DCGM_FI_DEV_NVLINK_CRC_DATA_ERROR_COUNT_TOTAL`
- DCGM health watch: `DCGM_HEALTH_WATCH_NVLINK`
- `nvidia-smi topo -m` — verify NVLink topology is intact

**Impact:** NVLink failures cause massive slowdowns in multi-GPU training (allreduce falls back to PCIe). A single bad NVLink can make an 8-GPU node perform worse than 4 healthy GPUs.

### 1.3 PCIe Degradation

**Failure modes:**
- PCIe link width reduction (x16 → x8 or x4) — halves or quarters bandwidth
- PCIe generation downgrade (Gen4 → Gen3) — halves bandwidth
- PCIe correctable errors — retransmissions, recoverable but slow
- PCIe uncorrectable errors — link retraining or device drop-off

**Detection:**
- `nvidia-smi -q -d PERFORMANCE` — shows current PCIe link speed/width
- `lspci -vvv -s <GPU BDF>` — detailed PCIe info including LnkSta (actual) vs LnkCap (capability)
- Expected: `LnkSta: Speed 16GT/s, Width x16` for PCIe Gen4
- Kernel logs: `dmesg | grep -i "pcie\|aer"` for PCIe errors
- DCGM fields: `DCGM_FI_DEV_PCIE_REPLAY_COUNTER`

### 1.4 Thermal Throttling

GPUs have thermal protection that reduces clock speeds when temperature exceeds thresholds.

**Temperature thresholds (typical datacenter GPUs):**
- Normal operation: <80°C
- Slowdown threshold: 83-85°C (clocks reduced)
- Shutdown threshold: 90-92°C (GPU powers off)
- Memory junction temp (HBM): separate, can throttle at ~95°C

**Causes:**
- Failed/degraded fans
- Blocked airflow in chassis
- Failed liquid cooling (for SXM form factors)
- Ambient temperature too high (datacenter HVAC failure)
- Thermal paste degradation over time

**Detection:**
- `nvidia-smi --query-gpu=temperature.gpu,temperature.memory --format=csv`
- DCGM fields: `DCGM_FI_DEV_GPU_TEMP`, `DCGM_FI_DEV_MEMORY_TEMP`
- Clock throttle reason: `nvidia-smi --query-gpu=clocks_throttle_reasons.active --format=csv`
- Bit flags: `clocks_throttle_reasons.gpu_idle`, `clocks_throttle_reasons.hw_thermal_slowdown`, `clocks_throttle_reasons.hw_power_brake_slowdown`

### 1.5 Power Throttling

**Causes:**
- PSU degradation or failure
- Power capping policies (cloud providers often cap to 300W instead of 400W TDP)
- Power supply overload (multiple GPUs drawing max simultaneously)
- Firmware bugs in power management

**Detection:**
- `nvidia-smi --query-gpu=power.draw,power.limit,enforced.power.limit --format=csv`
- DCGM field: `DCGM_FI_DEV_POWER_USAGE`
- Throttle reason: `clocks_throttle_reasons.sw_power_cap`
- Compare `power.draw` vs `power.limit` — if consistently at limit, likely throttling

### 1.6 Fan Failures

**Relevant for PCIe form-factor GPUs (not SXM which use liquid cooling):**
- Fan speed 0 RPM when GPU is under load = fan failure
- Fan speed stuck at max = sensor failure or thermal emergency
- `nvidia-smi --query-gpu=fan.speed --format=csv`
- Note: SXM GPUs report N/A for fan speed (server chassis handles cooling)

---

## 2. Software / Driver Failures

### 2.1 Xid Errors (NVIDIA Driver Error Codes)

Xid errors are logged to the kernel log (`dmesg`) by the NVIDIA driver. They are the primary indicator of GPU issues.

**Critical Xid errors and meanings:**

| Xid | Name | Severity | Meaning |
|-----|------|----------|---------|
| 13 | Graphics Engine Exception | High | GPU hang, illegal instruction, or access violation |
| 31 | GPU memory page fault | High | Invalid memory access by GPU application |
| 32 | Invalid/Corrupted push buffer | Critical | Driver-GPU command stream corrupted |
| 38 | Driver firmware error | Critical | Internal driver/firmware failure |
| 43 | GPU stopped processing | Critical | GPU hang — no response to commands |
| 45 | Preemptive cleanup for hung GPU | Critical | Driver attempting recovery of hung GPU |
| 48 | Double-bit ECC error | Critical | Uncorrectable memory error detected |
| 56 | Display engine error | Low | Irrelevant for datacenter (headless) |
| 61 | Internal firmware error | Critical | GPU firmware crash |
| 62 | Internal firmware error | Critical | Row-remapping event for ECC |
| 63 | ECC page retirement (double-bit) | Critical | Memory page retired due to uncorrectable error |
| 64 | ECC page retirement (single-bit) | Medium | Memory page retired due to excessive correctable errors |
| 69 | Graphics engine class error | High | Shader/compute kernel error |
| 79 | GPU fell off the bus | Critical | PCIe link lost — GPU unreachable, requires reboot |
| 92 | High single-bit ECC rate | Medium | Elevated correctable ECC error rate |
| 94 | Contained ECC error | High | Uncorrectable error that was contained |
| 95 | Uncontained ECC error | Critical | Uncorrectable error that could not be contained — data corruption possible |

**Detection:**
- `dmesg | grep -i "NVRM: Xid"` — kernel log
- Pattern: `NVRM: Xid (PCI:0000:3b:00): 79, pid=1234, GPU has fallen off the bus`
- DCGM field: `DCGM_FI_DEV_XID_ERRORS`

**Response by severity:**
- Critical (48, 79, 95): Immediately cordon node, drain workloads, alert
- High (13, 31, 43, 45, 94): Cordon after 2+ occurrences within 1 hour
- Medium (64, 92): Monitor closely, cordon if sustained

### 2.2 Driver Crashes

**Symptoms:**
- `nvidia-smi` returns error or hangs
- Kernel log shows `NVRM: GPU at PCI:xxxx:xx:xx has fallen off the bus`
- `/dev/nvidia*` devices disappear
- CUDA calls return `cudaErrorUnknown` or `cudaErrorNoDevice`

**Detection:**
- Periodic `nvidia-smi` health check (exit code != 0 means failure)
- Check `/proc/driver/nvidia/version` exists
- Verify NVIDIA kernel modules loaded: `lsmod | grep nvidia`

### 2.3 CUDA Errors

**Common errors indicating hardware issues:**
- `CUDA_ERROR_ECC_UNCORRECTABLE` — hardware memory error
- `CUDA_ERROR_HARDWARE_STACK_ERROR` — GPU hardware stack corruption
- `CUDA_ERROR_ILLEGAL_INSTRUCTION` — GPU executed invalid instruction
- `CUDA_ERROR_NOT_READY` — GPU hung or not responding
- `CUDA_ERROR_UNKNOWN` — catch-all, often after Xid errors

### 2.4 Hung GPU (No Response)

**Symptoms:**
- `nvidia-smi` hangs indefinitely
- GPU utilization shows 100% but no actual progress
- CUDA operations timeout
- Watchdog timer fires (if configured)

**Detection:**
- `timeout 10 nvidia-smi` — if it doesn't return in 10s, GPU is likely hung
- Monitor for GPU utilization stuck at 100% with no application progress
- NCCL watchdog timeout: `Watchdog caught collective operation timeout`

---

## 3. Network Failures

### 3.1 InfiniBand Errors

InfiniBand is the primary inter-node fabric for GPU clusters (200-400 Gb/s per port).

**Error types:**
- Symbol errors — physical layer signal integrity issues
- Link error recovery — link had to retrain
- Link downed — link went completely down
- Port receive errors — corrupted packets received
- Excessive buffer overrun — flow control failure

**Detection:**
- `ibstat` — HCA port status (State: Active/Down, Physical State: LinkUp/Polling)
- `perfquery` — port error counters
- Key counters: `SymbolErrorCounter`, `LinkErrorRecoveryCounter`, `LinkDownedCounter`, `PortRcvErrors`, `PortRcvRemotePhysicalErrors`
- `ibdiagnet` — comprehensive fabric diagnostics
- `mlnx_tune` — check for suboptimal configuration

**Thresholds:**
- `LinkDownedCounter > 0` — link instability, investigate immediately
- `SymbolErrorCounter` increasing — physical layer degradation
- `PortRcvErrors > 0` — packet corruption

### 3.2 RDMA Failures

**Symptoms:**
- GPUDirect RDMA falling back to host memory (massive performance drop)
- NCCL reporting `Using network Socket` instead of `InfiniBand/RDMA`
- `rping` failures between nodes

**Detection:**
- Check NCCL debug output: `NCCL_DEBUG=INFO`
- Verify GPUDirect RDMA: `/sys/kernel/mm/memory_peers/nv_mem/` exists
- `rdma link show` — RDMA device status
- `show_gids` — GID table for RoCE/IB

### 3.3 NCCL Timeout Patterns

NCCL (NVIDIA Collective Communications Library) timeouts indicate communication failures.

**Common patterns:**
- `Watchdog caught collective operation timeout` — one rank can't reach others
- `NCCL WARN Cuda failure: all CUDA-capable devices are busy or unavailable` — GPU overloaded
- `NCCL WARN NET/IB: Got completion with error` — InfiniBand error during transfer
- `NCCL INFO Transport: NET/Socket` — fell back to slow TCP/IP instead of RDMA

**Root causes:**
- One node has IB link down (others wait for it)
- GPU on one node is hung (blocks collective)
- Network fabric congestion or switch failure
- Misconfigured NCCL environment variables

---

## 4. Performance Degradation

### 4.1 GPU Clock Throttling

**Detection:**
- Compare actual SM clock vs max boost clock
- `nvidia-smi --query-gpu=clocks.current.sm,clocks.max.sm --format=csv`
- If `current << max` during active workload, throttling is occurring

**Throttle reasons (bitmask from nvidia-smi):**
- `gpu_idle` — normal, GPU not under load
- `applications_clocks_setting` — admin set lower clocks
- `sw_power_cap` — software power limit active
- `hw_slowdown` — hardware thermal or power throttle
- `hw_thermal_slowdown` — GPU too hot
- `hw_power_brake_slowdown` — external power brake signal
- `sync_boost` — GPU waiting for other GPUs to sync clocks

### 4.2 Memory Bandwidth Degradation

**Symptoms:**
- HBM bandwidth below spec (A100: expected ~1.5-1.8 TB/s achieved)
- Workloads that are memory-bound run slower than expected
- Row remapping reducing effective memory bandwidth

**Detection:**
- Run bandwidth test: `cuda-bandwidth-test` or custom kernel
- Compare memory clock: `nvidia-smi --query-gpu=clocks.current.mem,clocks.max.mem --format=csv`
- Check retired pages: `nvidia-smi --query-gpu=retired_pages.count --format=csv`

### 4.3 Straggler Detection (Slow AllReduce)

In distributed training, one slow GPU ("straggler") blocks all others during collective operations.

**Detection approach:**
- Measure per-GPU allreduce completion time
- Compare each GPU's time to the group median
- Flag GPUs consistently >20% slower as stragglers

**Common causes of stragglers:**
- Thermal throttling on one node
- NVLink degradation on one node
- ECC error recovery overhead
- Memory bandwidth reduction from row remapping
- Different GPU SKU mixed in (e.g., A100-40GB mixed with A100-80GB)
- CPU bottleneck on one node (data loading)
- PCIe downgrade on one node

**Metrics:**
- Per-node step completion time
- Per-node allreduce latency
- Variance in step times across nodes (high variance = straggler present)

---

## 5. Kubernetes-Level Failures

### 5.1 Node NotReady

**Causes:**
- kubelet crash or unresponsive
- Container runtime (containerd/CRI-O) hang
- Kernel panic or OOM kill of kubelet
- Network partition from API server

**Detection:**
- `kubectl get nodes` — check STATUS column
- Node conditions: `Ready`, `MemoryPressure`, `DiskPressure`, `PIDPressure`
- `kubectl describe node <name>` — detailed conditions and events

### 5.2 Pod Evictions

**GPU-related eviction causes:**
- OOMKilled — pod exceeded memory limit (CPU memory, not GPU)
- GPU device plugin pod crash — nvidia-device-plugin DaemonSet restart
- Node taint added (e.g., after GPU failure detection)
- Preemption by higher-priority workloads

**Detection:**
- Pod status: `Evicted`, `OOMKilled`, `Error`
- Events: `kubectl get events --field-selector reason=Evicted`

### 5.3 NVIDIA Device Plugin Failures

The NVIDIA device plugin (k8s-device-plugin) exposes GPUs to Kubernetes.

**Failure modes:**
- Plugin pod crashes — GPUs invisible to scheduler
- Stale GPU allocation — plugin reports GPUs that are actually dead
- Health check failures — plugin marks GPU as unhealthy but doesn't remove

**Detection:**
- `kubectl get pods -n kube-system -l app=nvidia-device-plugin` — check plugin pods
- `kubectl describe node <name> | grep nvidia.com/gpu` — check allocatable GPUs
- If `Capacity: nvidia.com/gpu: 8` but `Allocatable: nvidia.com/gpu: 0` — device plugin issue

### 5.4 GPU Operator Issues

NVIDIA GPU Operator manages the full GPU software stack on K8s.

**Common issues:**
- Driver container failing to load kernel module
- DCGM exporter crash (loses monitoring)
- GFD (GPU Feature Discovery) reporting wrong GPU info
- Toolkit container init failure

---

## 6. Composite Health Scoring

### Signal Weighting for Health Score (0-100)

| Signal | Weight | Critical Threshold |
|--------|--------|--------------------|
| Uncorrectable ECC errors | 30 | Any occurrence |
| Xid errors (critical) | 25 | Any Xid 48/79/95 |
| nvidia-smi responsiveness | 15 | Timeout >10s |
| Temperature | 10 | >85°C |
| NVLink errors | 8 | CRC errors increasing |
| PCIe link degradation | 5 | Width < x16 |
| InfiniBand status | 5 | Link not Active |
| Clock throttling | 2 | Sustained thermal throttle |

### Recommended Thresholds

- **Score 80-100:** Healthy — no action needed
- **Score 60-79:** Degraded — increase monitoring frequency, alert
- **Score 30-59:** Unhealthy — cordon node, drain non-critical workloads
- **Score 0-29:** Critical — cordon node, drain ALL workloads, alert on-call

---

## References

- [NVIDIA Xid Errors Documentation](https://docs.nvidia.com/deploy/xid-errors/index.html)
- [NVIDIA GPU Debug Guidelines](https://docs.nvidia.com/deploy/gpu-debug-guidelines/index.html)
- [NVIDIA DCGM Documentation](https://docs.nvidia.com/datacenter/dcgm/latest/)
- [A100 GPU Memory Error Management](https://docs.nvidia.com/deploy/a100-gpu-mem-error-mgmt/)
- [NVSentinel — Automated K8s GPU Health](https://developer.nvidia.com/blog/automate-kubernetes-ai-cluster-health-with-nvsentinel/)
- [Monitoring GPUs in K8s with DCGM](https://developer.nvidia.com/blog/monitoring-gpus-in-kubernetes-with-dcgm/)
- [Falcon: Straggler Detection for Large-Scale Training](https://arxiv.org/html/2410.12588v1)
