"""Tests for network health checks."""

import pytest
from unittest.mock import patch

from chamber_node_detector.network_health import (
    IBPortInfo,
    IBErrorCounters,
    NVLinkInfo,
    NetworkHealthInfo,
    NetworkHealthStatus,
    parse_ibstat_output,
    parse_perfquery_output,
    parse_nvlink_errors,
    evaluate_network_health,
)


class TestParseIbstat:
    def test_parse_single_port(self):
        output = """CA 'mlx5_0'
\tCA type: MT4123
\tNumber of ports: 1
\tFirmware version: 20.31.1014
\tHardware version: 0
\tNode GUID: 0x1234
\tSystem image GUID: 0x5678
\tPort 1:
\t\tState: Active
\t\tPhysical state: LinkUp
\t\tRate: 200
\t\tBase lid: 1
\t\tLMC: 0
\t\tSM lid: 1
\t\tCapability mask: 0x1234
\t\tLink layer: InfiniBand"""

        ports = parse_ibstat_output(output)
        assert len(ports) == 1
        assert ports[0].device == "mlx5_0"
        assert ports[0].port == 1
        assert ports[0].state == "Active"
        assert ports[0].physical_state == "LinkUp"
        assert ports[0].rate == "200"
        assert ports[0].link_layer == "InfiniBand"

    def test_parse_multiple_ports(self):
        output = """CA 'mlx5_0'
\tPort 1:
\t\tState: Active
\t\tPhysical state: LinkUp
\t\tRate: 200
\t\tLink layer: InfiniBand
CA 'mlx5_1'
\tPort 1:
\t\tState: Down
\t\tPhysical state: Polling
\t\tRate: 0
\t\tLink layer: InfiniBand"""

        ports = parse_ibstat_output(output)
        assert len(ports) == 2
        assert ports[0].state == "Active"
        assert ports[1].state == "Down"

    def test_parse_empty(self):
        assert parse_ibstat_output("") == []

    def test_port_to_dict(self):
        port = IBPortInfo(device="mlx5_0", port=1, state="Active", physical_state="LinkUp")
        d = port.to_dict()
        assert d["device"] == "mlx5_0"
        assert d["state"] == "Active"


class TestParsePerfquery:
    def test_parse_errors(self):
        output = """# Port counters: Lid 1 port 1
SymbolErrorCounter:....................0
LinkErrorRecoveryCounter:..............2
LinkDownedCounter:.....................1
PortRcvErrors:.........................5
PortRcvRemotePhysicalErrors:...........0
PortRcvSwitchRelayErrors:..............0
PortXmitDiscards:......................0
PortXmitConstraintErrors:..............0
PortRcvConstraintErrors:...............0
ExcessiveBufferOverrunErrors:..........0
VL15Dropped:...........................0"""

        counters = parse_perfquery_output(output)
        assert counters.symbol_errors == 0
        assert counters.link_error_recovery == 2
        assert counters.link_downed == 1
        assert counters.port_rcv_errors == 5

    def test_has_errors(self):
        counters = IBErrorCounters(link_downed=1)
        assert counters.has_errors() is True

    def test_no_errors(self):
        counters = IBErrorCounters()
        assert counters.has_errors() is False

    def test_parse_empty(self):
        counters = parse_perfquery_output("")
        assert counters.symbol_errors == 0


class TestParseNVLinkErrors:
    def test_parse_gpu_errors(self):
        output = """GPU 0:
\tLink 0: CRC Flit Errors: 0
\tLink 0: CRC Data Errors: 2
\tLink 0: Replay Errors: 1
\tLink 0: Recovery Errors: 0
GPU 1:
\tLink 0: CRC Flit Errors: 5
\tLink 0: CRC Data Errors: 0
\tLink 0: Replay Errors: 0
\tLink 0: Recovery Errors: 1"""

        nvlinks = parse_nvlink_errors(output)
        assert len(nvlinks) == 2
        assert nvlinks[0].gpu_id == 0
        assert nvlinks[0].crc_data_errors == 2
        assert nvlinks[0].replay_errors == 1
        assert nvlinks[1].gpu_id == 1
        assert nvlinks[1].crc_flit_errors == 5
        assert nvlinks[1].recovery_errors == 1

    def test_parse_empty(self):
        assert parse_nvlink_errors("") == []


class TestEvaluateNetworkHealth:
    def test_healthy_network(self):
        info = NetworkHealthInfo(
            ib_ports=[IBPortInfo(device="mlx5_0", port=1, state="Active", physical_state="LinkUp")],
            ib_errors=[IBErrorCounters()],
            nvlink_info=[NVLinkInfo(gpu_id=0)],
        )
        result = evaluate_network_health(info)
        assert result.status == NetworkHealthStatus.HEALTHY
        assert len(result.issues) == 0

    def test_ib_port_down_critical(self):
        info = NetworkHealthInfo(
            ib_ports=[IBPortInfo(device="mlx5_0", port=1, state="Down", physical_state="Polling")],
        )
        result = evaluate_network_health(info)
        assert result.status == NetworkHealthStatus.CRITICAL

    def test_ib_link_downed_events(self):
        info = NetworkHealthInfo(
            ib_errors=[IBErrorCounters(link_downed=3)],
        )
        result = evaluate_network_health(info)
        assert result.status == NetworkHealthStatus.UNHEALTHY

    def test_ib_symbol_errors_degraded(self):
        info = NetworkHealthInfo(
            ib_errors=[IBErrorCounters(symbol_errors=10)],
        )
        result = evaluate_network_health(info)
        assert result.status == NetworkHealthStatus.DEGRADED

    def test_nvlink_errors_degraded(self):
        info = NetworkHealthInfo(
            nvlink_info=[NVLinkInfo(gpu_id=0, crc_flit_errors=5)],
        )
        result = evaluate_network_health(info)
        assert result.status == NetworkHealthStatus.DEGRADED

    def test_nvlink_recovery_errors_unhealthy(self):
        info = NetworkHealthInfo(
            nvlink_info=[NVLinkInfo(gpu_id=0, recovery_errors=1)],
        )
        result = evaluate_network_health(info)
        assert result.status == NetworkHealthStatus.UNHEALTHY

    def test_to_dict(self):
        info = NetworkHealthInfo()
        result = evaluate_network_health(info)
        d = result.to_dict()
        assert "status" in d
        assert "ib_ports" in d
        assert "nvlink_info" in d
