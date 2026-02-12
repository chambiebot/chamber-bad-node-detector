"""Tests for the fleet analyzer."""

import pytest

from chamber_node_detector.fleet_analyzer import (
    FleetAnalyzer,
    FleetReport,
    FleetIssue,
    NodeSnapshot,
)


class TestNodeSnapshot:
    def test_create_snapshot(self):
        snap = NodeSnapshot(
            node_name="gpu-node-01",
            health_score=85.0,
            gpu_score=90.0,
            network_score=100.0,
            gpu_temperatures=[65.0, 67.0],
            gpu_model="A100",
            rack_id="rack-01",
        )
        assert snap.node_name == "gpu-node-01"
        assert snap.health_score == 85.0


class TestFleetIssue:
    def test_to_dict(self):
        issue = FleetIssue(
            issue_type="rack_cooling",
            severity="high",
            affected_nodes=["node-1", "node-2"],
            description="Rack overheating",
            evidence={"rack_id": "rack-01"},
            recommended_action="Check cooling",
        )
        d = issue.to_dict()
        assert d["issue_type"] == "rack_cooling"
        assert d["affected_count"] == 2
        assert d["severity"] == "high"


class TestFleetReport:
    def test_to_dict(self):
        report = FleetReport(
            total_nodes=10,
            healthy_nodes=7,
            degraded_nodes=2,
            unhealthy_nodes=1,
            fleet_health_score=82.5,
        )
        d = report.to_dict()
        assert d["total_nodes"] == 10
        assert d["healthy_nodes"] == 7
        assert d["fleet_health_score"] == 82.5


class TestFleetAnalyzer:
    def _make_healthy_node(self, name, rack_id="rack-01", **kwargs):
        defaults = {
            "node_name": name,
            "health_score": 90.0,
            "gpu_score": 95.0,
            "network_score": 100.0,
            "gpu_temperatures": [65.0, 66.0],
            "gpu_model": "A100",
            "rack_id": rack_id,
        }
        defaults.update(kwargs)
        return NodeSnapshot(**defaults)

    def _make_unhealthy_node(self, name, rack_id="rack-01", **kwargs):
        defaults = {
            "node_name": name,
            "health_score": 35.0,
            "gpu_score": 30.0,
            "network_score": 50.0,
            "gpu_temperatures": [88.0, 90.0],
            "ecc_dbe_total": 5,
            "gpu_model": "A100",
            "rack_id": rack_id,
        }
        defaults.update(kwargs)
        return NodeSnapshot(**defaults)

    def test_empty_fleet(self):
        analyzer = FleetAnalyzer()
        report = analyzer.analyze()
        assert report.total_nodes == 0

    def test_all_healthy(self):
        analyzer = FleetAnalyzer()
        for i in range(5):
            analyzer.update_node(self._make_healthy_node(f"node-{i}"))

        report = analyzer.analyze()
        assert report.total_nodes == 5
        assert report.healthy_nodes == 5
        assert report.unhealthy_nodes == 0
        assert report.fleet_health_score >= 80

    def test_node_count_categories(self):
        analyzer = FleetAnalyzer()
        analyzer.update_node(self._make_healthy_node("h1", health_score=90))
        analyzer.update_node(self._make_healthy_node("d1", health_score=65))
        analyzer.update_node(self._make_healthy_node("u1", health_score=45))
        analyzer.update_node(self._make_healthy_node("c1", health_score=15))

        report = analyzer.analyze()
        assert report.healthy_nodes == 1
        assert report.degraded_nodes == 1
        assert report.unhealthy_nodes == 1
        assert report.critical_nodes == 1

    def test_node_rankings_worst_first(self):
        analyzer = FleetAnalyzer()
        analyzer.update_node(self._make_healthy_node("good", health_score=95))
        analyzer.update_node(self._make_unhealthy_node("bad"))
        analyzer.update_node(self._make_healthy_node("ok", health_score=75))

        report = analyzer.analyze()
        assert report.node_rankings[0]["node_name"] == "bad"
        assert report.node_rankings[-1]["node_name"] == "good"

    def test_detect_rack_cooling_issue(self):
        analyzer = FleetAnalyzer(rack_unhealthy_ratio=0.3)
        # Rack-01: 3 unhealthy out of 4 nodes (hot)
        for i in range(3):
            analyzer.update_node(self._make_unhealthy_node(
                f"hot-{i}", rack_id="rack-01",
                gpu_temperatures=[90.0, 92.0],
            ))
        analyzer.update_node(self._make_healthy_node("ok-01", rack_id="rack-01"))

        # Rack-02: all healthy (cool reference)
        for i in range(4):
            analyzer.update_node(self._make_healthy_node(
                f"cool-{i}", rack_id="rack-02",
                gpu_temperatures=[60.0, 62.0],
            ))

        report = analyzer.analyze()
        rack_issues = [i for i in report.issues if "rack" in i.issue_type]
        assert len(rack_issues) >= 1
        assert any("rack-01" in str(i.evidence) for i in rack_issues)

    def test_detect_bad_batch(self):
        analyzer = FleetAnalyzer(batch_failure_threshold=3)
        # 4 failing GPUs with same serial prefix
        for i in range(4):
            analyzer.update_node(self._make_unhealthy_node(
                f"batch-fail-{i}",
                gpu_serial_prefix="ABCD1234",
            ))
        # 2 healthy from same batch
        for i in range(2):
            analyzer.update_node(self._make_healthy_node(
                f"batch-ok-{i}",
                gpu_serial_prefix="ABCD1234",
            ))

        report = analyzer.analyze()
        batch_issues = [i for i in report.issues if i.issue_type == "bad_batch"]
        assert len(batch_issues) == 1
        assert batch_issues[0].evidence["serial_prefix"] == "ABCD1234"

    def test_no_batch_issue_below_threshold(self):
        analyzer = FleetAnalyzer(batch_failure_threshold=5)
        for i in range(3):
            analyzer.update_node(self._make_unhealthy_node(
                f"batch-{i}",
                gpu_serial_prefix="XXXX1234",
            ))

        report = analyzer.analyze()
        batch_issues = [i for i in report.issues if i.issue_type == "bad_batch"]
        assert len(batch_issues) == 0

    def test_detect_correlated_xids(self):
        analyzer = FleetAnalyzer()
        # Xid 79 appearing on many nodes
        for i in range(5):
            analyzer.update_node(NodeSnapshot(
                node_name=f"xid-node-{i}",
                health_score=40.0,
                gpu_score=35.0,
                network_score=80.0,
                xid_codes=[79],
                rack_id="rack-01",
            ))
        # A few healthy nodes
        for i in range(5):
            analyzer.update_node(self._make_healthy_node(f"healthy-{i}"))

        report = analyzer.analyze()
        xid_issues = [i for i in report.issues if i.issue_type == "correlated_xid"]
        assert len(xid_issues) >= 1
        assert xid_issues[0].evidence["xid_code"] == 79

    def test_detect_widespread_ecc(self):
        analyzer = FleetAnalyzer(ecc_fleet_threshold=0.1)
        # 3 out of 10 nodes with ECC DBE
        for i in range(3):
            analyzer.update_node(self._make_unhealthy_node(
                f"ecc-node-{i}", ecc_dbe_total=10,
            ))
        for i in range(7):
            analyzer.update_node(self._make_healthy_node(f"ok-node-{i}"))

        report = analyzer.analyze()
        ecc_issues = [i for i in report.issues if i.issue_type == "widespread_ecc"]
        assert len(ecc_issues) == 1

    def test_detect_thermal_outliers(self):
        analyzer = FleetAnalyzer(thermal_outlier_threshold=5.0)
        # Most nodes at 65°C
        for i in range(8):
            analyzer.update_node(self._make_healthy_node(
                f"normal-{i}",
                gpu_temperatures=[65.0, 66.0],
            ))
        # 2 outlier nodes at 85°C
        for i in range(2):
            analyzer.update_node(self._make_healthy_node(
                f"hot-{i}",
                gpu_temperatures=[85.0, 87.0],
            ))

        report = analyzer.analyze()
        thermal_issues = [i for i in report.issues if i.issue_type == "thermal_outlier"]
        assert len(thermal_issues) == 1
        assert "hot-0" in thermal_issues[0].affected_nodes

    def test_detect_fleet_degradation(self):
        analyzer = FleetAnalyzer()
        for i in range(5):
            analyzer.update_node(self._make_unhealthy_node(f"bad-{i}"))

        report = analyzer.analyze()
        fleet_issues = [i for i in report.issues if i.issue_type == "fleet_degradation"]
        assert len(fleet_issues) == 1
        assert fleet_issues[0].severity == "critical"

    def test_rack_summary(self):
        analyzer = FleetAnalyzer()
        for i in range(3):
            analyzer.update_node(self._make_healthy_node(f"r1-{i}", rack_id="rack-01"))
        for i in range(2):
            analyzer.update_node(self._make_unhealthy_node(f"r2-{i}", rack_id="rack-02"))

        report = analyzer.analyze()
        assert "rack-01" in report.rack_summary
        assert "rack-02" in report.rack_summary
        assert report.rack_summary["rack-01"]["node_count"] == 3
        assert report.rack_summary["rack-02"]["node_count"] == 2

    def test_remove_node(self):
        analyzer = FleetAnalyzer()
        analyzer.update_node(self._make_healthy_node("node-1"))
        analyzer.update_node(self._make_healthy_node("node-2"))
        analyzer.remove_node("node-1")
        assert analyzer.get_node_count() == 1

    def test_get_worst_nodes(self):
        analyzer = FleetAnalyzer()
        analyzer.update_node(self._make_healthy_node("good", health_score=95))
        analyzer.update_node(self._make_unhealthy_node("worst"))
        analyzer.update_node(self._make_healthy_node("mid", health_score=70))

        worst = analyzer.get_worst_nodes(limit=2)
        assert len(worst) == 2
        assert worst[0].node_name == "worst"

    def test_clear(self):
        analyzer = FleetAnalyzer()
        analyzer.update_node(self._make_healthy_node("node-1"))
        analyzer.clear()
        assert analyzer.get_node_count() == 0

    def test_fleet_report_to_dict_has_all_fields(self):
        analyzer = FleetAnalyzer()
        for i in range(3):
            analyzer.update_node(self._make_healthy_node(f"node-{i}"))

        report = analyzer.analyze()
        d = report.to_dict()
        assert "total_nodes" in d
        assert "fleet_health_score" in d
        assert "issues" in d
        assert "node_rankings" in d
        assert "rack_summary" in d

    def test_update_node_replaces(self):
        analyzer = FleetAnalyzer()
        analyzer.update_node(self._make_healthy_node("node-1", health_score=90))
        analyzer.update_node(self._make_unhealthy_node("node-1", health_score=30))
        assert analyzer.get_node_count() == 1
        worst = analyzer.get_worst_nodes(1)
        assert worst[0].health_score == 30
