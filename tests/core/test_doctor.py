"""Doctor report built from a recorded snapshot and fake sysfs links."""

from copy import deepcopy

import pytest

from kohakutt.core.doctor import format_report, pcie_links, run_doctor

SNAPSHOT = {
    "host_info": {"Hostname": "h", "Driver": "TT-KMD 2.12.0"},
    "host_sw_vers": {"tt_smi": "6.0.0", "tt_umd": "0.9.5"},
    "device_info": [
        {
            "board_info": {
                "bus_id": "0000:c1:00.0",
                "board_type": "p150a",
                "dram_status": True,
            },
            "telemetry": {
                "aiclk": " 800",
                "power": " 41.0",
                "asic_temperature": "48.8",
            },
            "smbus_telem": {"ENABLED_TENSIX_COL": "0xfff"},
            "firmwares": {"fw_bundle_version": "19.13.1.0"},
            "limits": {"asic_fmax": "1350"},
        }
    ],
}


@pytest.fixture(autouse=True)
def _no_link_override(monkeypatch):
    monkeypatch.delenv("KTT_EXPECT_PCIE", raising=False)


@pytest.fixture
def n150_snapshot():
    return {
        "device_info": [
            {
                "board_info": {
                    "bus_id": "0000:01:00.0",
                    "board_type": "n150 L",
                    "dram_status": True,
                    "dram_speed": "12G",
                    "pcie_speed": 3,
                    "pcie_width": "16",
                },
                "smbus_telem": {"DEVICE_ID": "0x401e1e52"},
                "limits": {
                    "asic_fmax": "1000",
                    "thm_limit": "75",
                    "therm_trip_l1_limit": "83",
                },
                "telemetry": {"asic_temperature": "32.8"},
            }
        ]
    }


def link(speed, width, max_speed="16.0 GT/s PCIe", max_width="8", bus="0000:c1:00.0"):
    return {
        bus: {
            "speed": speed,
            "width": width,
            "max_speed": max_speed,
            "max_width": max_width,
        }
    }


def test_healthy_card_has_no_warnings():
    report = run_doctor(SNAPSHOT, link("16.0 GT/s PCIe", "8"))
    card = report["cards"][0]
    assert card["tensix_columns"] == 12 and card["aiclk_mhz"] == 800.0
    assert report["warnings"] == []
    assert "card 0" in format_report(report)


@pytest.mark.parametrize("speed", ["2.5 GT/s PCIe", "8.0 GT/s PCIe"])
def test_downtrained_link_is_warned(speed):
    report = run_doctor(SNAPSHOT, link(speed, "8"))
    assert any("PCIe" in w for w in report["warnings"])


def test_pcie_override_takes_precedence_over_sysfs_max(monkeypatch):
    monkeypatch.setenv("KTT_EXPECT_PCIE", "16.0 GT/s PCIe x8")
    assert (
        run_doctor(SNAPSHOT, link("16.0 GT/s PCIe", "8", "32.0 GT/s PCIe", "16"))[
            "warnings"
        ]
        == []
    )
    report = run_doctor(SNAPSHOT, link("16.0 GT/s PCIe", "16", max_width="16"))
    assert "expected 16.0 GT/s PCIe x8" in report["warnings"][0]


def test_width_below_sysfs_max_is_warned():
    report = run_doctor(SNAPSHOT, link("16.0 GT/s PCIe", "4"))
    assert "expected 16.0 GT/s PCIe x8" in report["warnings"][0]


@pytest.mark.parametrize("speed", ["8.0 GT/s PCIe", "16.0 GT/s PCIe"])
def test_healthy_n150_link_and_absent_column_mask(n150_snapshot, speed, tmp_path):
    bus = "0000:01:00.0"
    upstream = tmp_path / "pci0000:00" / "0000:00:01.0"
    endpoint = upstream / bus
    endpoint.mkdir(parents=True)
    root = tmp_path / "devices"
    root.mkdir()
    (root / bus).symlink_to(endpoint, target_is_directory=True)
    (upstream / "max_link_speed").write_text(speed)
    (upstream / "max_link_width").write_text("16")
    (endpoint / "vendor").write_text("0x1e52")
    (endpoint / "current_link_speed").write_text(speed)
    (endpoint / "current_link_width").write_text("16")
    (endpoint / "max_link_speed").write_text("16.0 GT/s PCIe")
    (endpoint / "max_link_width").write_text("16")
    report = run_doctor(n150_snapshot, pcie_links(root))
    card = report["cards"][0]
    assert report["warnings"] == []
    assert card["board_type"] == "n150 L"
    assert card["asic_temp_c"] == 32.8
    assert card["tensix_columns"] is None
    assert "tensix cols" not in format_report(report)


@pytest.mark.parametrize("temperature,hot", [("75", False), ("76.2", True)])
def test_n150_temperature_uses_throttle_limit(n150_snapshot, temperature, hot):
    n150_snapshot["device_info"][0]["telemetry"]["asic_temperature"] = temperature
    speed = "8.0 GT/s PCIe"
    report = run_doctor(n150_snapshot, link(speed, "16", speed, "16", "0000:01:00.0"))
    assert report["warnings"] == ([f"card 0: ASIC at {temperature} C"] if hot else [])


def test_temperature_defaults_to_85_without_limit():
    snapshot = deepcopy(SNAPSHOT)
    snapshot["device_info"][0]["telemetry"]["asic_temperature"] = "86"
    report = run_doctor(snapshot, link("16.0 GT/s PCIe", "8"))
    assert report["warnings"] == ["card 0: ASIC at 86.0 C"]


def test_without_tt_smi_cards_come_from_sysfs(monkeypatch):
    monkeypatch.setattr("kohakutt.core.doctor.tt_smi_snapshot", lambda: None)
    monkeypatch.setattr("kohakutt.core.doctor.snapshot_commands", lambda: [])
    links = {"0000:c1:00.0": {"speed": "16.0 GT/s PCIe", "width": "8"}}
    report = run_doctor(None, links)
    assert [c["bus_id"] for c in report["cards"]] == ["0000:c1:00.0"]
    assert report["cards"][0]["pcie"] == links["0000:c1:00.0"]
    assert any("KTT_TT_SMI" in w for w in report["warnings"])
    assert any("missing" in w and "PCIe" in w for w in report["warnings"])


def test_missing_snapshot_is_reported():
    report = run_doctor({"device_info": []}, {})
    assert report["cards"] == []
