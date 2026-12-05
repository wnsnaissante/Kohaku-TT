"""`ktt doctor`: a read-only report of the host and every Tenstorrent card, from a
tt-smi telemetry snapshot (tt-smi, or the `tt` CLI) and PCIe link state in sysfs.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

TT_VENDOR = "0x1e52"


def find_tt_smi():
    """Path of the tt-smi executable: $KTT_TT_SMI, this environment's, then PATH."""
    beside = Path(sys.executable).parent / "tt-smi"
    for candidate in (
        os.environ.get("KTT_TT_SMI"),
        str(beside),
        shutil.which("tt-smi"),
    ):
        if candidate and Path(candidate).exists():
            return candidate
    return None


def snapshot_commands():
    """The commands that print a tt-smi snapshot, in the order tried: tt-smi itself,
    then the `tt` CLI's raw device status (the same JSON)."""
    commands = []
    tt_smi = find_tt_smi()
    if tt_smi:
        commands.append([tt_smi, "-s", "--snapshot_no_tty", "--offline"])
    tt = shutil.which("tt")
    if tt:
        commands.append([tt, "device", "status", "--raw"])
    return commands


def tt_smi_snapshot(timeout=60):
    """The parsed telemetry snapshot of the first snapshot_commands() entry that
    succeeds, or None when none is installed or all fail."""
    for command in snapshot_commands():
        try:
            proc = subprocess.run(
                command, capture_output=True, text=True, timeout=timeout, cwd="/tmp"
            )
            start = proc.stdout.find("{")
            if proc.returncode == 0 and start >= 0:
                return json.loads(proc.stdout[start:])
        except (OSError, subprocess.SubprocessError, ValueError):
            continue
    return None


def pcie_links(root="/sys/bus/pci/devices"):
    """{bus_id: link dict} for every Tenstorrent PCIe function, from sysfs."""
    links = {}
    for dev in sorted(Path(root).iterdir()):
        if _read(dev / "vendor") != TT_VENDOR:
            continue
        link = {
            "speed": _read(dev / "current_link_speed"),
            "width": _read(dev / "current_link_width"),
            "max_speed": _read(dev / "max_link_speed"),
            "max_width": _read(dev / "max_link_width"),
        }
        upstream = dev.resolve().parent
        for attr in ("speed", "width"):
            maximum = _read(upstream / f"max_link_{attr}")
            if maximum is not None:
                link[f"upstream_max_{attr}"] = maximum
        links[dev.name] = link
    return links


def run_doctor(snapshot=None, links=None):
    """The report: host, software and one entry per card, each with warnings."""
    snapshot = tt_smi_snapshot() if snapshot is None else snapshot
    links = pcie_links() if links is None else links
    report = {"host": {}, "software": {}, "cards": [], "warnings": []}
    if snapshot is None:
        # No telemetry: the cards sysfs lists, with their PCIe link only.
        report["warnings"].append(
            "no telemetry (firmware, clocks, power, temperature): "
            + (
                "the tt-smi / tt snapshot failed"
                if snapshot_commands()
                else "neither tt-smi nor tt found; pip install tt-smi, or set "
                "KTT_TT_SMI to its path"
            )
        )
        snapshot = {"device_info": [{"board_info": {"bus_id": bus}} for bus in links]}
    report["host"] = snapshot.get("host_info", {})
    report["software"] = snapshot.get("host_sw_vers", {})

    for index, dev in enumerate(snapshot.get("device_info", [])):
        card = _card(index, dev, links)
        report["cards"].append(card)
        report["warnings"] += [f"card {index}: {w}" for w in card["warnings"]]
    return report


def _card(index, dev, links):
    """One card's identity, firmware, link, clocks, power and temperature."""
    board = dev.get("board_info", {})
    telem = dev.get("telemetry", {})
    smbus = dev.get("smbus_telem", {})
    fw = dev.get("firmwares", {})
    limits = dev.get("limits", {})
    bus = board.get("bus_id")
    link = links.get(bus, {})
    tensix_columns = None
    if "ENABLED_TENSIX_COL" in smbus:
        tensix_columns = int(smbus["ENABLED_TENSIX_COL"] or "0", 16).bit_count()
    temp_limit = _num(limits.get("thm_limit"))

    card = {
        "index": index,
        "bus_id": bus,
        "board_type": board.get("board_type"),
        "board_id": board.get("board_id"),
        "firmware": {
            "bundle": fw.get("fw_bundle_version"),
            "cm": fw.get("cm_fw"),
            "eth": fw.get("eth_fw"),
            "dm_app": fw.get("dm_app_fw"),
            "gddr": fw.get("gddr_fw"),
        },
        "pcie": link,
        "aiclk_mhz": _num(telem.get("aiclk")),
        "aiclk_max_mhz": _num(limits.get("asic_fmax")),
        "power_w": _num(telem.get("power")),
        "current_a": _num(telem.get("current")),
        "vcore_v": _num(telem.get("voltage")),
        "asic_temp_c": _num(telem.get("asic_temperature")),
        "fan_rpm": _num(telem.get("fan_speed")),
        "tdp_limit_w": _num(limits.get("tdp_limit")),
        "tensix_columns": tensix_columns,
        "dram_ok": board.get("dram_status"),
        "dram_speed": board.get("dram_speed"),
        "warnings": [],
    }

    # Warnings: link below the expected training, DRAM down, hot ASIC.
    link_warning = _pcie_warning(link)
    if link_warning:
        card["warnings"].append(link_warning)
    if board.get("dram_status") is False:
        card["warnings"].append("DRAM training failed")
    if card["asic_temp_c"] is not None and card["asic_temp_c"] > (
        85.0 if temp_limit is None else temp_limit
    ):
        card["warnings"].append(f"ASIC at {card['asic_temp_c']} C")
    return card


def format_report(report):
    """The report as aligned text lines."""
    host, sw = report["host"], report["software"]
    lines = [
        (
            f"host {host.get('Hostname')}  {host.get('Driver')}  "
            f"tt-smi {sw.get('tt_smi')}  umd {sw.get('tt_umd')}"
            if host or sw
            else "host: no tt-smi telemetry (cards from sysfs)"
        )
    ]
    for c in report["cards"]:
        link = c["pcie"]
        columns = c["tensix_columns"]
        lines.append(
            f"card {c['index']}  {c['board_type']} {c['bus_id']}"
            f"  fw {c['firmware']['bundle']}"
            f"  pcie {link.get('speed')} x{link.get('width')}"
            f"  aiclk {c['aiclk_mhz']}/{c['aiclk_max_mhz']} MHz  {c['power_w']} W"
            f"  {c['asic_temp_c']} C"
            + (f"  tensix cols {columns}" if columns is not None else "")
        )
    lines += [f"warning: {w}" for w in report["warnings"]] or ["no warnings"]
    return "\n".join(lines)


def _pcie_warning(link):
    if not link:
        return "no sysfs PCIe link found for this bus id"
    speed, width = link.get("speed"), link.get("width")
    current = f"{speed} x{width}"
    expected = os.environ.get("KTT_EXPECT_PCIE")
    if expected is not None:
        degraded = current != expected
    else:
        max_speed, max_speed_value = _link_max(link, "speed", _pcie_speed)
        max_width, max_width_value = _link_max(link, "width", _num)
        speed_value, width_value = _pcie_speed(speed), _num(width)
        if None in (speed_value, width_value, max_speed_value, max_width_value):
            return "missing current or maximum sysfs PCIe link speed or width"
        degraded = speed_value < max_speed_value or width_value < max_width_value
        expected = f"{max_speed} x{max_width}"
    if degraded:
        return f"PCIe {current} (expected {expected}); retrain manually after a reset"
    return None


def _link_max(link, attr, parse):
    """Use the smaller capability when both ends of the link are known."""
    endpoint, upstream = link.get(f"max_{attr}"), link.get(f"upstream_max_{attr}")
    limit, upstream_limit = parse(endpoint), parse(upstream)
    if limit is not None and upstream_limit is not None and upstream_limit < limit:
        return upstream, upstream_limit
    return endpoint, limit


def _pcie_speed(value):
    return _num((value or "").partition(" ")[0])


def _num(value):
    """A telemetry string as a float, or None."""
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def _read(path):
    """A sysfs attribute as stripped text, or None."""
    try:
        return path.read_text().strip()
    except OSError:
        return None
