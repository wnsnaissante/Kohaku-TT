"""Performance: roofline (matmul / vector / DRAM utilization), comparisons."""

from kohakutt.device.info import device_profile


def device_defaults(device):
    """Nominal rates and core count for benchmark output and peak calculations."""
    try:
        profile = device_profile(device)
    except (AttributeError, RuntimeError, ValueError):
        return {"arch": "p150a", "cores": 110, "clock_ghz": 1.35, "dram_gbps": 512.0}
    return {
        "arch": profile.arch,
        "cores": profile.grid_x * profile.grid_y,
        "clock_ghz": profile.clock_hz / 1e9 or 1.35,
        "dram_gbps": profile.dram_bw_bps / 1e9 or 512.0,
    }
