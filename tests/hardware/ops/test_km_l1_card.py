"""Metal-level programs on a crowded L1 (tests/km_l1.py in a process whose activations
live in L1): a repeat launch and a torch-op replay are refused by the launch-time check
and a new launch by the first-launch check, a trace replay by the trace's L1 guard;
each runs again once the L1 tensors are freed."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

SCRIPT = Path(__file__).resolve().parents[2] / "km_l1.py"
REFUSED = re.compile(
    r"RuntimeError: .*user program l1_chain: this launch's circular buffers and "
    r"scratch take (\d+) bytes of L1 per core, (\d+) are free below the lowest live "
    r"L1 buffer; nothing was launched$"
)


def _outcomes(mode):
    """{label: outcome} of the script's run in `mode`."""
    env = {**os.environ, "KTT_L1_BUDGET": "0.7"}
    run = subprocess.run(
        [sys.executable, str(SCRIPT), mode],
        capture_output=True,
        text=True,
        timeout=100,
        env=env,
    )
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
    lines = [line.split(": ", 1) for line in run.stdout.splitlines()]
    return {line[0]: line[1] for line in lines if len(line) == 2}


@pytest.mark.hw
def test_launches_on_a_crowded_l1_are_refused_and_run_once_it_is_freed():
    out = _outcomes("eager")
    assert out["first launch"] == "ran, equal True"
    assert out["first op"] == "ran, equal True"
    for label in ("repeat launch", "op replay"):
        refused = REFUSED.search(out[label])
        assert refused, out[label]
        need, free = map(int, refused.groups())
        assert free < need
    assert re.fullmatch(
        r"ValueError: kohakutt.dsl.metal: l1_chain: this launch's circular buffers "
        r"and scratch take \d+ bytes of L1 per core, \d+ are free",
        out["new launch"],
    )
    assert out["after repeat launch"] == "ran, equal True"
    assert out["after op replay"] == "ran, equal True"


@pytest.mark.hw
def test_a_traced_program_is_not_replayed_over_a_live_l1_tensor():
    out = _outcomes("trace")
    assert out["captured"] == "ran, equal True"
    assert "lies inside the circular-buffer region of trace" in out["replay"]
    assert out["after replay"] == "ran, equal True"


@pytest.mark.hw
def test_gemm_bias_is_counted_at_the_plan_budget(native, monkeypatch, capfd):
    # Match the native plan's 32 KiB budget class. With one K block the buffers
    # are double-buffered A, W, output subblocks, and optionally bias.
    budget = torch.ops.ktt.cb_budget() // 32768 * 32768
    kb = 16
    for bm in range(1, 17):
        bn = (budget // 4096 - 1) // kb - bm
        if bn > 0 and 4096 * (kb * (bm + bn) + 1 + bn) > budget:
            break
    else:
        pytest.fail(f"no GEMM bias boundary for a {budget}-byte budget")

    gen = torch.Generator().manual_seed(7)
    a = torch.randn(256, kb * 32, generator=gen).bfloat16()
    w = (torch.randn(bn * 32, kb * 32, generator=gen) / 32).bfloat16()
    bias = torch.randn(bn * 32, generator=gen).bfloat16()
    at, wt, bt = (t.to("tt") for t in (a, w, bias))
    monkeypatch.setenv("KTT_GEMM_PLAN", f"1,{bm},{bn},1,1,{kb},1,1")
    monkeypatch.setenv("KTT_GEMM_TRACE", "1")
    F.linear(at, wt)
    native.synchronize()
    assert "ktt_gemm forced: 1d grid" in capfd.readouterr().err
    got = F.linear(at, wt, bt).cpu()
    assert "ktt_gemm forced: none" in capfd.readouterr().err
    torch.testing.assert_close(got, F.linear(a, w, bias), atol=0.04, rtol=0.02)


@pytest.mark.hw
def test_group_norm_stats_cross_the_live_l1_budget(native):
    # The plane-form stats kernel needs 32 KiB plus 16 bytes per (image, group).
    # Two spatial values per image and multiple images keep the row form out.
    groups = 128
    budget = torch.ops.ktt.cb_budget()
    last_batch = (budget - 32768) // (groups * 16)
    assert last_batch >= 2
    for batch in (last_batch, last_batch + 1):
        base = torch.arange(groups).remainder(7).view(1, groups, 1, 1)
        x = (base + torch.tensor([0.0, 2.0])).expand(batch, -1, -1, -1).bfloat16()
        args = (None, None, batch, groups, 2, groups, 1e-5)
        xt = x.contiguous().to("tt")
        before = native.counters()["ops"]
        expansions_before = torch.ops.ktt._debug_layout_expansions()
        got = torch.ops.aten.native_group_norm(xt, *args)
        native.synchronize()
        ops = native.counters()["ops"] - before
        # Expanding a Flat input into tiles also increments the op counter.
        ops -= torch.ops.ktt._debug_layout_expansions() - expansions_before
        if batch == last_batch:
            assert ops == 3  # moments, stats, affine
        else:
            assert ops > 3  # composing GroupNorm after the stats kernel declines
        for actual, expected in zip(got, torch.ops.aten.native_group_norm(x, *args)):
            torch.testing.assert_close(actual.cpu(), expected, atol=0.02, rtol=0.02)
