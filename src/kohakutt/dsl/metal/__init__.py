"""The metal level (`km`): a typed model of a TT-Metalium program (cores, buffers,
semaphores, dm0 / dm1 / compute kernels, argument binding times), a verifier that
runs on the model, and a C++ emitter. `km.op` runs a program as a torch op.
"""

from kohakutt.dsl.metal import sfpu
from kohakutt.dsl.metal.binding import Static, VerifyError, auto, minimum, select
from kohakutt.dsl.metal.body import CBUse, CppFn, SfpuFn
from kohakutt.dsl.metal.bridge import Call, Launcher, op
from kohakutt.dsl.metal.dump import dump, fingerprint
from kohakutt.dsl.metal.emit import cache_dir, emit, source
from kohakutt.dsl.metal.lane import Lane
from kohakutt.dsl.metal.machine import (
    L1_BUDGET,
    N150S_ETH,
    N150S_WORKER,
    P150A,
    SIZE_CLASSES,
    CoreSet,
    Machine,
)
from kohakutt.dsl.metal.model import Out, Program, Template, TensorRef, program
from kohakutt.dsl.metal.pages import PageWarning
from kohakutt.dsl.metal.passes import k_passes, matmul_passes
from kohakutt.dsl.metal.sfpu import sfpu_fn
from kohakutt.dsl.metal.verify import RULES, verify

# km.min, left out of __all__ so that a star import keeps the built-in min.
min = minimum

__all__ = [
    "RULES",
    "SIZE_CLASSES",
    "CBUse",
    "Call",
    "CppFn",
    "CoreSet",
    "Lane",
    "L1_BUDGET",
    "Launcher",
    "Machine",
    "N150S_ETH",
    "N150S_WORKER",
    "Out",
    "P150A",
    "PageWarning",
    "Program",
    "SfpuFn",
    "Static",
    "Template",
    "TensorRef",
    "VerifyError",
    "auto",
    "cache_dir",
    "dump",
    "emit",
    "fingerprint",
    "k_passes",
    "matmul_passes",
    "op",
    "program",
    "select",
    "sfpu",
    "sfpu_fn",
    "source",
    "verify",
]
