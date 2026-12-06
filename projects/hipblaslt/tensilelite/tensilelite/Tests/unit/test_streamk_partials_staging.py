# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Staging registers of the Stream-K partials store of subtile kernels (gfx950).

A workgroup that computed only part of a tile's K range writes its accumulators
to the Stream-K workspace: it copies them into staging vgprs and stores those.
The store checks the staging vgprs out of the register pool, so their indices
are absolute.  The block is emitted behind the post-loop code, where the
assembler symbol vgprValuC holds the post-loop ValuC base; an operand written as
"vgprValuC + index" is therefore only the checked-out register while vgprValuC
is 0.  With the base added, the staging window sits that many registers higher:

  * on a D accumulator tile that did not fit the accumulator registers and was
    placed in the vgprs (more than 64 MFMA tiles per wave), which is still
    live: wrong results;
  * past v255 when the staging registers reach the top of the vgprs, which
    does not assemble.

These tests generate such kernels and read the registers of the emitted block.
"""

import copy
import re
import shutil

import pytest

from tensilelite.Common.GlobalParameters import defaultSolution

pytestmark = pytest.mark.unit

_PRISTINE_DEFAULT_SOLUTION = copy.deepcopy(dict(defaultSolution))

# MatrixInstruction: MIWaveTile at [5], [6]; MIWaveGroup at [7], [8]
_SPILLS_D = [16, 16, 128, 1, 1, 8, 10, 2, 2]     # MT256x320: 80 tiles per wave, 16 D tiles in the vgprs
_TOP_OF_POOL = [16, 16, 128, 1, 1, 6, 10, 2, 2]  # MT192x320: 60 tiles per wave, staging up to v255
_SMALL = [16, 16, 128, 1, 1, 4, 4, 2, 2]         # MT128x128


@pytest.fixture(scope="module")
def _gp_gfx950(gfx950_iim):
    from tensilelite.Common.GlobalParameters import globalParameters, assignGlobalParameters
    from tensilelite.Common.ValidParameters import validParameters

    saved_gp = copy.deepcopy(dict(globalParameters))
    saved_vp = copy.deepcopy(dict(validParameters))
    saved_ds = copy.deepcopy(dict(defaultSolution))
    defaultSolution.clear()
    defaultSolution.update(copy.deepcopy(_PRISTINE_DEFAULT_SOLUTION))
    assignGlobalParameters({}, gfx950_iim)
    yield
    globalParameters.clear()
    globalParameters.update(saved_gp)
    validParameters.clear()
    validParameters.update(saved_vp)
    defaultSolution.clear()
    defaultSolution.update(saved_ds)


def _generate(gfx950_iim, assembler, mi, dest, streamK=3, **problemType):
    """(writer, assembly text) of one gfx950 MXFP8 subtile Stream-K kernel (streamK 3: static grid, 5: hybrid)."""
    import rocisa
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.SolutionStructs.Solution import Solution
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import matrixInstructionToMIParameters
    from tensilelite.Toolchain.Validators import validateToolchain
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions, processKernelSource

    cxx = validateToolchain("amdclang++")
    if not cxx or not shutil.which(cxx):
        pytest.skip("gfx950 assembly toolchain (amdclang++) unavailable")
    isa = gfxToIsa("gfx950")
    problem_type = {
        "OperationType": "GEMM", "DataType": "F8", "DestDataType": dest,
        "ComputeDataType": "s", "HighPrecisionAccumulate": True,
        "TransposeA": True, "TransposeB": False, "UseBeta": True,
        "Batched": True, "StridedBatched": True, "MXBlockA": 32, "MXBlockB": 32,
    }
    problem_type.update(problemType)
    params = {
        "ProblemType": problem_type, "ISA": isa, "MatrixInstruction": mi,
        "WorkGroup": [16, 16, 1], "WavefrontSize": 64, "DepthU": 128,
        "KernelLanguage": "Assembly", "PrefetchGlobalRead": 2, "PrefetchLocalRead": 0,
        "ScheduleIterAlg": 3, "StaggerU": 0, "GlobalSplitU": 1, "InnerUnroll": 1,
        "LdsPadA": -1, "LdsPadB": -1, "LdsBlockSizePerPadA": -1, "LdsBlockSizePerPadB": -1,
        "1LDSBuffer": 0, "VectorWidthA": -1, "VectorWidthB": -1, "StoreVectorWidth": -1,
        "GlobalReadVectorWidthA": -1, "GlobalReadVectorWidthB": -1, "LocalReadVectorWidth": -1,
        "SourceSwap": False, "ExpandPointerSwap": False,
        "GlobalSplitUAlgorithm": "MultipleBuffer", "DirectToLds": 1, "StreamK": streamK,
        "PrefetchAcrossPersistent": 0, "UseSubtileImpl": True, "StoreRemapVectorWidth": 0,
        "DirectToVgprA": False, "DirectToVgprB": False,
        "DirectToVgprSparseMetadata": False, "WorkGroupMapping": 4,
    }
    params.update(matrixInstructionToMIParameters(mi, isa, 64, problem_type, params["WorkGroup"], gfx950_iim))
    sol = Solution(params, False, True, False, assembler, gfx950_iim)
    assert sol["Valid"]
    kernel = next(iter(generateKernelObjectsFromSolutions([sol])))
    ri = rocisa.rocIsa.getInstance()
    ri.init(tuple(kernel["ISA"]), shutil.which(cxx))
    ri.setKernel(tuple(kernel["ISA"]), kernel["WavefrontSize"])
    kernel["BaseName"] = "streamk_partials_probe"
    writer = KernelWriterAssembly(assembler, DebugConfig())
    res = processKernelSource(writer, ri.getData(), ri.getOutputOptions(), False, kernel)
    assert res.err == 0, "kernel generation failed (err=%s)" % res.err
    return writer, (res.src.decode(errors="replace") if isinstance(res.src, (bytes, bytearray)) else res.src)


_SET_VALUC = re.compile(r"^\.set vgprValuC, (\d+)")
_STAGE = re.compile(r"^v_(?:accvgpr_read|mov)_b32 v\[vgprValuC\+(\d+)\], (?:acc|v)\d+\b")
_WS_STORE = re.compile(r"^buffer_store_dword(x[24])? v(?:\[(\d+):(\d+)\]|(\d+)), v\d+, s\[sgprSrdWS:")


def _partials_block(src):
    """(staging vgprs written, vgprs stored to the workspace, vgprValuC values set from the block on) of the partials block.

    The block starts at its label (deferred behind the post-loop code for the
    static grid, in place for the dynamic and hybrid strategies) and ends
    where vgprValuC is set again behind its stores.
    """
    valuc, inside, staged, stored, sets = 0, False, [], [], []
    lines = src.splitlines()
    # (a deferred block leaves a stub with the plain label where it would have been)
    label = next(l for l in ("label_GW_Partials_E0_Deferred:", "label_GW_Partials_E0:") if l in lines)
    for line in lines:
        m = _SET_VALUC.match(line)
        if m:
            valuc = int(m.group(1))
            if inside:
                sets.append(valuc)
                if stored:
                    break
            continue
        if line == label:
            inside = True
            continue
        if not inside:
            continue
        m = _STAGE.match(line)
        if m:
            staged.append(valuc + int(m.group(1)))
            continue
        m = _WS_STORE.match(line)
        if m:
            lo, hi = (int(m.group(2)), int(m.group(3))) if m.group(2) else (int(m.group(4)),) * 2
            stored.extend(range(lo, hi + 1))
    return staged, stored, sets


# the activation functions of the shipped problem types hold vgprs below the post-loop ValuC base
_ACTIVATION = {"Activation": True, "ActivationType": "hipblaslt_all"}


@pytest.mark.parametrize("mi, dest, streamK, problemType, spilledTiles", [
    (_SPILLS_D, "s", 3, {}, 16), (_TOP_OF_POOL, "s", 3, _ACTIVATION, 0), (_SMALL, "s", 3, {}, 0), (_SMALL, "b", 3, _ACTIVATION, 0),
    (_SMALL, "s", 5, _ACTIVATION, 0), (_SMALL, "b", 5, _ACTIVATION, 0)])
def test_partials_are_staged_in_the_registers_the_store_checked_out(_gp_gfx950, gfx950_iim, assembler, mi, dest, streamK, problemType, spilledTiles):
    writer, src = _generate(gfx950_iim, assembler, mi, dest, streamK=streamK, **problemType)
    spilled = set()
    for lo, hi in writer.states.subtileSpilledDRanges:
        spilled.update(range(lo, hi))
    assert len(writer.states.subtileSpilledDRanges) == spilledTiles
    staged, stored, sets = _partials_block(src)
    assert sets[:1] == [0], "the block names its staging registers from ValuC base 0"
    tiles = mi[5] * mi[6]
    # (the batches of a large tile reuse the staging registers)
    assert len(staged) == 4 * tiles, "one staging register per accumulator register of the wave"
    # the staging window is inside the vgprs and off every live D accumulator
    assert max(staged) <= 255, "staging register v%d does not exist" % max(staged)
    assert not spilled.intersection(staged), \
        "staged over D accumulators in the vgprs: %s" % sorted(spilled.intersection(staged))
    # the workspace store reads what was staged (float32 stores every register;
    # the 16-bit destinations convert in place first and store the packed registers)
    assert set(stored) <= set(staged)
    if dest == "s":
        assert sorted(stored) == sorted(staged)
    else:
        assert stored


@pytest.mark.parametrize("streamK", [3, 5])
def test_partials_block_restores_the_valuc_base(_gp_gfx950, gfx950_iim, assembler, streamK):
    """The block names registers from base 0 and gives vgprValuC back to the code emitted behind it."""
    writer, src = _generate(gfx950_iim, assembler, _SMALL, "s", streamK=streamK, **_ACTIVATION)
    lines = src.splitlines()
    begin = max(i for i, l in enumerate(lines) if l in ("label_GW_Partials_E0_Deferred:", "label_GW_Partials_E0:"))
    post = next(int(_SET_VALUC.match(l).group(1)) for l in lines[:begin][::-1] if _SET_VALUC.match(l))
    assert post > 0, "the post-loop ValuC base of this kernel is not 0, so the pin matters"
    assert _partials_block(src)[2] == [0, post]
