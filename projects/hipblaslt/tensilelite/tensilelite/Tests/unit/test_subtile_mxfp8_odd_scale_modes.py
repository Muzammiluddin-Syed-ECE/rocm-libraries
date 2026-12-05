# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Scale modes for odd MIWaveTile on the mxfp8 subtile path (gfx950).

An odd per-wave MMA-tile count lets a wave or workgroup start in the second
half of a 32-row scale swizzle group (start parity p).  The generator-internal
mode (TENSILE_ODD_SCALE_MODE, default "pertile") selects how that is resolved;
see SubtileScaleEmit.oddScaleScheme.  The scheme of a dimension is a fixed
function of the kernel and the switches, decided once per kernel; a kernel the
decided scheme cannot serve is an error (OddScaleSchemeError), never another
scheme.

  pertile  one byte-rotated ds_read_b32 per tile (test_subtile_mxfp8_odd_wavetile.py)
  perm     one aligned ds_read_b32 per tile pair, then one in-place v_perm_b32
           per register; tile t then uses register t//2, byte t%2 + 2*phase

These tests pin:
  * a pure-Python model of the permute: for every odd tile count and both
    parities each tile ends up at the byte the even operand rule selects;
  * the selector constants and the scheme rule (default, per dimension,
    one-tile dimensions, the "modtile" rule);
  * the emitted structure: aligned group reads through one address register,
    exactly one fix-up per read emission, none in loop copies that do not
    read, the MFMA operand rule, the two parity sources (per-wave vgpr,
    workgroup sgpr), the single-period placement at the first consumer, and
    the even cut of a partitioned odd dimension;
  * the errors: a schedule, a register budget or a global-read path that
    cannot serve the decided scheme.
"""

import importlib.util
import os
import re
import types

import pytest

from tensilelite.Components.Subtile import SubtileScaleEmit as SSE

_spec = importlib.util.spec_from_file_location(
    "_odd_wavetile_tests", os.path.join(os.path.dirname(__file__), "test_subtile_mxfp8_odd_wavetile.py"))
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)
# fixtures and helpers of the per-tile tests (same solution template)
gfx950_iim = _base.gfx950_iim
assembler = _base.assembler
_gp_gfx950 = _base._gp_gfx950
_emit = _base._emit
_scale_reads = _base._scale_reads

pytestmark = pytest.mark.unit

# Both switches are unset at the start of every unit test (conftest._no_odd_scale_mode_switches).

_ODD_M5_2W = [16, 16, 128, 1, 1, 5, 4, 2, 2]   # MT160x128: 5 A tiles per wave, two waves in M
_ODD_M5_1W = [16, 16, 128, 1, 1, 5, 4, 1, 2]   # MT80x128: one wave in M (workgroup parity)
_BOTH_ODD_2W = [16, 16, 128, 1, 1, 5, 5, 2, 2]  # MT160x160
_SKINNY_M = [16, 16, 128, 1, 1, 1, 4, 1, 4]    # MT16x256: one tile in M
_ODD_M9_2W = [16, 16, 128, 1, 1, 9, 8, 2, 2]   # MT288x256: partitioned at 4+5, D accumulators spill


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def _perm_b32(src0, src1, sel):
    """v_perm_b32: selector byte 0..3 picks a byte of src1, 4..7 of src0."""
    data = src1.to_bytes(4, "little") + src0.to_bytes(4, "little")
    return int.from_bytes(bytes(data[b & 7] for b in sel.to_bytes(4, "little")), "little")


def _group_dword(scale, group):
    """LDS dword of one swizzle group: [tile0 K0, tile1 K0, tile0 K1, tile1 K1]."""
    return int.from_bytes(bytes([scale(2 * group, 0), scale(2 * group + 1, 0),
                                 scale(2 * group, 1), scale(2 * group + 1, 1)]), "little")


def _scale(tile, phase):
    """A distinct byte per (macrotile tile, K phase)."""
    return (17 * tile + 101 * phase + 3) & 0xFF


@pytest.mark.parametrize("parity", [0, 1])
def test_selector_constants(parity):
    assert SSE.SCALE_PERM_SEL_IDENTITY == 0x03020100
    assert SSE.SCALE_PERM_SEL_DELTA == 0x03010301
    assert SSE.scalePermSelector(parity) == (0x03020100, 0x06030401)[parity]
    # identity for a start on a group boundary
    assert _perm_b32(0xAABBCCDD, 0x11223344, SSE.scalePermSelector(0)) == 0x11223344


@pytest.mark.parametrize("numTiles", [1, 3, 5, 7, 9, 11, 13, 15])
@pytest.mark.parametrize("firstTile", [0, 1, 6, 7, 9, 18])
def test_perm_model_gives_the_even_operand_rule(numTiles, firstTile):
    """Aligned group reads + ascending in-place permute put tile t at register t//2, byte t%2 + 2*phase."""
    parity, firstGroup = firstTile & 1, firstTile >> 1
    sel = SSE.scalePermSelector(parity)
    numRegs = (numTiles + 1) // 2
    regs = [_group_dword(_scale, firstGroup + i) for i in range(numRegs)]
    for i in range(numRegs):
        nxt = regs[i + 1] if i + 1 < numRegs else regs[i]
        regs[i] = _perm_b32(nxt, regs[i], sel)
    for t in range(numTiles):
        for phase in (0, 1):
            got = regs[t // 2].to_bytes(4, "little")[t % 2 + 2 * phase]
            assert got == _scale(firstTile + t, phase), (numTiles, firstTile, t, phase)


def test_perm_applied_twice_corrupts_a_mid_group_start():
    """Why the fix-up must run exactly once per read."""
    sel = SSE.scalePermSelector(1)
    regs = [_group_dword(_scale, g) for g in range(2)]
    once = [_perm_b32(regs[1], regs[0], sel), _perm_b32(regs[1], regs[1], sel)]
    twice = [_perm_b32(once[1], once[0], sel), _perm_b32(once[1], once[1], sel)]
    assert once[0].to_bytes(4, "little")[0] == _scale(1, 0)
    assert twice[0] != once[0]
    # ... and is harmless (identity) for a start on a group boundary
    sel0 = SSE.scalePermSelector(0)
    assert _perm_b32(regs[1], _perm_b32(regs[1], regs[0], sel0), sel0) == regs[0]


# ---------------------------------------------------------------------------
# Mode selection
# ---------------------------------------------------------------------------
def _kernel(waveTile, pt=None):
    return {"MIWaveTile": list(waveTile), "UseSubtileImpl": True,
            "ProblemType": pt or {"TransposeA": True, "TransposeB": False},
            # what the "modtile" rule reads of a kernel (as an mxfp8 TN kernel has them)
            "_ABTilePairA": "AB_B8", "_ABTilePairB": "AB_B8", "PackedC1IndicesX": [1], "CompactLoopStore": False}


def _writer(kernel):
    """What the readers of the decision need of a kernel writer: its per-kernel state."""
    return types.SimpleNamespace(states=types.SimpleNamespace(kernel=kernel, oddScaleScheme=SSE.oddScaleSchemes(kernel)))


def test_default_mode_is_pertile(monkeypatch):
    monkeypatch.delenv(SSE.ODD_SCALE_MODE_ENV, raising=False)
    assert SSE.oddScaleScheme(_kernel((5, 5)), 0) == "pertile"
    assert SSE.oddScaleScheme(_kernel((5, 5)), 1) == "pertile"


def test_mode_is_per_dimension_and_only_for_three_or_more_odd_tiles(monkeypatch):
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "perm")
    assert SSE.oddScaleScheme(_kernel((5, 4)), 0) == "perm"
    assert SSE.oddScaleScheme(_kernel((5, 4)), 1) == "pertile"   # even: no parity
    assert SSE.oddScaleScheme(_kernel((1, 3)), 0) == "pertile"   # one tile keeps its single read
    assert SSE.oddScaleScheme(_kernel((1, 3)), 1) == "perm"
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "pertile,perm")
    assert SSE.oddScaleScheme(_kernel((5, 5)), 0) == "pertile"
    assert SSE.oddScaleScheme(_kernel((5, 5)), 1) == "perm"


def test_unknown_mode_is_an_error(monkeypatch):
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "permute")
    with pytest.raises(ValueError):
        SSE.oddScaleScheme(_kernel((5, 5)), 0)


def test_one_tile_dimensions_are_switched_separately(monkeypatch):
    monkeypatch.delenv(SSE.ODD_SCALE_MODE_ENV, raising=False)
    monkeypatch.setenv(SSE.ODD_SCALE_ONE_TILE_MODE_ENV, "perm")
    assert SSE.oddScaleScheme(_kernel((1, 5)), 0) == "perm"
    assert SSE.oddScaleScheme(_kernel((1, 5)), 1) == "pertile"   # governed by the other variable
    assert SSE.oddScaleScheme(_kernel((1, 4)), 1) == "pertile"
    monkeypatch.setenv(SSE.ODD_SCALE_ONE_TILE_MODE_ENV, "pertile,perm")
    assert SSE.oddScaleScheme(_kernel((1, 1)), 0) == "pertile"
    assert SSE.oddScaleScheme(_kernel((1, 1)), 1) == "perm"
    monkeypatch.setenv(SSE.ODD_SCALE_ONE_TILE_MODE_ENV, "remap")
    with pytest.raises(ValueError):
        SSE.oddScaleScheme(_kernel((1, 1)), 0)


@pytest.mark.parametrize("env, value, kernelTiles, dim", [
    (SSE.ODD_SCALE_MODE_ENV, "bodies", (5, 4), 0),
    (SSE.ODD_SCALE_MODE_ENV, "bodies,perm", (5, 5), 0),
    (SSE.ODD_SCALE_MODE_ENV, "perm,bodies", (5, 5), 1),
    (SSE.ODD_SCALE_MODE_ENV, "modtile,bodies", (5, 5), 1),
    (SSE.ODD_SCALE_MODE_ENV, "bodies", (1, 4), 0),            # a one-tile dimension looks at the main switch too
    (SSE.ODD_SCALE_ONE_TILE_MODE_ENV, "bodies", (1, 1), 1),
    (SSE.ODD_SCALE_ONE_TILE_MODE_ENV, "perm,bodies", (1, 1), 1),
])
def test_removed_bodies_mode_is_rejected(monkeypatch, env, value, kernelTiles, dim):
    """The dropped scheme with one loop copy per start parity is an unknown mode: an error, never another mode."""
    monkeypatch.delenv(SSE.ODD_SCALE_MODE_ENV, raising=False)
    monkeypatch.delenv(SSE.ODD_SCALE_ONE_TILE_MODE_ENV, raising=False)
    monkeypatch.setenv(env, value)
    assert "bodies" not in SSE.ODD_SCALE_MODES + SSE.ODD_SCALE_ONE_TILE_MODES + SSE.GROUP_READ_SCALE_MODES
    with pytest.raises(ValueError, match="%s=.*bodies.*: expected one of" % env):
        SSE.oddScaleScheme(_kernel(kernelTiles), dim)


def test_removed_bodies_mode_fails_kernel_generation(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "bodies")
    with pytest.raises(ValueError, match="expected one of pertile, perm, modtile$"):
        _emit(gfx950_iim, assembler, _ODD_M5_2W)


@pytest.mark.parametrize("value", ["remap", "remap,perm", "modtile,remap"])
def test_removed_remap_value_is_rejected(monkeypatch, value):
    """The value that named a scheme never built is an unknown mode."""
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, value)
    assert "remap" not in SSE.ODD_SCALE_MODES
    with pytest.raises(ValueError, match="expected one of pertile, perm, modtile$"):
        SSE.oddScaleScheme(_kernel((5, 5)), 0 if value.startswith("remap") else 1)


# ---------------------------------------------------------------------------
# Emitted structure
# ---------------------------------------------------------------------------
_FIX = re.compile(r"v_perm_b32 (v\d+), (v\d+), (v\d+), (v\d+)\s*// scale(MXS[AB])\[group(\d+)\]: start-parity byte fix-up")
_MFMA = re.compile(r"v_mfma_scale\S* \S+ \S+ \S+ \S+ (v\d+), (v\d+) op_sel:\[(\d),(\d)\] op_sel_hi:\[(\d),(\d)\].*// MFMA C\[(\d+),(\d+)\]")
_READ = re.compile(r"ds_read_b32 (v\d+), (v\d+) offset:(\d+)\s*// scale(MXS[AB])\[(tile|group)(\d+),")


def _regions(src):
    """{label: text} of the loop bodies, by their start/end comments."""
    out = {}
    for m in re.finditer(r"/\* (\w+) start \*/\n(.*?)/\* \1 end \*/", src, re.S):
        out[m.group(1)] = m.group(2)
    return out


def _mfma_block(lines, at):
    """(line of the "partition=.. subIterK=.." marker, lines of the MFMAs) of the scheduler's MFMA block around line `at`."""
    marks = [i for i, l in enumerate(lines) if re.match(r"/\* partition=\d+ subIterK=\d+ \*/", l)]
    start = max(i for i in marks if i <= at)
    end = min([i for i in marks if i > at] or [len(lines)])
    return start, [i for i in range(start, end) if lines[i].startswith("v_mfma")]


def _fixups(text, tc):
    return [(int(m.group(6)), m.group(1), m.group(2), m.group(3), m.group(4))
            for m in _FIX.finditer(text) if m.group(5) == tc]


def _check_region(text, tc, numTiles):
    """A region that reads tc's scales fixes each register once, after the reads; one that does not, never."""
    reads = [(int(m.group(6)), m.group(1), m.group(2), int(m.group(3)))
             for m in _READ.finditer(text) if m.group(4) == tc]
    fixes = _fixups(text, tc)
    numRegs = (numTiles + 1) // 2
    if not reads:
        return 0, fixes
    assert all(m.group(5) == "group" for m in _READ.finditer(text) if m.group(4) == tc)
    assert len(reads) % numRegs == 0
    assert len({r[2] for r in reads}) == 1, "one address register"
    assert len(fixes) == len(reads), "one fix-up per scale register read"
    for i in range(0, len(reads), numRegs):
        regs = [r[1] for r in reads[i:i + numRegs]]
        assert [r[0] for r in reads[i:i + numRegs]] == list(range(numRegs))
        chunk = fixes[i:i + numRegs]
        assert [f[0] for f in chunk] == list(range(numRegs)), "ascending pair order"
        for j, (_, dst, src0, src1, _sel) in enumerate(chunk):
            assert dst == src1 == regs[j]
            assert src0 == (regs[j + 1] if j + 1 < numRegs else regs[j])
    return len(reads) // numRegs, fixes


def test_default_emits_no_fixup(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    monkeypatch.delenv(SSE.ODD_SCALE_MODE_ENV, raising=False)
    src = _emit(gfx950_iim, assembler, _ODD_M5_2W)
    assert "v_perm_b32" not in src
    assert [w for w, _, _ in _scale_reads(src, "MXSA")] == ["tile"] * 5


def test_perm_structure_dual_period_multi_wave(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "perm")
    src = _emit(gfx950_iim, assembler, _ODD_M5_2W)
    # three aligned group reads through one address register; the even N dim is untouched
    assert sorted({(w, i) for w, i, _ in _scale_reads(src, "MXSA")}) == [("group", 0), ("group", 1), ("group", 2)]
    assert len({r for _, _, r in _scale_reads(src, "MXSA")}) == 1
    assert "scaleMXSB" in src and not _fixups(src, "MXSB")
    regions = _regions(src)
    counts = {name: _check_region(text, "MXSA", 5)[0] for name, text in regions.items()}
    # one scale epoch = two data iterations: read (and fix) in the first body only
    assert counts["MAINLOOP_C0"] == 1 and counts["MAINLOOP_C1"] == 0, counts
    assert not _fixups(regions["MAINLOOP_C1"], "MXSA")
    for name, text in regions.items():
        if counts[name] == 0:
            assert not _fixups(text, "MXSA"), "fix-up in %s, which reads no scales" % name
    assert counts["TAILLOOP"] == 1
    assert sum(counts.values()) >= 4      # main loop, two exit paths, tail
    # selector: per-wave parity, identity + p * delta, in a vgpr
    assert "wave starts in the 2nd half of a swizzle group" in src
    assert "sgprScaleByteOffMXSA" not in src
    assert re.search(r"v_mov_b32 v\d+, 0x3010301\s", src) and re.search(r"v_mov_b32 v\d+, 0x3020100\s", src)
    sels = {f[4] for f in _fixups(src, "MXSA")}
    assert len(sels) == 1


def test_perm_fixup_precedes_the_first_mfma_and_operands_follow_the_even_rule(
        _gp_gfx950, gfx950_iim, assembler, monkeypatch):
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "perm")
    src = _emit(gfx950_iim, assembler, _ODD_M5_2W)
    body = _regions(src)["MAINLOOP_C0"]
    lines = body.splitlines()
    firstMfma = next(i for i, l in enumerate(lines) if l.startswith("v_mfma"))
    fixLines = [i for i, l in enumerate(lines) if _FIX.search(l)]
    readLines = [i for i, l in enumerate(lines) if "// scaleMXSA[" in l and l.startswith("ds_read_b32")]
    waitLines = [i for i, l in enumerate(lines) if "Wait for LR to complete" in l]
    assert max(readLines) < min(fixLines)
    assert any(max(readLines) < w < min(fixLines) for w in waitLines), "reads must have returned"
    pairReg = {g: dst for g, dst, _, _, _ in _fixups(body, "MXSA")}
    # each register is fixed in front of the block of MFMAs (one partition's) that first uses it: the pairs of
    # the first partition (tiles 0..2) at the top of the loop, the last pair where the second one (tiles 3, 4) starts
    firstUse = {}
    for i, l in enumerate(lines):
        m = _MFMA.search(l)
        if m:
            firstUse.setdefault(m.group(1), (i, int(m.group(7))))
    fixAt = {m.group(1): i for i, l in enumerate(lines) for m in [_FIX.search(l)] if m}
    assert set(fixAt) == set(pairReg.values())
    for reg, at in fixAt.items():
        block, blockMfmas = _mfma_block(lines, firstUse[reg][0])
        assert block < at < blockMfmas[0], "%s is fixed at the head of the block that first uses it" % reg
    assert max(fixAt[pairReg[0]], fixAt[pairReg[1]]) < firstMfma == firstUse[pairReg[0]][0]
    assert fixAt[pairReg[2]] > firstUse[pairReg[1]][0] and firstUse[pairReg[2]][1] == 4, "the last pair waits for a later partition"
    # ... and its source register is still as read: no fix-up of a later pair comes first
    assert [g for g, *_ in _fixups(body, "MXSA")] == [0, 1, 2]
    seen = set()
    for region in ("MAINLOOP_C0", "MAINLOOP_C1"):
        phase = region[-1]
        for m in _MFMA.finditer(_regions(src)[region]):
            sa, selA, hiA, a = m.group(1), m.group(3), m.group(5), int(m.group(7))
            assert sa == pairReg[a // 2], "tile %d reads the pair register" % a
            assert selA == str(a % 2) and hiA == phase
            seen.add(a)
    assert seen == set(range(5))


def test_perm_structure_single_wave_uses_the_workgroup_parity(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "perm")
    src = _emit(gfx950_iim, assembler, _ODD_M5_1W)
    assert "workgroup starts in the 2nd half of a swizzle group" in src
    assert re.search(r"v_mov_b32 v\d+, s\[sgprScaleByteOffMXSA\]", src)
    for name, text in _regions(src).items():
        _check_region(text, "MXSA", 5)
    assert _fixups(src, "MXSA")


def test_perm_both_dimensions(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "perm")
    src = _emit(gfx950_iim, assembler, _BOTH_ODD_2W)
    for name, text in _regions(src).items():
        nA, _ = _check_region(text, "MXSA", 5)
        nB, _ = _check_region(text, "MXSB", 5)
        assert nA == nB
    assert {f[4] for f in _fixups(src, "MXSA")}.isdisjoint({f[4] for f in _fixups(src, "MXSB")}), "a selector per dimension"


def test_perm_partitioned_dimension_dual_period(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    """Nine tiles are computed in two partitions; the epoch's reads still come as one event."""
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "perm")
    src = _emit(gfx950_iim, assembler, _ODD_M9_2W)
    regions = _regions(src)
    assert _check_region(regions["MAINLOOP_C0"], "MXSA", 9)[0] == 1
    pairReg = {g: dst for g, dst, _, _, _ in _fixups(regions["MAINLOOP_C0"], "MXSA")}
    for m in _MFMA.finditer(regions["MAINLOOP_C0"]):
        a = int(m.group(7))
        assert m.group(1) == pairReg[a // 2] and m.group(3) == str(a % 2)


def test_one_tile_dimension_keeps_its_read_under_perm(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    monkeypatch.delenv(SSE.ODD_SCALE_MODE_ENV, raising=False)
    ref = _emit(gfx950_iim, assembler, _SKINNY_M)
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "perm")
    assert _emit(gfx950_iim, assembler, _SKINNY_M) == ref


# ---------------------------------------------------------------------------
# Single-period path (DepthU=256, PGR1): the scale read is a prefetch issued in
# one loop copy and consumed from the top of the next.
# ---------------------------------------------------------------------------
_DU256 = dict(depth_u=256, PrefetchGlobalRead=1, PrefetchLocalRead=1)
_ODD_M7_2W = [16, 16, 128, 1, 1, 7, 8, 2, 2]     # MT224x256: M in one partition
_ODD_M13 = [16, 16, 128, 1, 1, 13, 4, 1, 4]      # MT208x256: M partitioned


def test_perm_single_period_fixes_at_the_first_consumer(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "perm")
    src = _emit(gfx950_iim, assembler, _ODD_M7_2W, **_DU256)
    regions = _regions(src)
    numRegs = 4
    bodies = [n for n in regions if n.startswith(("MAINLOOP_C", "NLL_C"))]
    assert len([n for n in bodies if n.startswith("MAINLOOP_C")]) >= 2
    for name in bodies:
        lines = regions[name].splitlines()
        fixLines = [i for i, l in enumerate(lines) if _FIX.search(l) and "scaleMXSA" in l]
        assert len(fixLines) == numRegs, "%s: one fix-up of the dimension per body" % name
        firstMfma = next(i for i, l in enumerate(lines) if l.startswith("v_mfma"))
        assert max(fixLines) < firstMfma
        assert any("Wait for LR to complete" in l for l in lines[:min(fixLines)])
        # the registers fixed are the ones this body's MFMAs read ...
        fixed = [_FIX.search(lines[i]).group(1) for i in fixLines]
        used = {m.group(1) for m in _MFMA.finditer(regions[name])}
        assert used == set(fixed)
        # ... and not the ones the body prefetches for the next one (main loop only)
        prefetched = {m.group(1) for m in _READ.finditer(regions[name]) if m.group(4) == "MXSA"}
        if name.startswith("MAINLOOP_C"):
            assert prefetched and prefetched.isdisjoint(fixed)
    # consecutive main-loop copies alternate the register set
    c0 = {_FIX.search(l).group(1) for l in regions["MAINLOOP_C0"].splitlines() if _FIX.search(l)}
    c1 = {_FIX.search(l).group(1) for l in regions["MAINLOOP_C1"].splitlines() if _FIX.search(l)}
    assert c0.isdisjoint(c1)
    assert _check_region(regions["TAILLOOP"], "MXSA", 7)[0] == 1


_PIECE_READ = re.compile(r"ds_read_b32 (v\d+), (v\d+) offset:(\d+)\s*// scale(MXS[AB])\[group(\d+),K=\d+\]: load 4B from LDS"
                         r"( \(the group behind this piece)?")


def _piece_events(text, tc):
    """Scale read events of tc in emission order: [(pair registers, register of the group behind the piece or None)].

    The reads of one event come in ascending group order (other instructions may sit between them); a read of the
    group behind a piece ends its event.
    """
    events, cur, lastGroup = [], None, -1
    for line in text.splitlines():
        m = _PIECE_READ.search(line)
        if m and m.group(4) == tc:
            group = int(m.group(5))
            if cur is None or group <= lastGroup:
                cur = [[], None]
                events.append(cur)
            lastGroup = group
            if m.group(6):
                cur[1] = m.group(1)
                cur = None
            else:
                cur[0].append(m.group(1))
        elif "v_perm_b32" in line and "scale" + tc in line:
            cur = None
    return [(tuple(regs), behind) for regs, behind in events]


@pytest.mark.parametrize("mi,tc,numTiles", [
    (_ODD_M13, "MXSA", 13),                                   # MT208x256, one wave in M
    ([16, 16, 128, 1, 1, 11, 4, 1, 2], "MXSA", 11),           # MT176x128, one wave in M
    ([16, 16, 128, 1, 1, 4, 11, 2, 1], "MXSB", 11),           # MT128x176, one wave in N
    ([16, 16, 128, 1, 1, 11, 4, 2, 2], "MXSA", 11),           # MT352x128, two waves in M (per-wave parity)
])
def test_perm_on_a_partitioned_dimension_single_period(_gp_gfx950, gfx950_iim, assembler, monkeypatch, mi, tc, numTiles):
    """The dimension is cut at an even tile; the first piece also reads the dword of the group behind it."""
    e = lambda mode: _emit_with(monkeypatch, gfx950_iim, assembler, mi, mode, None, **_DU256)
    src = e("perm")
    assert {w for w, _, _ in _scale_reads(src, tc)} == {"group"}
    regions = _regions(src)
    loops = {n: t for n, t in regions.items() if n != "TAILLOOP"}
    sizes = set()
    for name, text in loops.items():
        fixes = {dst: (src0, src1) for _, dst, src0, src1, _sel in _fixups(text, tc)}
        for regs, behind in _piece_events(text, tc):
            if behind is not None:
                # a piece that ends inside the dimension: its pair dwords and the dword of the next group,
                # which is only read (never a fix-up's destination)
                assert behind not in regs and behind not in fixes
                chain = list(regs) + [behind]
                sizes.add(("first", 2 * len(regs)))
            else:
                # the last piece: the usual chain, the last register with itself
                chain = list(regs) + [regs[-1]]
                sizes.add(("last", 2 * len(regs) - 1))
            for j, r in enumerate(regs):
                # (a piece read at the end of a body is fixed at the top of the next one, in another region)
                if r in fixes:
                    assert fixes[r] == (chain[j + 1], r), (name, regs, behind)
    # one cut, at an even tile, the same in every loop body
    assert len(sizes) == 2 and sum(n for _, n in sizes) == numTiles, sizes
    first = dict(sizes)["first"]
    assert first % 2 == 0 and first >= 2
    # in the loop each piece is fixed once per read: a first piece by first/2 fix-ups, a last one by (last+1)/2
    body = regions["MAINLOOP_C0"]
    events = _piece_events(body, tc)
    assert len(_fixups(body, tc)) == sum(len(regs) for regs, _ in events)
    assert sum(behind is not None for _, behind in events) == sum(behind is None for _, behind in events) >= 1
    # the tail reads the whole dimension per K step and fixes it as one chain over all pair registers
    assert len(_fixups(regions["TAILLOOP"], tc)) % ((numTiles + 1) // 2) == 0 and _fixups(regions["TAILLOOP"], tc)
    # per-tile reads cut the dimension elsewhere: a different kernel
    assert e(None) != src


@pytest.mark.parametrize("numTiles", [3, 5, 7, 9, 11, 13, 15])
@pytest.mark.parametrize("parity", [0, 1])
def test_perm_piece_model(numTiles, parity):
    """Every cut at an even tile: pieces fixed separately give the even operand rule for the whole dimension.

    Registers are per tile (the pair dword in the even tile's); a piece that ends inside the dimension reads the
    next group's dword into its last (odd) tile's register and the last pair takes its second tile from there.
    """
    sel = SSE.scalePermSelector(parity)
    dword = lambda g: _group_dword(lambda t, ph: _scale(t - parity, ph) if 0 <= t - parity < numTiles else 0xEE, g)
    for cut in range(2, numTiles, 2):
        for cuts in ([cut], list(range(cut, numTiles, cut))):
            bounds = [0] + cuts + [numTiles]
            reg = {}
            for lo, hi in zip(bounds, bounds[1:]):
                pair = list(range(lo, hi, 2))
                for t in pair:
                    reg[t] = dword(t // 2)
                if hi < numTiles:
                    reg[hi - 1] = dword(hi // 2)
                chain = pair + ([hi - 1] if hi < numTiles else [pair[-1]])
                for j, t in enumerate(pair):
                    reg[t] = _perm_b32(reg[chain[j + 1]], reg[t], sel)
            for t in range(numTiles):
                for phase in (0, 1):
                    assert reg[t - t % 2].to_bytes(4, "little")[t % 2 + 2 * phase] == _scale(t, phase), (cuts, t, phase)


def test_perm_is_an_error_when_the_schedule_cannot_serve_it(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    """A schedule that reports the dimension as unsupported is not a candidate; with none left the kernel is an error."""
    import tensilelite.Components.Subtile.LogicalScheduler as LS
    real = LS.LogicalScheduler._attach_scale_fix_ops
    def refuse(self):
        real(self)
        self.scalePermUnsupported.update(self.config.scaleGroupReadTensors)
    monkeypatch.setattr(LS.LogicalScheduler, "_attach_scale_fix_ops", refuse)
    for mode, scheme in (("perm", "perm"), ("modtile", "perm")):       # one wave in M: the rule gives "perm" for both
        monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, mode)
        with pytest.raises(SSE.OddScaleSchemeError) as err:
            _emit(gfx950_iim, assembler, _ODD_M13, **_DU256)
        msg = str(err.value)
        assert "no partition of the 13x4 MFMA tiles per wave serves the odd-tile scale scheme" in msg
        assert '"%s" on SA' % scheme in msg and "its scale reads do not serve" in msg
        assert "Cijk_" in msg, "the kernel is named"
    # the default kernel does not ask the schedule for anything
    monkeypatch.delenv(SSE.ODD_SCALE_MODE_ENV)
    assert "v_perm_b32" not in _emit(gfx950_iim, assembler, _ODD_M13, **_DU256)


# ---------------------------------------------------------------------------
# One-tile dimensions (16-wide tiles), switched by their own variable: the
# aligned read plus one self-permute, placed like the other fix-ups.
# ---------------------------------------------------------------------------
_SKINNY_SQ = [16, 16, 128, 1, 1, 1, 1, 1, 1]   # MT16x16, single-period only
_SKINNY_MWG = [16, 16, 128, 1, 1, 1, 4, 2, 2]  # MT32x128: one tile per wave, two waves in M


def test_one_tile_perm_dual_period(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    monkeypatch.delenv(SSE.ODD_SCALE_MODE_ENV, raising=False)
    monkeypatch.setenv(SSE.ODD_SCALE_ONE_TILE_MODE_ENV, "perm")
    for mi, parity in ((_SKINNY_M, "workgroup starts"), (_SKINNY_MWG, "wave starts")):
        src = _emit(gfx950_iim, assembler, mi)
        assert parity + " in the 2nd half of a swizzle group" in src
        regions = _regions(src)
        counts = {name: _check_region(text, "MXSA", 1)[0] for name, text in regions.items()}
        assert counts["MAINLOOP_C0"] == 1 and counts["MAINLOOP_C1"] == 0 and counts["TAILLOOP"] == 1, counts
        for _, dst, src0, src1, _sel in _fixups(src, "MXSA"):
            assert dst == src0 == src1, "self-permute"
        # the tile's byte select stays 0 / phase
        assert {(m.group(3), m.group(5)) for m in _MFMA.finditer(regions["MAINLOOP_C0"])} == {("0", "0")}


def test_one_tile_perm_single_period_16x16(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    """The scale dword is prefetched in one loop copy, fixed once at the top of the next and reused for the second K phase."""
    monkeypatch.delenv(SSE.ODD_SCALE_MODE_ENV, raising=False)
    monkeypatch.setenv(SSE.ODD_SCALE_ONE_TILE_MODE_ENV, "perm")
    src = _emit(gfx950_iim, assembler, _SKINNY_SQ, **_DU256)
    regions = _regions(src)
    bodies = [n for n in regions if n.startswith(("MAINLOOP_C", "NLL_C"))]
    assert bodies
    for name in bodies:
        lines = regions[name].splitlines()
        mfmas = [i for i, l in enumerate(lines) if l.startswith("v_mfma")]
        assert len(mfmas) == 2, "two K phases per body"
        for tc in ("MXSA", "MXSB"):
            fix = [i for i, l in enumerate(lines) if _FIX.search(l) and ("scale" + tc) in l]
            assert len(fix) == 1 and fix[0] < mfmas[0], "%s %s: one fix-up, ahead of the first K phase" % (name, tc)
        ops = [_MFMA.search(lines[i]) for i in mfmas]
        assert ops[0].group(1) == ops[1].group(1) and ops[0].group(2) == ops[1].group(2), "same dwords for both K phases"
        assert (ops[0].group(5), ops[1].group(5)) == ("0", "1")
    monkeypatch.delenv(SSE.ODD_SCALE_ONE_TILE_MODE_ENV)
    assert "v_perm_b32" not in _emit(gfx950_iim, assembler, _SKINNY_SQ, **_DU256)


# ---------------------------------------------------------------------------
# "modtile": wave w owns tiles w*(n-1) .. w*(n-1)+n-2 and the mod tile
# W*(n-1)+w.  Model of the ownership, of the guard count and of the mod tile's
# byte selection, then the emitted structure.
# ---------------------------------------------------------------------------
_MOD_SHAPES = [(w, n) for w in (2, 4) for n in (3, 5, 7, 9, 11, 13, 15)]


@pytest.mark.parametrize("waves,n", _MOD_SHAPES)
def test_modtile_ownership_model(waves, n):
    owned = [SSE.modTileOwnedTiles(waves, n, w) for w in range(waves)]
    # every tile of the macrotile exactly once
    assert sorted(t for o in owned for t in o) == list(range(waves * n))
    for w, o in enumerate(owned):
        pair, mod = o[:-1], o[-1]
        assert pair == list(range(w * (n - 1), (w + 1) * (n - 1)))
        assert pair[0] % 2 == 0 and len(pair) % 2 == 0, "whole swizzle groups from a group boundary"
        assert mod == waves * (n - 1) + w
        # the scale read setup: pair base group, mod group and its half
        assert pair[0] // 2 == w * (n - 1) // 2
        assert mod // 2 == waves * (n - 1) // 2 + (w >> 1) and mod % 2 == w & 1
        # the global read: strip i of LDS partition w starts at (n-1)*w tiles, the last
        # strip register holds W*(n-1) - w*(n-2) tiles
        assert [(n - 1) * w + i for i in range(n - 1)] == pair
        assert (n - 1) * w + waves * (n - 1) - w * (n - 2) == mod
        # the store: the mod slot's static offset is n-1 tiles; the per-wave distance
        assert w * (n - 1) + (n - 1) + (waves - 1) * (n - 1) - w * (n - 2) == mod


@pytest.mark.parametrize("waves,n", _MOD_SHAPES)
def test_modtile_guard_count_matches_slot_validity(waves, n):
    """One valid-row count per wave, in slot order, reproduces the validity of every row of every slot."""
    for valid in range(0, 16 * waves * n + 40):
        for w in range(waves):
            slots = SSE.modTileOwnedTiles(waves, n, w)
            rowsValid = [16 * t + r < valid for t in slots for r in range(16)]
            count = SSE.modTileValidRows(waves, n, w, valid)
            assert count == sum(rowsValid)
            # monotonic: the valid rows are exactly the first `count` rows in slot order,
            # so "blocks = ceil(count/16)" and "partial rows = count % 16" describe them
            assert rowsValid == [i < count for i in range(16 * n)], (valid, w)
            # a mod tile in range implies every pair tile of every wave in range
            if rowsValid[16 * (n - 1)]:
                assert all(SSE.modTileValidRows(waves, n, v, valid) >= 16 * (n - 1) for v in range(waves))


@pytest.mark.parametrize("waves,n", [(2, 3), (2, 9), (4, 3), (4, 7)])
def test_modtile_scale_bytes_model(waves, n):
    """Pair part: plain even rule.  Mod tile: aligned read of its group, self-permute for odd waves, byte 0."""
    for w in range(waves):
        tiles = SSE.modTileOwnedTiles(waves, n, w)
        regs = [_group_dword(_scale, tiles[0] // 2 + i) for i in range((n - 1) // 2)]
        mod = _group_dword(_scale, tiles[-1] // 2)
        mod = _perm_b32(mod, mod, SSE.scalePermSelector(w & 1))
        for slot, tile in enumerate(tiles[:-1]):
            for phase in (0, 1):
                assert regs[slot // 2].to_bytes(4, "little")[slot % 2 + 2 * phase] == _scale(tile, phase)
        for phase in (0, 1):
            assert mod.to_bytes(4, "little")[2 * phase] == _scale(tiles[-1], phase)


def test_modtile_rule(monkeypatch):
    """ "modtile": several waves and 3+ tiles -> modtile; one wave -> perm.  Nothing else enters the rule."""
    from tensilelite.Common.DataType import DataType
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "modtile")
    def k(waveTile, waveGroup, dual=True, dest="b"):
        d = _kernel(waveTile, {"TransposeA": True, "TransposeB": False, "DestDataType": DataType(dest),
                               "MXBlockA": 32, "MXBlockB": 32})
        d.update({"MIWaveGroup": list(waveGroup), "_DualPeriodMXFP8": dual})
        return d
    def dims(kernel):
        return tuple(SSE.modTileDim(_writer(kernel), d) for d in (0, 1))
    assert SSE.oddScaleScheme(k((5, 4), (2, 2)), 0) == "modtile"
    assert SSE.oddScaleSchemes(k((5, 4), (2, 2))) == ("modtile", None)       # even N: no scheme at all
    assert dims(k((5, 4), (2, 2))) == ((2, 5), None)
    assert SSE.oddScaleSchemes(k((5, 5), (1, 4))) == ("perm", "modtile")     # one wave in M
    assert dims(k((5, 5), (1, 4))) == (None, (4, 5))
    assert SSE.oddScaleSchemes(k((5, 5), (4, 1))) == ("modtile", "perm")
    assert SSE.oddScaleSchemes(k((3, 15), (2, 2))) == ("modtile", "modtile")
    # the same on the single-period path and with PrefetchAcrossPersistent
    assert SSE.oddScaleSchemes(k((5, 4), (2, 2), dual=False)) == ("modtile", None)
    kp = k((5, 4), (2, 2))
    kp["PrefetchAcrossPersistent"] = 1
    assert SSE.oddScaleSchemes(kp) == ("modtile", None) and dims(kp) == ((2, 5), None)
    # the verified destinations
    for dest in ("b", "h", "s"):
        assert SSE.oddScaleScheme(k((5, 4), (2, 2), dest=dest), 0) == "modtile", dest
    # any other destination is an error where "modtile" would apply, not another scheme ...
    for dest in ("F8", "d"):
        with pytest.raises(SSE.OddScaleSchemeError, match="only verified for the bf16, half and float32 destinations"):
            SSE.oddScaleScheme(k((5, 4), (2, 2), dest=dest), 0)
        with pytest.raises(SSE.OddScaleSchemeError, match="^some_kernel: TENSILE_ODD_SCALE_MODE=modtile: dimension 0 has 5 tiles on 2 waves"):
            SSE.oddScaleSchemes(k((5, 4), (2, 2), dest=dest), "some_kernel")
        # ... and no concern of the dimensions the rule gives "perm" or nothing
        assert SSE.oddScaleSchemes(k((5, 4), (1, 2), dest=dest)) == ("perm", None)
        assert SSE.oddScaleSchemes(k((4, 4), (2, 2), dest=dest)) == (None, None)
    # no scheme without the subtile path, without MX scales, and none on "modtile" without the switch
    plain = k((5, 5), (2, 2)); plain["UseSubtileImpl"] = False
    assert SSE.oddScaleSchemes(plain) == (None, None)
    noScaleB = k((5, 5), (2, 2)); noScaleB["ProblemType"]["MXBlockB"] = 0
    assert SSE.oddScaleSchemes(noScaleB) == ("modtile", None)
    monkeypatch.delenv(SSE.ODD_SCALE_MODE_ENV)
    assert SSE.oddScaleSchemes(k((5, 4), (2, 2))) == ("pertile", None) and dims(k((5, 4), (2, 2))) == (None, None)


def test_decision_is_read_from_the_writer_state_not_the_environment(monkeypatch):
    """modTileDim answers from the per-kernel decision; a later change of the switch does not move it."""
    from tensilelite.Common.DataType import DataType
    kernel = _kernel((5, 4), {"TransposeA": True, "TransposeB": False, "DestDataType": DataType("b"),
                              "MXBlockA": 32, "MXBlockB": 32})
    kernel["MIWaveGroup"] = [2, 2]
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "modtile")
    writer = _writer(kernel)
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "not a mode")
    assert SSE.modTileDim(writer, 0) == (2, 5) and SSE.usesGroupReadScaleScheme(writer)
    monkeypatch.delenv(SSE.ODD_SCALE_MODE_ENV)
    assert SSE.modTileDim(_writer(kernel), 0) is None and not SSE.usesGroupReadScaleScheme(_writer(kernel))
    # shared store paths ask for every kernel: a writer state without the decision (the
    # hand-built states of unrelated tests) is that of a kernel with no scheme
    bare = types.SimpleNamespace(states=types.SimpleNamespace())
    assert SSE.modTileDim(bare, 0) is None and not SSE.usesGroupReadScaleScheme(bare)


def test_modtile_chain_one_tile_dimension(monkeypatch):
    """A one-tile dimension follows "modtile" with the one-tile "perm" variant unless its own switch is set."""
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "modtile")
    monkeypatch.delenv(SSE.ODD_SCALE_ONE_TILE_MODE_ENV, raising=False)
    assert SSE.oddScaleScheme(_kernel((1, 4)), 0) == "perm"
    assert SSE.oddScaleScheme(_kernel((1, 1)), 0) == "perm"
    assert SSE.oddScaleScheme(_kernel((1, 1)), 1) == "perm"
    # an explicit value of the one-tile switch wins, per dimension
    for explicit in ("pertile", "perm"):
        monkeypatch.setenv(SSE.ODD_SCALE_ONE_TILE_MODE_ENV, explicit)
        assert SSE.oddScaleScheme(_kernel((1, 4)), 0) == explicit
    monkeypatch.setenv(SSE.ODD_SCALE_ONE_TILE_MODE_ENV, "pertile,perm")
    assert SSE.oddScaleScheme(_kernel((1, 1)), 0) == "pertile"
    assert SSE.oddScaleScheme(_kernel((1, 1)), 1) == "perm"
    # only "modtile" pulls the one-tile dimension along; the other modes leave it on its own switch
    monkeypatch.delenv(SSE.ODD_SCALE_ONE_TILE_MODE_ENV)
    for other in ("perm", "pertile"):
        monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, other)
        assert SSE.oddScaleScheme(_kernel((1, 5)), 0) == "pertile"
    # an unknown main mode is still an error, also when only a one-tile dimension looks at it
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "permute")
    with pytest.raises(ValueError):
        SSE.oddScaleScheme(_kernel((1, 4)), 0)


def test_modtile_chain_is_per_dimension(monkeypatch):
    """With "<A>,<B>" the chain applies to the dimension that asked for "modtile"; the other keeps its named mode."""
    from tensilelite.Common.DataType import DataType
    monkeypatch.delenv(SSE.ODD_SCALE_ONE_TILE_MODE_ENV, raising=False)
    def k(waveTile, waveGroup):
        d = _kernel(waveTile, {"TransposeA": True, "TransposeB": False, "DestDataType": DataType("b"),
                               "MXBlockA": 32, "MXBlockB": 32})
        d["MIWaveGroup"] = list(waveGroup)
        return d
    one = k((5, 5), (1, 1))      # one wave in both dimensions
    for setting, expect in (("modtile,pertile", ("perm", "pertile")), ("pertile,modtile", ("pertile", "perm")),
                            ("perm,modtile", ("perm", "perm")),
                            ("modtile,perm", ("perm", "perm")), ("pertile,perm", ("pertile", "perm")),
                            ("perm,pertile", ("perm", "pertile"))):
        monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, setting)
        assert (SSE.oddScaleScheme(one, 0), SSE.oddScaleScheme(one, 1)) == expect, setting
    multi = k((5, 5), (2, 2))
    for setting, expect in (("modtile,pertile", ("modtile", "pertile")), ("perm,modtile", ("perm", "modtile")),
                            ("modtile,perm", ("modtile", "perm"))):
        monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, setting)
        assert (SSE.oddScaleScheme(multi, 0), SSE.oddScaleScheme(multi, 1)) == expect, setting
    # one-tile dimensions: only the dimension whose main mode is "modtile" follows
    skinny = k((1, 1), (2, 2))
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "modtile,perm")
    assert (SSE.oddScaleScheme(skinny, 0), SSE.oddScaleScheme(skinny, 1)) == ("perm", "pertile")
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "pertile,modtile")
    assert (SSE.oddScaleScheme(skinny, 0), SSE.oddScaleScheme(skinny, 1)) == ("pertile", "perm")


def test_modtile_structure(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "modtile")
    src = _emit(gfx950_iim, assembler, _ODD_M5_2W)
    regions = _regions(src)
    body = regions["MAINLOOP_C0"]
    reads = re.findall(r"ds_read_b32 (v\d+), (v\d+) offset:(\d+)\s*// scaleMXSA\[(group\d|modtile),", body)
    assert [r[3] for r in reads] == ["group0", "group1", "modtile"], reads
    assert reads[0][1] == reads[1][1] != reads[2][1], "the mod tile has its own address register"
    assert reads[2][2] == "0"
    fix = re.findall(r"v_perm_b32 (v\d+), (v\d+), (v\d+), v\d+\s*// scaleMXSA\[modtile\]", body)
    assert fix == [(reads[2][0],) * 3], "one self-permute, on the mod tile's register"
    # ... in front of the first MFMA that uses the mod tile (tile 4, in the second partition), not at the loop top
    lines = body.splitlines()
    fixAt = next(i for i, l in enumerate(lines) if l.startswith("v_perm_b32"))
    mfmas = [(i, m) for i, l in enumerate(lines) for m in [_MFMA.search(l)] if m]
    firstMod = next(i for i, m in mfmas if m.group(1) == reads[2][0])
    block, blockMfmas = _mfma_block(lines, firstMod)
    assert mfmas[0][0] < block < fixAt < blockMfmas[0]
    assert int(next(m for i, m in mfmas if i == firstMod).group(7)) == 4
    assert "start-parity byte fix-up" not in src
    # even operand rule for the pair part, byte 0 of its own register for the mod tile
    regOf = {0: reads[0][0], 1: reads[0][0], 2: reads[1][0], 3: reads[1][0], 4: reads[2][0]}
    seen = set()
    for m in _MFMA.finditer(body):
        a = int(m.group(7))
        assert m.group(1) == regOf[a] and m.group(3) == str(a % 2)
        seen.add(a)
    assert seen == set(range(5))
    # the fix-up count follows the reads in every region; none in the body that reads no scales
    for name, text in regions.items():
        nRead = len(re.findall(r"// scaleMXSA\[modtile,", text))
        assert len(re.findall(r"// scaleMXSA\[modtile\]: byte fix-up", text)) == nRead, name
    assert not re.search(r"// scaleMXSA\[modtile", regions["MAINLOOP_C1"])
    # global read: the last strip register is per wave; guards count rows in slot order
    assert "A: mod tile strip = W*(n-1) - p*(n-2) tiles past the partition's first row" in src
    assert "remainder = valid rows of this wave in slot order" in src
    # the even N dimension is untouched
    assert "B: mod tile strip" not in src and "validN_wave = valid columns of this wave in slot order" not in src


def _emit_with(monkeypatch, gfx950_iim, assembler, mi, mode=None, oneTile=None, **over):
    for env, val in ((SSE.ODD_SCALE_MODE_ENV, mode), (SSE.ODD_SCALE_ONE_TILE_MODE_ENV, oneTile)):
        if val is None:
            monkeypatch.delenv(env, raising=False)
        else:
            monkeypatch.setenv(env, val)
    return _emit(gfx950_iim, assembler, mi, **over)


def test_modtile_rule_gives_perm_on_a_single_wave_dimension(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    e = lambda mi, mode=None, oneTile=None, **over: _emit_with(monkeypatch, gfx950_iim, assembler, mi, mode, oneTile, **over)
    # one wave in the odd dimension: the kernel "perm" gives, not per-tile reads
    src = e(_ODD_M5_1W, "modtile")
    assert src == e(_ODD_M5_1W, "perm") != e(_ODD_M5_1W)
    assert _fixups(src, "MXSA") and "scaleMXSA[modtile" not in src
    assert {w for w, _, _ in _scale_reads(src, "MXSA")} == {"group"}
    # M on one wave, N on two: "perm" on M next to "modtile" on N, as the explicit pair gives
    mixed = [16, 16, 128, 1, 1, 5, 5, 1, 2]
    src = e(mixed, "modtile")
    assert src == e(mixed, "perm,modtile")
    assert _fixups(src, "MXSA") and "scaleMXSB[modtile" in src
    # explicit per-dimension settings keep the named mode on the other dimension
    assert e(mixed, "modtile,pertile") == e(mixed, "perm,pertile")
    assert e(mixed, "pertile,modtile") != src
    # several waves: "modtile" itself
    assert e(_ODD_M5_2W, "modtile") != e(_ODD_M5_2W, "perm")
    assert "scaleMXSA[modtile" in e(_ODD_M5_2W, "modtile")


def test_modtile_one_tile_dimension_gets_the_one_tile_perm(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    e = lambda mi, mode=None, oneTile=None, **over: _emit_with(monkeypatch, gfx950_iim, assembler, mi, mode, oneTile, **over)
    for mi, over in ((_SKINNY_M, {}), (_SKINNY_MWG, {}), (_SKINNY_SQ, _DU256)):
        ref = e(mi, None, "perm", **over)
        assert e(mi, "modtile", **over) == ref, mi
        assert _fixups(ref, "MXSA")
        # the explicit one-tile switch wins
        assert e(mi, "modtile", "pertile", **over) == e(mi, **over), mi
        assert e(mi, "modtile", "perm", **over) == ref, mi
    # one tile in M, "modtile" in N (two waves of 9 tiles)
    both = [16, 16, 128, 1, 1, 1, 9, 2, 2]
    src = e(both, "modtile")
    assert src == e(both, "modtile", "perm") != e(both, "modtile", "pertile")
    assert _fixups(src, "MXSA") and "scaleMXSB[modtile" in src


def test_modtile_is_an_error_when_the_schedule_cannot_serve_it(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    """No "generate the kernel again": a schedule that cannot serve "modtile" fails the kernel, naming it and the reason."""
    e = lambda mi, mode=None, oneTile=None, **over: _emit_with(monkeypatch, gfx950_iim, assembler, mi, mode, oneTile, **over)
    import tensilelite.Components.Subtile.LogicalScheduler as LS
    import tensilelite.KernelWriterAssembly as KWA
    real = LS.LogicalScheduler._attach_scale_fix_ops
    def refuse(self):
        real(self)
        self.scalePermUnsupported.update(self.config.scaleModTensors)
    bodies = []
    realBody = KWA.KernelWriterAssembly.kernelBodySubtile
    def countBody(self, *args, **kwargs):
        bodies.append(self.states.oddScaleScheme)
        return realBody(self, *args, **kwargs)
    monkeypatch.setattr(KWA.KernelWriterAssembly, "kernelBodySubtile", countBody)
    with monkeypatch.context() as m:
        m.setattr(LS.LogicalScheduler, "_attach_scale_fix_ops", refuse)
        with pytest.raises(SSE.OddScaleSchemeError) as err:
            e(_ODD_M7_2W, "modtile", **_DU256)
    msg = str(err.value)
    assert "Cijk_" in msg and '"modtile" on SA' in msg and "its scale reads do not serve" in msg
    assert bodies == [("modtile", None)], "one generation pass, with the decided scheme"
    # the same kernel is fine with the real schedule, and is not the "perm" kernel
    src = e(_ODD_M7_2W, "modtile", **_DU256)
    assert "scaleMXSA[modtile]: byte fix-up" in src and src != e(_ODD_M7_2W, "perm", **_DU256)
    assert bodies[1:] == [("modtile", None), ("perm", None)]


def test_modtile_rule_single_wave_partitioned_dimension(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    e = lambda mi, mode=None, oneTile=None, **over: _emit_with(monkeypatch, gfx950_iim, assembler, mi, mode, oneTile, **over)
    # a single-wave dimension the single-period schedule reads in pieces: "perm", with the dimension cut at an even tile
    part = [16, 16, 128, 1, 1, 11, 4, 1, 2]
    src = e(part, "modtile", **_DU256)
    assert src == e(part, "perm", **_DU256)
    assert _fixups(src, "MXSA") and {w for w, _, _ in _scale_reads(src, "MXSA")} == {"group"}


def test_modtile_needs_the_global_read_path_that_remaps_the_rows(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    """The store and guard remaps are unconditional; a global read that does not follow the ownership is an error."""
    import tensilelite.Components.Subtile.SubtileGREmit as GR
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "modtile")
    monkeypatch.setattr(GR, "_grModTile", lambda writer, tileInfo: None)
    with pytest.raises(SSE.OddScaleSchemeError, match='Cijk_.*: "modtile" on dimension 0, but its global read does not follow the ownership'):
        _emit(gfx950_iim, assembler, _ODD_M5_2W)


def test_modtile_rule_needs_a_row_major_global_read(monkeypatch):
    """Which global read a kernel takes is in its parameters: refused before anything is emitted."""
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "modtile")
    k = lambda waveTile, **over: dict(_vector_kernel(waveTile, (2, 2)), **over)
    assert SSE.oddScaleSchemes(k((5, 5))) == ("modtile", "modtile")
    # a tensor read along its free dimension (TLU=1 geometry), on the dimension that would take "modtile"
    with pytest.raises(SSE.OddScaleSchemeError, match="dimension 0 has 5 tiles on 2 waves, but its global read does not follow "
                                                      "the ownership .A is read along the free dimension, AB_B16_TLU1."):
        SSE.oddScaleSchemes(k((5, 4), _ABTilePairA="AB_B16_TLU1"))
    with pytest.raises(SSE.OddScaleSchemeError, match="dimension 1 has 5 tiles on 2 waves, but its global read does not follow "
                                                      "the ownership .B is read along the free dimension"):
        SSE.oddScaleSchemes(k((4, 5), _ABTilePairB="AB_B16_TLU1"))
    # ... and no concern of the other dimension, or of a dimension the rule gives "perm"
    assert SSE.oddScaleSchemes(k((5, 4), _ABTilePairB="AB_B16_TLU1")) == ("modtile", None)
    assert SSE.oddScaleSchemes(dict(k((5, 4), _ABTilePairA="AB_B16_TLU1"), MIWaveGroup=[1, 2])) == ("perm", None)
    # TDM reads do not go through the per-strip offsets at all
    for tdm in ({"enableTDMA": True, "enableTDMB": True}, {"enableTDMA": True}):
        with pytest.raises(SSE.OddScaleSchemeError, match="its global read .TDM. does not follow the ownership"):
            SSE.oddScaleSchemes(k((5, 4), **tdm))
    assert SSE.oddScaleSchemes(k((5, 4), enableTDMA=False, enableTDMB=False)) == ("modtile", None)


def test_modtile_rule_needs_the_plain_column_cursor_on_n(monkeypatch):
    """ "modtile" on N steps the store's column cursor onto the mod tile: one packed column index, no CompactLoopStore."""
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "modtile")
    k = lambda waveTile, **over: dict(_vector_kernel(waveTile, (2, 2)), **over)
    with pytest.raises(SSE.OddScaleSchemeError, match="dimension 1 has 5 tiles on 2 waves, but its store walks 2 packed column indices"):
        SSE.oddScaleSchemes(k((4, 5), PackedC1IndicesX=[1, 2]))
    with pytest.raises(SSE.OddScaleSchemeError, match="dimension 1 has 5 tiles on 2 waves, but CompactLoopStore"):
        SSE.oddScaleSchemes(k((4, 5), CompactLoopStore=True))
    with pytest.raises(SSE.OddScaleSchemeError, match="dimension 1 .* CompactLoopStore"):
        SSE.oddScaleSchemes(k((5, 5), CompactLoopStore=True))
    # the M ownership does not use the column cursor
    assert SSE.oddScaleSchemes(k((5, 4), PackedC1IndicesX=[1, 2], CompactLoopStore=True)) == ("modtile", None)
    assert SSE.oddScaleSchemes(k((5, 5), CompactLoopStore=True, MIWaveGroup=[2, 1])) == ("modtile", "perm")


@pytest.mark.parametrize("mode", ["perm", "modtile"])
def test_scale_schemes_are_refused_on_the_mxfp4_subtile_path(monkeypatch, mode):
    """The MXFP4 path knows nothing of the schemes: an error (also under python -O), and only where a scheme would apply."""
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, mode)
    monkeypatch.setattr(SSE, "isMxf4SubtilePath", lambda kernel: True)
    with pytest.raises(SSE.OddScaleSchemeError, match="does not apply to the MXFP4 subtile path"):
        SSE.oddScaleSchemes(_vector_kernel((5, 4), (2, 2)))
    with pytest.raises(SSE.OddScaleSchemeError, match="^some_kernel: the odd MIWaveTile scale scheme"):
        SSE.oddScaleSchemes(_vector_kernel((4, 5), (2, 2)), "some_kernel")
    assert SSE.oddScaleSchemes(_vector_kernel((4, 4), (2, 2))) == (None, None)
    monkeypatch.delenv(SSE.ODD_SCALE_MODE_ENV)
    assert SSE.oddScaleSchemes(_vector_kernel((5, 4), (2, 2))) == ("pertile", None)


def test_modtile_checks_are_not_assertions(monkeypatch):
    """The checks hold with assertions compiled out (python -O): the modules are compiled at optimisation level 1 and run."""
    import tensilelite.Components.Subtile.Kernel as SK
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "modtile")
    namespace = {"__name__": SSE.__name__, "__package__": SSE.__package__}
    exec(compile(open(SSE.__file__).read(), SSE.__file__, "exec", optimize=1), namespace)
    refused = namespace["OddScaleSchemeError"]
    k = lambda waveTile, **over: dict(_vector_kernel(waveTile, (2, 2)), **over)
    assert namespace["oddScaleSchemes"](k((5, 4))) == ("modtile", None)
    for kernel in (k((5, 4), _ABTilePairA="AB_B16_TLU1"), k((4, 5), CompactLoopStore=True), k((4, 5), PackedC1IndicesX=[1, 2]),
                   _vector_kernel((4, 5), (2, 2), UseBias=2), _vector_kernel((4, 5), (2, 2), UseScaleAlphaVec=3)):
        with pytest.raises(refused):
            namespace["oddScaleSchemes"](kernel)
    namespace["isMxf4SubtilePath"] = lambda kernel: True
    with pytest.raises(refused, match="MXFP4"):
        namespace["oddScaleSchemes"](k((5, 4)))
    # an emission-time requirement raises as well
    writer = types.SimpleNamespace(states=types.SimpleNamespace(kernelName="some_kernel"))
    namespace["modTileRequire"](writer, True, "holds")
    with pytest.raises(refused, match='^some_kernel: "modtile": does not hold$'):
        namespace["modTileRequire"](writer, False, "does not hold")
    assert SK.OddScaleSchemeError is SSE.OddScaleSchemeError


def _problem_type(dest):
    return {"OperationType": "GEMM", "DataType": "F8", "DestDataType": dest, "ComputeDataType": "s",
            "HighPrecisionAccumulate": True, "TransposeA": True, "TransposeB": False, "UseBeta": True,
            "Batched": True, "StridedBatched": True, "MXBlockA": 32, "MXBlockB": 32}


@pytest.mark.parametrize("dest", ["s", "h"])
def test_modtile_other_destinations(_gp_gfx950, gfx950_iim, assembler, monkeypatch, dest):
    """float32 and half destinations take the "modtile" ownership like bf16 (same loop, their own store)."""
    e = lambda mi, mode=None, **over: _emit_with(monkeypatch, gfx950_iim, assembler, mi, mode, None, **over)
    pt = _problem_type(dest)
    for mi, tcs in ((_ODD_M5_2W, ["MXSA"]), ([16, 16, 128, 1, 1, 4, 5, 2, 2], ["MXSB"]), (_BOTH_ODD_2W, ["MXSA", "MXSB"])):
        src = e(mi, "modtile", ProblemType=pt)
        assert src != e(mi, None, ProblemType=pt) and src != e(mi, "perm", ProblemType=pt)
        body = _regions(src)["MAINLOOP_C0"]
        for tc in tcs:
            reads = re.findall(r"ds_read_b32 (v\d+), (v\d+) offset:(\d+)\s*// scale%s\[(group\d|modtile)," % tc, body)
            assert [r[3] for r in reads] == ["group0", "group1", "modtile"], reads
            assert len(re.findall(r"v_perm_b32 .*// scale%s\[modtile\]" % tc, body)) == 1
        assert "start-parity byte fix-up" not in src
        # the global read follows the ownership ...
        assert ("A: mod tile strip" in src) == ("MXSA" in tcs) and ("B: mod tile strip" in src) == ("MXSB" in tcs)
        if "MXSA" in tcs and dest == "s":
            # ... and the float32 element stores of the last M slot are moved onto the wave's mod tile and back
            assert src.count("address of the wave's mod tile") == src.count("back to the pair part's address") > 0
    # the loop is the bf16 kernel's: same scale reads and fix-ups
    fix = lambda text: re.findall(r"// (scaleMXS[AB]\[(?:group\d|modtile)[^\n]*)", _regions(text)["MAINLOOP_C0"])
    assert fix(e(_BOTH_ODD_2W, "modtile", ProblemType=pt)) == fix(e(_BOTH_ODD_2W, "modtile"))


# ---------------------------------------------------------------------------
# "modtile" and epilogue vectors (bias, ScaleAlphaVec) along M, N or both
_ODD_N5_2W = [16, 16, 128, 1, 1, 4, 5, 2, 2]    # MT128x160: 5 B tiles per wave, two waves in N
_VECTORS_M = {"UseBias": 1, "UseScaleAlphaVec": 1}
_VECTORS_N = {"UseBias": 2, "UseScaleAlphaVec": 2}
_VECTORS_MN = {"UseBias": 3, "UseScaleAlphaVec": 3}


def _vector_kernel(waveTile, waveGroup, **pt):
    from tensilelite.Common.DataType import DataType
    k = _kernel(waveTile, dict({"TransposeA": True, "TransposeB": False, "DestDataType": DataType("s"),
                                "MXBlockA": 32, "MXBlockB": 32}, **pt))
    k["MIWaveGroup"] = list(waveGroup)
    return k


@pytest.mark.parametrize("vectors", [_VECTORS_N, _VECTORS_MN, {"UseScaleAlphaVec": 2}, {"UseBias": 2},
                                     {"UseScaleAlphaVec": 6}, {"UseScaleAlphaVec": 7}])
def test_modtile_rule_with_a_vector_along_n(monkeypatch, vectors):
    """The ownership of M does not enter a vector indexed along N; "modtile" on N with such a vector is an error."""
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "modtile")
    # "modtile" on M only: the scheme stands
    assert SSE.oddScaleSchemes(_vector_kernel((5, 4), (2, 2), **vectors)) == ("modtile", None)
    assert SSE.oddScaleSchemes(_vector_kernel((5, 5), (2, 1), **vectors)) == ("modtile", "perm")
    # "modtile" on N: refused, naming the dimension and the reason, for N alone and for both dimensions
    for waveTile in ((4, 5), (5, 5), (3, 15)):
        with pytest.raises(SSE.OddScaleSchemeError, match="dimension 1 has %d tiles on 2 waves, but the problem type reads "
                                                          "an epilogue vector along N" % waveTile[1]):
            SSE.oddScaleSchemes(_vector_kernel(waveTile, (2, 2), **vectors))
    with pytest.raises(SSE.OddScaleSchemeError, match="^some_kernel: TENSILE_ODD_SCALE_MODE=modtile: dimension 1 "):
        SSE.oddScaleSchemes(_vector_kernel((4, 5), (2, 2), **vectors), "some_kernel")
    # where the rule does not give "modtile" on N there is nothing to refuse
    assert SSE.oddScaleSchemes(_vector_kernel((4, 5), (2, 1), **vectors)) == (None, "perm")
    assert SSE.oddScaleSchemes(_vector_kernel((4, 1), (2, 2), **vectors)) == (None, "perm")
    assert SSE.oddScaleSchemes(_vector_kernel((4, 4), (2, 2), **vectors)) == (None, None)
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "modtile,perm")
    assert SSE.oddScaleSchemes(_vector_kernel((5, 5), (2, 2), **vectors)) == ("modtile", "perm")
    for mode in ("perm", "pertile", None):
        if mode is None:
            monkeypatch.delenv(SSE.ODD_SCALE_MODE_ENV)
        else:
            monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, mode)
        assert SSE.oddScaleSchemes(_vector_kernel((5, 5), (2, 2), **vectors)) == ((mode or "pertile"),) * 2


@pytest.mark.parametrize("vectors", [{}, _VECTORS_M, {"UseBias": 1}, {"UseScaleAlphaVec": 1}, {"UseScaleAlphaVec": 4},
                                     {"UseScaleAlphaVec": 5}, {"UseScaleAB": "Scalar"}])
def test_modtile_rule_without_a_vector_along_n(monkeypatch, vectors):
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "modtile")
    assert SSE.oddScaleSchemes(_vector_kernel((4, 5), (2, 2), **vectors)) == (None, "modtile")
    assert SSE.oddScaleSchemes(_vector_kernel((5, 5), (2, 2), **vectors)) == ("modtile", "modtile")


def test_modtile_rule_refuses_scale_ab_vectors(monkeypatch):
    """ScaleAVec runs along M and ScaleBVec along N; neither has been run with a mod tile."""
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "modtile")
    with pytest.raises(SSE.OddScaleSchemeError, match="dimension 0 .*UseScaleAB=Vector"):
        SSE.oddScaleSchemes(_vector_kernel((5, 4), (2, 2), UseScaleAB="Vector"))
    with pytest.raises(SSE.OddScaleSchemeError, match="dimension 1 .*an epilogue vector along N"):
        SSE.oddScaleSchemes(_vector_kernel((4, 5), (2, 2), UseScaleAB="Vector"))
    assert SSE.oddScaleSchemes(_vector_kernel((5, 4), (1, 2), UseScaleAB="Vector")) == ("perm", None)


def _vector_problem_type(vectors):
    return dict(_problem_type("s"), BiasDataTypeList=["s"], **vectors)


@pytest.mark.parametrize("vectors", [_VECTORS_M, _VECTORS_N, _VECTORS_MN, {"UseScaleAlphaVec": 2}])
def test_modtile_on_m_generates_with_epilogue_vectors(_gp_gfx950, gfx950_iim, assembler, monkeypatch, vectors):
    """A kernel with "modtile" on M is generated whatever the direction of its epilogue vectors."""
    e = lambda mi, mode=None, **over: _emit_with(monkeypatch, gfx950_iim, assembler, mi, mode, None, **over)
    pt = _vector_problem_type(vectors)
    src = e(_ODD_M5_2W, "modtile", ProblemType=pt)
    # ... and is not the kernel of another scheme
    assert src != e(_ODD_M5_2W, None, ProblemType=pt) and src != e(_ODD_M5_2W, "perm", ProblemType=pt)


@pytest.mark.parametrize("mi", [_ODD_N5_2W, _BOTH_ODD_2W])
@pytest.mark.parametrize("vectors", [_VECTORS_N, _VECTORS_MN, {"UseScaleAlphaVec": 2}])
def test_modtile_on_n_with_a_vector_along_n_is_an_error(_gp_gfx950, gfx950_iim, assembler, monkeypatch, mi, vectors):
    e = lambda mode=None, **over: _emit_with(monkeypatch, gfx950_iim, assembler, mi, mode, None, **over)
    pt = _vector_problem_type(vectors)
    with pytest.raises(SSE.OddScaleSchemeError) as err:
        e("modtile", ProblemType=pt)
    msg = str(err.value)
    assert "Cijk_" in msg and "dimension 1 has 5 tiles on 2 waves" in msg and "an epilogue vector along N" in msg
    # nothing of the kind without the switch, with "perm", or with "modtile" kept off N
    assert e(None, ProblemType=pt) != e("perm", ProblemType=pt)
    if mi is _BOTH_ODD_2W:
        assert e("modtile,perm", ProblemType=pt) != e("perm", ProblemType=pt)


def test_modtile_on_n_generates_with_vectors_along_m(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    e = lambda mi, mode=None, **over: _emit_with(monkeypatch, gfx950_iim, assembler, mi, mode, None, **over)
    pt = _vector_problem_type(_VECTORS_M)
    for mi in (_ODD_N5_2W, _BOTH_ODD_2W):
        src = e(mi, "modtile", ProblemType=pt)
        assert src != e(mi, None, ProblemType=pt) and src != e(mi, "perm", ProblemType=pt)


def test_modtile_single_period(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "modtile")
    src = _emit(gfx950_iim, assembler, _ODD_M7_2W, **_DU256)
    assert "scaleMXSA[modtile]: byte fix-up" in src
    # M partitioned (MT352x128): the cut is at an even tile and only the piece with the mod tile is fixed up
    part = _emit(gfx950_iim, assembler, [16, 16, 128, 1, 1, 11, 4, 2, 2], **_DU256)
    assert "scaleMXSA[modtile]: byte fix-up" in part
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "pertile")
    assert part != _emit(gfx950_iim, assembler, [16, 16, 128, 1, 1, 11, 4, 2, 2], **_DU256)


def _only_piece_lists_fit(m):
    """Make every partition given as sizes exceed the register budget, so the search reaches the piece lists."""
    import tensilelite.Components.Subtile.LogicalScheduler as LS
    real = LS.LogicalScheduler.getNumVgpr
    def need(self, *args, **kwargs):
        cfg = self.config
        if isinstance(cfg.partitionSizeM, list) or isinstance(cfg.partitionSizeN, list):
            return real(self, *args, **kwargs)
        return 10 ** 6
    m.setattr(LS.LogicalScheduler, "getNumVgpr", need)


def test_partition_candidate_that_does_not_converge(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    """The scheduler says "no schedule for this candidate" with its own exception; only a piece list may be skipped for it."""
    import tensilelite.Components.Subtile.LogicalScheduler as LS
    assert not issubclass(LS.ScheduleNotConverged, AssertionError)
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "modtile")
    mi = [16, 16, 128, 1, 1, 13, 5, 2, 2]      # the piece list 6 + 7 is its last candidate
    real = LS.LogicalScheduler._assign_vgpr_tiles_free_list_pass
    def lists_fail(self, pad_short_partitions):
        cfg = self.config
        if isinstance(cfg.partitionSizeM, list) or isinstance(cfg.partitionSizeN, list):
            return False
        return real(self, pad_short_partitions)
    with monkeypatch.context() as m:
        _only_piece_lists_fit(m)
        m.setattr(LS.LogicalScheduler, "_assign_vgpr_tiles_free_list_pass", lists_fail)
        with pytest.raises(SSE.OddScaleSchemeError) as err:
            _emit(gfx950_iim, assembler, mi, **_DU256)
    msg = str(err.value)
    assert "[6, 7] x 5: assign_vgpr_tiles did not converge" in msg and "13 x 5: " in msg and "vgprs" in msg
    # a size (not a piece list) that does not converge is not skipped
    with monkeypatch.context() as m:
        m.setattr(LS.LogicalScheduler, "_assign_vgpr_tiles_free_list_pass", lambda self, pad_short_partitions: False)
        with pytest.raises(LS.ScheduleNotConverged):
            _emit(gfx950_iim, assembler, mi, **_DU256)
    # an assertion inside a candidate is a failed assertion, not "next candidate"
    def broken(self, pad_short_partitions):
        raise AssertionError("broken scheduler")
    with monkeypatch.context() as m:
        m.setattr(LS.LogicalScheduler, "_assign_vgpr_tiles_free_list_pass", broken)
        with pytest.raises(AssertionError, match="broken scheduler"):
            _emit(gfx950_iim, assembler, mi, **_DU256)


@pytest.mark.parametrize("mi,tc", [([16, 16, 128, 1, 1, 13, 5, 2, 2], "MXSA"), ([16, 16, 128, 1, 1, 5, 13, 2, 2], "MXSB")])
@pytest.mark.parametrize("pieceList", [False, True])
def test_modtile_single_period_cut_below_half(_gp_gfx950, gfx950_iim, assembler, monkeypatch, mi, tc, pieceList):
    """13 tiles next to 5 (65 per wave) are cut at 8 + 5; where no cut with the larger piece first fits the registers, at 6 + 7."""
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "modtile")
    with monkeypatch.context() as m:
        if pieceList:
            _only_piece_lists_fit(m)
        src = _emit(gfx950_iim, assembler, mi, **_DU256)
    assert "start-parity byte fix-up" not in src
    assert "scaleMXSA[modtile]: byte fix-up" in src and "scaleMXSB[modtile]: byte fix-up" in src
    body = _regions(src)["MAINLOOP_C0"]
    # two read events, whatever the cut (8 + 5 or 6 + 7): six pair dwords and the mod tile in all
    reads = re.findall(r"// scale%s\[(group\d|modtile),K=0\]" % tc, body)
    assert sorted(reads) == sorted(["group0", "group1", "group2", "group3", "group4", "group5", "modtile"]), reads
    assert len(re.findall(r"v_perm_b32 .*// scale%s\[modtile\]" % tc, body)) == 1


# ---------------------------------------------------------------------------
# "modtile" store epilogue: the mod tile's per-wave distance

_MOD_SERIAL = "mod tile: this wave's first Serial"
_MOD_ENTRY = re.compile(r"s_sub_u32 (s\d+), \d+, \1\s*// mod tile distance: .*, in (rows|columns) \(held for this store arm\)")
_SGPR_WRITE = re.compile(r"^\s*(?:s_(?!cmp|cbranch|branch|bitcmp|setpc|waitcnt|nop|barrier|endpgm)\w+|v_readfirstlane_b32) (s\d+),", re.M)


def _store_arms(src):
    return re.split(r"/\* edge=[01], allocate", src[src.index("Start of post-loop code"):])[1:]


@pytest.mark.parametrize("mi,dims", [(_ODD_M5_2W, ["rows"]), (_BOTH_ODD_2W, ["rows", "columns"])])
def test_modtile_distance_is_computed_once_per_store_arm(_gp_gfx950, gfx950_iim, assembler, monkeypatch, mi, dims):
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "modtile")
    src = _emit(gfx950_iim, assembler, mi)
    post = src[src.index("Start of post-loop code"):]
    armsWithEntry = 0
    for arm in _store_arms(src):
        entries = [(m.group(1), m.group(2), m.end()) for m in _MOD_ENTRY.finditer(arm)]
        # nothing outside the entry reads Serial for the distance
        assert arm.count(_MOD_SERIAL) == len(entries)
        if not entries:
            assert "the wave's mod tile" not in arm, "an arm that addresses the mod tile computes its distance"
            continue
        armsWithEntry += 1
        assert sorted(e[1] for e in entries) == sorted(set(e[1] for e in entries)), "once per dimension"
        assert set(e[1] for e in entries) <= set(dims)
        assert len({e[0] for e in entries}) == len(entries), "one sgpr per dimension"
        for reg, _, end in entries:
            uses = [m.end() for m in re.finditer(r"[ ,]%s\b[^\n]*// [^\n]*mod tile" % reg, arm[end:])]
            assert uses, "an entry is only emitted for an arm that uses it"
            # the register is held: nothing writes it between its entry and its last use
            held = arm[end:end + uses[-1]]
            assert reg not in [m.group(1) for m in _SGPR_WRITE.finditer(held)], reg
    assert armsWithEntry >= 2, "edge and non-edge arms"
    assert post.count(_MOD_SERIAL) == len(_MOD_ENTRY.findall(post))
    # the uses scale the held distance instead of recomputing it
    assert "mod tile distance * 4" in post                       # bias / ScaleAlphaVec / D addresses
    assert not re.search(r"// mod tile: \(W-1\)\*\(n-1\) - w\*\(n-2\) tiles past", post)


def test_modtile_distance_sgpr_over_budget_is_an_error(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    """The held distance is the only form: a store arm that cannot spare the sgpr fails the kernel."""
    import tensilelite.KernelWriterAssembly as KWA
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "modtile")
    hoisted = _emit(gfx950_iim, assembler, _BOTH_ODD_2W)
    assert "held for this store arm" in hoisted

    # Every sgpr up to the cap is in use when a store arm asks for the distance
    # register: holding it grows the pool past MaxSgpr.
    real = KWA.KernelWriterAssembly.modTileDistHold
    passes = []
    def tight(self):
        passes.append(self.states.kernelName)
        cap = self.states.regCaps["MaxSgpr"]
        fill = []
        while self.sgprPool.size() < cap or self.sgprPool.available() > 0:
            fill.append(self.sgprPool.checkOut(1, "fill", preventOverflow=False))
        try:
            real(self)
        finally:
            for f in fill:
                self.sgprPool.checkIn(f)
    monkeypatch.setattr(KWA.KernelWriterAssembly, "modTileDistHold", tight)
    with pytest.raises(SSE.OddScaleSchemeError) as err:
        _emit(gfx950_iim, assembler, _BOTH_ODD_2W)
    assert len(passes) == 1, "no second generation pass"
    msg = str(err.value)
    assert passes[0] in msg and '"modtile" on dimension 0' in msg and "holding the mod-tile distance for a store arm needs" in msg
    # and the same kernel is generated as before when the pool has room
    monkeypatch.setattr(KWA.KernelWriterAssembly, "modTileDistHold", real)
    assert _emit(gfx950_iim, assembler, _BOTH_ODD_2W) == hoisted


def test_modtile_distance_hold_is_taken_before_the_batches_are_sized(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    """The store sizes its batches from the sgprs left under the cap, so the hold is in the pool by then.

    With exactly as many sgprs left as the hold needs, the arm is generated (the batch is sized from what
    remains); with one fewer the kernel fails with the scheme's error, not with a batch that overflows.
    """
    import tensilelite.KernelWriterAssembly as KWA
    import tensilelite.AsmStoreState as ASS
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "modtile")
    real = KWA.KernelWriterAssembly.modTileDistHold
    order = []
    def hold(self):
        order.append("hold")
        real(self)
        order.append(sorted(self.states.modTileDist))
    realInit = ASS.StoreState.__init__
    def storeState(self, writer, *args, **kwargs):
        order.append("size")
        return realInit(self, writer, *args, **kwargs)
    monkeypatch.setattr(KWA.KernelWriterAssembly, "modTileDistHold", hold)
    monkeypatch.setattr(ASS.StoreState, "__init__", storeState)
    _emit(gfx950_iim, assembler, _BOTH_ODD_2W)
    arms = [order[i:i + 3] for i in range(0, len(order), 3)]
    assert arms and all(arm == ["hold", [0, 1], "size"] for arm in arms), arms

    def leave(spare):
        def tight(self):
            cap = self.states.regCaps["MaxSgpr"]
            fill = []
            while self.sgprPool.size() < cap - spare or self.sgprPool.available() > spare:
                fill.append(self.sgprPool.checkOut(1, "fill", preventOverflow=False))
            try:
                real(self)
            finally:
                for f in fill:
                    self.sgprPool.checkIn(f)
        return tight
    monkeypatch.setattr(ASS.StoreState, "__init__", realInit)
    monkeypatch.setattr(KWA.KernelWriterAssembly, "modTileDistHold", leave(1))
    with pytest.raises(SSE.OddScaleSchemeError, match='"modtile" on dimension 1: holding the mod-tile distance for a store arm needs'):
        _emit(gfx950_iim, assembler, _BOTH_ODD_2W)
    monkeypatch.setattr(KWA.KernelWriterAssembly, "modTileDistHold", leave(2))
    assert "held for this store arm" in _emit(gfx950_iim, assembler, _BOTH_ODD_2W)


def test_modtile_distance_is_not_available_outside_a_store_arm(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    """There is no recompute-at-each-use form to fall into."""
    import tensilelite.KernelWriterAssembly as KWA
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "modtile")
    monkeypatch.setattr(KWA.KernelWriterAssembly, "modTileDistHold", lambda self: None)
    with pytest.raises(AssertionError, match="mod-tile distance of dimension 0 used outside a store arm"):
        _emit(gfx950_iim, assembler, _ODD_M5_2W)


def test_modtile_distance_hold_does_not_touch_the_other_modes(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    for mode in (None, "perm"):
        if mode is None:
            monkeypatch.delenv(SSE.ODD_SCALE_MODE_ENV, raising=False)
        else:
            monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, mode)
        assert "mod tile" not in _emit(gfx950_iim, assembler, _BOTH_ODD_2W)


# ---------------------------------------------------------------------------
# The partition the main loop is scheduled with
# ---------------------------------------------------------------------------
def _partition_of(monkeypatch, gfx950_iim, assembler, mi, mode, **over):
    """(chosen partition, candidates passed over) of the kernel's main loop, from the writer's state.

    The partition is chosen when the loop is scheduled; whether the rest of the kernel (the store) then fits
    this test template's registers is not what is pinned here, so a later error code is let through.
    """
    import tensilelite.KernelWriterAssembly as KWA
    seen = []
    real = KWA.KernelWriterAssembly.kernelBodySubtile
    def body(self, *args, **kwargs):
        try:
            return real(self, *args, **kwargs)
        finally:
            seen.append((self.states.subtilePartition, self.states.subtilePartitionsPassedOver))
    with monkeypatch.context() as m:
        m.setattr(KWA.KernelWriterAssembly, "kernelBodySubtile", body)
        try:
            _emit_with(m, gfx950_iim, assembler, mi, mode, None, **over)
        except AssertionError as ex:
            assert "codegen failed (err=-2)" in str(ex)
    assert len(seen) == 1
    return seen[0]


_T13x5 = [16, 16, 128, 1, 1, 13, 5, 2, 2]     # MT416x160
_T5x13 = [16, 16, 128, 1, 1, 5, 13, 2, 2]     # MT160x416


@pytest.mark.parametrize("mi,mode,over,partition,passedOver", [
    # 13 tiles on two waves next to 5 (DepthU 256): 8 + 5 in every scheme combination
    (_T13x5, "modtile", _DU256, (8, 5), ["13 x 5: 308 vgprs + 2 scratch, 229 available", "12 x 5: 285 vgprs + 2 scratch, 229 available",
                                         "10 x 5: 253 vgprs + 2 scratch, 229 available"]),
    (_T5x13, "modtile", _DU256, (5, 8), ["5 x 13: 308 vgprs + 2 scratch, 229 available", "5 x 12: 285 vgprs + 2 scratch, 229 available",
                                         "5 x 10: 253 vgprs + 2 scratch, 229 available"]),
    (_T13x5, "modtile,perm", _DU256, (8, 5), ["13 x 5: 308 vgprs + 2 scratch, 231 available", "12 x 5: 285 vgprs + 2 scratch, 231 available",
                                              "10 x 5: 253 vgprs + 2 scratch, 231 available"]),
    (_T5x13, "modtile,perm", _DU256, (5, 8), ["5 x 13: 308 vgprs + 2 scratch, 231 available", "5 x 12: 286 vgprs + 2 scratch, 231 available",
                                              "5 x 10: 254 vgprs + 2 scratch, 231 available"]),
    (_T13x5, "perm,modtile", _DU256, (8, 5), ["13 x 5: 308 vgprs + 2 scratch, 231 available", "12 x 5: 286 vgprs + 2 scratch, 231 available",
                                              "10 x 5: 254 vgprs + 2 scratch, 231 available"]),
    (_T5x13, "perm,modtile", _DU256, (5, 8), ["5 x 13: 308 vgprs + 2 scratch, 231 available", "5 x 12: 285 vgprs + 2 scratch, 231 available",
                                              "5 x 10: 253 vgprs + 2 scratch, 231 available"]),
    (_T13x5, "perm", _DU256, (8, 5), ["13 x 5: 308 vgprs + 2 scratch, 233 available", "12 x 5: 286 vgprs + 2 scratch, 233 available",
                                      "10 x 5: 254 vgprs + 2 scratch, 233 available"]),
    # ordinary cases: per-tile reads, an even kernel, a dimension in one piece, the dual-period forced split
    (_T13x5, None, _DU256, (7, 5), ["13 x 5: 324 vgprs, 231 available"]),
    ([16, 16, 128, 1, 1, 8, 8, 2, 2], None, _DU256, (8, 4), ["8 x 8: 272 vgprs, 239 available"]),
    (_ODD_M7_2W, "modtile", _DU256, (7, 4), ["7 x 8: 256 vgprs, 236 available"]),
    (_ODD_M13, "modtile", _DU256, (8, 4), ["13 x 4: 290 vgprs + 2 scratch, 237 available", "12 x 4: 268 vgprs + 2 scratch, 237 available",
                               "10 x 4: 236 vgprs + 2 scratch, 237 available"]),
    (_ODD_M5_2W, "modtile", {}, (3, 2), []),
    (_ODD_M9_2W, "modtile", {}, (5, 4), []),
])
def test_chosen_partition_is_recorded(_gp_gfx950, gfx950_iim, assembler, monkeypatch, mi, mode, over, partition, passedOver):
    """The partition a kernel is scheduled with, and every candidate passed over on the way, are on the writer's state."""
    chosen, skipped = _partition_of(monkeypatch, gfx950_iim, assembler, mi, mode, **over)
    assert chosen == partition
    assert list(skipped) == passedOver


def test_a_candidate_that_does_not_converge_is_recorded(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    """A piece-list candidate whose register assignment does not repeat is skipped, and says so."""
    import tensilelite.Components.Subtile.Kernel as SK
    real = SK.LogicalScheduler.build
    def build(self, *args, **kwargs):
        if isinstance(self.config.partitionSizeM, list):
            raise SK.ScheduleNotConverged("made not to converge")
        return real(self, *args, **kwargs)
    monkeypatch.setattr(SK.LogicalScheduler, "build", build)
    _only_piece_lists_fit(monkeypatch)
    with pytest.raises(SSE.OddScaleSchemeError, match=r"tried .*\[6, 7\] x 5: made not to converge"):
        _partition_of(monkeypatch, gfx950_iim, assembler, _T13x5, "modtile", **_DU256)


def test_unsupported_marks_of_an_abandoned_register_assignment_are_dropped():
    """The free-list assignment is tried twice; a mark made by the abandoned first attempt does not survive it."""
    import tensilelite.Components.Subtile.LogicalScheduler as LS
    sched = LS.LogicalScheduler.__new__(LS.LogicalScheduler)
    sched._partitions = []
    sched.scalePermUnsupported = {"SB"}
    calls = []
    def attempt(pad_short_partitions):
        calls.append(pad_short_partitions)
        if not pad_short_partitions:
            sched.scalePermUnsupported.add("SA")     # what the attempt that does not converge leaves behind
            return False
        return True
    sched._assign_vgpr_tiles_free_list_pass = attempt
    sched._assign_vgpr_tiles_free_list()
    assert calls == [False, True]
    assert sched.scalePermUnsupported == {"SB"}


# ---------------------------------------------------------------------------
# Scale registers of a group-read dimension: one per tile pair
# ---------------------------------------------------------------------------
def _scale_register_peaks(monkeypatch, gfx950_iim, assembler, mi, mode, **over):
    """{tensor: number of scale register tiles the main loop's schedule allocates}."""
    import tensilelite.Components.Subtile.LogicalScheduler as LS
    seen = []
    real = LS.LogicalScheduler.allocVgprTiles
    def alloc(self, *args, **kwargs):
        seen.append({t: self.tile_peaks.get(t, 0) for t in ("SA", "SB")})
        return real(self, *args, **kwargs)
    with monkeypatch.context() as m:
        m.setattr(LS.LogicalScheduler, "allocVgprTiles", alloc)
        src = _emit_with(m, gfx950_iim, assembler, mi, mode, None, **over)
    assert len(seen) == 1
    return seen[0], src


@pytest.mark.parametrize("mi,mode,over,peaks", [
    (_ODD_M5_2W, "perm", {}, {"SA": 3, "SB": 2}),           # 5 tiles: three pair dwords; the even N side: two
    (_ODD_M5_2W, "modtile", {}, {"SA": 3, "SB": 2}),        # two pair dwords and the mod tile
    (_BOTH_ODD_2W, "modtile", {}, {"SA": 3, "SB": 3}),
    (_ODD_M9_2W, "perm", {}, {"SA": 5, "SB": 4}),           # two partitions, one read event: one set
    (_ODD_M5_2W, None, {}, {"SA": 5, "SB": 2}),             # per-tile reads: one register per tile
])
def test_group_read_dimension_has_one_scale_register_per_pair(_gp_gfx950, gfx950_iim, assembler, monkeypatch, mi, mode, over, peaks):
    got, src = _scale_register_peaks(monkeypatch, gfx950_iim, assembler, mi, mode, **over)
    assert got == peaks
    if mode is not None:
        # every register the reads fill is an MFMA operand: none is idle
        body = _regions(src)["MAINLOOP_C0"]
        filled = set(re.findall(r"ds_read_b32 (v\d+), v\d+ offset:\d+\s*// scaleMXSA\[", body))
        used = {m.group(1) for m in _MFMA.finditer(body)}
        assert len(filled) == peaks["SA"] and filled <= used


def test_piece_end_keeps_a_register_for_the_group_behind_it(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    """ "perm" on a dimension read in pieces: the odd tile that ends the first piece has its own register (LogicalScheduler._reg_tile)."""
    import tensilelite.Components.Subtile.LogicalScheduler as LS
    seen = []
    real = LS.LogicalScheduler.allocVgprTiles
    def alloc(self, *args, **kwargs):
        seen.append((self.config.partitionSizeM, sorted(self._scale_piece_end_tiles("SA")),
                     sorted({self._reg_tile("SA", t) for t in range(self.config.numMFMATilesM)})))
        return real(self, *args, **kwargs)
    monkeypatch.setattr(LS.LogicalScheduler, "allocVgprTiles", alloc)
    src = _emit_with(monkeypatch, gfx950_iim, assembler, [16, 16, 128, 1, 1, 11, 4, 1, 2], "perm", None, **_DU256)
    (cut, ends, keys), = seen
    assert cut == 10 and ends == [9] and keys == [0, 2, 4, 6, 8, 9, 10]
    body = _regions(src)["MAINLOOP_C0"]
    events = _piece_events(body, "MXSA")
    behind = [b for _, b in events if b is not None]
    assert behind and all(b not in regs for regs, b in events if b is not None)
