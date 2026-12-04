# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Scale modes for odd MIWaveTile on the mxfp8 subtile path (gfx950).

An odd per-wave MMA-tile count lets a wave or workgroup start in the second
half of a 32-row scale swizzle group (start parity p).  The generator-internal
mode (TENSILE_ODD_SCALE_MODE, default "pertile") selects how that is resolved;
see SubtileScaleEmit.requestedOddScaleMode.

  pertile  one byte-rotated ds_read_b32 per tile (test_subtile_mxfp8_odd_wavetile.py)
  perm     one aligned ds_read_b32 per tile pair, then one in-place v_perm_b32
           per register; tile t then uses register t//2, byte t%2 + 2*phase
  bodies   the same aligned reads and no fix-up: the scaled loop sections are
           emitted once per start-parity combination and each wave branches to
           its copy, where tile t uses register (t+p)//2, byte (t+p)%2 + 2*phase

These tests pin:
  * a pure-Python model of the permute: for every odd tile count and both
    parities each tile ends up at the byte the even operand rule selects;
  * the selector constants and the mode selection (default, per dimension,
    fall back for one-tile dimensions);
  * the emitted structure: aligned group reads through one address register,
    exactly one fix-up per read emission, none in loop copies that do not
    read, the MFMA operand rule, the two parity sources (per-wave vgpr,
    workgroup sgpr), the single-period placement at the first consumer, and
    the fall back to per-tile reads when the odd dimension is partitioned.
"""

import importlib.util
import os
import re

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


@pytest.mark.parametrize("numTiles", [1, 3, 5, 7, 9, 11, 13, 15])
@pytest.mark.parametrize("firstTile", [0, 1, 6, 7, 9, 18])
def test_bodies_model_operand_rule(numTiles, firstTile):
    """Aligned group reads, no fix-up: in the copy for parity p tile t is at register (t+p)//2, byte (t+p)%2 + 2*phase."""
    parity, firstGroup = firstTile & 1, firstTile >> 1
    regs = [_group_dword(_scale, firstGroup + i) for i in range((numTiles + 1) // 2)]
    for t in range(numTiles):
        for phase in (0, 1):
            pos = t + parity
            assert pos // 2 < len(regs)
            assert regs[pos // 2].to_bytes(4, "little")[pos % 2 + 2 * phase] == _scale(firstTile + t, phase)
    if numTiles > 1 or parity:
        # the other parity's copy reads a different tile's scale somewhere
        wrong = 1 - parity
        assert any(regs[min((t + wrong) // 2, len(regs) - 1)].to_bytes(4, "little")[(t + wrong) % 2]
                   != _scale(firstTile + t, 0) for t in range(numTiles))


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
            "ProblemType": pt or {"TransposeA": True, "TransposeB": False}}


def test_default_mode_is_pertile(monkeypatch):
    monkeypatch.delenv(SSE.ODD_SCALE_MODE_ENV, raising=False)
    assert SSE.requestedOddScaleMode(_kernel((5, 5)), 0) == "pertile"
    assert SSE.requestedOddScaleMode(_kernel((5, 5)), 1) == "pertile"


def test_mode_is_per_dimension_and_only_for_three_or_more_odd_tiles(monkeypatch):
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "perm")
    assert SSE.requestedOddScaleMode(_kernel((5, 4)), 0) == "perm"
    assert SSE.requestedOddScaleMode(_kernel((5, 4)), 1) == "pertile"   # even: no parity
    assert SSE.requestedOddScaleMode(_kernel((1, 3)), 0) == "pertile"   # one tile keeps its single read
    assert SSE.requestedOddScaleMode(_kernel((1, 3)), 1) == "perm"
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "pertile,perm")
    assert SSE.requestedOddScaleMode(_kernel((5, 5)), 0) == "pertile"
    assert SSE.requestedOddScaleMode(_kernel((5, 5)), 1) == "perm"


def test_unknown_mode_is_an_error(monkeypatch):
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "permute")
    with pytest.raises(ValueError):
        SSE.requestedOddScaleMode(_kernel((5, 5)), 0)


def test_one_tile_dimensions_are_switched_separately(monkeypatch):
    monkeypatch.delenv(SSE.ODD_SCALE_MODE_ENV, raising=False)
    monkeypatch.setenv(SSE.ODD_SCALE_ONE_TILE_MODE_ENV, "perm")
    assert SSE.requestedOddScaleMode(_kernel((1, 5)), 0) == "perm"
    assert SSE.requestedOddScaleMode(_kernel((1, 5)), 1) == "pertile"   # governed by the other variable
    assert SSE.requestedOddScaleMode(_kernel((1, 4)), 1) == "pertile"
    monkeypatch.setenv(SSE.ODD_SCALE_ONE_TILE_MODE_ENV, "pertile,perm")
    assert SSE.requestedOddScaleMode(_kernel((1, 1)), 0) == "pertile"
    assert SSE.requestedOddScaleMode(_kernel((1, 1)), 1) == "perm"
    monkeypatch.setenv(SSE.ODD_SCALE_ONE_TILE_MODE_ENV, "remap")
    with pytest.raises(ValueError):
        SSE.requestedOddScaleMode(_kernel((1, 1)), 0)


def test_bodies_mode_selection(monkeypatch):
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "bodies")
    monkeypatch.setenv(SSE.ODD_SCALE_ONE_TILE_MODE_ENV, "bodies")
    assert SSE.requestedOddScaleMode(_kernel((5, 4)), 0) == "bodies"
    assert SSE.requestedOddScaleMode(_kernel((5, 4)), 1) == "pertile"
    assert SSE.requestedOddScaleMode(_kernel((1, 1)), 1) == "bodies"
    k = _kernel((5, 5))
    k["PrefetchAcrossPersistent"] = 1     # its per-NLL injection is not duplicated per body
    assert SSE.requestedOddScaleMode(k, 0) == "pertile"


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


def _fixups(text, tc):
    return [(int(m.group(6)), m.group(1), m.group(2), m.group(3), m.group(4))
            for m in _FIX.finditer(text) if m.group(5) == tc]


def _check_region(text, tc, numTiles):
    """A region that reads tc's scales fixes them once, right after the reads; one that does not, never."""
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
    assert max(readLines) < min(fixLines) and max(fixLines) < firstMfma
    assert any(max(readLines) < w < min(fixLines) for w in waitLines), "reads must have returned"
    pairReg = {g: dst for g, dst, _, _, _ in _fixups(body, "MXSA")}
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
    assert "not supported for this schedule" not in src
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


def test_perm_falls_back_when_the_schedule_cannot_serve_it(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    """A schedule that reports the dimension as unsupported gets per-tile reads (no kernel in the pool needs it)."""
    monkeypatch.delenv(SSE.ODD_SCALE_MODE_ENV, raising=False)
    ref = _emit(gfx950_iim, assembler, _ODD_M13, **_DU256)
    import tensilelite.Components.Subtile.LogicalScheduler as LS
    real = LS.LogicalScheduler._attach_scale_fix_ops
    def refuse(self):
        real(self)
        self.scalePermUnsupported.update(self.config.scalePermTensors)
    monkeypatch.setattr(LS.LogicalScheduler, "_attach_scale_fix_ops", refuse)
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "perm")
    src = _emit(gfx950_iim, assembler, _ODD_M13, **_DU256)
    assert "v_perm_b32" not in src
    assert "odd scale mode perm not supported for this schedule" in src
    assert {w for w, _, _ in _scale_reads(src, "MXSA")} == {"tile"}
    assert len({r for _, _, r in _scale_reads(src, "MXSA")}) == 2
    # same per-tile reads as the default kernel
    count = lambda s: len(re.findall(r"// scaleMXSA\[tile\d+,", s))
    assert count(src) == count(ref)
    # and "modtile" on a single-wave dimension ends there too: modtile -> perm -> per-tile reads
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "modtile")
    assert _emit(gfx950_iim, assembler, _ODD_M13, **_DU256) == src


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
# "bodies": one copy of the scaled loop sections per start-parity combination.
# ---------------------------------------------------------------------------
def _bodies(src):
    """Text of each scale body of the main/exit section and of the tail, by index."""
    main = {int(m.group(1)): m.group(2) for m in re.finditer(
        r"/\* scale body (\d): \{[^}]*\} \*/\n(.*?)(?=/\* scale body \d: |label_SkipToEnd:)", src, re.S)}
    tail = {int(m.group(1)): m.group(2) for m in re.finditer(
        r"/\* TAILLOOP scale body (\d): \{[^}]*\} \*/\n(.*?)(?=/\* TAILLOOP scale body \d: |label_TailScaleBodyJoin:)", src, re.S)}
    return main, tail


def _operands(text):
    """{(a, b, phase): (scaleA reg, scaleB reg, selA, selB)} of a body's first MFMA per tile and phase."""
    out = {}
    for m in _MFMA.finditer(text):
        out.setdefault((int(m.group(7)), int(m.group(8)), m.group(5)), (m.group(1), m.group(2), m.group(3), m.group(4)))
    return out


def _masked(text):
    text = re.sub(r"_SP\d", "", text)
    text = re.sub(r"(v_mfma_scale\S* \S+ \S+ \S+ \S+) v\d+, v\d+ op_sel:\[\d,\d\]", r"\1 <scale>", text)
    lines = [l.split("//")[0].rstrip() for l in text.splitlines() if "// scale body" not in l]
    return [l for l in lines if l]      # without the branch that ends every copy but the last


def test_bodies_structure_one_odd_dimension_multi_wave(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "bodies")
    src = _emit(gfx950_iim, assembler, _ODD_M5_2W)
    assert "v_perm_b32" not in src
    # aligned group reads through one address register, as for "perm"
    assert sorted({(w, i) for w, i, _ in _scale_reads(src, "MXSA")}) == [("group", 0), ("group", 1), ("group", 2)]
    assert len({r for _, _, r in _scale_reads(src, "MXSA")}) == 1
    main, tail = _bodies(src)
    assert sorted(main) == [0, 1] and sorted(tail) == [0, 1]
    # the copies differ only in MFMA scale operands and label names
    assert _masked(main[0]) == _masked(main[1]) and _masked(tail[0]) == _masked(tail[1])
    # dispatch: main entry, both preloop exits and the tail; several waves in M -> the wave index
    for label in ("label_ScaleBodyMainEntry:", "label_SkipToNGLL:", "label_SkipToNLL:",
                  "label_LoopBeginL_SP0:", "label_LoopBeginL_SP1:", "label_SkipToNGLL_SP1:", "label_SkipToNLL_SP1:",
                  "label_TailScaleBody_SP1:", "label_TailScaleBodyJoin:"):
        assert src.count("\n" + label) == 1, label
    assert "sgprScaleByteOffMXSA" not in src
    assert re.search(r"v_readfirstlane_b32 s\d+, v\[vgprSerial\]\s*// scaleMXSA: this wave's first Serial\n"
                     r"s_bitcmp1_b32 s\d+, 6\s", src)
    # operand rule: copy p reads tile t from the register of group (t+p)//2, byte (t+p)%2
    groupReg = {i: m.group(1) for m in _READ.finditer(main[0]) if m.group(4) == "MXSA" for i in [int(m.group(6))]}
    assert sorted(groupReg) == [0, 1, 2]
    for p in (0, 1):
        ops = _operands(main[p])
        assert {a for a, _, _ in ops} == set(range(5))
        for (a, b, phase), (sa, sb, selA, selB) in ops.items():
            assert sa == groupReg[(a + p) // 2] and selA == str((a + p) % 2), (p, a)
            assert selB == str(b % 2)
        topsA = {(a, phase): v[0] for (a, b, phase), v in _operands(tail[p]).items()}
        assert topsA, "tail body %d has MFMAs" % p


def test_bodies_single_wave_dispatches_on_the_workgroup_parity(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "bodies")
    src = _emit(gfx950_iim, assembler, _ODD_M5_1W)
    main, tail = _bodies(src)
    assert sorted(main) == [0, 1] and sorted(tail) == [0, 1]
    assert len(re.findall(r"s_bitcmp1_b32 s\[sgprScaleByteOffMXSA\], 0", src)) == 4   # NGLL, NLL, main, tail
    assert "this wave's first Serial" not in src


def test_bodies_both_dimensions_give_four_copies(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "bodies")
    src = _emit(gfx950_iim, assembler, _BOTH_ODD_2W)
    main, tail = _bodies(src)
    assert sorted(main) == [0, 1, 2, 3] and sorted(tail) == [0, 1, 2, 3]
    regA = {int(m.group(6)): m.group(1) for m in _READ.finditer(main[0]) if m.group(4) == "MXSA"}
    regB = {int(m.group(6)): m.group(1) for m in _READ.finditer(main[0]) if m.group(4) == "MXSB"}
    for q in range(4):
        assert _masked(main[q]) == _masked(main[0])
        pA, pB = q & 1, q >> 1
        for (a, b, phase), (sa, sb, selA, selB) in _operands(main[q]).items():
            assert (sa, selA) == (regA[(a + pA) // 2], str((a + pA) % 2))
            assert (sb, selB) == (regB[(b + pB) // 2], str((b + pB) % 2))
    # B parity is bit 7 of Serial with two waves in M (wave = waveM + 2 * waveN)
    assert re.search(r"// scaleMXSB: this wave's first Serial\ns_bitcmp1_b32 s\d+, 7\s", src)


def test_bodies_partitioned_dimension_dual_period(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "bodies")
    src = _emit(gfx950_iim, assembler, _ODD_M9_2W)
    main, _ = _bodies(src)
    regA = {int(m.group(6)): m.group(1) for m in _READ.finditer(main[0]) if m.group(4) == "MXSA"}
    assert sorted(regA) == [0, 1, 2, 3, 4]
    for p in (0, 1):
        ops = _operands(main[p])
        assert {a for a, _, _ in ops} == set(range(9))
        for (a, b, phase), (sa, _sb, selA, _selB) in ops.items():
            assert (sa, selA) == (regA[(a + p) // 2], str((a + p) % 2))


def test_bodies_one_tile_single_period_16x16(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    monkeypatch.delenv(SSE.ODD_SCALE_MODE_ENV, raising=False)
    monkeypatch.setenv(SSE.ODD_SCALE_ONE_TILE_MODE_ENV, "bodies")
    src = _emit(gfx950_iim, assembler, _SKINNY_SQ, **_DU256)
    assert "v_perm_b32" not in src
    main, tail = _bodies(src)
    assert sorted(main) == [0, 1, 2, 3] and sorted(tail) == [0, 1, 2, 3]
    for q in range(4):
        assert _masked(main[q]) == _masked(main[0])
        sels = {(m.group(3), m.group(4)) for m in _MFMA.finditer(main[q])}
        assert sels == {(str(q & 1), str(q >> 1))}, "body %d reads byte p of the aligned dword" % q
    # one aligned read per dimension and body, through an address without the parity
    assert "byte-rotated LR" not in src


def test_bodies_falls_back_when_the_odd_dimension_is_partitioned(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "bodies")
    src = _emit(gfx950_iim, assembler, _ODD_M13, **_DU256)
    assert "scale body" not in src and "_SP0" not in src
    assert "odd scale mode bodies not supported for this schedule" in src
    assert {w for w, _, _ in _scale_reads(src, "MXSA")} == {"tile"}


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


def test_modtile_mode_selection(monkeypatch):
    from tensilelite.Common.DataType import DataType
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "modtile")
    monkeypatch.delenv(SSE.ODD_SCALE_ONE_TILE_MODE_ENV, raising=False)
    def k(waveTile, waveGroup, dual=True, dest="b"):
        d = _kernel(waveTile, {"TransposeA": True, "TransposeB": False, "DestDataType": DataType(dest),
                               "MXBlockA": 32, "MXBlockB": 32})
        d.update({"MIWaveGroup": list(waveGroup), "_DualPeriodMXFP8": dual})
        return d
    assert SSE.requestedOddScaleMode(k((5, 4), (2, 2)), 0) == "modtile"
    assert SSE.modTileDim(k((5, 4), (2, 2)), 0) == (2, 5) and SSE.modTileDim(k((5, 4), (2, 2)), 1) is None
    # where "modtile" does not apply the dimension continues with "perm" (aligned reads)
    assert SSE.requestedOddScaleMode(k((5, 5), (1, 4)), 0) == "perm"         # one wave in M
    assert SSE.modTileDim(k((5, 5), (1, 4)), 0) is None
    assert SSE.requestedOddScaleMode(k((5, 5), (1, 4)), 1) == "modtile"
    assert SSE.requestedOddScaleMode(k((5, 4), (2, 2), dual=False), 0) == "modtile"
    # a schedule that cannot serve the mode withdraws it, for that kernel and dimension only
    kw = k((5, 5), (2, 2), dual=False)
    try:
        SSE.resetModTileWithdrawn(kw, {0})
        assert SSE.requestedOddScaleMode(kw, 0) == "perm" and SSE.modTileDim(kw, 0) is None
        assert SSE.requestedOddScaleMode(kw, 1) == "modtile"
        assert SSE.requestedOddScaleMode(k((5, 5), (2, 2), dual=False), 0) == "modtile"
    finally:
        SSE.resetModTileWithdrawn()
    assert SSE.requestedOddScaleMode(kw, 0) == "modtile"
    # destinations: bf16, half and float32 stores address the mod tile; any other continues with "perm"
    for dest, mode in (("b", "modtile"), ("h", "modtile"), ("s", "modtile"), ("F8", "perm"), ("d", "perm")):
        assert SSE.requestedOddScaleMode(k((5, 4), (2, 2), dest=dest), 0) == mode, dest
    assert SSE.modTileDim(k((5, 4), (2, 2), dest="s"), 0) == (2, 5)
    kp = k((5, 4), (2, 2))
    kp["PrefetchAcrossPersistent"] = 1
    assert SSE.requestedOddScaleMode(kp, 0) == "perm" and SSE.modTileDim(kp, 0) is None
    assert SSE.requestedOddScaleMode(k((5, 4), (2, 2)), 1) == "pertile"      # even: no parity
    monkeypatch.delenv(SSE.ODD_SCALE_MODE_ENV)
    assert SSE.modTileDim(k((5, 4), (2, 2)), 0) is None


def test_modtile_chain_one_tile_dimension(monkeypatch):
    """A one-tile dimension follows "modtile" with the one-tile "perm" variant unless its own switch is set."""
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "modtile")
    monkeypatch.delenv(SSE.ODD_SCALE_ONE_TILE_MODE_ENV, raising=False)
    assert SSE.requestedOddScaleMode(_kernel((1, 4)), 0) == "perm"
    assert SSE.requestedOddScaleMode(_kernel((1, 1)), 0) == "perm"
    assert SSE.requestedOddScaleMode(_kernel((1, 1)), 1) == "perm"
    # an explicit value of the one-tile switch wins, per dimension
    for explicit in ("pertile", "bodies", "perm"):
        monkeypatch.setenv(SSE.ODD_SCALE_ONE_TILE_MODE_ENV, explicit)
        assert SSE.requestedOddScaleMode(_kernel((1, 4)), 0) == explicit
    monkeypatch.setenv(SSE.ODD_SCALE_ONE_TILE_MODE_ENV, "pertile,perm")
    assert SSE.requestedOddScaleMode(_kernel((1, 1)), 0) == "pertile"
    assert SSE.requestedOddScaleMode(_kernel((1, 1)), 1) == "perm"
    # only "modtile" pulls the one-tile dimension along; the other modes leave it on its own switch
    monkeypatch.delenv(SSE.ODD_SCALE_ONE_TILE_MODE_ENV)
    for other in ("perm", "bodies", "pertile", "remap"):
        monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, other)
        assert SSE.requestedOddScaleMode(_kernel((1, 5)), 0) == "pertile"
    # an unknown main mode is still an error, also when only a one-tile dimension looks at it
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "permute")
    with pytest.raises(ValueError):
        SSE.requestedOddScaleMode(_kernel((1, 4)), 0)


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
                            ("modtile,bodies", ("perm", "bodies")), ("perm,modtile", ("perm", "perm")),
                            ("modtile,perm", ("perm", "perm")), ("pertile,perm", ("pertile", "perm")),
                            ("perm,pertile", ("perm", "pertile")), ("remap,modtile", ("pertile", "perm"))):
        monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, setting)
        assert (SSE.requestedOddScaleMode(one, 0), SSE.requestedOddScaleMode(one, 1)) == expect, setting
    multi = k((5, 5), (2, 2))
    for setting, expect in (("modtile,pertile", ("modtile", "pertile")), ("perm,modtile", ("perm", "modtile")),
                            ("modtile,perm", ("modtile", "perm"))):
        monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, setting)
        assert (SSE.requestedOddScaleMode(multi, 0), SSE.requestedOddScaleMode(multi, 1)) == expect, setting
    # one-tile dimensions: only the dimension whose main mode is "modtile" follows
    skinny = k((1, 1), (2, 2))
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "modtile,perm")
    assert (SSE.requestedOddScaleMode(skinny, 0), SSE.requestedOddScaleMode(skinny, 1)) == ("perm", "pertile")
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "pertile,modtile")
    assert (SSE.requestedOddScaleMode(skinny, 0), SSE.requestedOddScaleMode(skinny, 1)) == ("pertile", "perm")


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


def test_modtile_falls_back_to_perm_on_a_single_wave_dimension(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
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
    # a dimension "modtile" serves is not touched by the chain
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


def test_withdrawn_modtile_continues_with_perm(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    e = lambda mi, mode=None, oneTile=None, **over: _emit_with(monkeypatch, gfx950_iim, assembler, mi, mode, oneTile, **over)
    refPerm = e(_ODD_M7_2W, "perm", **_DU256)
    assert _fixups(refPerm, "MXSA")
    # A schedule that cannot serve "modtile": it is withdrawn and the kernel generated again, with "perm".
    import tensilelite.Components.Subtile.Kernel as SK
    real = SK.finalizeOddScaleMode
    calls = []
    def refuse(refused):
        def f(writer, kernel, ti_, supported):
            if ti_.tc == "MXSA":
                calls.append(ti_.scaleMode)
            return real(writer, kernel, ti_, supported and ti_.scaleMode not in refused)
        return f
    monkeypatch.setattr(SK, "finalizeOddScaleMode", refuse(("modtile",)))
    assert e(_ODD_M7_2W, "modtile", **_DU256) == refPerm, "withdrawn: the perm kernel"
    assert calls == ["modtile", "perm"] and SSE._modTileWithdrawn[0] is None
    monkeypatch.setattr(SK, "finalizeOddScaleMode", real)
    # a single-wave dimension the single-period schedule reads in pieces: "perm", with the dimension cut at an even tile
    part = [16, 16, 128, 1, 1, 11, 4, 1, 2]
    src = e(part, "modtile", **_DU256)
    assert src == e(part, "perm", **_DU256)
    assert "not supported for this schedule" not in src and _fixups(src, "MXSA")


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
        assert "start-parity byte fix-up" not in src and "not supported for this schedule" not in src
        # the global read follows the ownership ...
        assert ("A: mod tile strip" in src) == ("MXSA" in tcs) and ("B: mod tile strip" in src) == ("MXSB" in tcs)
        if "MXSA" in tcs and dest == "s":
            # ... and the float32 element stores of the last M slot are moved onto the wave's mod tile and back
            assert src.count("address of the wave's mod tile") == src.count("back to the pair part's address") > 0
    # the loop is the bf16 kernel's: same scale reads and fix-ups
    fix = lambda text: re.findall(r"// (scaleMXS[AB]\[(?:group\d|modtile)[^\n]*)", _regions(text)["MAINLOOP_C0"])
    assert fix(e(_BOTH_ODD_2W, "modtile", ProblemType=pt)) == fix(e(_BOTH_ODD_2W, "modtile"))


def test_modtile_single_period(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "modtile")
    src = _emit(gfx950_iim, assembler, _ODD_M7_2W, **_DU256)
    assert "scaleMXSA[modtile]: byte fix-up" in src
    assert "not supported for this schedule" not in src
    # M partitioned (MT352x128): the cut is at an even tile and only the piece with the mod tile is fixed up
    part = _emit(gfx950_iim, assembler, [16, 16, 128, 1, 1, 11, 4, 2, 2], **_DU256)
    assert "scaleMXSA[modtile]: byte fix-up" in part
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "pertile")
    assert part != _emit(gfx950_iim, assembler, [16, 16, 128, 1, 1, 11, 4, 2, 2], **_DU256)


@pytest.mark.parametrize("mi,tc", [([16, 16, 128, 1, 1, 13, 5, 2, 2], "MXSA"), ([16, 16, 128, 1, 1, 5, 13, 2, 2], "MXSB")])
def test_modtile_single_period_cut_below_half(_gp_gfx950, gfx950_iim, assembler, monkeypatch, mi, tc):
    """13 tiles next to 5 (65 per wave): no cut with the larger piece first fits the registers; 6 + 7 does."""
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "modtile")
    src = _emit(gfx950_iim, assembler, mi, **_DU256)
    assert "not supported for this schedule" not in src and "start-parity byte fix-up" not in src
    assert "scaleMXSA[modtile]: byte fix-up" in src and "scaleMXSB[modtile]: byte fix-up" in src
    body = _regions(src)["MAINLOOP_C0"]
    # two read events: tiles 0..5 (three pair dwords), and tiles 6..12 (three pair dwords and the mod tile)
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


def test_modtile_distance_is_recomputed_when_the_sgpr_budget_is_exceeded(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    """A kernel whose store arms cannot spare the sgpr keeps the form that holds none."""
    import tensilelite.KernelWriterAssembly as KWA
    monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, "modtile")
    hoisted = _emit(gfx950_iim, assembler, _BOTH_ODD_2W)
    with monkeypatch.context() as m:
        m.setattr(KWA, "modTileDistHoistAllowed", lambda kernel: False)
        inline = _emit(gfx950_iim, assembler, _BOTH_ODD_2W)
    assert "held for this store arm" not in inline
    assert inline.count(_MOD_SERIAL) > hoisted.count(_MOD_SERIAL) > 0
    assert len(inline.splitlines()) > len(hoisted.splitlines())

    # Every sgpr up to the cap is in use when a store arm asks for the distance
    # register: holding it grows the pool past MaxSgpr.
    real = KWA.KernelWriterAssembly.modTileDistBegin
    passes = []
    def tight(self, kernel, module):
        if not KWA.modTileDistHoistAllowed(kernel):
            passes.append("inline")
            return real(self, kernel, module)
        passes.append("held")
        cap = self.states.regCaps["MaxSgpr"]
        fill = []
        while self.sgprPool.size() < cap or self.sgprPool.available() > 0:
            fill.append(self.sgprPool.checkOut(1, "fill", preventOverflow=False))
        try:
            real(self, kernel, module)
        finally:
            for f in fill:
                self.sgprPool.checkIn(f)
        assert self.sgprPool.size() > cap
    monkeypatch.setattr(KWA.KernelWriterAssembly, "modTileDistBegin", tight)
    src = _emit(gfx950_iim, assembler, _BOTH_ODD_2W)
    assert src == inline, "generated again without the held register"
    assert "held" in passes and passes[-1] == "inline" and "held" not in passes[passes.index("inline"):]
    assert SSE._modTileDistInline[0] is None, "the fallback is per kernel"
    # and the same kernel keeps the hoist when the pool has room
    monkeypatch.setattr(KWA.KernelWriterAssembly, "modTileDistBegin", real)
    assert _emit(gfx950_iim, assembler, _BOTH_ODD_2W) == hoisted


def test_modtile_distance_hold_does_not_touch_the_other_modes(_gp_gfx950, gfx950_iim, assembler, monkeypatch):
    import tensilelite.KernelWriterAssembly as KWA
    for mode in (None, "perm", "bodies"):
        if mode is None:
            monkeypatch.delenv(SSE.ODD_SCALE_MODE_ENV, raising=False)
        else:
            monkeypatch.setenv(SSE.ODD_SCALE_MODE_ENV, mode)
        src = _emit(gfx950_iim, assembler, _BOTH_ODD_2W)
        assert "mod tile" not in src
        with monkeypatch.context() as m:
            m.setattr(KWA, "modTileDistHoistAllowed", lambda kernel: False)
            assert _emit(gfx950_iim, assembler, _BOTH_ODD_2W) == src

