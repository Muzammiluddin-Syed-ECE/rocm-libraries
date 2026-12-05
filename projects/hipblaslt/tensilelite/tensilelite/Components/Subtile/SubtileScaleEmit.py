# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

################################################################################
# Scale GR/LR emit for MX scale factor operands (MXSA/MXSB).
#
# Scale factors use a simpler access pattern than data tiles:
#   GR: DTL with linear offset (serial * loadWidth), one buffer_load per wave
#   LR: ds_read_b32 per scale group (2 M-adjacent subtiles per group)
#
# Each function operates on a single tensor component (MXSA or MXSB),
# called once per scale operand.
#
# Uses ti.sharedVgprGROffset / ti.sharedVgprLROffset (compat properties)
# since MXScaleTilePair has gr=None, lr=None.
################################################################################

import math
import os

from rocisa.code import Module
from rocisa.container import DSModifiers, MUBUFModifiers, vgpr, sgpr, mgpr
from rocisa.instruction import (
    BufferLoadB128,
    DSLoadB32,
    SAddCU32, SAddU32, SSubU32, SLShiftLeftB32, SMovB32, SMulI32, SNop, SXorB32,
    VAddU32, VAndB32, VMovB32, VMulLOU32, VReadfirstlaneB32, VXorB32,
    VLShiftLeftB32, VLShiftRightB32,
)
from ...Common import isMxf4SubtilePath
from ...Common.ScaleAlphaVec import scaleAlphaVectorMode
from .SubtileGeometry import GRTag_TLU1


# ---------------------------------------------------------------------------
# Odd MIWaveTile: how the start parity of a scale swizzle group is resolved
# ---------------------------------------------------------------------------
#
# With an odd per-wave MMA-tile count n a wave (or the workgroup) can start in
# the second half of a 32-row scale swizzle group.  p is that runtime parity.
#
#   pertile  one ds_read_b32 per tile, byte-rotated by the address, MFMA byte
#            select fixed at 0.  n reads, half of them unaligned.
#   perm     the (n+1)/2 aligned group reads G[0..(n-1)/2] of the wave, then one
#            in-place v_perm_b32 per register, after which tile t uses register
#            t//2 and byte t%2 + 2*phase for both parities (the even rule):
#              R[i] = perm(src0=R[i+1], src1=R[i], sel),  ascending i,
#              sel  = SCALE_PERM_SEL_IDENTITY + p * SCALE_PERM_SEL_DELTA
#            (selector byte 0..3 picks a byte of src1, 4..7 of src0; the last
#            register uses itself as src0, its upper tile does not exist).
#
#   modtile  changes which tiles a wave owns in a dimension with W waves: wave
#            w takes the (n-1) tiles from w*(n-1) on, whole swizzle groups that
#            start on a group boundary, plus the single "mod" tile W*(n-1)+w;
#            the mod tiles of all waves sit together at the end of the
#            macrotile.  The pair part needs no parity handling at all; the
#            mod tile's group dword is read aligned through a second address
#            register and gets the one-register "perm" fix-up (waves with odd
#            w own the second half of the shared group).  The ownership is
#            realised in the global read (which rows a strip fetches), in the
#            store addresses and in the edge guards; the LDS layout, the data
#            local reads and the schedule are unchanged.  Destinations
#            bf16, half and float32 (the stores verified with it); not on N
#            for a problem type with an epilogue vector along N
#            (_modTileRefusal).
#
# The scheme of a dimension is a fixed function of the kernel and of two
# generator-internal switches (oddScaleScheme below).  It is decided once per
# kernel, before anything is emitted (KernelWriter._initKernel), and kept in
# the writer's per-kernel state, states.oddScaleScheme; nothing revises it.  A
# kernel whose schedule or registers cannot serve the decided scheme is an
# error (OddScaleSchemeError), never another scheme.
#
#   TENSILE_ODD_SCALE_MODE ("pertile" when unset; one value for both
#   dimensions, or "<A>,<B>") names the scheme of a dimension with 3 or more
#   odd tiles per wave.  "modtile" stands for the rule
#     several waves in the dimension  -> "modtile"
#     one wave in the dimension       -> "perm"
#     one tile per wave               -> the one-tile "perm" variant
#
#   TENSILE_ODD_SCALE_ONE_TILE_MODE (same syntax, values "pertile" and "perm")
#   names the scheme of a one-tile dimension (MIWaveTile 1, the 16-wide
#   tiles) and, where set, wins over the rule above.  Such a dimension has a
#   single register and its "pertile" form is one read, byte-late for a start
#   mid-group; it is switched separately so that it does not ride on the mode
#   of the other dimension.  Its "perm" form is the general one with a single
#   register: the aligned read, then R = perm(src0=R, src1=R, sel), which for
#   p=1 swaps the two tiles' bytes ([b1, b0, b3, b2]) so the tile sits at
#   bytes 0 and 2.
ODD_SCALE_MODES = ("pertile", "perm", "modtile")
# modes that read one aligned dword per tile pair
GROUP_READ_SCALE_MODES = ("perm", "modtile")
# modes of a one-tile dimension
ODD_SCALE_ONE_TILE_MODES = ("pertile", "perm")
ODD_SCALE_MODE_ENV = "TENSILE_ODD_SCALE_MODE"
ODD_SCALE_ONE_TILE_MODE_ENV = "TENSILE_ODD_SCALE_ONE_TILE_MODE"
SCALE_PERM_SEL_IDENTITY = 0x03020100
SCALE_PERM_SEL_DELTA = 0x03010301


class OddScaleSchemeError(Exception):
  """A kernel cannot be generated with the odd-tile scale scheme decided for it.

  Deliberately not a RuntimeError: the kernel writer turns those into an error
  code, and this is not a condition to continue from with another scheme.
  """


def modTileRequire(writer, condition, what: str):
  """A condition the code emitted for the "modtile" ownership relies on; when it does not hold, an error naming the kernel and `what` (the failure).

  What a kernel's parameters decide is refused before anything is emitted
  (_modTileRefusal); this is for what only the emission knows.  Not an
  assert: it has to hold under python -O as well.
  """
  if not condition:
    raise OddScaleSchemeError("%s: \"modtile\": %s" % (writer.states.kernelName, what))


def scalePermSelector(parity: int) -> int:
  """v_perm_b32 selector of the "perm" fix-up for start parity 0 or 1."""
  return SCALE_PERM_SEL_IDENTITY + parity * SCALE_PERM_SEL_DELTA


def _oddScaleModeSetting(env: str, allowed, dim: int):
  """Value of a mode switch for dimension dim, or None when the switch is not set."""
  raw = os.environ.get(env, "").strip().lower()
  if not raw:
    return None
  parts = [x.strip() for x in raw.split(",")]
  mode = parts[dim] if len(parts) > 1 else parts[0]
  if mode not in allowed or len(parts) > 2:
    raise ValueError("%s=%r: expected one of %s" % (env, raw, ", ".join(allowed)))
  return mode


def _modTileDestination(destDataType) -> bool:
  """Destination types whose store paths address a wave's mod tile (and are verified with it)."""
  return destDataType.isBFloat16() or destDataType.isHalf() or destDataType.isSingle()


def _epilogueVectorDims(problemType) -> set:
  """Dimensions (0 = M, 1 = N) along which the problem type's kernels read an epilogue vector (bias, ScaleAlphaVec, ScaleA/BVec)."""
  dims = set()
  for directions in (int(problemType.get("UseBias", 0)), scaleAlphaVectorMode(int(problemType.get("UseScaleAlphaVec", 0)))):
    dims.update(d for d in (0, 1) if directions & (1 << d))
  if problemType.get("UseScaleAB") == "Vector":
    dims.update((0, 1))
  return dims


def _modTileRefusal(kernel, dim: int):
  """Why dimension dim of this kernel cannot take the "modtile" ownership (a clause for the error), or None."""
  pt = kernel["ProblemType"]
  # The store has to address the mod tile: the 16-bit destinations (bf16,
  # half) store the last odd tile through the single-tile path, which builds
  # the mod tile's address itself; the element stores of the float32
  # destination, and every load of C, bias and ScaleAlphaVec, go through
  # KernelWriterAssembly.addStore / readInput, which move the address onto
  # the mod tile.  The 8-bit float destinations the problem types also allow
  # have not been run with it.
  dest = pt["DestDataType"]
  if not _modTileDestination(dest):
    return "the \"modtile\" stores are only verified for the bf16, half and float32 destinations, not %s" % dest
  # An epilogue vector indexed along a "modtile" dimension has to be read at
  # the mod tile's rows / columns.  Along M that is the address shift of
  # GlobalWriteBatch._modTileVectorDelta; along N there is no such shift (the
  # non-edge store reads the vector at "pair part + column offset", which is
  # another wave's columns: wrong results on the GPU).
  vectorDims = _epilogueVectorDims(pt)
  if dim == 1 and 1 in vectorDims:
    return ("the problem type reads an epilogue vector along N (UseBias=%s, UseScaleAlphaVec=%s, UseScaleAB=%s) and "
            "the read of a mod tile's columns is not implemented"
            % (pt.get("UseBias", 0), pt.get("UseScaleAlphaVec", 0), pt.get("UseScaleAB", 0)))
  if pt.get("UseScaleAB") == "Vector":
    return "the ScaleAVec read of a mod tile (UseScaleAB=Vector) has not been run"
  # The ownership is realised in the rows a global-read strip fetches, by the
  # row-major read with one offset register per strip
  # (SubtileGREmit._grComputeSubtileOffsets_legacy) and by nothing else.
  tc = "AB"[dim]
  if kernel.get("enableTDMA") or kernel.get("enableTDMB"):
    return "its global read (TDM) does not follow the ownership"
  from .Kernel import selectABGeometry    # (Kernel imports this module)
  if isinstance(selectABGeometry(kernel, tc).gr.tag, GRTag_TLU1):
    return "its global read does not follow the ownership (%s is read along the free dimension, %s)" % (tc, kernel["_ABTilePair%s" % tc])
  if dim == 1:
    # the store's column cursor (row pointers, SrdC / SrdD) steps onto the mod tile and back
    if len(kernel["PackedC1IndicesX"]) != 1:
      return "its store walks %d packed column indices, not one" % len(kernel["PackedC1IndicesX"])
    if kernel["CompactLoopStore"]:
      return "CompactLoopStore does not step its column cursor onto the mod tile"
  return None


def oddScaleScheme(kernel, dim: int) -> str:
  """Scale scheme of an odd MIWaveTile dimension (0 = M/A, 1 = N/B): a fixed function of the kernel and the switches.

    switch value      tiles per wave   waves in the dimension   scheme
    unset / pertile   any              any                      pertile
    perm              3 or more        any                      perm
    modtile           3 or more        2 or more                modtile
    modtile           3 or more        1                        perm
    modtile           1                any                      perm (the one-tile variant)
  A one-tile dimension looks at the one-tile switch first, and at the main
  switch only for "modtile" when its own is not set.  An even dimension has no
  start parity and is "pertile" whatever the switches say.
  """
  waveTiles = int(kernel["MIWaveTile"][dim])
  if waveTiles == 1:
    mode = _oddScaleModeSetting(ODD_SCALE_ONE_TILE_MODE_ENV, ODD_SCALE_ONE_TILE_MODES, dim)
    if mode is None and _oddScaleModeSetting(ODD_SCALE_MODE_ENV, ODD_SCALE_MODES, dim) == "modtile":
      mode = "perm"
  else:
    mode = _oddScaleModeSetting(ODD_SCALE_MODE_ENV, ODD_SCALE_MODES, dim)
  if mode is None or mode == "pertile" or waveTiles % 2 == 0:
    return "pertile"
  # Odd tiles are an mxfp8 feature (Solution validation); the MXFP4 path's
  # deferred address setup and staged stores know nothing of these schemes.
  if isMxf4SubtilePath(kernel):
    raise OddScaleSchemeError("the odd MIWaveTile scale scheme \"%s\" (dimension %d, %d tiles per wave) does not apply "
                              "to the MXFP4 subtile path" % (mode, dim, waveTiles))
  if mode == "modtile":
    if int(kernel["MIWaveGroup"][dim]) < 2:
      return "perm"       # the mod tiles are what several waves share
    refusal = _modTileRefusal(kernel, dim)
    if refusal:
      raise OddScaleSchemeError("%s=modtile: dimension %d has %d tiles on %d waves, but %s"
                                % (ODD_SCALE_MODE_ENV, dim, waveTiles, int(kernel["MIWaveGroup"][dim]), refusal))
  return mode


def oddScaleSchemes(kernel, kernelName: str = "") -> tuple:
  """Per dimension (M/A, N/B): the scale scheme of an odd MX scale dimension of a subtile kernel, else None.

  The one decision of a kernel; KernelWriter._initKernel stores it in
  states.oddScaleScheme and everything else reads it from there.
  """
  if not kernel.get("UseSubtileImpl"):
    return (None, None)
  pt = kernel["ProblemType"]
  try:
    return tuple(oddScaleScheme(kernel, dim)
                 if pt.get("MXBlock%s" % "AB"[dim], 0) and int(kernel["MIWaveTile"][dim]) % 2 == 1 else None
                 for dim in (0, 1))
  except OddScaleSchemeError as ex:
    raise OddScaleSchemeError("%s: %s" % (kernelName or "kernel", ex)) from ex


def modTileDim(writer, dim: int):
  """(waves, tiles per wave) when dimension dim of the kernel being written uses the "modtile" ownership, else None."""
  states = writer.states
  # Shared store and global-read paths ask this for every kernel; a writer
  # state without the decision is that of a kernel with no scheme.
  if getattr(states, "oddScaleScheme", (None, None))[dim] != "modtile":
    return None
  return int(states.kernel["MIWaveGroup"][dim]), int(states.kernel["MIWaveTile"][dim])


def usesGroupReadScaleScheme(writer) -> bool:
  """Does the kernel being written use a scheme other than the shipped per-tile reads on some dimension?"""
  return any(scheme in GROUP_READ_SCALE_MODES for scheme in getattr(writer.states, "oddScaleScheme", (None, None)))


def modTileOwnedTiles(waves: int, waveTiles: int, wave: int):
  """Macrotile tile indices wave `wave` owns, in slot order (pair part, then the mod tile)."""
  return [wave * (waveTiles - 1) + i for i in range(waveTiles - 1)] + [waves * (waveTiles - 1) + wave]


def modTileValidRows(waves: int, waveTiles: int, wave: int, valid: int, tileRows: int = 16) -> int:
  """Rows of a wave's slots that are in range when `valid` rows of the macrotile are, counted in slot order.

  Slot validity is monotonic (the mod tiles lie behind every pair tile), so
  one count per wave serves the guards and exec masks exactly as the
  contiguous ownership's count does.
  """
  pair = min(max(valid - wave * (waveTiles - 1) * tileRows, 0), (waveTiles - 1) * tileRows)
  mod = min(max(valid - (waves * (waveTiles - 1) + wave) * tileRows, 0), tileRows)
  return pair + mod


# ---------------------------------------------------------------------------
# Scale GR load (DTL)
# ---------------------------------------------------------------------------

def emitScaleGRLoad(ti, writer, kernel):
  """Emit buffer_load_b128 DTL for scale data (global -> LDS)."""
  module = Module(f"Scale GR Load ({ti.tc})")
  tc = ti.tc

  isGlc = bool(kernel.get(f"NonTemporal{tc}", 0) & 0x1)
  isSlc = bool(kernel.get(f"NonTemporal{tc}", 0) & 0x2)
  isNT  = bool(kernel.get(f"NonTemporal{tc}", 0) & 0x4)

  module.add(SMovB32(dst=mgpr(0), src=sgpr(f"LocalWriteBaseAddr{tc}"),
             comment=f"scale{tc}: M0 = scaleLdsBase"))

  mubuf = MUBUFModifiers(offen=True, offset12=0, glc=isGlc, slc=isSlc, nt=isNT, lds=True)
  module.add(BufferLoadB128(dst=None, vaddr=vgpr(ti.sharedVgprGROffset[0]),
             saddr=sgpr(f"Srd{tc}", 4), soffset=0, mubuf=mubuf,
             comment=f"scale{tc}: DTL b128 load"))

  return module


# ---------------------------------------------------------------------------
# Scale LR load
# ---------------------------------------------------------------------------

def emitScaleLRLoad(ti, writer, kernel):
  """Emit ds_read_b32 for all scale groups."""
  module = Module(f"Scale LR Load ({ti.tc})")
  tc = ti.tc

  if ti.mxBlock == 0:
    return module

  numScaleGroups = (int(ti.lrGlobalSubtileGrid[0]) // ti.waveGroupSize) * int(ti.lrGlobalSubtileGrid[1])
  groupStride = int(ti.lrSubtileSize)

  for gid in range(numScaleGroups):
    dsOffset = groupStride * gid
    vdst = ti.vgprTiles[4 * gid].regList.indices[0]
    module.add(DSLoadB32(dst=vgpr(vdst),
               src=vgpr(ti.sharedVgprLROffset[0]),
               ds=DSModifiers(offset=dsOffset),
               comment=f"scale{tc}[group{gid}]: 4B from LDS"))

  return module


# ---------------------------------------------------------------------------
# Scale GR ptr update
# ---------------------------------------------------------------------------

def emitScaleGRPtrUpdate(ti, writer, kernel, holdOnLastIter=False):
  """Advance scale SRD base pointer by one depthU iteration."""
  # Deferred: SubtileGREmit imports this module, so it cannot be imported here
  # at module scope.
  from .SubtileGREmit import emitSrdAdvance

  module = Module()
  tc = ti.tc

  inc = int(ti.lrSubtileSize * ti.lrGlobalSubtileGrid[1])
  module.addComment0("Scale SRD update: %s += %u" % (tc, inc))
  emitSrdAdvance(module, tc, inc, writer, kernel, holdOnLastIter)
  # Dual-period MXFP8 only: shrink num_records in lock-step with the base advance
  # so base+num_records stays pinned to the tile's scale-buffer end.  computeLoadSrd
  # sized Srd+2 one full ScaleGroupSpan high ((numLine+1)*span) precisely to absorb
  # this shrink: across the K-loop the base slides one span forward, so the window
  # stays wide enough for every real top-group read and tightens to exactly the tile
  # end at the last real epoch -- clamping the trailing phantom prefetch (which would
  # otherwise read one group past the scale allocation and fault at deep K).  Other
  # swizzled-scale kernels (e.g. MXFP4) keep the legacy fixed num_records.
  if kernel.get("_DualPeriodMXFP8"):
    module.add(SSubU32(dst=sgpr(f"Srd{tc}+2"), src0=sgpr(f"Srd{tc}+2"), src1=inc,
                       comment="shrink num_records in lock-step with base advance"))
  return module


# ---------------------------------------------------------------------------
# Scale LDS buffer swaps
# ---------------------------------------------------------------------------

def emitScaleGRLDSSwap(ti, writer, kernel):
  """Toggle scale GR DTL write target between double-buffer halves."""
  module = Module()
  tc = ti.tc
  module.addComment0("Emit code to swap %s GR m0 offsets"%tc)
  module.add(SXorB32(dst=sgpr(f"LocalWriteBaseAddr{tc}"),
             src0=sgpr(f"LocalWriteBaseAddr{tc}"), src1=sgpr(f"Swap{tc}"),
             comment=""))
  return module


def emitScaleLRLDSSwap(ti, writer, kernel):
  """Toggle scale LR read offsets between double-buffer halves."""
  module = Module()
  module.addComment0("Emit code to swap %s LR vgpr offsets"%ti.tc)
  for i in range(len(ti.sharedVgprLROffset)):
    vOff  = ti.sharedVgprLROffset[i]
    vSwap = ti.sharedVgprLROffsetSwap[i]
    module.add(VXorB32(dst=vgpr(vOff), src0=vgpr(vOff), src1=vgpr(vSwap), comment=""))
  return module


# =========================================================================
# Legacy Scale emit functions (moved from SubtileBasedKernel.py)
# =========================================================================

##################################################
# Compute the per-thread global-read (DTL) vaddr for scale tensor tc.
#
# With DTL (buffer_load lds=True) the same vaddr serves as:
#   - global byte offset from the SRD base  (where to read from global memory)
#   - LDS byte offset from M0               (where to write in LDS)
#
# Threads within a wave are split into groups of numThreadsPerGroup.
# Each group loads one contiguous subtile-column worth of scale bytes:
#
#   groupId  = serial / numThreadsPerGroup          (which scale column)
#   threadId = serial % numThreadsPerGroup           (position within group)
#
#   grOffset = groupId  * stride_bpe                (column byte offset via tensor stride)
#            + threadId * loadWidth                  (byte offset within column)
#
# Output: sharedVgprGROffset[0] = grOffset (used as vaddr in DTL load)
#
def _graTileAssignmentScaleSwizzledCommon(tc, writer, kernel):
  module = Module()

  module.addComment("Computing GR Offset for %s"%tc)

  # TODO: revisit property mappings below (lrSubtileSize,
  # lrGlobalSubtileGrid); add helpers on TileInfo if they recur across emit functions.
  ti_ = writer.states.mxsa.tileInfo if tc == 'MXSA' else writer.states.mxsb.tileInfo
  loadWidth = ti_.loadWidthGR
  loadWidthShift = loadWidth.bit_length() - 1

  # lrSubtileSize = LR subtile bytes (2x2 MMA tiles = 256B for FP4 scale).
  # This equals the old "2 * subtileSize" (2 M-adjacent [1,2] subtiles).
  # lrGlobalSubtileGrid[1] = K-dim subtile count = old localSubtileGrid[1].
  scaleGroupSize = ti_.lrSubtileSize
  numThreadsPerGroup = (scaleGroupSize * int(ti_.lrGlobalSubtileGrid[1])) // loadWidth

  vtmp = writer.vgprPool.checkOut(1, tag="_graTileAssignmentScaleSwizzledCommon_vtmp")

  stmp = writer.sgprPool.checkOut(1, tag="_graTileAssignmentScaleSwizzledCommon_stmp")

  # numThreadsPerGroup is the scale K-subtile count times constants that are all
  # powers of two, and MX rejects a non-power-of-two DepthU, so the split is a
  # shift and a mask.
  splitComment = ("%s: groupId = serial / %u, threadId = serial %% %u"
                  % (tc, numThreadsPerGroup, numThreadsPerGroup))
  module.add(VLShiftRightB32(dst=vgpr(vtmp),
             shiftHex=hex(numThreadsPerGroup.bit_length() - 1), src=vgpr("Serial"),
             comment=splitComment))
  module.add(VAndB32(dst=vgpr(ti_.sharedVgprGROffset[0]),
             src0=hex(numThreadsPerGroup - 1), src1=vgpr("Serial"),
             comment=splitComment))
  module.add(SLShiftLeftB32(sgpr(stmp), int(math.log2(ti_.bpe)), sgpr("ScaleGroupSpan%s"%tc), comment="*= bpe (%d)"%(ti_.bpe)))

  module.add(VMulLOU32(dst=vgpr(vtmp), src1=vgpr(vtmp), src0=sgpr(stmp), comment="Apply scale%s stride to each group"%tc))
  module.add(VLShiftLeftB32(dst=vgpr(ti_.sharedVgprGROffset[0]),
                            shiftHex=hex(loadWidthShift), src=vgpr(ti_.sharedVgprGROffset[0]),
                            comment="Scale by load width for each thread in group"))
  module.add(VAddU32(dst=vgpr(ti_.sharedVgprGROffset[0]), src0=vgpr(ti_.sharedVgprGROffset[0]), src1=vgpr(vtmp), comment="Final offset calc"))
  writer.vgprPool.checkIn(vtmp)
  writer.sgprPool.checkIn(stmp)

  return module

##################################################
# Generate GR offset calculation for scaleA/B (DTL).
#
# With DTL, vaddr serves as both the global read offset (from SRD)
# and the LDS write offset (from M0). Simple linear access:
#   grOffset = serial * scaleLoadWidth
#
def graTileAssignmentScaleSwizzled(writer, kernel):
  module = Module()
  if not kernel["ProblemType"].get("MXBlockA", 0) and not kernel["ProblemType"].get("MXBlockB", 0):
    return module
  module.add(_graTileAssignmentScaleSwizzledCommon('MXSA', writer, kernel))
  module.add(_graTileAssignmentScaleSwizzledCommon('MXSB', writer, kernel))
  return module


##################################################
# Apply wave partition offset for scale LR.
#
# Each wave reads from its assigned LDS partition for scale A or B.
#
#   MXSA: partition index = waveId % MIWaveGroup[0]  (M-direction wave index)
#   MXSB: partition index = waveId / MIWaveGroup[0]  (N-direction wave index)
#         Using MIWaveGroup[0] (not [1]) correctly handles asymmetric configs
#         (e.g. 4x1: all 4 M-waves share the same N partition -> index = 0).
#
# Output: sharedVgprLROffset[0] = partitionIndex * totalScaleBytes
#
def _applyScaleWavePartitionLROffset(module, writer, kernel, ti_, waveId):
  tc = ti_.tc

  # totalScaleBytes = bytes per wave partition in LDS for this scale tensor.
  # lrGlobalSubtileGrid[0] = M-dim LR subtile count (globalMMATileGrid[0] / lrSubtileShape[0])
  # lrGlobalSubtileGrid[1] = K-dim LR subtile count
  # lrSubtileSize = bytes per LR subtile (2x2 MMA tiles for FP4 scale)
  index = 0 if tc == 'MXSA' else 1
  totalScaleBytes = (int(ti_.lrGlobalSubtileGrid[0]) // kernel["MIWaveGroup"][index]) * int(ti_.lrGlobalSubtileGrid[1]) * int(ti_.lrSubtileSize)

  tmpSgpr = writer.sgprPool.checkOut(1, tag="_applyScaleWavePartitionLROffset_tmpSgpr")
  tmp = writer.vgprPool.checkOut(2, tag="_applyScaleWavePartitionLROffset_tmp")

  if tc == 'MXSA':
    module.add(VAndB32(dst=vgpr(tmp), src0=kernel["MIWaveGroup"][0]-1, src1=vgpr(waveId), comment="scale%s: waveId %% 2"%tc))
  else:
    module.add(VLShiftRightB32(dst=vgpr(tmp), shiftHex=int(math.log2(kernel["MIWaveGroup"][0])), src=vgpr(waveId), comment="scale%s: waveId / numWavesM"%tc))

  waveTiles = int(ti_.localMMATileGrid[0])
  if ti_.perTileScale and kernel["MIWaveGroup"][index] > 1:
    # Odd per-wave tile count with several waves in this dim: wave w starts at
    # tile w*waveTiles of the macrotile, i.e. in swizzle group (w*waveTiles)>>1
    # and in its second half when w*waveTiles is odd.  (The macrotile itself is
    # a whole number of groups because the wave count is even.)
    groupBytes = int(ti_.lrSubtileSize) * int(ti_.lrLocalSubtileGrid[1])
    if ti_.scaleMode == "modtile":
      # Wave w owns the whole groups from w*(n-1)/2 on and the mod tile in
      # group W*(n-1)/2 + (w>>1), its second half when w is odd.
      numWaves = int(kernel["MIWaveGroup"][index])
      vMod = ti_.sharedVgprLROffset[1]
      vParity = ti_._scalePermSelVgpr
      ti_._scaleParityVgpr = vParity
      module.add(VAndB32(dst=vgpr(vParity), src0=1, src1=vgpr(tmp), comment="scale%s: mod tile is the 2nd half of its swizzle group?"%tc))
      module.add(VLShiftRightB32(dst=vgpr(vMod), shiftHex=hex(1), src=vgpr(tmp), comment="scale%s: wave / 2"%tc))
      module.add(VAddU32(dst=vgpr(vMod), src0=vgpr(vMod), src1=numWaves * (waveTiles - 1) // 2, comment="scale%s: swizzle group of the mod tile"%tc))
      module.add(SMovB32(dst=sgpr(tmpSgpr), src=groupBytes, comment="scale%s: LDS bytes per swizzle group"%tc))
      module.add(VMulLOU32(dst=vgpr(vMod), src0=sgpr(tmpSgpr), src1=vgpr(vMod), comment="scale%s: mod tile partition offset"%tc))
      module.add(SMovB32(dst=sgpr(tmpSgpr), src=(waveTiles - 1) // 2 * groupBytes, comment="scale%s: LDS bytes of a wave's pair part"%tc))
      module.add(VMulLOU32(dst=vgpr(ti_.sharedVgprLROffset[0]), src0=sgpr(tmpSgpr), src1=vgpr(tmp), comment="scale%s: partition offset"%tc))
      writer.vgprPool.checkIn(tmp)
      writer.sgprPool.checkIn(tmpSgpr)
      return
    if ti_.scaleMode == "pertile":
      ti_._scaleParityVgpr = writer.vgprPool.checkOut(1, tag="_applyScaleWavePartitionLROffset_parity")
    else:
      # The parity goes into the selector register, which the group-read
      # setup (_scaleGroupReadSetup) turns into the selector in place.
      ti_._scaleParityVgpr = ti_._scalePermSelVgpr
    module.add(SMovB32(dst=sgpr(tmpSgpr), src=waveTiles, comment="scale%s: MMA tiles per wave"%tc))
    module.add(VMulLOU32(dst=vgpr(tmp), src0=sgpr(tmpSgpr), src1=vgpr(tmp), comment="scale%s: wave's first tile in the macrotile"%tc))
    module.add(VAndB32(dst=vgpr(ti_._scaleParityVgpr), src0=1, src1=vgpr(tmp), comment="scale%s: wave starts in the 2nd half of a swizzle group?"%tc))
    module.add(VLShiftRightB32(dst=vgpr(tmp), shiftHex=hex(1), src=vgpr(tmp), comment="scale%s: wave's first swizzle group"%tc))
    module.add(SMovB32(dst=sgpr(tmpSgpr), src=groupBytes, comment="scale%s: LDS bytes per swizzle group"%tc))
    module.add(VMulLOU32(dst=vgpr(ti_.sharedVgprLROffset[0]), src0=sgpr(tmpSgpr), src1=vgpr(tmp), comment="scale%s: partition offset"%tc))
  else:
    module.add(SMovB32(dst=sgpr(tmpSgpr), src=totalScaleBytes, comment="scale%s: scale region"%tc))
    module.add(VMulLOU32(dst=vgpr(ti_.sharedVgprLROffset[0]), src0=sgpr(tmpSgpr), src1=vgpr(tmp), comment="scale%s: partition offset"%tc))

  writer.vgprPool.checkIn(tmp)
  writer.sgprPool.checkIn(tmpSgpr)


##################################################
# Generate LR offset calculation for scaleA/B.
#
# Computes the per-lane LDS read offset for scale tensors. Called once
# during kernel setup; the resulting VGPRs are used every loop iteration.
#
# Final LR offset per lane:
#   lrOffset[lane] = wavePartitionOffset + laneId * 4 + ldsStartOffset
#
# where:
#   wavePartitionOffset  = partitionIndex * totalScaleBytes
#     MXSA partitionIndex = waveId % MIWaveGroup[0]   (M-direction)
#     MXSB partitionIndex = waveId / MIWaveGroup[0]   (N-direction)
#   laneId               = serial & (wavesize - 1)
#   ldsStartOffset       = writer.ldsStartOffsetMXSA/B
#
# LDS layout (double-buffered, one buffer shown):
#   [ DataA | DataB | ScaleA | ScaleB ]
#   ScaleA starts at ldsStartOffsetMXSA, ScaleB at ldsStartOffsetMXSB.
#
# After the LR offset is fully computed, the double-buffer swap VGPR is
# initialised here (not in localReadDTLInitCommonSwapVgpr, which runs
# before this function and would use uninitialised values):
#   swapVgpr = lrOffset XOR (lrOffset + ldsTotalSize)
# This lets localReadLDSBufferSwap toggle between buffer 0 and buffer 1.
#
def lraTileAssignmentScaleSwizzled(writer, kernel):
  return _lraTileAssignmentScaleSwizzled_legacy(writer, kernel)

def _lraTileAssignmentScaleSwizzled_legacy(writer, kernel):
  module = Module()
  if not kernel["ProblemType"].get("MXBlockA", 0) and not kernel["ProblemType"].get("MXBlockB", 0):
    return module
  tiA_ = writer.states.mxsa.tileInfo
  tiB_ = writer.states.mxsb.tileInfo
  module.addComment0("LR Offset Calculation for Scale Tensors")
  wavesize = kernel["WavefrontSize"]
  waveIdVgpr = writer.vgprPool.checkOut(1, tag="_lraTileAssignmentScaleSwizzled_legacy_waveIdVgpr")
  module.add(VLShiftRightB32(dst=vgpr(waveIdVgpr), shiftHex=hex(wavesize.bit_length()-1), src=vgpr("Serial"), comment="scale: waveId"))
  _applyScaleWavePartitionLROffset(module, writer, kernel, tiA_, waveIdVgpr)
  _applyScaleWavePartitionLROffset(module, writer, kernel, tiB_, waveIdVgpr)
  writer.vgprPool.checkIn(waveIdVgpr)
  laneOffset = writer.vgprPool.checkOut(1, tag="_lraTileAssignmentScaleSwizzled_legacy_laneOffset")
  module.add(VAndB32(dst=vgpr(laneOffset), src0=vgpr("Serial"), src1=wavesize-1, comment="scale: laneId"))
  module.add(VLShiftLeftB32(dst=vgpr(laneOffset), shiftHex=hex(2), src=vgpr(laneOffset), comment="scale: laneId * 4"))
  module.add(VAddU32(dst=vgpr(tiA_.sharedVgprLROffset[0]), src0=vgpr(laneOffset), src1=vgpr(tiA_.sharedVgprLROffset[0]), comment="scaleA: lrOffset = laneId * 4"))
  module.add(VAddU32(dst=vgpr(tiB_.sharedVgprLROffset[0]), src0=vgpr(laneOffset), src1=vgpr(tiB_.sharedVgprLROffset[0]), comment="scaleB: lrOffset = laneId * 4"))
  tmpSgpr = writer.sgprPool.checkOut(1, tag="_lraTileAssignmentScaleSwizzled_legacy_tmpSgpr")
  module.add(SMovB32(dst=sgpr(tmpSgpr), src=hex(writer.ldsStartOffsetMXSA), comment="scale: LDS offset for A scale"))
  module.add(VAddU32(dst=vgpr(tiA_.sharedVgprLROffset[0]), src0=vgpr(tiA_.sharedVgprLROffset[0]), src1=sgpr(tmpSgpr), comment="scaleA: +=LDS offset"))
  module.add(SMovB32(dst=sgpr(tmpSgpr), src=hex(writer.ldsStartOffsetMXSB), comment="scale: LDS offset for B scale"))
  module.add(VAddU32(dst=vgpr(tiB_.sharedVgprLROffset[0]), src0=vgpr(tiB_.sharedVgprLROffset[0]), src1=sgpr(tmpSgpr), comment="scaleB: +=LDS offset"))
  for ti_, start in ((tiA_, writer.ldsStartOffsetMXSA), (tiB_, writer.ldsStartOffsetMXSB)):
    if ti_.perTileScale and ti_.scaleMode == "modtile":
      # the mod tile's address: lane dword and region start as for the pair part
      vMod = ti_.sharedVgprLROffset[1]
      module.add(VAddU32(dst=vgpr(vMod), src0=vgpr(laneOffset), src1=vgpr(vMod), comment="scale%s mod tile: lrOffset = laneId * 4" % ti_.tc))
      module.add(SMovB32(dst=sgpr(tmpSgpr), src=hex(start), comment="scale%s: LDS offset" % ti_.tc))
      module.add(VAddU32(dst=vgpr(vMod), src0=vgpr(vMod), src1=sgpr(tmpSgpr), comment="scale%s mod tile: +=LDS offset" % ti_.tc))
  writer.vgprPool.checkIn(laneOffset)
  # Per-tile scale read (odd per-wave tile count, see TileInfo.perTileScale).
  # p = 1 when this wave's first tile is the second half of a 32-row swizzle
  # group: a runtime wave parity when the dim has several waves, else the
  # workgroup parity recorded by computeLoadSrd (ScaleByteOff).  Reading a
  # scale dword one byte later rotates the second-half tile into byte 0, so
  #   even-numbered tiles: address + p                  (same group, byte p)
  #   odd-numbered tiles:  address + (p ? group : 1)    (next group byte 0, or byte 1)
  # Applied before the swap value below so the XOR toggle keeps the offsets.
  for ti_ in [tiA_, tiB_]:
    if not ti_.perTileScale or ti_.scaleMode != "pertile":
      continue
    tc_ = ti_.tc
    vE = ti_.sharedVgprLROffset[0]
    vPar = getattr(ti_, "_scaleParityVgpr", None)
    sPar = "ScaleByteOff%s" % tc_
    assert (vPar is not None) != (sPar in writer.sgprs), "scale%s: exactly one start-parity source expected" % tc_
    if len(ti_.sharedVgprLROffset) > 1:
      vO = ti_.sharedVgprLROffset[1]
      groupBytes = int(ti_.lrSubtileSize) * int(ti_.lrLocalSubtileGrid[1])
      module.add(VAddU32(dst=vgpr(vO), src0=vgpr(vE), src1=1, comment="scale%s odd tiles: byte 1 of the same group (p=0)" % tc_))
      if vPar is not None:
        vtmp = writer.vgprPool.checkOut(1, tag="_lraTileAssignmentScaleSwizzled_oddAdj")
        module.add(SMovB32(dst=sgpr(tmpSgpr), src=groupBytes - 1, comment="scale%s: group bytes - 1" % tc_))
        module.add(VMulLOU32(dst=vgpr(vtmp), src0=sgpr(tmpSgpr), src1=vgpr(vPar), comment="scale%s: p * (group - 1)" % tc_))
        module.add(VAddU32(dst=vgpr(vO), src0=vgpr(vO), src1=vgpr(vtmp), comment="scale%s odd tiles: byte 0 of the next group (p=1)" % tc_))
        writer.vgprPool.checkIn(vtmp)
      else:
        module.add(SMulI32(dst=sgpr(tmpSgpr), src0=sgpr(sPar), src1=groupBytes - 1, comment="scale%s: p * (group - 1)" % tc_))
        module.add(VAddU32(dst=vgpr(vO), src0=vgpr(vO), src1=sgpr(tmpSgpr), comment="scale%s odd tiles: byte 0 of the next group (p=1)" % tc_))
    if vPar is not None:
      module.add(VAddU32(dst=vgpr(vE), src0=vgpr(vE), src1=vgpr(vPar), comment="scale%s even tiles: += p (byte-rotated LR)" % tc_))
      writer.vgprPool.checkIn(vPar)
      ti_._scaleParityVgpr = None
    else:
      module.add(VAddU32(dst=vgpr(vE), src0=vgpr(vE), src1=sgpr(sPar), comment="scale%s even tiles: += p (byte-rotated LR)" % tc_))
  module.add(SMovB32(dst=sgpr(tmpSgpr), src=writer.ldsTotalSize, comment="scale: total LDS size for swap"))
  for ti_ in [tiA_, tiB_]:
    if ti_.perTileScale and ti_.scaleMode != "pertile":
      continue
    for i in range(len(ti_.sharedVgprLROffset)):
      vgprId     = ti_.sharedVgprLROffset[i]
      vgprSwapId = ti_.sharedVgprLROffsetSwap[i]
      module.add(VAddU32(dst=vgpr(vgprSwapId), src0=vgpr(vgprId), src1=sgpr(tmpSgpr), comment="scale%s: LR swap"%ti_.tc))
      module.add(VXorB32(dst=vgpr(vgprSwapId), src0=vgpr(vgprId), src1=vgpr(vgprSwapId), comment="scale%s: LR swap"%ti_.tc))
  writer.sgprPool.checkIn(tmpSgpr)
  for ti_ in [tiA_, tiB_]:
    if ti_.perTileScale and ti_.scaleMode != "pertile":
      module.add(_scaleGroupReadSetup(writer, ti_))
  return module


def _scaleGroupReadSetup(writer, ti_):
  """Parity setup and LDS swap of an odd scale dimension read by aligned group dwords ("perm", "modtile").

  Uses no scratch register: constants go through the dimension's own swap
  register, which is written last.
  """
  assert ti_.scaleMode in GROUP_READ_SCALE_MODES, "scale%s: unhandled odd scale mode %s" % (ti_.tc, ti_.scaleMode)
  module = Module("scale%s: start-parity setup" % ti_.tc)
  tc_ = ti_.tc
  vSwapE = ti_._sharedVgprLROffsetSwap[0]
  vPar = getattr(ti_, "_scaleParityVgpr", None)
  sPar = "ScaleByteOff%s" % tc_
  assert (vPar is not None) != (sPar in writer.sgprs), "scale%s: exactly one start-parity source expected" % tc_
  vSel = ti_._scalePermSelVgpr
  assert vPar is None or vPar == vSel
  if vPar is None:
    module.add(VMovB32(dst=vgpr(vSel), src=sgpr(sPar), comment="scale%s: p (workgroup starts mid-group)" % tc_))
  # Reads stay at the aligned group base for both parities; only the byte
  # selector of the fix-up depends on p ("modtile": of the mod tile's one).
  module.add(VMovB32(dst=vgpr(vSwapE), src=hex(SCALE_PERM_SEL_DELTA), comment="scale%s: selector delta for a start mid-group" % tc_))
  module.add(VMulLOU32(dst=vgpr(vSel), src0=vgpr(vSwapE), src1=vgpr(vSel), comment="scale%s: p * delta" % tc_))
  module.add(VMovB32(dst=vgpr(vSwapE), src=hex(SCALE_PERM_SEL_IDENTITY), comment="scale%s: identity byte selector" % tc_))
  module.add(VAddU32(dst=vgpr(vSel), src0=vgpr(vSel), src1=vgpr(vSwapE), comment="scale%s: v_perm selector" % tc_))
  ti_._scaleParityVgpr = None
  for i in range(len(ti_.sharedVgprLROffset)):
    vgprId     = ti_.sharedVgprLROffset[i]
    vgprSwapId = ti_.sharedVgprLROffsetSwap[i]
    module.add(VMovB32(dst=vgpr(vgprSwapId), src=hex(writer.ldsTotalSize), comment="scale%s: total LDS size for swap" % tc_))
    module.add(VAddU32(dst=vgpr(vgprSwapId), src0=vgpr(vgprId), src1=vgpr(vgprSwapId), comment="scale%s: LR swap"%ti_.tc))
    module.add(VXorB32(dst=vgpr(vgprSwapId), src0=vgpr(vgprId), src1=vgpr(vgprSwapId), comment="scale%s: LR swap"%ti_.tc))
  return module

##################################################
# Scale GR: Load scale bytes from global memory directly to LDS (DTL).
#
# Uses BufferLoadB128 with lds=True. M0 is set to scaleLdsBase, and
# sharedVgprGROffset[0] = serial * scaleLoadWidth serves as both the
# global read offset (from SRD) and the LDS write offset (from M0).
def globalReadDoScaleSubtile(tc, writer, kernel):
  module = Module()

  if not kernel["ProblemType"].get("MXBlockA", 0) and not kernel["ProblemType"].get("MXBlockB", 0):
    return module

  tileInfo = writer.states.mxsa.tileInfo if tc == 'MXSA' else writer.states.mxsb.tileInfo

  isGlc = bool(kernel["NonTemporal%s"%tc] & 0x1)
  isSlc = bool(kernel["NonTemporal%s"%tc] & 0x2)
  isNT  = bool(kernel["NonTemporal%s"%tc] & 0x4)

  assert len(tileInfo.sharedVgprGROffset) > 0, "Scale GR requires at least 1 GR offset VGPR"

  module.addComment0("Scale GR: %s (DTL: BufferLoadB128 -> LDS)" % tc)

  # Set M0 to scale LDS base address for DTL write destination
  module.add(SMovB32(dst=mgpr(0), src=sgpr("LocalWriteBaseAddr%s"%tc),
                     comment="scale%s: M0 = scaleLdsBase" % tc))

  # DTL load: data goes directly from global memory to LDS (no intermediate VGPR)
  mubuf = MUBUFModifiers(offen=True, offset12=0, glc=isGlc, slc=isSlc, nt=isNT, lds=True)
  module.add(BufferLoadB128(dst=None, vaddr=vgpr(tileInfo.sharedVgprGROffset[0]),
                            saddr=sgpr("Srd%s" % tc, 4), soffset=0, mubuf=mubuf,
                            comment="scale%s: DTL b128 load" % tc))

  return module

##################################################
# Scale LR: Read scale data from LDS into scale VGPRs (DSLoadB32).
#
# Each lane reads 4 bytes from LDS using ds_read_b32. The base address
# is sharedVgprLROffset[0] (computed by lraTileAssignmentScaleSwizzled).
# MMA tile and subtile selection is done via constant ds_offset at emit time.
#
# Each 32-bit VGPR holds 4 E8M0 scale bytes; opsel/opsel_hi selects
# the correct byte per MFMA invocation.
#
def emitSubtileScaleDsRead(tc, writer, kernel, scaleGroupIdx):
  """Emit a single DSLoadB32 for a scale group (2 M-adjacent [1,2] subtiles).
  Each ds_read_b32 loads 4 bytes = 4 E8M0 scale values into one VGPR."""
  module = Module()
  tileInfo = writer.states.mxsa.tileInfo if tc == 'MXSA' else writer.states.mxsb.tileInfo

  if tileInfo.mxBlock == 0:
    return module

  # TileInfo LR subtile (2,2) already spans 2 M-adjacent tiles -> stride = lrSubtileSize.
  # Legacy TileInfo subtile (1,2) spans 1 M-tile -> stride = 2 * subtileSize.
  if hasattr(tileInfo, 'lrSubtileSize'):
    groupStride = int(tileInfo.lrSubtileSize)
  else:
    groupStride = 2 * tileInfo.subtileSize
  dsOffset = groupStride * scaleGroupIdx
  vdst = tileInfo.vgprTiles[4 * scaleGroupIdx].regList.indices[0]
  module.add(DSLoadB32(dst=vgpr(vdst),
                       src=vgpr(tileInfo.sharedVgprLROffset[0]),
                       ds=DSModifiers(offset=dsOffset),
                       comment="scale%s[group%u]: load 4B from LDS" % (tc, scaleGroupIdx)))
  return module

def localReadDoScaleSubtile(tc, writer, kernel):
  """Emit scale ds_reads for all scale groups (PGR=0 path)."""
  module = Module()

  if not kernel["ProblemType"].get("MXBlockA", 0) and not kernel["ProblemType"].get("MXBlockB", 0):
    return module

  tileInfo = writer.states.mxsa.tileInfo if tc == 'MXSA' else writer.states.mxsb.tileInfo

  # Iterate over scale groups: one ds_read per 2 M-adjacent subtiles
  numScaleGroups = math.ceil(tileInfo.localSubtileGrid[0] / 2) * tileInfo.localSubtileGrid[1]
  for gid in range(numScaleGroups):
    module.add(emitSubtileScaleDsRead(tc, writer, kernel, gid))

  return module

##################################################
# Scale SRD pointer update: advance scale SRD by scaleDepthU * scaleBpe bytes.
#
def globalReadScalePtrUpdates(tc, writer, kernel, holdOnLastIter=False):
  ti_ = writer.states.mxsa.tileInfo if tc == 'MXSA' else writer.states.mxsb.tileInfo
  return emitScaleGRPtrUpdate(ti_, writer, kernel, holdOnLastIter)

##################################################
# Subroutine to generate DTL M0 LDS buffer swap
#
# For Swizzled Scales each wave will collectively stream
# the scale values
#
def globalReadScaleSwizzledDTLInitCommonSgpr(writer, kernel):
  module = Module()

  wavesize = kernel["WavefrontSize"]
  vgprWaveId = writer.vgprPool.checkOut(1, tag="globalReadScaleSwizzledDTLInitCommonSgpr_vgprWaveId")
  module.addComment0("Compute shared offsets used by m0 in DTL loads")
  module.add(VLShiftRightB32(dst=vgpr(vgprWaveId), shiftHex=hex(wavesize.bit_length()-1), src=vgpr("Serial"), comment="Wave Id"))

  tiMXSA_ = writer.states.mxsa.tileInfo
  tiMXSB_ = writer.states.mxsb.tileInfo

  loadWidth = tiMXSA_.loadWidthGR

  bytesPerLoad = loadWidth * wavesize
  module.add(VLShiftLeftB32(dst=vgpr(vgprWaveId), shiftHex=hex((bytesPerLoad).bit_length()-1), src=vgpr(vgprWaveId), comment="Apply wave-specific common offset (%u) for A/B"%bytesPerLoad))

  module.add(SNop(waitState=0, comment="Wait for VGPR to be ready"))
  module.add(VReadfirstlaneB32(dst=sgpr("LocalWriteBaseAddrMXSA"), src=vgpr(vgprWaveId), comment="Store base LDS offset, will be modified"))
  module.add(VReadfirstlaneB32(dst=sgpr("LocalWriteBaseAddrMXSB"), src=vgpr(vgprWaveId), comment="Store base LDS offset, will be modified"))
  module.add(SAddU32(dst=sgpr("LocalWriteBaseAddrMXSA"), src0=sgpr("LocalWriteBaseAddrMXSA"), src1=hex(writer.ldsStartOffsetMXSA), comment=""))
  module.add(SAddU32(dst=sgpr("LocalWriteBaseAddrMXSB"), src0=sgpr("LocalWriteBaseAddrMXSB"), src1=hex(writer.ldsStartOffsetMXSB), comment=""))

  module.add(SAddU32(dst=sgpr("SwapMXSA"), src0=sgpr("LocalWriteBaseAddrMXSA"), src1=writer.ldsTotalSize, comment=""))
  module.add(SXorB32(dst=sgpr("SwapMXSA"), src0=sgpr("LocalWriteBaseAddrMXSA"), src1=sgpr("SwapMXSA"), comment=""))
  module.add(SAddU32(dst=sgpr("SwapMXSB"), src0=sgpr("LocalWriteBaseAddrMXSB"), src1=writer.ldsTotalSize, comment=""))
  module.add(SXorB32(dst=sgpr("SwapMXSB"), src0=sgpr("LocalWriteBaseAddrMXSB"), src1=sgpr("SwapMXSB"), comment=""))

  writer.vgprPool.checkIn(vgprWaveId)
  return module
