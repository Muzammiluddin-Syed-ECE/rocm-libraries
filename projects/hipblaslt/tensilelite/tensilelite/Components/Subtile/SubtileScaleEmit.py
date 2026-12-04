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
#   bodies   the same aligned group reads as "perm" and no fix-up: every loop
#            section with scaled MFMAs is emitted once per parity combination
#            and each wave branches once to its copy (LogicalScheduler,
#            scale bodies).  In the copy for parity p tile t uses register
#            (t+p)//2 and byte (t+p)%2 + 2*phase.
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
#            bf16, half and float32 (the stores verified with it).  A
#            dimension "modtile" cannot serve (one wave, a schedule that
#            reads its scales in pieces) continues with "perm", and with "pertile" where
#            "perm" cannot serve it either; a one-tile dimension gets the
#            one-tile "perm" variant unless its own switch is set.
#
# The mode is generator-internal and selected by TENSILE_ODD_SCALE_MODE
# ("pertile" when unset); one value for both dimensions, or "<A>,<B>".
#
# A one-tile dimension (MIWaveTile 1, the 16-wide tiles) has a single register
# and its "pertile" form is one read, byte-late for a start mid-group.  It is
# switched separately, by TENSILE_ODD_SCALE_ONE_TILE_MODE (same syntax, values
# "pertile" and "perm"), so that it does not ride on the mode of the other
# dimension.  Its "perm" form is the general one with a single register: the
# aligned read, then R = perm(src0=R, src1=R, sel), which for p=1 swaps the
# two tiles' bytes ([b1, b0, b3, b2]) so the tile sits at bytes 0 and 2.
ODD_SCALE_MODES = ("pertile", "perm", "bodies", "modtile", "remap")
# modes that read one aligned dword per tile pair
GROUP_READ_SCALE_MODES = ("perm", "bodies", "modtile")
ODD_SCALE_MODE_ENV = "TENSILE_ODD_SCALE_MODE"
ODD_SCALE_ONE_TILE_MODE_ENV = "TENSILE_ODD_SCALE_ONE_TILE_MODE"
SCALE_PERM_SEL_IDENTITY = 0x03020100


class OddScaleModeWithdrawn(Exception):
  """The schedule cannot serve "modtile" on dimension `dim`; generate the kernel again without it."""
  def __init__(self, dim: int):
    super().__init__("modtile withdrawn on dimension %d" % dim)
    self.dim = dim


# (kernel being generated, dimensions "modtile" was withdrawn on)
_modTileWithdrawn = [None, frozenset()]


def resetModTileWithdrawn(kernel=None, dims=()):
  """Record the dimensions "modtile" is withdrawn on for the kernel being generated."""
  _modTileWithdrawn[0] = kernel
  _modTileWithdrawn[1] = frozenset(dims)


# The store epilogue of a "modtile" kernel needs, per modtile dimension, the
# distance of a wave's mod tile from its pair part.  Each store arm computes it
# once into an sgpr it holds to the arm's end (KernelWriterAssembly,
# modTileDistBegin).  A kernel that does not fit the sgpr budget that way is
# generated again with the distance recomputed at every use, which holds no
# register; this records the kernel that form applies to.
_modTileDistInline = [None]


def resetModTileDistInline(kernel=None):
  """Record the kernel whose mod-tile distance is recomputed at each use (no held sgpr)."""
  _modTileDistInline[0] = kernel


def modTileDistHoistAllowed(kernel) -> bool:
  return _modTileDistInline[0] is not kernel
SCALE_PERM_SEL_DELTA = 0x03010301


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


def requestedOddScaleMode(kernel, dim: int) -> str:
  """Mode requested for an odd MIWaveTile dimension (0 = M/A, 1 = N/B).

  Returns the next mode of the fallback chain for anything the requested mode
  does not cover up front; schedule-dependent limits are applied later by
  finalizeOddScaleMode.

  Fallback chain of a dimension that asked for "modtile":
    3 or more tiles: "modtile" -> "perm" -> "pertile".  "perm" takes over
      wherever "modtile" is refused here (single-wave dimension, destination
      other than bf16 / half / float32, PrefetchAcrossPersistent) or
      withdrawn by the schedule;
      "perm" keeps its own schedule-dependent fallback to "pertile".
    one tile: the one-tile "perm" variant, unless the one-tile switch is set
      (an explicit one-tile setting always wins).
  The other modes fall back to "pertile" directly.
  """
  waveTiles = int(kernel["MIWaveTile"][dim])
  if waveTiles == 1:
    mode = _oddScaleModeSetting(ODD_SCALE_ONE_TILE_MODE_ENV, ("pertile", "perm", "bodies"), dim)
    if mode is None and _oddScaleModeSetting(ODD_SCALE_MODE_ENV, ODD_SCALE_MODES, dim) == "modtile":
      mode = "perm"       # "modtile" as the main mode: aligned reads on one-tile dimensions too
  else:
    mode = _oddScaleModeSetting(ODD_SCALE_MODE_ENV, ODD_SCALE_MODES, dim)
  if mode is None:
    return "pertile"
  if waveTiles % 2 == 0:
    return "pertile"      # even tiles have no parity
  if isMxf4SubtilePath(kernel):
    return "pertile"      # deferred address setup / staged store paths are not covered
  if mode == "remap":
    return "pertile"      # not implemented
  if mode == "bodies" and kernel.get("PrefetchAcrossPersistent"):
    return "pertile"      # the per-NLL prefetch injection is not duplicated per body
  if mode == "modtile":
    # Needs several waves in the dimension (the mod tiles are what the waves
    # share) and a store that addresses the mod tile: the 16-bit destinations
    # (bf16, half) store the last odd tile through the single-tile path, which
    # builds the mod tile's address itself; the element stores of the float32
    # destination, and every load of C, bias and ScaleAlphaVec, go through
    # KernelWriterAssembly.addStore / readInput, which move the address onto
    # the mod tile.  A schedule that cannot serve the mode is only
    # known after the global-read setup is emitted; the kernel is then
    # generated again with the dimension withdrawn (OddScaleModeWithdrawn).
    # Either way the dimension continues with "perm", the other scheme with
    # aligned reads.
    pt = kernel["ProblemType"]
    if int(kernel["MIWaveGroup"][dim]) < 2 or waveTiles < 3 \
        or not _modTileDestination(pt["DestDataType"]) or kernel.get("PrefetchAcrossPersistent"):
      return "perm"
    if _modTileWithdrawn[0] is kernel and dim in _modTileWithdrawn[1]:
      return "perm"       # the schedule cannot serve "modtile" on this dimension
  return mode


def modTileDim(kernel, dim: int):
  """(waves, tiles per wave) when dimension dim uses the "modtile" ownership, else None."""
  try:
    if not kernel.get("UseSubtileImpl") or not kernel["ProblemType"].get("MXBlock%s" % "AB"[dim], 0):
      return None
    if int(kernel["MIWaveTile"][dim]) % 2 == 0 or requestedOddScaleMode(kernel, dim) != "modtile":
      return None
  except (KeyError, TypeError, AttributeError):
    return None
  return int(kernel["MIWaveGroup"][dim]), int(kernel["MIWaveTile"][dim])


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
      # The parity is consumed by finalizeOddScaleMode, after more registers
      # have been allocated: park it in the selector register, which that code
      # rewrites in place, instead of holding a scratch register until then.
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
  # A dimension whose mode is not "pertile" gets its parity-dependent setup
  # (and its swap, which is derived from the final address) once the loop
  # schedule has confirmed the mode: finalizeOddScaleMode fills this module.
  for ti_ in [tiA_, tiB_]:
    if ti_.perTileScale and ti_.scaleMode != "pertile":
      assert getattr(writer, "_deferredPreloopLraModules", None) is None
      ti_._scaleLateSetupModule = Module("scale%s: start-parity setup" % ti_.tc)
      module.add(ti_._scaleLateSetupModule)
  return module


def finalizeOddScaleMode(writer, kernel, ti_, supported: bool):
  """Fix the mode of an odd scale dimension and emit its parity setup.

  Called once the loop schedule is known.  supported=False falls back to
  "pertile".  Fills the module lraTileAssignmentScaleSwizzled left in place.

  The code lands at that earlier point of the kernel while the register pools
  are in their later state, so it uses no scratch register: constants go
  through the dimension's own swap register, which is written last.
  """
  if not ti_.perTileScale or ti_.scaleModeFinal:
    return
  module = ti_._scaleLateSetupModule
  tc_ = ti_.tc
  vE = ti_._sharedVgprLROffset[0]
  vSwapE = ti_._sharedVgprLROffsetSwap[0]
  vPar = getattr(ti_, "_scaleParityVgpr", None)
  sPar = "ScaleByteOff%s" % tc_
  assert (vPar is not None) != (sPar in writer.sgprs), "scale%s: exactly one start-parity source expected" % tc_
  vSel = ti_._scalePermSelVgpr
  assert vPar is None or vPar == vSel
  if vPar is None and not (supported and ti_.scaleMode == "bodies"):
    module.add(VMovB32(dst=vgpr(vSel), src=sgpr(sPar), comment="scale%s: p (workgroup starts mid-group)" % tc_))
  groupBytes = int(ti_.lrSubtileSize) * int(ti_.lrLocalSubtileGrid[1])
  if not supported and ti_.scaleMode == "modtile":
    # The global read already follows the modtile ownership.
    raise OddScaleModeWithdrawn(0 if tc_ == "MXSA" else 1)
  if not supported:
    assert ti_.scaleMode in GROUP_READ_SCALE_MODES and ti_._scaleModeSpareVgpr is not None, \
        "scale%s: no fallback registers for mode %s" % (tc_, ti_.scaleMode)
    module.addComment0("scale%s: odd scale mode %s not supported for this schedule, per-tile reads" % (tc_, ti_.scaleMode))
    ti_.scaleMode = "pertile"
    if int(ti_.localMMATileGrid[0]) == 1:
      # One tile: a single address, byte-late for a start mid-group.
      module.add(VAddU32(dst=vgpr(vE), src0=vgpr(vE), src1=vgpr(vSel), comment="scale%s: += p (byte-rotated LR)" % tc_))
      for attr in ("_scalePermSelVgpr", "_scaleModeSpareVgpr"):
        writer.vgprPool.checkIn(getattr(ti_, attr))
        setattr(ti_, attr, None)
    else:
      # The selector register (holding p) becomes the odd tiles' address and
      # the spare its swap.
      vO = vSel
      ti_._sharedVgprLROffset.append(vO)
      ti_._sharedVgprLROffsetSwap.append(ti_._scaleModeSpareVgpr)
      ti_._scalePermSelVgpr = None
      ti_._scaleModeSpareVgpr = None
      # even tiles: base + p (same group, byte p)
      # odd tiles:  base + (p ? group : 1) = (base + p) + p * (group - 2) + 1
      module.add(VAddU32(dst=vgpr(vE), src0=vgpr(vE), src1=vgpr(vO), comment="scale%s even tiles: += p (byte-rotated LR)" % tc_))
      module.add(VMovB32(dst=vgpr(vSwapE), src=hex(groupBytes - 2), comment="scale%s: group bytes - 2" % tc_))
      module.add(VMulLOU32(dst=vgpr(vO), src0=vgpr(vSwapE), src1=vgpr(vO), comment="scale%s: p * (group - 2)" % tc_))
      module.add(VAddU32(dst=vgpr(vO), src0=vgpr(vO), src1=vgpr(vE), comment="scale%s odd tiles: even-tile address + p * (group - 2)" % tc_))
      module.add(VAddU32(dst=vgpr(vO), src0=vgpr(vO), src1=1, comment="scale%s odd tiles: byte 1 of the same group (p=0), byte 0 of the next (p=1)" % tc_))
  elif ti_.scaleMode in ("perm", "modtile"):
    # Reads stay at the aligned group base for both parities; only the byte
    # selector of the fix-up depends on p ("modtile": of the mod tile's one).
    module.add(VMovB32(dst=vgpr(vSwapE), src=hex(SCALE_PERM_SEL_DELTA), comment="scale%s: selector delta for a start mid-group" % tc_))
    module.add(VMulLOU32(dst=vgpr(vSel), src0=vgpr(vSwapE), src1=vgpr(vSel), comment="scale%s: p * delta" % tc_))
    module.add(VMovB32(dst=vgpr(vSwapE), src=hex(SCALE_PERM_SEL_IDENTITY), comment="scale%s: identity byte selector" % tc_))
    module.add(VAddU32(dst=vgpr(vSel), src0=vgpr(vSel), src1=vgpr(vSwapE), comment="scale%s: v_perm selector" % tc_))
    if ti_._scaleModeSpareVgpr is not None:
      writer.vgprPool.checkIn(ti_._scaleModeSpareVgpr)
      ti_._scaleModeSpareVgpr = None
  elif ti_.scaleMode == "bodies":
    # Aligned reads for both parities and no fix-up; the parity only picks the
    # loop copy (LogicalScheduler._scaleBodyDispatch: the ScaleByteOff sgpr for
    # a one-wave dimension, the wave index for several waves), so nothing is
    # set up here and the parked parity is dropped.
    for attr in ("_scalePermSelVgpr", "_scaleModeSpareVgpr"):
      if getattr(ti_, attr) is not None:
        writer.vgprPool.checkIn(getattr(ti_, attr))
        setattr(ti_, attr, None)
  else:
    raise AssertionError("scale%s: unhandled odd scale mode %s" % (tc_, ti_.scaleMode))
  ti_._scaleParityVgpr = None
  for i in range(len(ti_.sharedVgprLROffset)):
    vgprId     = ti_.sharedVgprLROffset[i]
    vgprSwapId = ti_.sharedVgprLROffsetSwap[i]
    module.add(VMovB32(dst=vgpr(vgprSwapId), src=hex(writer.ldsTotalSize), comment="scale%s: total LDS size for swap" % tc_))
    module.add(VAddU32(dst=vgpr(vgprSwapId), src0=vgpr(vgprId), src1=vgpr(vgprSwapId), comment="scale%s: LR swap"%ti_.tc))
    module.add(VXorB32(dst=vgpr(vgprSwapId), src0=vgpr(vgprId), src1=vgpr(vgprSwapId), comment="scale%s: LR swap"%ti_.tc))
  ti_.scaleModeFinal = True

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
