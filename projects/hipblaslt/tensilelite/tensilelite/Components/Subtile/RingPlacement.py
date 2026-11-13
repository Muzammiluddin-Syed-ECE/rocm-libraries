# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Ring placement targets for one half of a dual-period MXFP8 half-disjoint body.

The two bodies of the K loop form one ring of MFMA gaps with four halves, each
opened by today's barrier. The load plan has already given every direct-to-LDS load
and every ds_read its half; this module picks the gap of each:

- Loads go on a uniform grid over the half's load gaps, at most ringLoadCap to a
  gap, so their spacing is the half's gap count over its load count.
- Every ds_read has a window: from its floor (the half's barrier, the last MFMA that
  reads its destination's old contents, the scale-source retain distance) to its
  deadline (RingRules.lead MFMAs ahead of its first consumer, and fenceLead ahead of
  the fence that drains its cell). Reads take a uniform grid of their own, kept off
  the load gaps, at most RingRules.readsPerGap to a gap, earliest deadline first.
- One ds_read goes in the barrier gap when a chain head's window covers it
  (RingHalf.barrierRead is cleared when none does).
- Reads that can only fit on load targets keep them; the loads then spread over the
  load gaps left free.

Reads of one chain keep their order. A read that fits no gap in its window raises
RingInfeasible, naming it; the half then retries on the next rung of RING_LADDER.
"""

import heapq
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set

RING_FENCE_LEAD_MFMAS = 4
# Issue slots behind one MFMA; the first takes no ds_read.
RING_GAP_SLOTS = 5


@dataclass(frozen=True)
class RingRules:
    """One rung of the ring's relaxation ladder. readsPerGap None is unbounded;
    loadsPerGap None is the fewest the half allows (ringLoadCap)."""
    readsPerGap: Optional[int] = 2
    lead: int = 6
    loadsPerGap: Optional[int] = 1

    @property
    def fenceLead(self) -> int:
        """MFMAs a read stays ahead of the next local-read fence of its half."""
        return min(self.lead, RING_FENCE_LEAD_MFMAS)

    @property
    def dense(self) -> bool:
        """The last rung: no capacity or lead limit, only the hard ordering rules."""
        return self.readsPerGap is None


# Reads per gap rise first: a third or fourth read in a gap costs only issue
# slots. The lead then shrinks, which exposes LDS latency at the consumer or the
# fence. Loads sharing gaps, and then the dense rung, come last: loads sharing
# a gap stall the MFMA stream.
RING_LADDER = (
    tuple(RingRules(reads, 6, 1) for reads in (2, 3, 4))
    + tuple(RingRules(4, lead, 1) for lead in (5, 4, 3, 2, 1, 0))
    + (RingRules(4, 0, None), RingRules(None, 0, None)))


def ringLoadCap(perGap: Optional[int], count: int, gaps: int) -> int:
    """Loads a gap may take: perGap, or when it is None two or the even share
    if that is more."""
    if perGap is not None:
        return perGap
    return max(2, -(-count // gaps)) if gaps else 2


class RingInfeasible(Exception):
    """A load or read has no gap left in its window."""


@dataclass
class RingRead:
    floor: int
    deadline: int
    chain: int
    name: str = ""
    target: Optional[int] = None
    onGrid: bool = False


@dataclass
class RingHalf:
    """One half's gaps. Gap g follows the half's MFMA g.

    barrierGap opens the half. loadGaps lists, in order, the gaps a load may take.
    readBlocked holds gaps no ds_read may take, reserved the ds_reads a gap
    already holds (scale refreshes placed by the shadow plan) and busy the other
    issue slots a gap already fills (waits and the barrier).
    """
    gaps: int
    barrierGap: int
    loadGaps: List[int]
    loadCount: int
    reads: List[RingRead]
    readBlocked: Set[int] = field(default_factory=set)
    reserved: Dict[int, int] = field(default_factory=dict)
    busy: Dict[int, int] = field(default_factory=dict)
    barrierRead: bool = True
    readsPerGap: Optional[int] = 2


def ringLoadTargets(loadGaps: Sequence[int], count: int,
                    perGap: Optional[int] = 1) -> List[int]:
    """count gaps of loadGaps, one at the middle of each of count equal shares.

    With more loads than gaps the loads spread evenly, at most
    ringLoadCap(perGap) to a gap.
    """
    if count <= 0:
        return []
    n = len(loadGaps)
    if not n or n * ringLoadCap(perGap, count, n) < count:
        raise RingInfeasible(f"{count} loads over {n} load gaps")
    if n < count:
        return [loadGaps[k * n // count] for k in range(count)]
    return [loadGaps[(2 * k + 1) * n // (2 * count)] for k in range(count)]


def ringLoadsClearOfReads(loadGaps: Sequence[int], loadTargets: Sequence[int],
                          reads: Sequence[RingRead], perGap: Optional[int] = 1) -> List[int]:
    """loadTargets, or, when reads had to take some of them, count loads spread
    the same way over the load gaps no read holds (if enough are left)."""
    taken = {read.target for read in reads}
    if not taken & set(loadTargets):
        return list(loadTargets)
    free = [g for g in loadGaps if g not in taken]
    if len(free) < len(loadTargets):
        return list(loadTargets)
    return ringLoadTargets(free, len(loadTargets), perGap)


def _chainOrdered(reads: List[RingRead]):
    """Floors rise and deadlines fall back along each chain, so EDF keeps chain order."""
    lastFloor = {}
    for read in reads:
        read.floor = max(read.floor, lastFloor.get(read.chain, read.floor))
        lastFloor[read.chain] = read.floor
    nextDeadline = {}
    for read in reversed(reads):
        read.deadline = min(read.deadline, nextDeadline.get(read.chain, read.deadline))
        nextDeadline[read.chain] = read.deadline


def _readGrid(half: RingHalf, loadSet: Set[int], last: int) -> Dict[int, int]:
    """Uniform read targets from the barrier gap to last, moved off load gaps."""
    grid: Dict[int, int] = {}
    n = len(half.reads)
    if not n:
        return grid
    first = half.barrierGap
    span = max(1, last - first + 1)
    cap = half.readsPerGap if half.readsPerGap is not None else n

    def room(g):
        return (first <= g <= last and g not in loadSet and g not in half.readBlocked
                and grid.get(g, 0) + half.reserved.get(g, 0) < cap)

    for k in range(n):
        target = first + k * span // n
        for d in range(span + 1):
            spot = next((g for g in (target - d, target + d) if room(g)), None)
            if spot is not None:
                grid[spot] = grid.get(spot, 0) + 1
                break
    return grid


def ringReadTargets(half: RingHalf, loadTargets: Sequence[int]) -> List[RingRead]:
    """Give every read of half a target gap (RingRead.target), or raise RingInfeasible."""
    reads = half.reads
    _chainOrdered(reads)
    for read in reads:
        if read.floor > read.deadline:
            raise RingInfeasible(
                f"{read.name or 'ds_read'}: empty window [{read.floor}, {read.deadline}]")
    loadSet = set(loadTargets)
    last = max((read.deadline for read in reads), default=half.barrierGap)
    grid = _readGrid(half, loadSet, last)
    count = dict(half.reserved)
    used: Dict[int, int] = {}

    def take(g, read, onGrid):
        read.target = g
        read.onGrid = onGrid
        count[g] = count.get(g, 0) + 1
        if onGrid:
            used[g] = used.get(g, 0) + 1

    cap = half.readsPerGap if half.readsPerGap is not None else len(reads)
    loadsAt = {g: list(loadTargets).count(g) for g in loadSet}

    def free(g):
        if g in half.readBlocked:
            return 0
        # An m0 write or a placed wait can take the slot no ds_read may; each load
        # takes two slots and the reads share the rest.
        taken = half.busy.get(g, 0) + 2 * loadsAt.get(g, 0)
        return min(cap, RING_GAP_SLOTS - max(1, taken)) - count.get(g, 0)

    if half.barrierRead and reads:
        heads = {}
        for read in reads:
            heads.setdefault(read.chain, read)
        candidates = [r for r in heads.values()
                      if r.floor <= half.barrierGap <= r.deadline]
        if candidates and half.barrierGap not in half.readBlocked:
            take(half.barrierGap,
                 min(candidates, key=lambda r: (r.deadline, reads.index(r))), True)
        else:
            half.barrierRead = False

    passes = (
        lambda g: min(grid.get(g, 0) - used.get(g, 0), free(g)),
        lambda g: 0 if g in loadSet else free(g),
        free,
        # A load target full of reads moves its load on; the half's check decides.
        lambda g: 0 if g in half.readBlocked else cap - count.get(g, 0),
    )
    pending = [read for read in reads if read.target is None]
    for capacity in passes:
        pending = _edf(pending, capacity, half.gaps,
                       lambda g, read, onGrid=capacity is passes[0]: take(g, read, onGrid))
        if not pending:
            break
    if pending:
        raise RingInfeasible(
            f"{pending[0].name or 'ds_read'}: window [{pending[0].floor}, "
            f"{pending[0].deadline}] full")
    return reads


def _edf(reads, capacity, gaps, take):
    """Earliest deadline first along the half; returns the reads left unplaced."""
    order = sorted(range(len(reads)), key=lambda i: reads[i].floor)
    heap, k, unplaced = [], 0, []
    for g in range(gaps):
        while k < len(order) and reads[order[k]].floor <= g:
            i = order[k]
            heapq.heappush(heap, (reads[i].deadline, i))
            k += 1
        while heap and heap[0][0] < g:
            unplaced.append(reads[heapq.heappop(heap)[1]])
        room = capacity(g)
        while heap and room > 0:
            take(g, reads[heapq.heappop(heap)[1]])
            room -= 1
    unplaced += [reads[i] for _, i in heap]
    unplaced += [reads[i] for i in order[k:]]
    return sorted(unplaced, key=reads.index)
