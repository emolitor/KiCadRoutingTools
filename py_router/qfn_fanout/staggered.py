"""
Staggered surface fan-out for fine-pitch QFN/QFP pads, planned per side.

The radial fan (`calculate_fanout_stub`) gives every pad its own stub: straight
out, then a 45-degree leg. Two such legs from adjacent pads run parallel only
pitch/sqrt(2) apart, so at 0.4 mm pitch with a 0.2 mm track and 0.15 mm
clearance (0.283 mm against the 0.35 mm needed) no pair of them is legal, the
legs collapse to bare straight escapes, and the router is left to find every
exit one net at a time -- where the first net to arrive closes its neighbour's
only way out.

Here a run of adjacent pads is planned as ONE bundle of lanes:

* every lane leaves its pad straight, at the pad pitch (legal whenever the
  pitch is at least track width plus clearance);
* where the bundle turns 45 degrees, the bend points are staggered along the
  escape axis so the diagonals keep that same pitch (the lanes are parallel
  offsets of one centreline);
* the lane ends are spread to `fan_pitch` (about 1 mm: room at each end for a
  track either side, or a via of its own) and land on the routing grid.

A bundle takes one of these shapes, the least copper among the legal
candidates its search reaches:

  fan     straight - 45 - straight, the lanes moving sideways by amounts that
          grow across the bundle (one-sided, or a V about a pivot lane);
  corner  straight - 45 - then ALONG the part's edge, the lanes stacked at
          `fan_pitch` away from the part (the way out of a corner pocket);
  jog     straight - 45 - straight at the pad pitch to pass a gap between
          nearby parts, then a fan.

"Legal" is decided by the caller's `blocked(p1, p2, net_id)` for every whole
segment (the radial fan's own test: board edge, existing tracks and vias,
holes and keep-outs, every pad's true copper), by exact segment distances
between the plan's lanes at the nets' pair clearance, and by a run-out probe:
the first `RUNOUT` mm straight ahead of each lane end must be free too, so an
end is never laid facing a wall, and a later bundle keeps out of it. A bundle
with no room for `fan_pitch` is tried at smaller pitches and, last, left as
straight escapes with staggered ends. A straight escape is laid only where it
clears the lanes already planned -- a pad with none is dropped and reported --
and keeps out of their run-outs where it can: a bare escape that cannot is
laid and reported. The straight escapes themselves are promised no run-out.

The search is a fixed order of candidates, not an optimiser: fans before
corners, a jog only when neither exists, the largest pitch that works, the
first bend stagger that works at it, and for a corner the first depth that
has a legal candidate. Within what it reaches it keeps the least copper.
`CHECK_BUDGET` bounds each bundle's search on its own (the check cache is
emptied between bundles, so one bundle's search cannot change what the next
one's budget buys).

Geometry is worked in a per-bundle frame (depth along the pads' escape axis,
lateral along the edge) and is exact for any part rotation. On a part placed
at a multiple of 90 degrees the front the ends finish on is on the routing
grid, and so is every end that moved sideways from a snapped anchor; a fan
whose pivot lane runs straight keeps that pad's own line, and its other ends
sit whole pitches from it, on the grid only if the pad is.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from geometry_utils import segment_to_segment_distance

Point = Tuple[float, float]

#: The furthest (mm) a lane may run from its pad centre, along the escape
#: axis or sideways. The caller measures every pad within this of the part.
MAX_REACH = 12.0
#: Free length (mm) required straight ahead of every lane end: room for the
#: router to leave the end, drop a via and turn. At 1.0 an end could still be
#: laid facing a pad just past the probe, and a neighbour's via then closed it.
RUNOUT = 2.0
#: The furthest (mm) from a pad centre, along either board axis, that the plan
#: tests copper: a lane may reach MAX_REACH along each of the part's own axes
#: (sqrt(2) times that on a board axis for a part at 45 degrees), and the
#: run-out probe goes RUNOUT beyond a lane's end. The caller must measure
#: every pad within this of the pads being fanned.
PLAN_REACH = MAX_REACH * math.sqrt(2) + RUNOUT
#: Shortest final straight (mm) after a lane's last bend.
TAIL_MIN = 0.1
#: tan(22.5 deg): the bend-point stagger per mm of lane spacing that makes
#: the diagonals of a 45-degree turn parallel offsets at the same pitch.
_MITRE = math.tan(math.pi / 8)
#: Search steps (mm): the depth of a bundle's first bend, a sideways move,
#: and the coarser steps of the jog search.
_DEPTH_STEP = 0.05
_STEP = 0.1
_JOG_STEP = 0.2
#: Pitches tried when `fan_pitch` does not fit, as fractions of it.
_PITCH_LADDER = (1.0, 0.8, 0.6)
#: Depth stagger (mm) between neighbouring ends of a straight-only bundle.
_STRAIGHT_STAGGER = 0.6
#: Segment checks one bundle's search may spend, over every pitch it tries.
#: A count, never a clock, so a run lays the same copper every time. A long
#: pad run boxed in by other parts has no fan to find, and without the bound
#: the jog search looked for one for minutes.
CHECK_BUDGET = 40000
_EPS = 1e-6


@dataclass
class PlannedLane:
    """One pad's stub: `points` is its polyline in board coordinates, from
    the pad centre to the lane end."""
    info: object                     # qfn_fanout.types.PadInfo
    points: List[Point]
    shape: str                       # 'fan', 'corner', 'jog', 'straight'

    @property
    def net_id(self) -> int:
        return self.info.pad.net_id


@dataclass
class StaggeredPlan:
    lanes: List[PlannedLane] = field(default_factory=list)
    dropped: List[object] = field(default_factory=list)      # PadInfo
    lines: List[str] = field(default_factory=list)
    groups: List[Dict] = field(default_factory=list)

    def tracks(self, layer: str, width: float) -> List[Dict]:
        out = []
        for lane in self.lanes:
            for a, b in zip(lane.points, lane.points[1:]):
                if math.hypot(b[0] - a[0], b[1] - a[1]) > 1e-4:
                    out.append({'start': a, 'end': b, 'width': width,
                                'layer': layer, 'net_id': lane.net_id})
        return out


class _Frame:
    """A bundle's working frame: `depth` along the escape axis from the pad
    centres, `lat` along the edge. Snaps a coordinate to the routing grid when
    the frame is axis-aligned on the board (else leaves it alone)."""

    def __init__(self, origin: Point, e: Point, grid: float):
        self.o = origin
        self.e = e
        self.t = (-e[1], e[0])
        self.grid = grid
        self.aligned = grid > 0 and (abs(e[0]) < 1e-9 or abs(e[1]) < 1e-9)

    def to_local(self, p: Point) -> Tuple[float, float]:
        dx, dy = p[0] - self.o[0], p[1] - self.o[1]
        return (dx * self.e[0] + dy * self.e[1], dx * self.t[0] + dy * self.t[1])

    def to_board(self, d: float, lat: float) -> Point:
        return (self.o[0] + self.e[0] * d + self.t[0] * lat,
                self.o[1] + self.e[1] * d + self.t[1] * lat)

    def _snap(self, v: float, axis: Point, direction: int) -> float:
        """`v` along `axis` moved (not at all, or forward in `direction`) so
        the board coordinate that axis drives lands on the grid."""
        if not self.aligned:
            return v
        k = 0 if abs(axis[0]) > 0.5 else 1          # board axis this drives
        sign = 1.0 if axis[k] > 0 else -1.0
        board = self.o[k] + sign * v
        g = self.grid
        want = sign * direction                      # board direction to move
        n = board / g
        r = round(n)
        if abs(n - r) < 1e-6:
            snapped = r * g
        elif want > 0:
            snapped = math.ceil(n - 1e-9) * g
        else:
            snapped = math.floor(n + 1e-9) * g
        return (snapped - self.o[k]) / sign

    def snap_depth(self, d: float) -> float:
        """The first on-grid depth at or beyond `d`."""
        return self._snap(d, self.e, +1)

    def snap_lat(self, lat: float, direction: int) -> float:
        """The first on-grid lateral at `lat` or beyond it in `direction`."""
        return self._snap(lat, self.t, direction if direction else +1)


def _path_len(pts: Sequence[Tuple[float, float]]) -> float:
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))


def _clean(pts: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Drop repeated points and merge collinear legs."""
    out: List[Tuple[float, float]] = []
    for p in pts:
        if out and math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) < 1e-6:
            continue
        if len(out) >= 2:
            ax, ay = out[-1][0] - out[-2][0], out[-1][1] - out[-2][1]
            bx, by = p[0] - out[-1][0], p[1] - out[-1][1]
            if abs(ax * by - ay * bx) < 1e-9 and ax * bx + ay * by > 0:
                out[-1] = p
                continue
        out.append(p)
    return out


class _BudgetSpent(Exception):
    """A bundle's search has used its CHECK_BUDGET."""


class _Group:
    """A run of adjacent pads on one side, with its frame and search."""

    def __init__(self, infos, frame: _Frame, pitch: float, planner):
        self.frame = frame
        self.pl = planner
        rows = sorted(((frame.to_local((pi.pad.global_x, pi.pad.global_y)), pi)
                       for pi in infos), key=lambda r: r[0][1])
        self.infos = [pi for _, pi in rows]
        self.z = [loc[0] for loc, _ in rows]           # pad-centre depth (~0)
        self.u = [loc[1] for loc, _ in rows]           # lateral
        self.h = [pi.pad_width / 2 for pi in self.infos]
        self.nets = [pi.pad.net_id for pi in self.infos]
        self.n = len(self.infos)
        self.pitch = pitch
        if self.n > 1:
            self.pitch = min(b - a for a, b in zip(self.u, self.u[1:]))
        # the stagger that keeps the bundle's pitch on a diagonal, and the
        # least one track width plus clearance allows there (for a pocket too
        # shallow for the first)
        tight = math.sqrt(2) * (planner.spacing + 0.005) - self.pitch
        self.staggers = [max(self.pitch * _MITRE, tight)]
        if tight > 0 and tight < self.staggers[0] - 0.01:
            self.staggers.append(tight)
        self.stagger = self.staggers[0]
        self.straight_max: List[float] = []

    # ---- static checks -------------------------------------------------
    def clear(self, i: int, a, b) -> bool:
        """A lane-i leg (local points) against the board."""
        fr = self.frame
        return self.pl.static_clear(fr.to_board(*a), fr.to_board(*b), self.nets[i])

    def _reach(self, i: int, start, limit: float, floor: float) -> float:
        """How far lane i can run straight on from `start` (a local point),
        as a depth no greater than `limit`; `floor` is a depth already known
        to be clear. By bisection: a longer straight only meets more copper."""
        lat = start[1]
        if self.clear(i, start, (limit, lat)):
            return limit
        lo, hi = floor, limit
        while hi - lo > 0.01:
            mid = (lo + hi) / 2
            if self.clear(i, start, (mid, lat)):
                lo = mid
            else:
                hi = mid
        return lo

    def find_straight_max(self) -> None:
        """How far each lane can run straight out of its pad (a length from
        the pad centre; 0 when even the bare escape is blocked)."""
        for i in range(self.n):
            start = (self.z[i], self.u[i])
            first = self.h[i] + self.pl.extension
            if not self.clear(i, start, (self.z[i] + first, self.u[i])):
                self.straight_max.append(0.0)
                continue
            self.straight_max.append(
                self._reach(i, start, self.z[i] + MAX_REACH, self.z[i] + first) - self.z[i])

    # ---- shapes --------------------------------------------------------
    def fan_from(self, starts, base: float, centre: float, shift: float,
                 pitch: float):
        """Fan legs for lanes standing at `starts` [(depth, lat)] and heading
        out: lane i ends at lateral `anchor + (i - centre) * pitch`, bending at
        depths staggered from `base` so the outermost lane turns first.
        `shift` moves every end sideways (a one-sided fan's pivot lane then
        bends too). Returns (legs per lane, probes) or None when a lane would
        have to move against its side of the fan."""
        fr, n = self.frame, self.n
        lo_i, hi_i = int(math.floor(centre)), int(math.ceil(centre))
        direction = (shift > 0) - (shift < 0)
        if lo_i == hi_i:
            anchor = starts[lo_i][1] + shift
            if direction or n == 1:
                anchor = fr.snap_lat(anchor, direction)
            else:
                # a pivot lane that runs straight keeps its own lateral
                anchor = fr.snap_lat(anchor, +1) if abs(
                    fr.snap_lat(anchor, +1) - anchor) < _EPS else anchor
        else:
            # between two lanes: the ends, not the midpoint, go on the grid
            mid = (starts[lo_i][1] + starts[hi_i][1]) / 2 + shift
            anchor = fr.snap_lat(mid - pitch / 2, -1) + pitch / 2
        far = max(centre, n - 1 - centre)
        rows = []
        for i in range(n):
            d0, u0 = starts[i]
            end_lat = anchor + (i - centre) * pitch
            move = end_lat - u0
            side = (i > centre) - (i < centre)
            if side * move < -_EPS or (side == 0 and direction * move < -_EPS):
                return None
            bend = base + (far - abs(i - centre)) * self.stagger
            if bend < d0 - _EPS:
                return None
            rows.append((d0, u0, bend, move, end_lat))
        # every lane runs on to ONE front, past the deepest bend: an end set
        # back among its neighbours' diagonals is the one a neighbour's route
        # closes in
        tip = fr.snap_depth(max(bend + abs(move) for _, _, bend, move, _ in rows)
                            + TAIL_MIN)
        legs, probes = [], []
        for d0, u0, bend, move, end_lat in rows:
            if abs(move) < _EPS:
                pts = [(d0, u0), (tip, u0)]
            else:
                pts = [(d0, u0), (bend, u0), (bend + abs(move), end_lat), (tip, end_lat)]
            legs.append(pts)
            probes.append(((tip, pts[-1][1]), (tip + RUNOUT, pts[-1][1])))
        return legs, probes

    def corner_from(self, base: float, first_move: float, sigma: int, pitch: float):
        """Corner legs: lane q (q = 0 the lane furthest along `sigma`) leaves
        its straight at `base + q * stagger`, runs 45 degrees to a depth
        stacked `pitch` apart, then along the edge in direction `sigma`."""
        fr, n = self.frame, self.n
        lane0 = fr.snap_depth(base + first_move)
        rows = []
        for i in range(n):
            q = (n - 1 - i) if sigma > 0 else i
            bend = self.z[i] + base + q * self.stagger
            depth = self.z[i] + lane0 + q * pitch
            move = depth - bend
            if move < _EPS:
                return None
            rows.append((i, bend, depth, self.u[i] + sigma * move))
        # one front along the edge, as fan_from keeps one away from the part
        tip = fr.snap_lat(sigma * max(sigma * lat for _, _, _, lat in rows)
                          + sigma * TAIL_MIN, sigma)
        legs, probes = [None] * n, [None] * n
        for i, bend, depth, lat in rows:
            legs[i] = [(self.z[i], self.u[i]), (bend, self.u[i]), (depth, lat), (depth, tip)]
            probes[i] = ((depth, tip), (depth, tip + sigma * RUNOUT))
        return legs, probes

    # ---- evaluation ----------------------------------------------------
    def feasible(self, paths, probes) -> bool:
        """Every leg against the board, the lanes against each other and the
        lanes already placed, and the run-out ahead of each end."""
        fr, pl = self.frame, self.pl
        for i, pts in enumerate(paths):
            for k, (a, b) in enumerate(zip(pts, pts[1:])):
                if max(abs(a[0]), abs(b[0])) > MAX_REACH or \
                        max(abs(a[1] - self.u[i]), abs(b[1] - self.u[i])) > MAX_REACH:
                    return False
                if k == 0 and abs(b[1] - a[1]) < _EPS \
                        and b[0] - self.z[i] <= self.straight_max[i] + _EPS:
                    continue            # inside the lane's measured straight
                if not self.clear(i, a, b):
                    return False
        board = [[fr.to_board(*p) for p in pts] for pts in paths]
        for i in range(self.n):
            for j in range(i + 1, self.n):
                if self.nets[i] == self.nets[j]:
                    continue
                if not pl.lanes_apart(board[i], self.nets[i], board[j], self.nets[j]):
                    return False
        for i in range(self.n):
            if not pl.clear_of_placed(board[i], self.nets[i]):
                return False
            # ... nor through the run-out an earlier bundle's end was promised
            if not pl.clear_of_reserved(board[i], self.nets[i]):
                return False
        for i, (a, b) in enumerate(probes):
            ga, gb = fr.to_board(*a), fr.to_board(*b)
            if not pl.static_clear(ga, gb, self.nets[i]):
                return False
            if not pl.clear_of_placed([ga, gb], self.nets[i]):
                return False
            if not pl.clear_of_reserved([ga, gb], self.nets[i]):
                return False
            for j in range(self.n):
                if j != i and self.nets[i] != self.nets[j] and \
                        not pl.lanes_apart([ga, gb], self.nets[i], board[j], self.nets[j]):
                    return False
        return True

    def _centres(self) -> List[float]:
        """Fan pivots: the bundle's middle first, then outwards to its ends."""
        n = self.n
        mid = (n - 1) / 2
        cs = [k / 2 for k in range(0, 2 * (n - 1) + 1)]
        return sorted(cs, key=lambda c: (abs(c - mid), c))

    def search(self, pitch: float):
        """The cheapest legal plan at `pitch`: (cost, shape, paths) or None."""
        n = self.n
        best = None
        self.found = None           # the best so far, for a search cut short
        a_min = max(self.h) + self.pl.extension
        a_cap = min(self.straight_max)
        depths = []
        a = a_min
        while a <= a_cap + _EPS:
            depths.append(a)
            a += _DEPTH_STEP
        starts = [(self.z[i], self.u[i]) for i in range(n)]
        max_shift = 4.0

        def cost_of(paths):
            return sum(_path_len(p) for p in paths)

        def consider(shape, paths, probes):
            nonlocal best
            paths = [_clean(p) for p in paths]
            cost = cost_of(paths)
            if best is not None and cost >= best[0] - _EPS:
                return False
            if not self.feasible(paths, probes):
                return False
            best = self.found = (cost, shape, paths, probes)
            return True

        # fan: a V about each pivot, and one-sided with a sideways shift
        for centre in self._centres():
            shifts = [0.0]
            if centre == 0 or centre == n - 1:
                sgn = [+1] if centre == 0 else [-1]
                if n == 1:
                    sgn = [+1, -1]
                k = 1
                while k * _STEP <= max_shift + _EPS:
                    shifts += [s * k * _STEP for s in sgn]
                    k += 1
            for shift in shifts:
                for a in depths:
                    got = self.fan_from(starts, a, centre, shift, pitch)
                    if got is None:
                        break
                    legs, probes = got
                    if any(len(legs[i]) > 2 and
                           legs[i][1][0] - self.z[i] > self.straight_max[i] + _EPS
                           for i in range(n)):
                        break
                    if best is not None and cost_of(legs) >= best[0]:
                        break
                    if consider('fan', legs, probes):
                        break
        # corner: out, 45, then along the edge
        for sigma in (+1, -1):
            found = False
            for a in depths:
                if found:
                    break
                if any(a + ((n - 1 - i) if sigma > 0 else i) * self.stagger
                       > self.straight_max[i] + _EPS for i in range(n)):
                    break
                k = 1
                while k * _STEP <= max_shift + _EPS:
                    got = self.corner_from(a, k * _STEP, sigma, pitch)
                    k += 1
                    if got is None:
                        continue
                    legs, probes = got
                    if best is not None and cost_of(legs) >= best[0]:
                        break
                    if consider('corner', legs, probes):
                        found = True
                        break
        if best is not None or n == 1:
            return best
        # jog: out, a uniform 45-degree step sideways at the pad pitch, on
        # straight past whatever stood in the way, then a fan
        mitre = self.pitch * _MITRE
        # beyond the gap the fan pivots on the middle lane or on an end one
        jog_centres = []
        for c in (self._centres()[0], 0.0, float(n - 1)):
            if c not in jog_centres:
                jog_centres.append(c)
        for sigma in (+1, -1):
            for a in depths[::4]:
                bends = [a + ((n - 1 - i) if sigma > 0 else i) * mitre for i in range(n)]
                if any(bends[i] > self.straight_max[i] + _EPS for i in range(n)):
                    break
                k = 1
                while k * _JOG_STEP <= 3.0 + _EPS:
                    jog = k * _JOG_STEP
                    k += 1
                    pre = [[(self.z[i], self.u[i]), (self.z[i] + bends[i], self.u[i]),
                            (self.z[i] + bends[i] + jog, self.u[i] + sigma * jog)]
                           for i in range(n)]
                    if best is not None and cost_of(pre) >= best[0]:
                        break
                    if not all(self.clear(i, pre[i][1], pre[i][2]) for i in range(n)):
                        continue
                    after = [p[-1] for p in pre]
                    base0 = max(p[0] for p in after)
                    # how far the jogged bundle can run on, lane by lane
                    reach = min(self._reach(i, after[i], MAX_REACH, after[i][0])
                                for i in range(n))
                    for centre in jog_centres:
                        run = 0.0
                        while base0 + run <= reach + _EPS:
                            got = self.fan_from(after, base0 + run, centre, 0.0, pitch)
                            run += _JOG_STEP
                            if got is None:
                                break
                            legs, probes = got
                            paths = [pre[i] + legs[i][1:] for i in range(n)]
                            if best is not None and \
                                    cost_of([_clean(p) for p in paths]) >= best[0]:
                                break
                            if consider('jog', paths, probes):
                                break
        return best

    def straight_only(self):
        """The fallback: straight escapes, neighbouring ends staggered in
        depth. Returns (paths by lane index, dropped lane indices)."""
        fr = self.frame
        paths, dropped = {}, []
        for i in range(self.n):
            if self.straight_max[i] <= 0.0:
                dropped.append(i)
                continue
            bare = self.h[i] + self.pl.extension
            tip = fr.snap_depth(self.z[i] + bare + (i % 3) * _STRAIGHT_STAGGER) - self.z[i]
            if tip > self.straight_max[i] + _EPS:
                tip = bare
            paths[i] = [(self.z[i], self.u[i]), (self.z[i] + tip, self.u[i])]
        return paths, dropped


class _Planner:
    def __init__(self, track_width, extension, blocked, pair_clearance):
        self.w = track_width
        self.extension = extension
        self._blocked = blocked
        self._pair = pair_clearance
        self.spacing = track_width            # + clearance, set by the caller
        self.placed: List[Tuple[List[Point], int]] = []
        #: the run-outs ahead of the placed lanes' ends: kept free of every
        #: later bundle's lanes and run-outs
        self.reserved: List[Tuple[List[Point], int]] = []
        self._cache: Dict[Tuple, bool] = {}
        self.checks = 0
        self.budget: Optional[int] = None     # checks left in a bundle's search

    def static_clear(self, a: Point, b: Point, net_id: int) -> bool:
        key = (round(a[0], 5), round(a[1], 5), round(b[0], 5), round(b[1], 5), net_id)
        hit = self._cache.get(key)
        if hit is None:
            if self.budget is not None:
                if self.budget <= 0:
                    raise _BudgetSpent()
                self.budget -= 1
            self.checks += 1
            hit = self._cache[key] = not self._blocked(a, b, net_id)
        return hit

    def lanes_apart(self, pa, net_a, pb, net_b) -> bool:
        need = self.w + self._pair(net_a, net_b) - _EPS
        ax = [p[0] for p in pa]
        ay = [p[1] for p in pa]
        bx = [p[0] for p in pb]
        by = [p[1] for p in pb]
        if min(ax) - max(bx) > need or min(bx) - max(ax) > need or \
                min(ay) - max(by) > need or min(by) - max(ay) > need:
            return True
        for a1, a2 in zip(pa, pa[1:]):
            for b1, b2 in zip(pb, pb[1:]):
                if segment_to_segment_distance(a1[0], a1[1], a2[0], a2[1],
                                               b1[0], b1[1], b2[0], b2[1]) < need:
                    return False
        return True

    def clear_of_placed(self, pts, net_id) -> bool:
        for other, onet in self.placed:
            if onet != net_id and not self.lanes_apart(pts, net_id, other, onet):
                return False
        return True

    def clear_of_reserved(self, pts, net_id) -> bool:
        for other, onet in self.reserved:
            if onet != net_id and not self.lanes_apart(pts, net_id, other, onet):
                return False
        return True


def _bundles(pad_infos, pad_pitch: float) -> List[List[object]]:
    """Runs of adjacent pads: same side and escape direction, each within
    1.5 pad pitches of the next along the edge."""
    by_side: Dict[Tuple, List[object]] = {}
    for pi in pad_infos:
        ex, ey = pi.escape_direction
        by_side.setdefault((pi.side, round(ex, 3), round(ey, 3)), []).append(pi)
    out = []
    for (_side, ex, ey), infos in sorted(by_side.items()):
        tx, ty = -ey, ex
        infos = sorted(infos, key=lambda pi: pi.pad.global_x * tx + pi.pad.global_y * ty)
        run = [infos[0]]
        for prev, cur in zip(infos, infos[1:]):
            gap = ((cur.pad.global_x - prev.pad.global_x) * tx
                   + (cur.pad.global_y - prev.pad.global_y) * ty)
            if gap > 1.5 * pad_pitch + _EPS:
                out.append(run)
                run = []
            run.append(cur)
        out.append(run)
    return out


def plan_staggered_fanout(pad_infos,
                          track_width: float,
                          extension: float,
                          grid_step: float,
                          fan_pitch: float,
                          blocked: Callable[[Point, Point, int], bool],
                          pair_clearance: Callable[[int, int], float],
                          pad_pitch: Optional[float] = None,
                          cancel: Optional[Callable[[], bool]] = None,
                          ) -> StaggeredPlan:
    """Plan the staggered fan-out of `pad_infos` (the edge pads of one part).

    `blocked(p1, p2, net_id)` says whether a track of `net_id` from p1 to p2
    (board mm) breaks a rule against anything already on the board;
    `pair_clearance(net_a, net_b)` is the clearance between two of the plan's
    own tracks. Bundles are planned largest first, each clear of the ones
    before it and of the run-outs ahead of their ends.
    """
    plan = StaggeredPlan()
    infos = [pi for pi in pad_infos if pi.side != 'center']
    if not infos:
        return plan
    planner = _Planner(track_width, extension, blocked, pair_clearance)
    nets = sorted({pi.pad.net_id for pi in infos})
    planner.spacing = track_width + min(
        [pair_clearance(a, b) for a in nets for b in nets if a < b]
        or [pair_clearance(nets[0], nets[0])])
    if not pad_pitch:
        gaps = []
        for run in _bundles(infos, 1e9):
            e = run[0].escape_direction
            lat = sorted(pi.pad.global_x * -e[1] + pi.pad.global_y * e[0] for pi in run)
            gaps += [b - a for a, b in zip(lat, lat[1:]) if b - a > 1e-3]
        pad_pitch = min(gaps) if gaps else 0.5
    grid = grid_step if grid_step and grid_step > 0 else 0.0
    if not (fan_pitch and math.isfinite(fan_pitch) and fan_pitch > 0):
        raise ValueError(f"fan_pitch must be a positive number of mm, got {fan_pitch!r}")
    pitches = []
    for f in _PITCH_LADDER:
        p = fan_pitch * f
        if grid:
            p = max(grid, round(p / grid) * grid)
        if p > pad_pitch + _EPS and p not in pitches:
            pitches.append(p)

    groups = []
    for run in _bundles(infos, pad_pitch):
        pad0 = run[0].pad
        frame = _Frame((pad0.global_x, pad0.global_y), run[0].escape_direction, grid)
        groups.append(_Group(run, frame, pad_pitch, planner))
    groups.sort(key=lambda g: -g.n)

    for g in groups:
        if cancel is not None and cancel():
            break
        # each bundle starts with an empty check cache: what its budget buys
        # then depends on the bundle and the board, not on which checks the
        # bundles before it happened to make
        planner._cache = {}
        g.find_straight_max()
        label = (f"{g.infos[0].side} pads "
                 f"{g.infos[0].pad.pad_number}..{g.infos[-1].pad.pad_number} "
                 f"({g.n} lane{'s' if g.n != 1 else ''})")
        chosen = None
        cut_short = False
        if min(g.straight_max) > 0.0 and g.pitch >= planner.spacing - _EPS:
            planner.budget = CHECK_BUDGET
            pitch = None
            try:
                for pitch in pitches:
                    for g.stagger in g.staggers:
                        got = g.search(pitch)
                        if got is not None:
                            chosen = (pitch,) + got
                            break
                    if chosen is not None:
                        break
            except _BudgetSpent:
                # keep what the search had found when its checks ran out
                cut_short = True
                if g.found is not None:
                    chosen = (pitch,) + g.found
            planner.budget = None
        fr = g.frame
        if chosen is not None:
            pitch, cost, shape, paths, probes = chosen
            for i, pts in enumerate(paths):
                board = [fr.to_board(*p) for p in pts]
                plan.lanes.append(PlannedLane(g.infos[i], board, shape))
                planner.placed.append((board, g.nets[i]))
            for i, (a, b) in enumerate(probes):
                planner.reserved.append(([fr.to_board(*a), fr.to_board(*b)], g.nets[i]))
            plan.groups.append({'label': label, 'shape': shape, 'pitch': pitch,
                                'lanes': g.n, 'copper_mm': round(cost, 2)})
            plan.lines.append(f"Staggered fan: {label}: {shape}, ends at "
                              f"{pitch:g} mm pitch, {cost:.1f} mm of copper"
                              + (f" (search stopped at {CHECK_BUDGET} checks)"
                                 if cut_short else ""))
            continue
        paths, dropped = g.straight_only()
        in_runout = 0
        for i, pts in sorted(paths.items()):
            # The staggered end, else the bare escape, whichever clears every
            # lane already planned (this bundle's included) and every run-out
            # promised to one. A bare escape that clears the LANES but not a
            # run-out is still laid: it reaches a track width past its own
            # pad, and a pad with no escape at all is the worse outcome. One
            # that does not clear the lanes is never laid: the pad is dropped.
            bare = [fr.to_board(*pts[0]),
                    fr.to_board(g.z[i] + g.h[i] + extension, g.u[i])]
            board = None
            for b in ([fr.to_board(*p) for p in pts], bare):
                if planner.clear_of_placed(b, g.nets[i]) \
                        and planner.clear_of_reserved(b, g.nets[i]):
                    board = b
                    break
            if board is None and planner.clear_of_placed(bare, g.nets[i]):
                board = bare
                in_runout += 1
            if board is None:
                dropped.append(i)
                continue
            plan.lanes.append(PlannedLane(g.infos[i], board, 'straight'))
            planner.placed.append((board, g.nets[i]))
        for i in sorted(dropped):
            plan.dropped.append(g.infos[i])
        plan.groups.append({'label': label, 'shape': 'straight', 'pitch': g.pitch,
                            'lanes': g.n - len(dropped), 'dropped': len(dropped)})
        why = ("the pad pitch is below track width plus clearance"
               if g.pitch < planner.spacing - _EPS else
               f"no legal fan found in {CHECK_BUDGET} checks" if cut_short else
               "no legal fan found at " + ', '.join(f"{p:g}" for p in pitches) + " mm pitch")
        plan.lines.append(f"Staggered fan: {label}: straight escapes with staggered "
                          f"ends ({why})"
                          + (f"; {in_runout} bare escape(s) laid inside a run-out "
                             f"kept for an earlier bundle" if in_runout else "")
                          + (f"; {len(dropped)} pad(s) with no legal straight escape "
                             f"dropped" if dropped else ""))
    plan.lines.append(f"Staggered fan: {len(plan.lanes)} stub(s) in "
                      f"{len(groups)} bundle(s), {planner.checks} segment checks")
    return plan
