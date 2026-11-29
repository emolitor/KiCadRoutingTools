#!/usr/bin/env python3
"""qfn_fanout --escape-method staggered: a fine-pitch side planned as a bundle.

  python3 tests/test_qfn_staggered_fanout.py [-v]

At 0.4 mm pitch with a 0.2 mm track and 0.15 mm clearance the radial fan
cannot be legal: two 45-degree legs from adjacent pads, bent at the same
depth, run 0.283 mm apart against the 0.35 mm needed. The staggered method
plans each run of adjacent pads together: straight exits, 45-degree bends at
staggered depths so the diagonals keep the pad pitch, every whole segment
tested against the board, and the ends spread to --fan-pitch on the grid.

The planner (qfn_fanout/staggered.py), on synthetic lanes and obstacles:

  1. CONTROL -- the fixture discriminates: the same pads' unstaggered
     diagonals are closer than track width plus clearance.
  2. Open field: one fan; exits straight, bends exactly 45 degrees, lanes at
     least track width plus clearance apart everywhere, ends on one front,
     `fan_pitch` apart, on the routing grid.
  3. A wall ahead with a gap to one side: the bundle jogs through the gap at
     the pad pitch and fans beyond it; nothing comes within clearance of the
     wall, and the run-out ahead of every end is free.
  4. A pocket open only along the edge: the bundle turns the corner.
  5. A pad pitch below track width plus clearance: no fan, and only the
     straight escapes that are legal against each other are laid -- the pads
     between them are dropped and the report says why.
  5c. A bundle that falls back to straight escapes beside a placed bundle
     lays no straight within clearance of a placed lane: that pad is dropped
     and reported. CONTROLS: with the placed bundle absent both pads get a
     straight; with the check disabled the illegal straight is laid.
  5d. A bare escape that clears the placed copper and only stands in a
     run-out is still laid, and the run says so.
  6. A pad whose straight escape is blocked is dropped, the rest still fan.
  7. A part rotated off the axes: the same shapes, bends still 45 degrees.
  7b. A bundle's search is bounded by a COUNT of segment checks: cut short
     before it finds a fan it falls back to straight escapes and says so, and
     the same input gives the same plan again.
  7c. The run-out ahead of a placed bundle's ends is kept free by the next
     bundle. CONTROL: with that one check disabled the same two bundles put
     an end of the second inside a run-out of the first.

Lane spacing is measured by `independent_gap`, written out in this file, not
by the distance function the planner itself uses (test 0 checks the two agree
on random segments, so a defect in either shows).

The engine and CLI, on a 48-pin 0.4 mm QFN:

  8. CONTROL -- `--escape-method stub` leaves neighbouring stub ends closer
     than 0.6 mm (the fans collapse) and prints its fine-pitch NOTE.
  9. `--escape-method staggered` escapes all 48 pads, check_drc finds no
     violation at the 0.15 mm clearance, and no two ends are closer than
     `--fan-pitch`.
 10. With a foreign via and track in front of one side the result is still
     clean: the plan goes round existing copper.
 11. `--fan-pitch 0` (and a negative or non-finite one) is a usage error.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tests'))
sys.path.insert(0, os.path.join(ROOT, 'py_router'))
from run_utils import tool                                      # noqa: E402
from geometry_utils import segment_to_segment_distance          # noqa: E402
from qfn_fanout.staggered import plan_staggered_fanout, RUNOUT  # noqa: E402

W, CL, GRID = 0.2, 0.15, 0.1
NEED = W + CL


# ---------------------------------------------------------------- synthetic
def lanes(n, pitch=0.4, origin=(100.0, 100.0), e=(0.0, 1.0), pad_len=0.8):
    """`n` pads in a row along the edge, all escaping along `e`; for the
    default `e` (+y) the row runs along +x from `origin`."""
    t = (e[1], -e[0])
    out = []
    for k in range(n):
        x = origin[0] + t[0] * pitch * k
        y = origin[1] + t[1] * pitch * k
        pad = SimpleNamespace(global_x=x, global_y=y, net_id=10 + k,
                              net_name=f'N{k}', pad_number=str(k + 1))
        out.append(SimpleNamespace(pad=pad, side='bottom', escape_direction=e,
                                   pad_width=pad_len, pad_length=0.2))
    return out


def _seg_rect_gap(a, b, rect):
    x0, y0, x1, y1 = rect
    inside = lambda p: x0 <= p[0] <= x1 and y0 <= p[1] <= y1
    if inside(a) or inside(b):
        return 0.0
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return min(segment_to_segment_distance(a[0], a[1], b[0], b[1],
                                           c[0], c[1], d[0], d[1])
               for c, d in zip(corners, corners[1:] + corners[:1]))


def walls(rects):
    """A `blocked` predicate: the board is these copper rectangles."""
    def blocked(a, b, net_id):
        return any(_seg_rect_gap(a, b, r) < W / 2 + CL - 1e-9 for r in rects)
    return blocked


def plan_of(infos, rects=(), fan_pitch=1.0, pad_pitch=0.4, grid=GRID):
    return plan_staggered_fanout(
        infos, track_width=W, extension=0.1, grid_step=grid,
        fan_pitch=fan_pitch, blocked=walls(list(rects)),
        pair_clearance=lambda a, b: CL, pad_pitch=pad_pitch)


def runout_gap(plan, first, second):
    """The smallest centre-line distance from the run-out ahead of a lane end
    of the nets `first` to a lane of the nets `second`."""
    best = math.inf
    for la in plan.lanes:
        if la.net_id not in first:
            continue
        (x0, y0), (x1, y1) = la.points[-2], la.points[-1]
        leg = math.hypot(x1 - x0, y1 - y0)
        rx, ry = x1 + (x1 - x0) / leg * RUNOUT, y1 + (y1 - y0) / leg * RUNOUT
        for lb in plan.lanes:
            if lb.net_id not in second:
                continue
            for a, b in zip(lb.points, lb.points[1:]):
                best = min(best, independent_gap((x1, y1), (rx, ry), a, b))
    return best


def independent_gap(a1, a2, b1, b2):
    """The distance between two segments, worked out here and NOT with the
    planner's own `segment_to_segment_distance`: zero if they cross, else the
    least of the four end-to-other-segment distances."""
    def side(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    def point_to_segment(p, q, r):
        vx, vy = r[0] - q[0], r[1] - q[1]
        length2 = vx * vx + vy * vy
        t = 0.0 if length2 == 0 else max(0.0, min(1.0, (
            (p[0] - q[0]) * vx + (p[1] - q[1]) * vy) / length2))
        return math.hypot(p[0] - (q[0] + t * vx), p[1] - (q[1] + t * vy))

    d1, d2 = side(a1, a2, b1), side(a1, a2, b2)
    d3, d4 = side(b1, b2, a1), side(b1, b2, a2)
    if d1 * d2 < 0 and d3 * d4 < 0:
        return 0.0
    return min(point_to_segment(a1, b1, b2), point_to_segment(a2, b1, b2),
               point_to_segment(b1, a1, a2), point_to_segment(b2, a1, a2))


def min_lane_gap(plan):
    """The smallest centre-line distance between two lanes of different nets,
    by the independent measure."""
    best = math.inf
    for i, la in enumerate(plan.lanes):
        for lb in plan.lanes[i + 1:]:
            if la.net_id == lb.net_id:
                continue
            for a1, a2 in zip(la.points, la.points[1:]):
                for b1, b2 in zip(lb.points, lb.points[1:]):
                    best = min(best, independent_gap(a1, a2, b1, b2))
    return best


def leg_angles(lane, e):
    """Each leg's angle to the escape axis, degrees in [0, 180]."""
    out = []
    for a, b in zip(lane.points, lane.points[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        out.append(math.degrees(math.atan2(abs(-dx * e[1] + dy * e[0]),
                                           dx * e[0] + dy * e[1])))
    return out


def on_grid(v, g=GRID):
    return abs(v / g - round(v / g)) < 1e-6


class ThePlanner(unittest.TestCase):

    def assert_legal(self, plan, rects=(), e=(0.0, 1.0)):
        self.assertGreaterEqual(min_lane_gap(plan), NEED - 1e-6)
        for lane in plan.lanes:
            for a, b in zip(lane.points, lane.points[1:]):
                for r in rects:
                    self.assertGreaterEqual(_seg_rect_gap(a, b, r),
                                            W / 2 + CL - 1e-6, (lane.net_id, a, b, r))
            for ang in leg_angles(lane, e):
                self.assertTrue(min(abs(ang - k) for k in (0, 45, 90)) < 1e-6,
                                f"a leg at {ang:.3f} degrees to the escape axis")
            first = leg_angles(lane, e)[0]
            self.assertLess(first, 1e-6, "every lane leaves its pad straight")

    def test_00_the_two_distance_measures_agree(self):
        import random
        rng = random.Random(7)
        for _ in range(2000):
            pts = [(rng.uniform(0, 3), rng.uniform(0, 3)) for _ in range(4)]
            if rng.random() < 0.2:                       # parallel pairs too
                pts[3] = (pts[2][0] + pts[1][0] - pts[0][0],
                          pts[2][1] + pts[1][1] - pts[0][1])
            mine = independent_gap(*pts)
            theirs = segment_to_segment_distance(
                pts[0][0], pts[0][1], pts[1][0], pts[1][1],
                pts[2][0], pts[2][1], pts[3][0], pts[3][1])
            self.assertAlmostEqual(mine, theirs, places=9, msg=str(pts))

    def test_01_control_unstaggered_diagonals_are_illegal(self):
        a, b = (100.0, 100.5), (100.4, 100.5)        # same depth, 0.4 apart
        gap = segment_to_segment_distance(a[0], a[1], a[0] + 1, a[1] + 1,
                                          b[0], b[1], b[0] + 1, b[1] + 1)
        self.assertAlmostEqual(gap, 0.4 / math.sqrt(2), places=6)
        self.assertLess(gap, NEED, "CONTROL: this pitch needs the stagger")

    def test_02_open_field_fan(self):
        plan = plan_of(lanes(5))
        self.assertEqual(len(plan.lanes), 5)
        self.assertEqual([g['shape'] for g in plan.groups], ['fan'])
        self.assertEqual(plan.groups[0]['pitch'], 1.0)
        self.assert_legal(plan)
        ends = sorted(l.points[-1] for l in plan.lanes)
        self.assertEqual(len({round(p[1], 6) for p in ends}), 1,
                         "the ends finish on one front")
        for (x0, _), (x1, _) in zip(ends, ends[1:]):
            self.assertAlmostEqual(x1 - x0, 1.0, places=6)
        for p in ends:
            self.assertTrue(on_grid(p[0]) and on_grid(p[1]), p)
        self.assertTrue(any(abs(a - 45) < 1e-6 for l in plan.lanes
                            for a in leg_angles(l, (0.0, 1.0))),
                        "a fan has diagonals")

    def test_03_a_gap_to_one_side_is_reached_by_a_jog(self):
        # a wall 2.5-3.5 mm ahead, open only for x 100.8..103.3: too near
        # for a fan with a free run-out, and half the pads face the wall
        rects = [(90.0, 102.5, 100.8, 103.5), (103.3, 102.5, 115.0, 103.5)]
        plan = plan_of(lanes(5), rects)
        self.assertEqual(len(plan.lanes), 5)
        self.assertEqual([g['shape'] for g in plan.groups], ['jog'])
        self.assertEqual(plan.groups[0]['pitch'], 1.0)
        self.assert_legal(plan, rects)
        for lane in plan.lanes:
            end = lane.points[-1]
            self.assertGreater(end[1], 103.5, "the ends are beyond the wall")
            probe = (end[0], end[1] + RUNOUT)
            for r in rects:
                self.assertGreaterEqual(_seg_rect_gap(end, probe, r), W / 2 + CL - 1e-6)

    def test_04_a_pocket_open_along_the_edge_turns_the_corner(self):
        # a wall across the whole front 2 mm out: a fan's run-out would hit
        # it, two lanes stacked 1 mm apart and led off along the edge fit
        rects = [(90.0, 102.0, 120.0, 103.0)]
        plan = plan_of(lanes(2), rects)
        self.assertEqual([g['shape'] for g in plan.groups], ['corner'])
        self.assertEqual(plan.groups[0]['pitch'], 1.0)
        self.assert_legal(plan, rects)
        ends = [l.points[-1] for l in plan.lanes]
        self.assertEqual(len({round(p[0], 6) for p in ends}), 1, "one front")
        ys = sorted(p[1] for p in ends)
        self.assertAlmostEqual(ys[1] - ys[0], 1.0, places=6)
        self.assertTrue(all(abs(a - 90) < 1e-6 for l in plan.lanes
                            for a in leg_angles(l, (0.0, 1.0))[-1:]),
                        "the last leg runs along the edge")

    def test_05_a_pitch_below_width_plus_clearance_lays_only_legal_straights(self):
        plan = plan_of(lanes(4, pitch=0.3), pad_pitch=0.3)
        self.assertEqual([g['shape'] for g in plan.groups], ['straight'])
        self.assertTrue(any('below track width plus clearance' in l
                            for l in plan.lines), plan.lines)
        # 0.3 mm apart, two neighbouring straights are 0.05 mm short of the
        # 0.35 mm they need at ANY length: every second pad has no legal
        # escape, and is dropped, not laid across its neighbour
        laid = sorted(int(l.info.pad.net_name[1:]) for l in plan.lanes)
        gone = sorted(int(pi.pad.net_name[1:]) for pi in plan.dropped)
        self.assertEqual(len(laid), 2)
        self.assertEqual(laid[1] - laid[0], 2, "the two laid are not neighbours")
        self.assertEqual(sorted(laid + gone), [0, 1, 2, 3], "laid or reported")
        self.assertGreaterEqual(min_lane_gap(plan), NEED - 1e-6)
        self.assertTrue(any('2 pad(s) with no legal straight escape dropped' in l
                            for l in plan.lines), plan.lines)
        self.assertEqual(plan.groups[0]['lanes'], 2)
        self.assertEqual(plan.groups[0]['dropped'], 2)
        for lane in plan.lanes:
            self.assertEqual(len(lane.points), 2)

    def test_05b_a_closed_pocket_gets_straight_escapes_with_staggered_ends(self):
        # walls on three sides, the front one 2 mm out: no fan, corner or
        # jog has a free run-out, the straights do fit
        rects = [(96.0, 102.0, 106.0, 103.0), (96.0, 99.0, 98.5, 103.0),
                 (103.1, 99.0, 106.0, 103.0)]
        plan = plan_of(lanes(4), rects)
        self.assertEqual([g['shape'] for g in plan.groups], ['straight'])
        self.assertTrue(any('no legal fan found' in l for l in plan.lines), plan.lines)
        self.assertEqual(len(plan.lanes), 4)
        self.assert_legal(plan, rects)
        depths = [round(l.points[-1][1] - 100.0, 3) for l in
                  sorted(plan.lanes, key=lambda l: l.points[0][0])]
        self.assertEqual(sorted(depths), [0.5, 0.5, 1.1, 1.7])
        for a, b in zip(depths, depths[1:]):
            self.assertGreaterEqual(abs(a - b), 0.6 - 1e-6,
                                    "neighbouring ends are staggered in depth")

    def test_05c_a_fallback_bundle_lays_nothing_across_a_placed_bundle(self):
        import qfn_fanout.staggered as st

        def second():
            # two pads round the corner from `first`, escaping along +x into
            # a pocket closed ahead and on its far side: no fan or corner
            # fits, so they fall back to straight escapes
            out = lanes(2, origin=(102.2, 100.3), e=(1.0, 0.0))
            for k, pi in enumerate(out):
                pi.pad.net_id, pi.pad.net_name = 50 + k, f'M{k}'
                pi.side, pi.pad.pad_number = 'right', f'R{k + 1}'
            return out

        # `first` is boxed so that it turns the corner and runs along +x at
        # y = 100.6, 0.3 mm from M0's line: no straight from M0 can clear it
        rects = [(96.0, 104.2, 102.2, 105.0), (96.0, 99.0, 99.2, 105.0),
                 (103.4, 97.0, 104.0, 100.25), (102.75, 98.6, 104.0, 99.55)]
        a_nets, b_nets = {10, 11, 12, 13}, {50, 51}

        alone = plan_of(second(), rects)
        self.assertEqual([g['shape'] for g in alone.groups], ['straight'])
        self.assertEqual(sorted(l.info.pad.net_name for l in alone.lanes), ['M0', 'M1'],
                         "CONTROL: with nothing placed both pads get a straight")
        self.assertEqual(alone.dropped, [])

        keep = (st._Planner.clear_of_placed, st._Planner.clear_of_reserved)
        try:
            st._Planner.clear_of_placed = lambda self, pts, net_id: True
            st._Planner.clear_of_reserved = lambda self, pts, net_id: True
            blind = plan_of(lanes(4) + second(), rects)
        finally:
            st._Planner.clear_of_placed, st._Planner.clear_of_reserved = keep
        self.assertEqual(sorted(l.info.pad.net_name for l in blind.lanes
                                if l.net_id in b_nets), ['M0', 'M1'])
        self.assertLess(min_lane_gap(blind), NEED - 1e-6,
                        "CONTROL: laid without the check, M0's straight is "
                        "closer to the placed lane than the rule allows")

        plan = plan_of(lanes(4) + second(), rects)
        self.assertEqual([g['shape'] for g in plan.groups], ['corner', 'straight'])
        self.assertEqual([l.info.pad.net_name for l in plan.lanes
                          if l.net_id in b_nets], ['M1'])
        self.assertEqual([pi.pad.net_name for pi in plan.dropped], ['M0'],
                         "the pad with no legal escape is reported, not laid")
        self.assertGreaterEqual(min_lane_gap(plan), NEED - 1e-6)
        self.assertGreaterEqual(runout_gap(plan, a_nets, b_nets), NEED - 1e-6)
        self.assertTrue(any('1 pad(s) with no legal straight escape dropped' in l
                            for l in plan.lines), plan.lines)

    def test_05d_a_bare_escape_that_only_meets_a_run_out_is_still_laid(self):
        def second():
            # as 05c, but 1.4 mm further along: past the END of the placed
            # lane, beside the run-out ahead of it and not beside its copper
            out = lanes(2, origin=(103.6, 100.3), e=(1.0, 0.0))
            for k, pi in enumerate(out):
                pi.pad.net_id, pi.pad.net_name = 50 + k, f'M{k}'
                pi.side, pi.pad.pad_number = 'right', f'R{k + 1}'
            return out

        rects = [(96.0, 104.2, 102.2, 105.0), (96.0, 99.0, 99.2, 105.0),
                 (104.8, 97.0, 105.4, 100.25), (104.15, 98.6, 105.4, 99.55)]
        a_nets, b_nets = {10, 11, 12, 13}, {50, 51}
        plan = plan_of(lanes(4) + second(), rects)
        self.assertEqual([g['shape'] for g in plan.groups], ['corner', 'straight'])
        self.assertEqual(sorted(l.info.pad.net_name for l in plan.lanes
                                if l.net_id in b_nets), ['M0', 'M1'],
                         "both pads keep an escape")
        self.assertEqual(plan.dropped, [])
        self.assertGreaterEqual(min_lane_gap(plan), NEED - 1e-6,
                                "no copper rule is broken")
        self.assertLess(runout_gap(plan, a_nets, b_nets), NEED - 1e-6,
                        "the fixture: M0's bare escape does stand in a run-out")
        self.assertTrue(any('1 bare escape(s) laid inside a run-out' in l
                            for l in plan.lines), plan.lines)
        m0 = next(l for l in plan.lanes if l.info.pad.net_name == 'M0')
        self.assertAlmostEqual(m0.points[-1][0] - m0.points[0][0], 0.5, places=6,
                               msg="and it is the bare escape, not a longer one")

    def test_06_a_blocked_escape_is_dropped_and_the_rest_fan(self):
        infos = lanes(3) + lanes(1, origin=(105.0, 100.0))
        infos[-1].pad.net_id, infos[-1].pad.net_name = 99, 'BOXED'
        rects = [(104.6, 100.45, 105.4, 100.9)]       # copper across its exit
        plan = plan_of(infos, rects)
        self.assertEqual([pi.pad.net_name for pi in plan.dropped], ['BOXED'])
        self.assertEqual(len(plan.lanes), 3)
        self.assert_legal(plan, rects)

    def test_07_a_rotated_part_keeps_its_45_degree_bends(self):
        ang = math.radians(30)
        e = (math.cos(ang), math.sin(ang))
        plan = plan_of(lanes(5, e=e))
        self.assertEqual([g['shape'] for g in plan.groups], ['fan'])
        self.assert_legal(plan, e=e)
        t = (-e[1], e[0])
        lat = sorted(p[0] * t[0] + p[1] * t[1]
                     for p in (l.points[-1] for l in plan.lanes))
        for a, b in zip(lat, lat[1:]):
            self.assertAlmostEqual(b - a, 1.0, places=6)


    def test_07b_the_search_is_bounded_by_a_check_count(self):
        import qfn_fanout.staggered as st
        rects = [(90.0, 102.5, 100.8, 103.5), (103.3, 102.5, 115.0, 103.5)]
        full = plan_of(lanes(5), rects)
        self.assertEqual([g['shape'] for g in full.groups], ['jog'],
                         "CONTROL: with the full budget this bundle jogs")
        keep = st.CHECK_BUDGET
        try:
            st.CHECK_BUDGET = 30
            cut = plan_of(lanes(5), rects)
            again = plan_of(lanes(5), rects)
        finally:
            st.CHECK_BUDGET = keep
        self.assertEqual([g['shape'] for g in cut.groups], ['straight'])
        self.assertTrue(any('no legal fan found in 30 checks' in l
                            for l in cut.lines), cut.lines)
        self.assertEqual(len(cut.lanes), 5, "every pad still gets its escape")
        self.assertEqual([l.points for l in cut.lanes], [l.points for l in again.lanes])

    def test_07c_a_placed_bundles_run_out_is_kept_free(self):
        import qfn_fanout.staggered as st

        def fixture():
            # a part's corner: four pads on one side, two just round it. The
            # walls leave the four one way out, along the edge past the two.
            first = lanes(4)
            second = lanes(2, origin=(102.2, 100.0), e=(1.0, 0.0))
            for k, pi in enumerate(second):
                pi.pad.net_id, pi.pad.net_name = 50 + k, f'M{k}'
                pi.side, pi.pad.pad_number = 'right', f'R{k + 1}'
            return first + second

        rects = [(96.0, 104.2, 102.2, 105.0), (96.0, 99.0, 99.2, 105.0)]
        a_nets, b_nets = {10, 11, 12, 13}, {50, 51}
        keep = st._Planner.clear_of_reserved
        try:
            st._Planner.clear_of_reserved = lambda self, pts, net_id: True
            loose = plan_of(fixture(), rects)
        finally:
            st._Planner.clear_of_reserved = keep
        self.assertEqual([g['shape'] for g in loose.groups], ['corner', 'fan'])
        self.assertGreaterEqual(min_lane_gap(loose), NEED - 1e-6)
        self.assertLess(runout_gap(loose, a_nets, b_nets), NEED - 1e-6,
                        "CONTROL: without the reservation the plan is legal lane "
                        "to lane, and an end of the second bundle stands in a "
                        "run-out of the first")
        plan = plan_of(fixture(), rects)
        self.assertEqual(len(plan.lanes), 6)
        self.assertEqual([g['shape'] for g in plan.groups], ['corner', 'fan'])
        self.assertGreaterEqual(min_lane_gap(plan), NEED - 1e-6)
        self.assertGreaterEqual(runout_gap(plan, a_nets, b_nets), NEED - 1e-6)


# -------------------------------------------------------------------- board
N, PITCH, ROW, PAD_L = 12, 0.4, 2.8, 0.8


def qfn48(extra=''):
    pads, n = [], 0
    for side in ('L', 'B', 'R', 'T'):
        for k in range(N):
            o = -PITCH * (N - 1) / 2 + PITCH * k
            px, py, sx, sy = {'L': (-ROW, o, PAD_L, 0.2), 'R': (ROW, -o, PAD_L, 0.2),
                              'B': (o, ROW, 0.2, PAD_L), 'T': (-o, -ROW, 0.2, PAD_L)}[side]
            n += 1
            pads.append(f'    (pad "{n}" smd rect (at {px} {py}) (size {sx} {sy}) '
                        f'(layers "F.Cu") (net {n} "/P{n}"))')
    nets = '\n'.join(f'  (net {i} "/P{i}")' for i in range(1, 4 * N + 1))
    edges = ''.join(f'  (gr_line (start {a} {b}) (end {c} {d}) (layer "Edge.Cuts") '
                    f'(width 0.1))\n' for a, b, c, d in ((80, 80, 120, 80),
                                                         (120, 80, 120, 120),
                                                         (120, 120, 80, 120),
                                                         (80, 120, 80, 80)))
    return ('(kicad_pcb (version 20240108) (generator test)\n'
            '  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))\n'
            '  (net 0 "")\n' + nets + '\n  (net 49 "FOREIGN")\n' + edges
            + '  (footprint "Package_DFN_QFN:QFN-48_6x6mm_P0.4mm" (at 100 100) '
              '(layer "F.Cu")\n    (attr smd)\n'
              '    (fp_text reference "U1" (at 0 -4) (layer "F.SilkS") '
              '(uuid "aaaaaaaa-0000-0000-0000-000000000001"))\n'
            + '\n'.join(pads) + '\n  )\n' + extra + ')\n')


def fan(src, out, method, *more):
    r = subprocess.run([sys.executable, tool('qfn_fanout.py'), src,
                        '--component', 'U1', '--output', out, '--nets', '/P*',
                        '--width', str(W), '--clearance', str(CL),
                        '--grid-step', str(GRID), '--escape-method', method,
                        *more], capture_output=True, text=True, cwd=ROOT)
    text = r.stdout + r.stderr
    assert r.returncode == 0 and os.path.isfile(out), text[-2000:]
    return text


def stub_ends(path):
    """Per net, the end of its fan-out copper furthest from the part centre."""
    from kicad_parser import parse_kicad_pcb
    p = parse_kicad_pcb(path)
    ends = {}
    for s in p.segments:
        name = p.nets[s.net_id].name
        if not name.startswith('/P'):
            continue
        for x, y in ((s.start_x, s.start_y), (s.end_x, s.end_y)):
            d = math.hypot(x - 100, y - 100)
            if name not in ends or d > ends[name][0]:
                ends[name] = (d, x, y)
    return {k: (v[1], v[2]) for k, v in ends.items()}


def fan_tracks(path):
    """{net name: [((x1, y1), (x2, y2)), ...]} of the fanned nets' copper."""
    from kicad_parser import parse_kicad_pcb
    p = parse_kicad_pcb(path)
    out = {}
    for s in p.segments:
        name = p.nets[s.net_id].name
        if name.startswith('/P'):
            out.setdefault(name, []).append(((s.start_x, s.start_y), (s.end_x, s.end_y)))
    return out


def closest_tracks(tracks):
    """The smallest centre-line distance between copper of two different
    nets in the written board, by the independent measure."""
    names = sorted(tracks)
    best = math.inf
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            for a1, a2 in tracks[a]:
                for b1, b2 in tracks[b]:
                    best = min(best, independent_gap(a1, a2, b1, b2))
    return best


def closest_ends(ends):
    pts = list(ends.values())
    return min(math.hypot(a[0] - b[0], a[1] - b[1])
               for i, a in enumerate(pts) for b in pts[i + 1:])


def drc(path):
    r = subprocess.run([sys.executable, tool('check_drc.py'), path,
                        '--clearance', str(CL)], capture_output=True, text=True,
                       cwd=ROOT)
    return r.stdout + r.stderr


class TheEngine(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from synth import with_partner_pads
        cls.wd = tempfile.TemporaryDirectory()
        cls.src = os.path.join(cls.wd.name, 'in.kicad_pcb')
        with open(cls.src, 'w') as f:
            f.write(qfn48())
        # #1342: a single-pad net is skipped as NC; give each a partner pad
        with_partner_pads(cls.src, cls.src, (81.5, 81.5), cols=4, pitch=0.8)

    @classmethod
    def tearDownClass(cls):
        cls.wd.cleanup()

    def test_08_control_the_stub_fan_collapses_at_this_pitch(self):
        out = os.path.join(self.wd.name, 'stub.kicad_pcb')
        text = fan(self.src, out, 'stub')
        self.assertIn('keeps adjacent fan stubs only 0.283 mm apart', text)
        self.assertLess(closest_ends(stub_ends(out)), 0.6,
                        "CONTROL: at 0.4 mm pitch the stub fan leaves "
                        "neighbouring ends within 0.6 mm")

    def test_09_staggered_escapes_every_pad_cleanly(self):
        out = os.path.join(self.wd.name, 'stag.kicad_pcb')
        text = fan(self.src, out, 'staggered')
        self.assertIn('Staggered fan: 48 stub(s) in 4 bundle(s)', text)
        self.assertIn('"escaped": 48', text)
        import json
        summary = json.loads(text.split('JSON_SUMMARY: ', 1)[1].splitlines()[0])
        self.assertEqual([(b['shape'], b['pitch'], b['lanes'])
                          for b in summary['staggered_bundles']],
                         [('fan', 1.0, 12)] * 4)
        ends = stub_ends(out)
        self.assertEqual(len(ends), 48)
        self.assertGreaterEqual(closest_ends(ends), 1.0 - 1e-6)
        for x, y in ends.values():
            self.assertTrue(on_grid(x) and on_grid(y), (x, y))
        self.assertIn('NO DRC VIOLATIONS FOUND', drc(out))
        # the same question asked of the WRITTEN board without check_drc:
        # no two nets' tracks closer than track width plus clearance
        self.assertGreaterEqual(closest_tracks(fan_tracks(out)), NEED - 1e-6)

    def test_10_existing_copper_is_gone_round(self):
        extra = ('  (via (at 95.6 100.2) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") '
                 '(net 49) (uuid "bbbbbbbb-0000-0000-0000-000000000001"))\n'
                 '  (segment (start 95.6 100.2) (end 93.0 97.0) (width 0.2) '
                 '(layer "F.Cu") (net 49) (uuid "bbbbbbbb-0000-0000-0000-000000000002"))\n')
        from synth import with_partner_pads
        src = os.path.join(self.wd.name, 'in_cu.kicad_pcb')
        with open(src, 'w') as f:
            f.write(qfn48(extra))
        with_partner_pads(src, src, (81.5, 81.5), cols=4, pitch=0.8)
        out = os.path.join(self.wd.name, 'stag_cu.kicad_pcb')
        text = fan(src, out, 'staggered')
        self.assertIn('Staggered fan: 48 stub(s) in 4 bundle(s)', text)
        self.assertEqual(len(stub_ends(out)), 48)
        self.assertIn('NO DRC VIOLATIONS FOUND', drc(out))
        self.assertGreaterEqual(closest_tracks(fan_tracks(out)), NEED - 1e-6)
        # the foreign copper itself: no fanned track within reach of the via
        # (0.3 mm radius) or the track (0.1 mm half width)
        via, far = (95.6, 100.2), (93.0, 97.0)
        for name, segs in fan_tracks(out).items():
            for a, b in segs:
                self.assertGreaterEqual(independent_gap(a, b, via, via),
                                        0.3 + W / 2 + CL - 1e-6, (name, a, b))
                self.assertGreaterEqual(independent_gap(a, b, via, far),
                                        0.1 + W / 2 + CL - 1e-6, (name, a, b))
        # CONTROL, made here so this test stands alone: the open-field plan
        # of the same part runs where that copper is
        plain_out = os.path.join(self.wd.name, 'stag_plain.kicad_pcb')
        fan(self.src, plain_out, 'staggered')
        self.assertNotEqual(stub_ends(plain_out), stub_ends(out),
                            "CONTROL: the via and track are in the open "
                            "plan's way, so the plan must differ")
        crossed = min(independent_gap(a, b, via, far)
                      for segs in fan_tracks(plain_out).values() for a, b in segs)
        self.assertLess(crossed, 0.1 + W / 2 + CL - 1e-6,
                        "CONTROL: the open-field plan would have broken "
                        "clearance to the foreign track")

    def test_11_a_fan_pitch_that_is_not_a_positive_length_is_refused(self):
        out = os.path.join(self.wd.name, 'never.kicad_pcb')
        for bad in ('0', '-1', 'nan', 'inf'):
            r = subprocess.run([sys.executable, tool('qfn_fanout.py'), self.src,
                                '--component', 'U1', '--output', out,
                                '--escape-method', 'staggered', f'--fan-pitch={bad}'],
                               capture_output=True, text=True, cwd=ROOT)
            text = r.stdout + r.stderr
            self.assertEqual(r.returncode, 2, text[-600:])
            self.assertIn('--fan-pitch must be a positive number of mm', text)
            self.assertNotIn('Traceback', text)
        self.assertFalse(os.path.exists(out), "a refused command writes no board")


if __name__ == '__main__':
    unittest.main(verbosity=2 if '-v' in sys.argv else 1,
                  argv=[a for a in sys.argv if a != '-v'])
