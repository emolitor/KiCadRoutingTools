#!/usr/bin/env python3
"""route.py --preset keyboard and --layer-directions.

  python3 tests/test_keyboard_preset.py [-v]

On a 2-layer through-hole switch matrix route.py's own defaults work against
the board: the back layer costs 3x the front, a via may sit in a pad of its
own net and costs 7.5 mm of track. `--preset keyboard` moves those DEFAULTS
(equal layer prices, --via-cost 300, --same-net-pad-clearance 0.1,
--escalation board); `--layer-directions` sets the preferred track axis of a
layer by its NAME instead of by its position in --layers.

Checks:
  1. the preset is read before the parse and installed as defaults, so a flag
     typed on the command line still wins, and a run without it is untouched;
  2. the layer prices resolve to 1.0 per ROUTED layer only when --layer-costs
     was omitted;
  3. the report names every value and whether the preset or the command line
     set it;
  4. --layer-directions: the axes follow the layer names whatever the order
     of the layers, a layer not named keeps its positional default, and 0
     strength still disables the preference;
  5. a malformed --layer-directions is refused by route.py with a usage error
     that says why (not a traceback), before any routing.
"""
from __future__ import annotations

RUN_ALL_FAST_OK = True

import argparse
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tests'))
sys.path.insert(0, os.path.join(ROOT, 'py_router'))

import route_presets                                           # noqa: E402
import routing_defaults as defaults                            # noqa: E402
from routing_config import GridRouteConfig                     # noqa: E402
import run_utils                                               # noqa: E402


def _parser():
    """The four knobs the preset moves, declared as route.py declares them."""
    p = argparse.ArgumentParser()
    p.add_argument('--via-cost', type=int, default=defaults.VIA_COST)
    p.add_argument('--same-net-pad-clearance', type=float, default=None)
    p.add_argument('--escalation', default='fab')
    p.add_argument('--layer-costs', nargs='+', type=float, default=[])
    route_presets.add_preset_args(p)
    return p


def _parse(argv):
    p = _parser()
    name = route_presets.preset_from_argv(argv)
    route_presets.apply_preset_defaults(p, name)
    return name, p.parse_args(argv)


class ThePreset(unittest.TestCase):

    def test_without_the_preset_nothing_moves(self):
        name, args = _parse([])
        self.assertIsNone(name)
        self.assertEqual(args.via_cost, defaults.VIA_COST)
        self.assertIsNone(args.same_net_pad_clearance)
        self.assertEqual(args.escalation, 'fab')
        costs, from_preset = route_presets.resolve_layer_costs(
            name, args.layer_costs, ['F.Cu', 'B.Cu'])
        self.assertEqual((costs, from_preset), ([], False),
                         "no preset: the empty list is route.py's own default")

    def test_the_preset_sets_the_four_defaults(self):
        name, args = _parse(['--preset', 'keyboard'])
        self.assertEqual(name, 'keyboard')
        self.assertEqual(args.via_cost, 300)
        self.assertEqual(args.same_net_pad_clearance, 0.1)
        self.assertEqual(args.escalation, 'board')
        costs, from_preset = route_presets.resolve_layer_costs(
            name, args.layer_costs, ['F.Cu', 'B.Cu'])
        self.assertEqual((costs, from_preset), ([1.0, 1.0], True))

    def test_a_typed_flag_beats_the_preset(self):
        argv = ['--preset', 'keyboard', '--via-cost', '1000',
                '--escalation', 'off', '--layer-costs', '1.0', '2.0']
        name, args = _parse(argv)
        self.assertEqual(args.via_cost, 1000)
        self.assertEqual(args.escalation, 'off')
        self.assertEqual(args.same_net_pad_clearance, 0.1)
        costs, from_preset = route_presets.resolve_layer_costs(
            name, args.layer_costs, ['F.Cu', 'B.Cu'])
        self.assertEqual((costs, from_preset), ([1.0, 2.0], False))

    def test_the_preset_prices_every_routed_layer(self):
        costs, _ = route_presets.resolve_layer_costs(
            'keyboard', [], ['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'])
        self.assertEqual(costs, [1.0] * 4)

    def test_the_report_says_where_each_value_came_from(self):
        argv = ['--preset', 'keyboard', '--via-cost=1000']
        name, args = _parse(argv)
        args.layer_costs, from_preset = route_presets.resolve_layer_costs(
            name, args.layer_costs, ['F.Cu', 'B.Cu'])
        text = '\n'.join(route_presets.preset_report(name, args, argv, from_preset))
        self.assertIn("Preset 'keyboard' resolved to:", text)
        self.assertIn('--layer-costs 1 1  [preset]', text)
        self.assertIn('--via-cost 1000  [command line]', text)
        self.assertIn('--same-net-pad-clearance 0.1  [preset]', text)
        self.assertIn('--escalation board  [preset]', text)
        self.assertEqual(route_presets.preset_report(None, args, argv, False), [])

    def test_an_unknown_preset_is_left_for_argparse_to_refuse(self):
        self.assertIsNone(route_presets.preset_from_argv(['--preset', 'nope']))
        with self.assertRaises(SystemExit):
            _parser().parse_args(['--preset', 'nope'])


class TheLayerAxes(unittest.TestCase):

    def test_positional_default_is_unchanged(self):
        cfg = GridRouteConfig(layers=['F.Cu', 'B.Cu'])
        self.assertEqual(cfg.get_layer_direction_preferences(), [0, 1])
        cfg = GridRouteConfig(layers=['B.Cu', 'F.Cu'])
        self.assertEqual(cfg.get_layer_direction_preferences(), [0, 1],
                         "CONTROL: without names the axes follow the list order")

    def test_names_decide_whatever_the_order(self):
        want = {'B.Cu': 'h', 'F.Cu': 'v'}
        for layers, prefs in ((['F.Cu', 'B.Cu'], [1, 0]),
                              (['B.Cu', 'F.Cu'], [0, 1])):
            cfg = GridRouteConfig(layers=layers, layer_directions=dict(want))
            self.assertEqual(cfg.get_layer_direction_preferences(), prefs, layers)

    def test_an_unnamed_layer_keeps_its_position_and_none_is_255(self):
        cfg = GridRouteConfig(layers=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'],
                              layer_directions={'In1.Cu': 'none', 'B.Cu': 'h'})
        self.assertEqual(cfg.get_layer_direction_preferences(), [0, 255, 0, 0])

    def test_zero_strength_still_disables_it(self):
        cfg = GridRouteConfig(layers=['F.Cu', 'B.Cu'], direction_preference_cost=0,
                              layer_directions={'B.Cu': 'h', 'F.Cu': 'v'})
        self.assertEqual(cfg.get_layer_direction_preferences(), [])

    def test_parse(self):
        p = route_presets.parse_layer_directions
        self.assertIsNone(p(None))
        self.assertEqual(p(['B.Cu=h', 'F.Cu=Vertical']), {'B.Cu': 'h', 'F.Cu': 'v'})
        self.assertEqual(p(['In1.Cu=none']), {'In1.Cu': 'none'})
        for bad, why in ((['B.Cu'], 'LAYER=AXIS'), (['B.Cu=diag'], 'LAYER=AXIS'),
                         (['B.Cu=h', 'B.Cu=v'], 'twice')):
            with self.assertRaises(ValueError) as cm:
                p(bad)
            self.assertIn(why, str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            p(['In1.Cu=h'], ['F.Cu', 'B.Cu'])
        self.assertIn("not one of this run's layers", str(cm.exception))

    def test_the_log_words(self):
        w = route_presets.layer_direction_words
        self.assertEqual(w(['F.Cu', 'B.Cu'], None, 250),
                         'F.Cu=horizontal, B.Cu=vertical (strength 250)')
        self.assertEqual(w(['F.Cu', 'B.Cu'], {'B.Cu': 'h', 'F.Cu': 'v'}, 4000),
                         'F.Cu=vertical, B.Cu=horizontal (strength 4000)')
        self.assertIn('off', w(['F.Cu', 'B.Cu'], None, 0))
        self.assertEqual(w(['F.Cu', 'In1.Cu', 'B.Cu'], None, 250, [1.0, -1, 1.0]),
                         'F.Cu=horizontal, B.Cu=horizontal (strength 250)')


class TheCli(unittest.TestCase):

    def test_a_malformed_axis_is_a_usage_error(self):
        from synth import RoutingBoard
        b = RoutingBoard()
        n = b.net('A')
        b.pad('R1', 10, 10, n)
        b.pad('R2', 20, 10, n)
        with tempfile.TemporaryDirectory() as wd:
            src = os.path.join(wd, 'in.kicad_pcb')
            with open(src, 'w') as f:
                f.write(b.text())
            out = os.path.join(wd, 'out.kicad_pcb')
            run_utils.check([sys.executable, run_utils.tool('route.py'), src, out,
                             '--nets', 'A', '--layer-directions', 'F.Cu=sideways'],
                            refuse='is not LAYER=AXIS', code=2)
            run_utils.check([sys.executable, run_utils.tool('route.py'), src, out,
                             '--nets', 'A', '--layer-directions', 'In9.Cu=h'],
                            refuse="not one of this run's layers", code=2)
            self.assertFalse(os.path.exists(out), "a refused command writes no board")


if __name__ == '__main__':
    unittest.main(verbosity=2 if '-v' in sys.argv else 1,
                  argv=[a for a in sys.argv if a != '-v'])
