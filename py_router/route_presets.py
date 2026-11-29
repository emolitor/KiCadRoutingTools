"""Named starting points for route.py's cost knobs (``--preset``), and the
layer axes by name (``--layer-directions``).

A preset only moves DEFAULTS: every value it sets is one an explicit flag on
the same command line still overrides, and the resolved values are printed so
a log states what the run used and where each value came from.

``keyboard`` is for a 2-layer board whose nets are a through-hole switch
matrix (rows along the diode pads, columns through the switch pins). On such a
board route.py's own 2-layer defaults work against the matrix:

* the back layer is priced 3x the front, so a link that starts on a back-side
  diode pad pays a via to reach the front after a few millimetres;
* a via may sit in or against a pad of its own net, which is where that price
  puts it;
* a via costs 7.5 mm of track, less than most detours round a switch.

The preset prices the layers equally, raises the via price to 30 mm of track,
keeps vias 0.1 mm off same-net pads and holds every descent at the board's own
declared minimums. Measured on a 91-key board: 323 matrix vias, 120 of them in
or against a pad, become 73 and 0, with 2 nets open instead of 5.
"""
from __future__ import annotations

import argparse
from typing import Dict, List, Optional, Sequence, Tuple

#: preset name -> {argparse dest: value}. ``layer_costs`` is resolved after
#: the layers are known (:func:`resolve_layer_costs`): a preset cannot know
#: how many layers the board routes on.
PRESETS: Dict[str, Dict[str, object]] = {
    'keyboard': {
        'via_cost': 300,
        'same_net_pad_clearance': 0.1,
        'escalation': 'board',
    },
}

#: preset name -> the price every routed layer gets when --layer-costs is
#: omitted.
PRESET_LAYER_COST: Dict[str, float] = {'keyboard': 1.0}

#: argparse dest -> the flag that sets it, for the report.
_FLAG = {
    'via_cost': '--via-cost',
    'same_net_pad_clearance': '--same-net-pad-clearance',
    'escalation': '--escalation',
    'layer_costs': '--layer-costs',
    'layer_directions': '--layer-directions',
}

_AXES = {'h': 'h', 'horizontal': 'h', 'x': 'h',
         'v': 'v', 'vertical': 'v', 'y': 'v',
         'none': 'none', 'any': 'none', 'off': 'none'}

#: axis -> the Rust router's code (routing_config.get_layer_direction_preferences).
AXIS_CODE = {'h': 0, 'v': 1, 'none': 255}
_AXIS_WORD = {'h': 'horizontal', 'v': 'vertical', 'none': 'none'}


def add_preset_args(parser: argparse.ArgumentParser) -> None:
    """``--preset`` and ``--layer-directions`` on a routing parser."""
    parser.add_argument(
        '--preset', choices=sorted(PRESETS), default=None,
        help="A named set of DEFAULTS for the cost knobs; any flag given on "
             "the command line still wins, and the resolved values are "
             "printed. 'keyboard' (a 2-layer through-hole switch matrix): "
             "every routed layer priced 1.0, --via-cost 300, "
             "--same-net-pad-clearance 0.1, --escalation board.")
    parser.add_argument(
        '--layer-directions', nargs='+', default=None, metavar='LAYER=AXIS',
        help="Preferred track axis per layer, by layer NAME: h (horizontal), "
             "v (vertical) or none, e.g. --layer-directions B.Cu=h F.Cu=v. "
             "A layer not named keeps the default (the --layers order: first "
             "horizontal, second vertical, alternating). The strength is "
             "--direction-preference-cost; 0 turns the preference off.")


def _spells(token: str, flag: str,
            parser: Optional[argparse.ArgumentParser]) -> bool:
    """Whether ``token`` is how ``parser`` reads ``flag``: the flag itself
    (``--flag`` or ``--flag=value``) or, as argparse allows, a prefix of it
    that no other option of the parser shares."""
    name = token.split('=', 1)[0]
    if name == flag:
        return True
    if parser is None or not getattr(parser, 'allow_abbrev', True):
        return False
    if not name.startswith('--') or len(name) < 3 or not flag.startswith(name):
        return False
    options = [o for a in parser._actions for o in a.option_strings]
    return name not in options and [o for o in options if o.startswith(name)] == [flag]


def preset_from_argv(argv: Sequence[str],
                     parser: Optional[argparse.ArgumentParser] = None
                     ) -> Optional[str]:
    """The ``--preset`` on ``argv``, read before the full parse so its values
    can be installed as defaults. Given the ``parser``, an abbreviation it
    would accept (``--pres keyboard``) is read too, so the name the parse
    records is never one whose values were not installed. An unknown name is
    left for argparse to refuse with its usual usage error."""
    argv = list(argv)
    found = None
    for i, token in enumerate(argv):
        if not _spells(token, '--preset', parser):
            continue
        if '=' in token:
            found = token.split('=', 1)[1]
        elif i + 1 < len(argv):
            found = argv[i + 1]
    return found if found in PRESETS else None


def apply_preset_defaults(parser: argparse.ArgumentParser,
                          name: Optional[str]) -> None:
    """Install the preset's values as the parser's defaults, so an explicit
    flag overrides them exactly as it overrides any other default."""
    if name:
        parser.set_defaults(**PRESETS[name])


def flag_given(argv: Sequence[str], flag: str,
               parser: Optional[argparse.ArgumentParser] = None) -> bool:
    """Whether ``flag`` was typed, as ``--flag value`` or ``--flag=value`` --
    or, given the ``parser``, as an abbreviation it accepts."""
    return any(_spells(a, flag, parser) for a in argv)


def parse_layer_directions(specs: Optional[Sequence[str]],
                           known_layers: Optional[Sequence[str]] = None,
                           layer_costs: Optional[Sequence[float]] = None
                           ) -> Optional[Dict[str, str]]:
    """``['B.Cu=h', 'F.Cu=v']`` -> ``{'B.Cu': 'h', 'F.Cu': 'v'}``.

    Raises ValueError for a malformed entry, an unknown axis, a layer named
    twice or -- when ``known_layers`` is given -- a layer the run does not
    route on: one it does not list, or (given ``layer_costs``, aligned to
    ``known_layers``) one whose cost is negative, where no track is laid and
    an axis would do nothing. None / empty -> None (the positional default)."""
    if not specs:
        return None
    out: Dict[str, str] = {}
    for spec in specs:
        layer, sep, axis = spec.partition('=')
        layer, axis = layer.strip(), axis.strip().lower()
        if not sep or not layer or axis not in _AXES:
            raise ValueError(f"'{spec}' is not LAYER=AXIS with AXIS one of h, v, none")
        if layer in out:
            raise ValueError(f"layer {layer} is named twice")
        if known_layers is not None and layer not in known_layers:
            raise ValueError(f"layer {layer} is not one of this run's layers "
                             f"({', '.join(known_layers)})")
        if known_layers is not None and layer_costs:
            i = list(known_layers).index(layer)
            if i < len(layer_costs) and layer_costs[i] < 0:
                raise ValueError(f"layer {layer} has a negative --layer-costs entry, so "
                                 f"no track is routed on it and an axis would do nothing")
        out[layer] = _AXES[axis]
    return out


def resolve_layer_costs(name: Optional[str], layer_costs: Sequence[float],
                        layers: Sequence[str]) -> Tuple[List[float], bool]:
    """The run's ``--layer-costs`` under a preset: the given list when one was
    given, else the preset's price on every routed layer. Returns
    ``(costs, from_preset)``; without a preset the list comes back unchanged
    (empty = route.py's own default)."""
    if layer_costs or not name or name not in PRESET_LAYER_COST:
        return list(layer_costs), False
    return [PRESET_LAYER_COST[name]] * len(layers), True


def layer_direction_words(layers: Sequence[str],
                          layer_directions: Optional[Dict[str, str]],
                          direction_preference_cost: int,
                          layer_costs: Optional[Sequence[float]] = None) -> str:
    """The axes a run prefers, layer by layer, for the log. Mirrors
    GridRouteConfig.get_layer_direction_preferences; a layer no track may be
    laid on (a negative cost) is left out."""
    if not direction_preference_cost:
        return 'off (--direction-preference-cost 0)'
    words = []
    for i, layer in enumerate(layers):
        if layer_costs is not None and i < len(layer_costs) and layer_costs[i] < 0:
            continue
        axis = (layer_directions or {}).get(layer) or ('h' if i % 2 == 0 else 'v')
        words.append(f"{layer}={_AXIS_WORD[axis]}")
    return ', '.join(words) + f" (strength {direction_preference_cost})"


def preset_report(name: Optional[str], args, argv: Sequence[str],
                  layers_costs_from_preset: bool,
                  parser: Optional[argparse.ArgumentParser] = None) -> List[str]:
    """The lines a run prints for ``--preset``: each value the preset covers,
    as resolved, and whether the preset or the command line set it (given the
    ``parser``, a flag typed as an abbreviation counts as typed)."""
    if not name:
        return []
    rows = []
    costs = ' '.join(f"{c:g}" for c in (getattr(args, 'layer_costs', None) or []))
    rows.append(('--layer-costs', costs or '(route.py default)',
                 'preset' if layers_costs_from_preset else 'command line'))
    for dest in PRESETS[name]:
        flag = _FLAG[dest]
        rows.append((flag, f"{getattr(args, dest)}",
                     'command line' if flag_given(argv, flag, parser) else 'preset'))
    lines = [f"Preset '{name}' resolved to:"]
    lines += [f"  {flag} {value}  [{src}]" for flag, value, src in rows]
    return lines
