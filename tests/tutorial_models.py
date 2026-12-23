"""Run tutorial models and collect their results for regression tests.

Each entry of MODELS describes one tutorial model: the directory, the
setup file, files to copy, extra output variables and attribute
overrides (the same ones the tutorial's mkm_job.py sets). `fast` holds
the overrides used by the default (fast) tests, normally a smaller
resolution over the same descriptor ranges; the `slow` tests run the
tutorial settings unchanged. `fast=None` means the tutorial settings are
quick enough to be the fast test, and there is no slow test;
`slow=False` keeps only the fast test and `fast=False` only the slow one.
"""
import contextlib
import io
import json
import math
import os
import runpy
import shutil
from pathlib import Path

TUTORIALS = Path(__file__).parent.parent / 'tutorials'
# Models that are not tutorials (for example from published work) live here
# and set root=EXTRA_MODELS in their MODELS entry.
EXTRA_MODELS = Path(__file__).parent / 'regression_models'
REFERENCE_DIR = Path(__file__).parent / 'regression_references'

MODELS = {
    'CO_oxidation': dict(
        dir='2-creating_microkinetic_model', mkm='CO_oxidation.mkm',
        files=['energies.txt'],
        outputs=['production_rate', 'free_energy'],
        fast=dict(resolution=6)),
    'CO_oxidation_refined': dict(
        dir='3-refining_microkinetic_model', mkm='CO_oxidation.mkm',
        files=['energies.txt'],
        outputs=['production_rate', 'free_energy'],
        fast=dict(resolution=5)),
    'CO_oxidation_TP_descriptors': dict(
        dir='thermodynamic_descriptors', mkm='CO_oxidation.mkm',
        files=['energies.txt'],
        outputs=['production_rate', 'free_energy'],
        fast=dict(resolution=6)),
    'CO_oxidation_interactions': dict(
        dir='including_adsorbate_interactions', mkm='CO_oxidation.mkm',
        files=['energies.txt', 'coverage_energies.txt'],
        outputs=['production_rate', 'free_energy', 'interaction_matrix'],
        fast=dict(resolution=5)),
    'EtOH_second_order': dict(
        dir='second_order_interactions', mkm='EtOH.mkm',
        files=['energies.txt'],
        outputs=['production_rate', 'selectivity', 'free_energy',
                 'interaction_matrix'],
        attrs=dict(interaction_strength=0.1),
        fast=dict(resolution=3)),
    'HER': dict(
        dir='electrochemistry/HER', mkm='HER.mkm', files=['HER_input.txt'],
        outputs=['production_rate', 'free_energy', 'selectivity',
                 'directional_rates'],
        fast=dict(resolution=6)),
    'ORR_thermo': dict(
        dir='electrochemistry/ORR_thermo', mkm='ORR.mkm',
        files=['make_input.py'], make_input=True,
        outputs=['production_rate', 'free_energy', 'selectivity'],
        fast=None),
    'ORR_scaling': dict(
        dir='electrochemistry/ORR_scaling', mkm='ORR.mkm',
        files=['make_input.py'], make_input=True,
        outputs=['production_rate', 'free_energy', 'selectivity'],
        fast=dict(resolution=[9, 1])),
    'electrons': dict(
        dir='electrochemistry/electrons', mkm='electrons.mkm',
        files=['input.txt'],
        outputs=['production_rate', 'free_energy', 'selectivity'],
        fast=None),
    # Alkaline HER from Patel et al., Electrochim. Acta 2025,
    # https://github.com/CatTheoryDTU/Alkaline_HER_descriptors (results/<metal>).
    # Surface-charge-density electrochemistry, first-order H interactions
    # with smooth piecewise-linear response, and rate control. The metals
    # share the mechanism and differ in energies and transfer coefficients.
    # Pt on a coarse voltage x pH map (fast only, exercises the 2D mapper):
    'alkaline_HER_Pt': dict(
        root=EXTRA_MODELS, dir='alkaline_HER/Pt', mkm='alkaline_HER.mkm',
        files=['energy_input.txt'],
        outputs=['production_rate', 'free_energy', 'rate_control'],
        fast=dict(resolution=[11, 3]), slow=False),
}
# Each metal at pH 13 over the paper's voltage range (slow: the paper's
# 201 voltages; fast: 21).
for _metal in ['Ag', 'Au', 'Cu', 'Ir', 'Ni', 'Pd', 'Pt', 'Rh']:
    MODELS['alkaline_HER_pH13_' + _metal] = dict(
        root=EXTRA_MODELS, dir='alkaline_HER/' + _metal, mkm='alkaline_HER.mkm',
        files=['energy_input.txt'],
        outputs=['production_rate', 'free_energy', 'rate_control'],
        attrs=dict(descriptor_ranges=[[-2.0, 0.0], [13.0, 13.0]],
                   resolution=[201, 1]),
        fast=dict(resolution=[21, 1]))

# C2 pathway of CO reduction on Cu(100) from Kastlunger et al., ACS Catal.
# 2022, 12, 4344 (Fig. 4), https://gitlab.com/gkastlun/ph-in-cor
# (figures/fig4_C2pathways/MKM, increase_0.0 energies). First-order
# interactions among 14 adsorbates and transition states on two sites
# (100 and the double layer), surface-charge-density electrochemistry. The
# interactions are too strong to converge directly, so interaction_strength
# is ramped from 0 to 1 as in the upstream run_mkm.sh (there the setup file
# also scaled its parameters by it; the final step is the same).
_RAMP = ('interaction_strength', [round(0.05*i, 2) for i in range(21)])
for _pH in [3, 7, 13]:
    MODELS['COR_C2_Cu100_pH{}'.format(_pH)] = dict(
        root=EXTRA_MODELS, dir='COR_C2_Cu100', mkm='COR.mkm',
        files=['formation_energies_for_catmap.txt'],
        mkm_vars=dict(pH=_pH, interaction_strength=1.0), ramp=_RAMP,
        outputs=['production_rate', 'free_energy'],
        # pH 13 alone in the fast tests (about 20 s); all three in the slow.
        fast=dict(resolution=[7, 1]) if _pH == 13 else False)

# Variables compared and their absolute tolerances. Values below these
# are at the level of the solver tolerance (or plotting thresholds of the
# tutorials) and are not meaningful.
COMPARED = {
    'coverage': 1e-20,
    'rate': 1e-30,
    'production_rate': 1e-30,
    'directional_rates': 1e-30,
    'selectivity': 1e-12,
    'free_energy': 1e-9,
    'interaction_matrix': 1e-9,
    'rate_control': 1e-6,
}
RTOL = 1e-6
# Degrees of rate control are finite differences of the turnover
# frequency. Where a product's rate is near the solver tolerance they are
# noise (values of 1e11 have been seen), so at descriptor points where
# every |production rate| is below this they are stored and compared as NaN.
RATE_CONTROL_MIN_RATE = 1e-8


def _flatten(value):
    if isinstance(value, (list, tuple)):
        out = []
        for v in value:
            out.extend(_flatten(v))
        return out
    return [float(value)]


def _point_key(descriptors):
    return ','.join('{:.8g}'.format(float(d)) for d in descriptors)


def run_model(name, workdir, tier='fast', attrs=None):
    """Run tutorial model `name` in `workdir` and return its results as
    {variable: {'labels': ..., 'points': {descriptor_key: [floats]}}}.
    attrs: model attributes that override those of the spec.

    Optional entries of the model spec:
    - mkm_vars: {name: value} assignments put at the top of the copied
      setup file (for setup files that read them from elsewhere).
    - ramp: (attribute, [values]): run the model once per value, each run
      starting from the coverage map of the previous one (how models with
      strong interactions are converged, e.g. ramping interaction_strength
      from 0 to 1). The results of the last run are returned.
    """
    spec = MODELS[name]
    src = spec.get('root', TUTORIALS) / spec['dir']
    workdir = Path(workdir)
    for f in [spec['mkm']] + spec.get('files', []):
        shutil.copy(src / f, workdir)
    if spec.get('mkm_vars'):
        mkm = workdir / spec['mkm']
        header = ''.join('{} = {!r}\n'.format(k, v)
                         for k, v in spec['mkm_vars'].items())
        mkm.write_text(header + mkm.read_text())
    ramp_attr, ramp_values = spec.get('ramp', (None, [None]))
    cwd = os.getcwd()
    os.chdir(workdir)
    try:
        from catmap import ReactionModel
        with contextlib.redirect_stdout(io.StringIO()):
            if spec.get('make_input'):
                runpy.run_path('make_input.py', run_name='__main__')
            for step, value in enumerate(ramp_values):
                model = ReactionModel(setup_file=spec['mkm'])
                model.output_variables += [v for v in spec['outputs']
                                           if v not in model.output_variables]
                for k, v in spec.get('attrs', {}).items():
                    setattr(model, k, v)
                if tier == 'fast':
                    for k, v in (spec['fast'] or {}).items():
                        setattr(model, k, v)
                for k, v in (attrs or {}).items():
                    setattr(model, k, v)
                if ramp_attr:
                    setattr(model, ramp_attr, value)
                model.data_file = str(workdir / 'out.pkl')
                model.log_file = str(workdir / 'out.log')
                if step:
                    model.load_data_file()  # coverages of the previous step
                model.run()
    finally:
        os.chdir(cwd)
    return collect(model)


def collect(model):
    results = {}
    for var in COMPARED:
        if var not in model.output_variables and var not in ('coverage', 'rate'):
            continue
        mapp = getattr(model, var + '_map', None)
        if not mapp:
            continue
        labels = model.output_labels.get(var)
        points = {}
        for descriptors, value in mapp:
            if var == 'rate_control':
                # Rows have one entry per rxn parameter, but only the
                # adsorbate/transition-state energies (labels[1]) are
                # differentiated; the interaction-parameter entries are 0.
                value = [list(row)[:len(labels[1])] for row in value]
            points[_point_key(descriptors)] = _flatten(value)
        results[var] = {'labels': _jsonable(labels), 'points': points}
    if 'rate_control' in results:
        _mask_rate_control(model, results['rate_control'])
    return results


def _mask_rate_control(model, res):
    rates = {_point_key(d): _flatten(v) for d, v in model.production_rate_map}
    for key, values in res['points'].items():
        rate = max(abs(r) for r in rates.get(key, [0.0]))
        if not rate >= RATE_CONTROL_MIN_RATE:
            res['points'][key] = [float('nan')]*len(values)


def _jsonable(x):
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (str, int, float)) or x is None:
        return x
    return str(x)


def tiers(name):
    spec = MODELS[name]
    if spec['fast'] is False:
        return ['slow']
    if spec['fast'] is None or spec.get('slow') is False:
        return ['fast']
    return ['fast', 'slow']


def reference_path(name, tier):
    return REFERENCE_DIR / '{}_{}.json'.format(name, tier)


def _short(x):
    # 10 significant digits is plenty for RTOL = 1e-6
    return float('{:.10g}'.format(x))


def save_reference(name, tier, results):
    """Write results as JSON with one descriptor point per line."""
    REFERENCE_DIR.mkdir(exist_ok=True)
    lines = ['{']
    variables = sorted(results)
    for vi, var in enumerate(variables):
        res = results[var]
        lines.append('{}: {{'.format(json.dumps(var)))
        lines.append(' "labels": {},'.format(json.dumps(res['labels'])))
        lines.append(' "points": {')
        keys = sorted(res['points'])
        for ki, key in enumerate(keys):
            values = [_short(v) for v in res['points'][key]]
            lines.append('  {}: {}{}'.format(json.dumps(key), json.dumps(values),
                                             ',' if ki < len(keys) - 1 else ''))
        lines.append(' }')
        lines.append('}' + (',' if vi < len(variables) - 1 else ''))
    lines.append('}')
    text = '\n'.join(lines) + '\n'
    json.loads(text)  # sanity check
    with open(reference_path(name, tier), 'w') as f:
        f.write(text)


def load_reference(name, tier):
    with open(reference_path(name, tier)) as f:
        return json.load(f)


def compare(actual, expected):
    """Return a list of human-readable differences (empty if equal)."""
    problems = []
    for var in sorted(set(actual) | set(expected)):
        if var not in actual or var not in expected:
            problems.append('{}: present in {} only'.format(
                var, 'results' if var in actual else 'reference'))
            continue
        a, e = actual[var], expected[var]
        if a['labels'] != e['labels']:
            problems.append('{}: labels changed\n  now: {}\n  ref: {}'.format(
                var, a['labels'], e['labels']))
        missing = sorted(set(e['points']) - set(a['points']))
        extra = sorted(set(a['points']) - set(e['points']))
        if missing:
            problems.append('{}: no result at {} point(s), e.g. {}'.format(
                var, len(missing), missing[:3]))
        if extra:
            problems.append('{}: new result at {} point(s), e.g. {}'.format(
                var, len(extra), extra[:3]))
        atol = COMPARED[var]
        worst = None
        n_bad = 0
        for key in sorted(set(a['points']) & set(e['points'])):
            av, ev = a['points'][key], e['points'][key]
            if len(av) != len(ev):
                problems.append('{} at {}: {} values, reference has {}'.format(
                    var, key, len(av), len(ev)))
                continue
            for i, (x, y) in enumerate(zip(av, ev)):
                if math.isnan(x) and math.isnan(y):
                    continue
                if not abs(x - y) <= atol + RTOL * abs(y):
                    n_bad += 1
                    rel = abs(x - y) / abs(y) if y else float('inf')
                    if worst is None or rel > worst[0]:
                        worst = (rel, key, i, x, y)
        if n_bad:
            rel, key, i, x, y = worst
            problems.append(
                '{}: {} value(s) differ; largest relative difference {:.3g} '
                'at {} index {} ({!r} vs reference {!r})'.format(
                    var, n_bad, rel, key, i, x, y))
    return problems
