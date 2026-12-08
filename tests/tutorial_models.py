"""Run tutorial models and collect their results for regression tests.

Each entry of MODELS describes one tutorial model: the directory, the
setup file, files to copy, extra output variables and attribute
overrides (the same ones the tutorial's mkm_job.py sets). `fast` holds
the overrides used by the default (fast) tests, normally a smaller
resolution over the same descriptor ranges; the `slow` tests run the
tutorial settings unchanged. `fast=None` means the tutorial settings are
quick enough to be the fast test, and there is no slow test.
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
}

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
}
RTOL = 1e-6


def _flatten(value):
    if isinstance(value, (list, tuple)):
        out = []
        for v in value:
            out.extend(_flatten(v))
        return out
    return [float(value)]


def _point_key(descriptors):
    return ','.join('{:.8g}'.format(float(d)) for d in descriptors)


def run_model(name, workdir, tier='fast'):
    """Run tutorial model `name` in `workdir` and return its results as
    {variable: {'labels': ..., 'points': {descriptor_key: [floats]}}}."""
    return collect(build_model(name, workdir, tier))


def build_model(name, workdir, tier='fast'):
    """Run tutorial model `name` in `workdir` and return the model."""
    spec = MODELS[name]
    src = TUTORIALS / spec['dir']
    workdir = Path(workdir)
    for f in [spec['mkm']] + spec.get('files', []):
        shutil.copy(src / f, workdir)
    cwd = os.getcwd()
    os.chdir(workdir)
    try:
        from catmap import ReactionModel
        with contextlib.redirect_stdout(io.StringIO()):
            if spec.get('make_input'):
                runpy.run_path('make_input.py', run_name='__main__')
            model = ReactionModel(setup_file=spec['mkm'])
            model.output_variables += [v for v in spec['outputs']
                                       if v not in model.output_variables]
            for k, v in spec.get('attrs', {}).items():
                setattr(model, k, v)
            if tier == 'fast':
                for k, v in (spec['fast'] or {}).items():
                    setattr(model, k, v)
            model.data_file = str(workdir / 'out.pkl')
            model.log_file = str(workdir / 'out.log')
            model.run()
    finally:
        os.chdir(cwd)
    return model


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
            points[_point_key(descriptors)] = _flatten(value)
        results[var] = {'labels': _jsonable(labels), 'points': points}
    return results


def _jsonable(x):
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (str, int, float)) or x is None:
        return x
    return str(x)


def tiers(name):
    return ['fast'] if MODELS[name]['fast'] is None else ['fast', 'slow']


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
