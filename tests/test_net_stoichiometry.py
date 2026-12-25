"""Steps with the same species on both sides in different numbers, such as
autocatalytic adsorption A* + * + A_g -> 2A*: the coverage balance and its
Jacobian must use the net number formed, and both solvers must find the
steady state."""
import random
import shutil
from pathlib import Path

import mpmath as mp
import pytest
from catmap import ReactionModel

ENERGIES = Path(__file__).parent / 'config' / 'two_site_numbers' / 'energies.txt'

SETUP = """
rxn_expressions = {rxns!r}
surface_names = ['Pt', 'Ag', 'Cu', 'Rh', 'Pd', 'Au', 'Ru', 'Ni']
descriptor_names = ['O_s', 'CO_s']
descriptor_ranges = [[2.0, 2.0], [1.7, 1.7]]
resolution = 1
temperature = 500
species_definitions = {{}}
species_definitions['CO_g'] = {{'pressure': 0.1}}
species_definitions['O2_g'] = {{'pressure': 1.}}
species_definitions['CO2_g'] = {{'pressure': 0}}
species_definitions['s'] = {{'site_names': ['111'], 'total': 1}}
gas_thermo_mode = 'shomate_gas'
adsorbate_thermo_mode = 'frozen_adsorbate'
scaling_constraint_dict = {{'O_s': ['+', 0, None], 'CO_s': [0, '+', None],
    'O-CO_s': 'initial_state', 'O-O_s': 'final_state'}}
input_file = 'energies.txt'
decimal_precision = 100
tolerance = 1e-50
max_rootfinding_iterations = 100
max_bisections = 0
"""

BASE = [
    '*_s + CO_g <-> CO_s',
    '2*_s + O2_g <-> O-O_s + *_s -> 2O_s',
    'CO_s + O_s <-> O-CO_s + *_s -> CO2_g + 2*_s',
]

STEPS = {
    'A+*+Ag->2A': 'CO_s + *_s + CO_g -> 2CO_s',
    '2A->A+*+Ag': '2CO_s -> CO_s + *_s + CO_g',
    '2A+*+Ag->3A': '2CO_s + *_s + CO_g -> 3CO_s',
    'A+2*+B2->3A': 'O_s + 2*_s + O2_g -> 3O_s',
    '2*+Ag->A+*': '2*_s + CO_g -> CO_s + *_s',
    'spectator': 'CO_s + 2*_s + O2_g -> CO_s + 2O_s',
}

# (use_numbers_solver, fix_x_star)
SOLVERS = [(False, True), (True, True), (True, False)]


def _model(tmp_path, monkeypatch, step, use_numbers_solver, fix_x_star):
    shutil.copy(ENERGIES, tmp_path)
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'input.mkm').write_text(SETUP.format(rxns=BASE + [step]))
    m = ReactionModel(setup_file='input.mkm')
    m.use_numbers_solver = use_numbers_solver
    m.fix_x_star = fix_x_star
    m.output_variables += ['coverage', 'rate']
    m.data_file = 'out.pkl'
    m.log_file = 'out.log'
    return m


@pytest.mark.parametrize('use_numbers_solver,fix_x_star', SOLVERS)
@pytest.mark.parametrize('step', STEPS.values(), ids=STEPS.keys())
def test_balance_and_jacobian(tmp_path, monkeypatch, step,
                              use_numbers_solver, fix_x_star):
    m = _model(tmp_path, monkeypatch, step, use_numbers_solver, fix_x_star)
    solver = m.solver
    solver._mpfloat = mp.mpf
    n_ads = len(m.adsorbate_names)
    species = list(m.adsorbate_names)
    if use_numbers_solver:
        species += [s for s in m.site_names if s != 'g']
    n = len(species)

    rng = random.Random(0)
    n_rxns = len(m.elementary_rxns)
    kf = [mp.mpf(rng.random()) for _ in range(n_rxns)]
    kr = [mp.mpf(rng.random()) for _ in range(n_rxns)]
    p = [mp.mpf(rng.random()) for _ in m.gas_names]
    theta = [mp.mpf(rng.random())*0.3 for _ in range(n_ads)]
    theta += [1 - sum(theta)]*(n - n_ads)

    def execute(lines, theta):
        env = dict(kf=kf, kr=kr, p=p, theta=theta, mpf=mp.mpf,
                   r=[0]*n_rxns, dtheta_dt=[0]*n, J=[[0]*n for _ in species])
        exec('\n'.join(lines), env)
        return env

    with mp.workdps(50):
        equations = solver.rate_equations()
        env = execute(equations, theta)
        for i, name in enumerate(species):
            expected = sum((rxn[-1].count(name) - rxn[0].count(name))*r
                           for rxn, r in zip(m.elementary_rxns, env['r']))
            assert mp.almosteq(env['dtheta_dt'][i], expected, 1e-30, 1e-30), name

        J = execute(solver.jacobian_equations(adsorbate_interactions=False),
                    theta)['J']
        # with x_star fixed the empty sites follow from the adsorbates, so
        # only the adsorbate columns are independent
        h = mp.mpf('1e-15')
        for j in range(n if not fix_x_star else n_ads):
            up, down = list(theta), list(theta)
            up[j] += h
            down[j] -= h
            up = execute(equations, up)['dtheta_dt']
            down = execute(equations, down)['dtheta_dt']
            for i in range(n):
                numerical = (up[i] - down[i])/(2*h)
                assert mp.almosteq(J[i][j], numerical, 1e-20, 1e-20), (
                    species[i], species[j])


@pytest.mark.parametrize('use_numbers_solver,fix_x_star', SOLVERS)
def test_autocatalytic_steady_state(tmp_path, monkeypatch,
                                    use_numbers_solver, fix_x_star):
    m = _model(tmp_path, monkeypatch, STEPS['A+*+Ag->2A'],
               use_numbers_solver, fix_x_star)
    m.run()
    (_, rates), = m.rate_map
    co_ads, o2_ads, co_ox, auto = rates
    assert auto > 0
    # CO adsorbs by both routes and leaves only as CO2; O likewise
    assert float((co_ads + auto)/co_ox) == pytest.approx(1, rel=1e-8)
    assert float(2*o2_ads/co_ox) == pytest.approx(1, rel=1e-8)
    # the autocatalytic route must matter, or this would test nothing
    assert float(auto/co_ox) > 0.1
