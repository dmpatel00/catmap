"""electrochemical_thermo_mode = 'grand_canonical': potential-dependent free
energies from grand-canonical DFT (gc_params) on top of
simple_electrochemical."""
import math

import pytest

from test_echem_species import ALKALINE, KB, assert_same_results, results, run

KT_LN10 = KB * 300 * math.log(10)


def grand_canonical(gc_params=None, U0=None):
    """Edit for the alkaline HER model: use the grand_canonical mode, with
    gc_params ({species: params}) and per-species gc_reference_potential
    ({species: U0}) set in species_definitions."""
    def edit(text):
        text = text.replace("'simple_electrochemical'", "'grand_canonical'")
        for sp in set(gc_params or {}) | set(U0 or {}):
            sd = {}
            if sp in (gc_params or {}):
                sd['gc_params'] = gc_params[sp]
            if sp in (U0 or {}):
                sd['gc_reference_potential'] = U0[sp]
            text += "\nspecies_definitions['{}'] = {!r}\n".format(sp, sd)
        return text
    return edit


def free_energies(m):
    labels = [str(l) for l in m.output_labels['free_energy']]
    return {float(d[0]): dict(zip(labels, [float(g) for g in G]))
            for d, G in m.free_energy_map}


@pytest.mark.parametrize('scale', ['SHE', 'RHE'])
def test_no_gc_params_is_simple_electrochemical(tmp_path, scale):
    ref = run(tmp_path, ALKALINE, 'input.mkm', potential_reference_scale=scale)
    gc = run(tmp_path, ALKALINE, 'input.mkm', grand_canonical(),
             potential_reference_scale=scale)
    assert_same_results(results(gc), results(ref))


@pytest.mark.parametrize('scale, beta, U_ref', [
    ('SHE', 0.5, 0.0), ('SHE', 0.3, -0.4), ('RHE', 0.5, 0.0), ('RHE', 0.7, -0.2)])
def test_linear_ts_params_reproduce_beta(tmp_path, scale, beta, U_ref):
    """gc_params = [beta, 0] on the transition state with
    gc_reference_potential = extrapolated_potential (SHE) is the transfer
    coefficient treatment of simple_electrochemical."""
    ref = run(tmp_path, ALKALINE, 'input.mkm', potential_reference_scale=scale,
              beta=beta, extrapolated_potential=U_ref)
    gc = run(tmp_path, ALKALINE, 'input.mkm',
             grand_canonical({'H2O-ele_s': [beta, 0.0]}),
             potential_reference_scale=scale, beta=0.5, gc_reference_potential=U_ref)
    assert_same_results(results(gc), results(ref))


@pytest.mark.parametrize('scale', ['SHE', 'RHE'])
def test_adsorbate_parabola(tmp_path, scale):
    """G(U) = G(U0) - dq*(U - U0) - C/2*(U - U0)**2 with U on the SHE scale;
    the constant term is ignored."""
    C, dq, U0 = 0.6, -0.15, -0.3
    params = {'H_s': [-C / 2, -dq, 5.0]}
    ref = free_energies(run(tmp_path, ALKALINE, 'input.mkm', grand_canonical(),
                            potential_reference_scale=scale))
    gc = free_energies(run(tmp_path, ALKALINE, 'input.mkm', grand_canonical(params),
                           potential_reference_scale=scale, gc_reference_potential=U0))
    assert sorted(gc) == sorted(ref) and len(gc) == 5
    for U in gc:
        U_SHE = U - KT_LN10 * 13 if scale == 'RHE' else U
        expected = -dq * (U_SHE - U0) - C / 2 * (U_SHE - U0) ** 2
        assert gc[U]['H_s'] - ref[U]['H_s'] == pytest.approx(expected, abs=1e-12)
        for sp in ref[U]:
            if sp != 'H_s':
                assert gc[U][sp] == pytest.approx(ref[U][sp], abs=1e-12), sp


@pytest.mark.parametrize('scale', ['SHE', 'RHE'])
def test_per_species_reference_potential(tmp_path, scale):
    """species_definitions[sp]['gc_reference_potential'] overrides the
    model's gc_reference_potential for that species only."""
    U_global, U_H = 0.2, -0.5
    params = {'H_s': [-0.3, 0.15, 0.0], 'H2O-ele_s': [0.4, 0.0]}
    ref = free_energies(run(tmp_path, ALKALINE, 'input.mkm', grand_canonical(),
                            potential_reference_scale=scale))
    gc = free_energies(run(tmp_path, ALKALINE, 'input.mkm',
                           grand_canonical(params, {'H_s': U_H, 'H2O-ele_s': None}),
                           potential_reference_scale=scale,
                           gc_reference_potential=U_global))
    for U in gc:
        U_SHE = U - KT_LN10 * 13 if scale == 'RHE' else U
        dU = U_SHE - U_H
        assert gc[U]['H_s'] - ref[U]['H_s'] == pytest.approx(
            -0.3 * dU ** 2 + 0.15 * dU, abs=1e-12)
    # the transition state (override None) uses the global value: same as
    # setting only the global gc_reference_potential
    glob = free_energies(run(tmp_path, ALKALINE, 'input.mkm',
                             grand_canonical({'H2O-ele_s': [0.4, 0.0]}),
                             potential_reference_scale=scale,
                             gc_reference_potential=U_global))
    for U in gc:
        assert gc[U]['H2O-ele_s'] == pytest.approx(glob[U]['H2O-ele_s'], abs=1e-12)


def test_gc_params_column(tmp_path):
    """gc_params and gc_reference_potential read from input file columns
    (gc_params in parse_headers), with '[]' / an empty entry for no potential
    dependence / the global reference potential, give the same results as
    species_definitions."""
    def edit(text):
        text = grand_canonical()(text)
        text = text.replace("input_file = 'input.txt'", "input_file = 'gc.txt'")
        return text + ("\nparse_headers = ['formation_energy', 'frequencies', 'gc_params']"
                       "\ngc_reference_potential = -0.3\n")
    rows = {'H': '[-0.3, 0.15, 0.0]', 'H2O-ele': '[0.4, 0.0]'}
    U0_rows = {'H': '-0.5'}  # others empty: fall back to the global value
    lines = (ALKALINE / 'input.txt').read_text().splitlines()
    out = [lines[0] + '\tgc_params\tgc_reference_potential']
    for line in lines[1:]:
        sp = line.split('\t')[2]
        out.append(line + '\t' + rows.get(sp, '[]') + '\t' + U0_rows.get(sp, ''))
    src = tmp_path / 'src'
    src.mkdir()
    (src / 'input.mkm').write_text((ALKALINE / 'input.mkm').read_text())
    (src / 'gc.txt').write_text('\n'.join(out) + '\n')

    col = run(tmp_path, src, 'input.mkm', edit)
    assert col.species_definitions['H_s']['gc_params'] == [[-0.3, 0.15, 0.0]]
    assert col.species_definitions['H2O_g']['gc_params'] is None
    assert col.species_definitions['H_s']['gc_reference_potential'] == [-0.5]
    assert col.species_definitions['H2O-ele_s']['gc_reference_potential'] == [None]
    ref = run(tmp_path, ALKALINE, 'input.mkm',
              grand_canonical({'H_s': [-0.3, 0.15, 0.0], 'H2O-ele_s': [0.4, 0.0]},
                              {'H_s': -0.5}),
              gc_reference_potential=-0.3)
    assert_same_results(results(col), results(ref))
