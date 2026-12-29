"""MultiSurfaceThermodynamicScaler: several surfaces in one model, either
with a 'surface' descriptor axis running over surface_names or, without
one, a full map for each surface."""
import pytest

from test_echem_species import run
from pathlib import Path

TWO = Path(__file__).parent / 'config' / 'alkaline_HER_two_surfaces'
VARS = ['coverage', 'rate', 'production_rate', 'free_energy']


def voltage_temperature(text, T=(300, 300), res=1):
    """Map voltage x temperature instead of surface x voltage."""
    return (text.replace("descriptor_names = ['surface', 'voltage']",
                         "descriptor_names = ['voltage', 'temperature']")
                .replace("descriptor_ranges = [[0, 1], [-0.2, -1.0]]",
                         "descriptor_ranges = [[-0.2, -1.0], [{}, {}]]".format(*T))
                .replace("resolution = [2, 5]", "resolution = [5, {}]".format(res)))


# per-surface mode: voltage x temperature on each surface
PER_SURFACE = dict(T=(300, 340), res=3)


def per_surface(extra=''):
    def edit(text):
        return voltage_temperature(text, **PER_SURFACE) + extra
    return edit


def single_surface(surface, extra='', **kwargs):
    """Edit: the same model with ThermodynamicScaler on one surface, mapped
    over voltage at 300 K (or voltage x temperature with kwargs)."""
    def edit(text):
        text = (text.replace("'MultiSurfaceThermodynamicScaler'", "'ThermodynamicScaler'")
                    .replace("surface_names = ['Pt', 'Au']",
                             "surface_names = [{!r}]".format(surface)))
        return voltage_temperature(text, **kwargs) + extra
    return edit


def by_point(m, var):
    """{descriptors: [values]} with plain floats."""
    labels = [str(l) for l in m.output_labels[var]]
    return labels, {tuple(round(float(d), 9) for d in desc): [float(v) for v in vals]
                    for desc, vals in getattr(m, var + '_map')}


def assert_matches_single_surface(multi, singles):
    """Point (i, U) of the multi-surface map equals point (U, 300) of the
    single-surface run on surface_names[i]."""
    for var in VARS:
        labels, points = by_point(multi, var)
        assert len(points) == 10, var
        for i, single in enumerate(singles):
            ref_labels, ref = by_point(single, var)
            assert labels == ref_labels, var
            assert len(ref) == 5
            for (U, T), vals in ref.items():
                assert points[(float(i), U)] == pytest.approx(vals, rel=1e-9, abs=1e-30), \
                    (var, i, U)


def test_each_surface_matches_single_surface_model(tmp_path):
    multi = run(tmp_path, TWO, 'input.mkm')
    singles = [run(tmp_path, TWO, 'input.mkm', single_surface(s)) for s in ['Pt', 'Au']]
    # the surfaces really differ
    _, G = by_point(multi, 'free_energy')
    assert G[(0.0, -0.2)] != G[(1.0, -0.2)]
    assert_matches_single_surface(multi, singles)


def test_per_surface_gc_params(tmp_path):
    """Per-surface gc_params (and gc_reference_potential) from input file
    columns: each surface uses its own."""
    gc = {('Pt', 'H'): ('[-0.3, 0.15, 0.0]', '-0.5'), ('Au', 'H'): ('[0.2, -0.1, 0.0]', ''),
          ('Pt', 'H2O-ele'): ('[0.4, 0.0]', ''), ('Au', 'H2O-ele'): ('[0.6, 0.0]', '0.1')}
    src = tmp_path / 'src'
    src.mkdir()
    lines = (TWO / 'input.txt').read_text().splitlines()
    out = [lines[0] + '\tgc_params\tgc_reference_potential']
    for line in lines[1:]:
        f = line.split('\t')
        params, U0 = gc.get((f[0], f[2]), ('[]', ''))
        out.append(line + '\t' + params + '\t' + U0)
    (src / 'input.txt').write_text('\n'.join(out) + '\n')
    (src / 'input.mkm').write_text((TWO / 'input.mkm').read_text())
    extra = ("\nelectrochemical_thermo_mode = 'grand_canonical'"
             "\nparse_headers = ['formation_energy', 'frequencies', 'gc_params']"
             "\ngc_reference_potential = -0.2\n")

    def with_gc(text):
        return text.replace("'simple_electrochemical'", "'grand_canonical'") + extra
    multi = run(tmp_path, src, 'input.mkm', with_gc)
    singles = [run(tmp_path, src, 'input.mkm', lambda t, s=s: single_surface(s, extra)(t))
               for s in ['Pt', 'Au']]
    assert_matches_single_surface(multi, singles)
    # gc_params changed the energies
    plain = run(tmp_path, TWO, 'input.mkm')
    assert by_point(multi, 'free_energy') != by_point(plain, 'free_energy')


def test_per_surface_interactions(tmp_path):
    extra_multi = ("\nadsorbate_interaction_model = 'first_order'"
                   "\nspecies_definitions['H_s'] = {'self_interaction_parameter': [0.3, 1.2]}\n")

    def single_extra(i):
        return ("\nadsorbate_interaction_model = 'first_order'"
                "\nspecies_definitions['H_s'] = {{'self_interaction_parameter': [{}]}}\n"
                .format([0.3, 1.2][i]))
    multi = run(tmp_path, TWO, 'input.mkm', lambda t: t + extra_multi)
    singles = [run(tmp_path, TWO, 'input.mkm', single_surface(s, single_extra(i)))
               for i, s in enumerate(['Pt', 'Au'])]
    assert_matches_single_surface(multi, singles)


def test_surface_axis_range_and_resolution_set_automatically(tmp_path):
    def edit(text):
        return (text.replace("descriptor_ranges = [[0, 1], [-0.2, -1.0]]",
                             "descriptor_ranges = [[0, 5], [-0.2, -1.0]]")
                    .replace("resolution = [2, 5]", "resolution = 5"))
    m = run(tmp_path, TWO, 'input.mkm', edit)
    assert [list(r) for r in m.descriptor_ranges] == [[0, 1], [-0.2, -1.0]]
    assert list(m.resolution) == [2, 5]
    _, points = by_point(m, 'coverage')
    assert sorted({p[0] for p in points}) == [0.0, 1.0]


def test_surface_axis_can_be_second(tmp_path):
    """'surface' as the second descriptor gives the same results."""
    def edit(text):
        return (text.replace("descriptor_names = ['surface', 'voltage']",
                             "descriptor_names = ['voltage', 'surface']")
                    .replace("descriptor_ranges = [[0, 1], [-0.2, -1.0]]",
                             "descriptor_ranges = [[-0.2, -1.0], [0, 1]]")
                    .replace("resolution = [2, 5]", "resolution = [5, 2]"))
    ref = run(tmp_path, TWO, 'input.mkm')
    swapped = run(tmp_path, TWO, 'input.mkm', edit)
    for var in VARS:
        labels, points = by_point(ref, var)
        labels2, points2 = by_point(swapped, var)
        assert labels == labels2
        for (i, U), vals in points.items():
            assert points2[(U, i)] == pytest.approx(vals, rel=1e-9, abs=1e-30), var


def test_missing_energy_on_a_surface(tmp_path):
    src = tmp_path / 'src'
    src.mkdir()
    (src / 'input.mkm').write_text((TWO / 'input.mkm').read_text())
    (src / 'input.txt').write_text('\n'.join(
        l for l in (TWO / 'input.txt').read_text().splitlines()
        if not l.startswith('Au\t111\tH2O-ele')) + '\n')
    with pytest.raises(ValueError, match='No formation energy for H2O-ele_s on surface Au'):
        run(tmp_path, src, 'input.mkm')


# ------------------------------------------------- one map per surface

def assert_surface_maps_match(multi, singles):
    """select_surface(s) gives the maps of the single-surface run on s."""
    for surface, single in zip(['Pt', 'Au'], singles):
        multi.select_surface(surface)
        for var in VARS:
            labels, points = by_point(multi, var)
            ref_labels, ref = by_point(single, var)
            assert labels == ref_labels, var
            assert sorted(points) == sorted(ref) and len(ref) == 15, var
            for pt, vals in ref.items():
                assert points[pt] == pytest.approx(vals, rel=1e-9, abs=1e-30), \
                    (surface, var, pt)


@pytest.mark.parametrize('case', ['plain', 'interactions'])
def test_per_surface_maps_match_single_surface_models(tmp_path, case):
    """Without a 'surface' descriptor each surface gets the full
    voltage x temperature map."""
    multi_extra = singles_extra = ['', '']
    if case == 'interactions':
        multi_extra = ("\nadsorbate_interaction_model = 'first_order'"
                       "\nspecies_definitions['H_s'] = {'self_interaction_parameter': [0.3, 1.2]}\n")
        singles_extra = ["\nadsorbate_interaction_model = 'first_order'"
                         "\nspecies_definitions['H_s'] = {{'self_interaction_parameter': [{}]}}\n"
                         .format(e) for e in [0.3, 1.2]]
    else:
        multi_extra = ''
    multi = run(tmp_path, TWO, 'input.mkm', per_surface(multi_extra))
    singles = [run(tmp_path, TWO, 'input.mkm',
                   single_surface(s, singles_extra[i], **PER_SURFACE))
               for i, s in enumerate(['Pt', 'Au'])]
    assert sorted(multi.surface_maps) == ['Au', 'Pt']
    assert_surface_maps_match(multi, singles)


def test_per_surface_files_and_empty_standard_maps(tmp_path):
    from catmap import analyze
    m = run(tmp_path, TWO, 'input.mkm', per_surface())
    work = Path(m.data_file).parent
    for name in ['out_Pt.pkl', 'out_Au.pkl', 'out_Pt.log', 'out_Au.log', 'out.pkl']:
        assert (work / name).exists(), name
    assert m.data_file == str(work / 'out.pkl')
    assert m.log_file == str(work / 'out.log')
    assert m.surface_index is None
    for var in VARS:
        assert getattr(m, var + '_map') is None
    vm = analyze.VectorMap(m)
    vm.plot_variable = 'production_rate'
    with pytest.raises(AttributeError, match='select_surface'):
        vm.get_pts_cols()
    m.select_surface(1)
    _, G = by_point(m, 'free_energy')
    m.select_surface('Au')
    assert by_point(m, 'free_energy')[1] == G
    # analysis classes copy the model, so select the surface first
    vm = analyze.VectorMap(m)
    vm.plot_variable = 'production_rate'
    vm.get_pts_cols()
    with pytest.raises(ValueError, match="No maps for surface 'Cu'"):
        m.select_surface('Cu')


def test_per_surface_second_run_reuses_results(tmp_path):
    m = run(tmp_path, TWO, 'input.mkm', per_surface())
    maps = {s: {k: v for k, v in mp.items()} for s, mp in m.surface_maps.items()}
    calls = []
    m.descriptor_space_analysis = lambda: calls.append(1)
    m.run()
    assert calls == []
    assert m.surface_maps == maps


def test_per_surface_rerun_from_saved_data(tmp_path):
    """A new model reading the saved data_file starts each surface from
    its own saved results and reproduces them."""
    import os
    from catmap import ReactionModel
    m = run(tmp_path, TWO, 'input.mkm', per_surface())
    work = Path(m.data_file).parent
    cwd = os.getcwd()
    os.chdir(work)
    try:
        m2 = ReactionModel(setup_file='input.mkm')
        m2.output_variables += ['production_rate', 'free_energy']
        m2.data_file = str(work / 'out.pkl')
        m2.log_file = str(work / 'out.log')
        m2.load_data_file()
        assert sorted(m2.surface_maps) == ['Au', 'Pt']
        m2.run()
    finally:
        os.chdir(cwd)
    for s in ['Pt', 'Au']:
        m.select_surface(s)
        m2.select_surface(s)
        for var in VARS:
            a, b = by_point(m, var), by_point(m2, var)
            assert a[0] == b[0] and sorted(a[1]) == sorted(b[1])
            for pt in a[1]:
                assert b[1][pt] == pytest.approx(a[1][pt], rel=1e-6, abs=1e-20), (s, var)
