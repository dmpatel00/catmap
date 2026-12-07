"""MultiSurfaceThermodynamicScaler: ThermodynamicScaler with a 'surface'
descriptor axis running over surface_names."""
import pytest

from test_echem_species import run
from pathlib import Path

TWO = Path(__file__).parent / 'config' / 'alkaline_HER_two_surfaces'
VARS = ['coverage', 'rate', 'production_rate', 'free_energy']


def single_surface(surface, extra=''):
    """Edit: the same model with ThermodynamicScaler on one surface, mapped
    over voltage at 300 K."""
    def edit(text):
        text = (text.replace("'MultiSurfaceThermodynamicScaler'", "'ThermodynamicScaler'")
                    .replace("surface_names = ['Pt', 'Au']",
                             "surface_names = [{!r}]".format(surface))
                    .replace("descriptor_names = ['surface', 'voltage']",
                             "descriptor_names = ['voltage', 'temperature']")
                    .replace("descriptor_ranges = [[0, 1], [-0.2, -1.0]]",
                             "descriptor_ranges = [[-0.2, -1.0], [300, 300]]")
                    .replace("resolution = [2, 5]", "resolution = [5, 1]"))
        return text + extra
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


def test_needs_surface_descriptor(tmp_path):
    def edit(text):
        return (text.replace("descriptor_names = ['surface', 'voltage']",
                             "descriptor_names = ['voltage', 'temperature']")
                    .replace("descriptor_ranges = [[0, 1], [-0.2, -1.0]]",
                             "descriptor_ranges = [[-0.2, -1.0], [300, 300]]"))
    with pytest.raises(ValueError, match="needs 'surface' in descriptor_names"):
        run(tmp_path, TWO, 'input.mkm', edit)


def test_missing_energy_on_a_surface(tmp_path):
    src = tmp_path / 'src'
    src.mkdir()
    (src / 'input.mkm').write_text((TWO / 'input.mkm').read_text())
    (src / 'input.txt').write_text('\n'.join(
        l for l in (TWO / 'input.txt').read_text().splitlines()
        if not l.startswith('Au\t111\tH2O-ele')) + '\n')
    with pytest.raises(ValueError, match='No formation energy for H2O-ele_s on surface Au'):
        run(tmp_path, src, 'input.mkm')
