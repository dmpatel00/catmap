"""Readable plot labels for species and elementary steps.

Species names follow the catmap convention ``<formula>_<site>``; gases end in
``_g`` and free sites are the bare site name (``s``) or ``*_s``. Labels use
matplotlib mathtext, e.g. ``CO2_g`` -> ``CO$_{2}$(g)``, ``OH_s`` -> ``OH*``,
``pe_g`` -> ``H$^{+}$ + e$^{-}$``.
"""
import re

ARROW = r' $\rightarrow$ '


def _surface_sites(model):
    sites = getattr(model, 'site_names', None) or []
    return [s for s in sites if s != 'g']


def _formula(name):
    """Subscript the counts in a chemical formula: H2O -> H$_{2}$O."""
    return re.sub(r'(?<=[A-Za-z\)])(\d+)', r'$_{\1}$', name)


def _special_gases(model):
    special = {'pe_g': r'H$^{+}$ + e$^{-}$', 'ele_g': r'e$^{-}$'}
    get = lambda attr, default: (getattr(model, attr)() if model is not None
                                 and callable(getattr(model, attr, None))
                                 else default)
    special[get('get_proton_species', 'H_g')] = r'H$^{+}$'
    special[get('get_hydroxide_species', 'OH_g')] = r'OH$^{-}$'
    return special


def species_label(name, model=None):
    """Readable label for one species name."""
    name = str(name)
    special = _special_gases(model)
    if name in special:
        return special[name]
    sites = _surface_sites(model)
    multi_site = len(sites) > 1
    definitions = getattr(model, 'species_definitions', None) or {}

    def star(site):
        return r'*$_{\mathrm{%s}}$' % site if multi_site and site else '*'

    if name.startswith('*_'):
        return star(name[2:])
    if name in sites or definitions.get(name, {}).get('type') == 'site':
        return star(name)
    if '_' not in name:
        return _formula(name)
    formula, site = name.rsplit('_', 1)
    if site == 'g':
        return _formula(formula) + '(g)'
    if formula.startswith('^'):  # generated echem TS, e.g. ^0.26eV_a
        return r'TS$_{%s}$' % formula[1:].replace('eV', r'\,eV') + star(site)
    return _formula(formula) + star(site)


def state_label(species, model=None):
    """'2H* + *' style label for a list of species (one state of a step)."""
    counts = {}
    for sp in species:
        counts[sp] = counts.get(sp, 0) + 1
    parts = []
    for sp, n in counts.items():  # dicts keep the order of first appearance
        label = species_label(sp, model)
        if n > 1:
            label = ('%d(%s)' % (n, label) if ' + ' in label
                     else '%d%s' % (n, label))
        parts.append(label)
    return ' + '.join(parts)


def reaction_label(rxn, model=None, include_TS=False):
    """Readable label for an elementary step [[IS], ([TS],) [FS]]."""
    states = [rxn[0], rxn[-1]]
    if include_TS and len(rxn) > 2:
        states = [rxn[0], rxn[1], rxn[-1]]
    return ARROW.join(state_label(s, model) for s in states)


def label(item, model=None):
    """Label for an output label: a species name or an elementary step."""
    if isinstance(item, (list, tuple)):
        if item and all(isinstance(s, (list, tuple)) for s in item):
            return reaction_label(item, model)
        return state_label(item, model)
    return species_label(item, model)


def text_length(label):
    """Approximate number of characters a mathtext label displays as."""
    stripped = re.sub(r'\\[a-zA-Z]+', 'x', label)
    return len(re.sub(r'[\$\{\}\^_,\\]', '', stripped))
