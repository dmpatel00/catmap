import os
import shutil

usage = {}

usage['import'] = """catmap import <mkm-file>
    Open a *.mkm project file and work with it interactively.
"""

usage['graphviz'] = """catmap graphviz <mkm-file>
    Create graphical representation of reaction mechanism in *.mkm file
"""

usage['explain'] = """catmap explain <log-or-mkm-file> --point=X,Y [options]
    Explain how the model calculates free energies, rates and turnover
    frequencies at a descriptor point (catmap.analyze.ModelExplainer).
    Give the .log file of a finished run to reuse its results; an .mkm
    file is run first (writing its .log and data files as usual).
      --summary       corrections, settings, TS energies and prefactors
                      of the whole model (no --point needed)
      --equations     rate equations of every step (no --point needed)
      --corrections   free energy of each species, correction by correction
      --rates         every step of the rate calculation
      --tof           turnover frequency of each gas, step by step
      --path          electronic and free energies along a mechanism
      --mechanism=M   with --path/--plot: a name from rxn_mechanisms or
                      1-based steps, e.g. 1,1,2,3,3 (default: the first);
                      with --mechanism-graph/--plot-network, only these
                      steps
      --plot=FILE     save plots of the corrections and the energy path
      --no-interactions   with --path/--plot: leave out adsorbate
                      interactions (included by default when the model
                      has them)
      --gas=NAME      with --tof or --graph, only this gas (repeatable)
      --graph=FILE    save the graph of the equations from the inputs to
                      the rates and TOFs; the format follows the extension:
                      .dot, .mmd (Mermaid), or .svg/.png/.pdf (needs the
                      Graphviz "dot" program). Values at --point if given.
      --step=N        with --graph, only the rate of step N (0-based, as
                      in --rates) and its inputs (repeatable)
      --all-edges     with --graph, also draw the temperature edges into
                      every rate constant
      --sites         with --graph, include empty sites of zero energy;
                      with --mechanism-graph/--plot-network, include the
                      free sites
      --mechanism-graph=FILE   save the reaction network: species and
                      steps as nodes; at --point (if given) with the
                      coverages and net rates, arrows in the net direction
                      and line widths by net rate. Formats as for --graph.
      --plot-network=FILE   plot the reaction network with matplotlib
                      (any format matplotlib saves, no Graphviz needed):
                      adsorbates colored by coverage, steps and arrows by
                      net rate, at --point if given
      --hide=NAME     with --mechanism-graph or --plot-network, leave out
                      a species that takes part in most steps, e.g. pe_g
                      (repeatable)
      --shift=SPECIES=EV   shift a free energy (repeatable; also for
                      --path and --plot)
      --resolve       re-solve the coverages for shifted energies
      --verbose       show the solver output
    Without a section option, --summary, --equations, --corrections,
    --rates and --tof are shown.
"""


def get_options(args=None, get_parser=False):
    import optparse
    import os
    from glob import glob
    import catmap

    parser = optparse.OptionParser(
        'Usage: %prog [help] ('
        + '|'.join(sorted(usage.keys()))
        + ') [options]\n\n' + '\n'.join(usage[k] for k in sorted(usage)),
        version=catmap.__version__)
    # options of "catmap explain"
    parser.add_option('--point', help='descriptor point, e.g. 1.0,1.75')
    for flag in ['summary', 'equations', 'corrections', 'rates', 'tof',
                 'path', 'resolve', 'verbose']:
        parser.add_option('--' + flag, action='store_true', default=False)
    parser.add_option('--no-interactions', dest='no_interactions',
                      action='store_true', default=False)
    parser.add_option('--gas', action='append', default=[])
    parser.add_option('--step', action='append', default=[], type='int')
    parser.add_option('--graph', metavar='FILE')
    parser.add_option('--mechanism-graph', dest='mechanism_graph',
                      metavar='FILE')
    parser.add_option('--hide', action='append', default=[])
    parser.add_option('--plot-network', dest='plot_network', metavar='FILE')
    parser.add_option('--all-edges', dest='all_edges', action='store_true',
                      default=False)
    parser.add_option('--sites', action='store_true', default=False)
    parser.add_option('--shift', action='append', default=[],
                      help='SPECIES=EV, e.g. O-CO_s=-0.2')
    parser.add_option('--mechanism')
    parser.add_option('--plot', metavar='FILE')

    if args is not None:
        options, args = parser.parse_args(args.split())
    else:
        options, args = parser.parse_args()
    if len(args) < 1:
        parser.error('Command expected')
    if get_parser:
        return options, args, parser
    else:
        return options, args


def match_keys(arg, usage, parser):
    """Try to match part of a command against
       the set of commands from usage. Throws
       an error if not successful.

    """
    possible_args = [key for key in usage if key.startswith(arg)]
    if len(possible_args) == 0:
        parser.error('Command "%s" not understood.' % arg)
    elif len(possible_args) > 1:
        parser.error(('Command "%s" ambiguous.\n'
                      'Could be one of %s\n\n') % (arg, possible_args))
    else:
        return possible_args[0]


def main(args=None):
    """The CLI main entry point function.

    The optional argument args, can be used to
    directly supply command line argument like

    $ catmap <args>

    otherwise args will be taken from STDIN.

    """
    from glob import glob

    options, args, parser = get_options(args, get_parser=True)

    if not args[0] in usage.keys():
        args[0] = match_keys(args[0], usage, parser)

    elif args[0] == 'import':
        if len(args) < 2:
            parser.error('mkm filename expected.')

        from catmap import ReactionModel
        mkm_file = args[1]
        global model
        model = ReactionModel(setup_file=mkm_file)
        sh(banner='Note: model = catmap.ReactionModel(setup_file=\'%s\')\n# do model.run()\nfor a fully initialized model.' %
           args[1])

    elif args[0] == 'graphviz':
        import catmap.analyze.mechanism
        import catmap.model
        if len(args) < 2:
            parser.error('mkm filename expected.')
        mkm_file = args[1]
        seed = mkm_file.split('.')[0]
        model = catmap.model.ReactionModel(setup_file=mkm_file)
        mechanism = catmap.analyze.mechanism.MechanismAnalysis(model)
        graph = mechanism.create_graph()
        graph.render(seed)

    elif args[0] == 'explain':
        if len(args) < 2:
            parser.error('log or mkm filename expected.')
        text = explain(args[1], options, parser)
        if text:
            print(text)


# above this many nodes, "catmap explain --graph" suggests --gas or --step
GRAPH_NODES_READABLE = 60


def explain(setup_file, options, parser):
    """Text of "catmap explain" for a setup (.mkm) or log file."""
    import contextlib
    import io
    import sys
    from catmap import ReactionModel
    from catmap.analyze import ModelExplainer

    sections_all = ('summary', 'equations', 'corrections', 'rates', 'tof',
                    'path')
    parts = [p for p in sections_all if getattr(options, p)]
    network = options.mechanism_graph or options.plot_network
    if not parts and not options.plot and not options.graph and \
            not network:
        parts = ['summary', 'equations', 'corrections', 'rates', 'tof']
    for flag, used in (('--step', options.step),
                       ('--all-edges', options.all_edges)):
        if used and not options.graph:
            parser.error('%s is an option of --graph.' % flag)
    if options.sites and not (options.graph or network):
        parser.error('--sites is an option of --graph, --mechanism-graph '
                     'and --plot-network.')
    if options.hide and not network:
        parser.error('--hide is an option of --mechanism-graph and '
                     '--plot-network.')
    point = None
    if options.point:
        try:
            point = [float(x) for x in options.point.split(',')]
        except ValueError:
            parser.error('--point must be comma-separated numbers, '
                         'e.g. --point=1.0,1.75')
    elif set(parts) - {'summary', 'equations'} or options.plot:
        parser.error('--point is required (except with only --summary, '
                     '--equations, --graph, --mechanism-graph and '
                     '--plot-network).')
    mechanism = None
    if options.mechanism:
        try:
            mechanism = [int(x) for x in options.mechanism.split(',')]
        except ValueError:
            mechanism = options.mechanism
    shifts = {}
    for item in options.shift:
        name, sep, value = item.rpartition('=')
        try:
            shifts[name] = float(value)
        except ValueError:
            sep = ''
        if not sep or not name:
            parser.error('--shift must be SPECIES=EV, e.g. O-CO_s=-0.2')
    interactions = False if options.no_interactions else None
    what_if = {}
    if shifts:
        what_if['energy_shifts'] = shifts
    if options.resolve:
        what_if['resolve'] = True
    if what_if and point is None:
        parser.error('--shift and --resolve need --point.')

    quiet = contextlib.nullcontext() if options.verbose else \
        contextlib.redirect_stdout(io.StringIO())
    sections = []
    with quiet:
        if not setup_file.endswith('.log'):
            sys.stderr.write('Running %s (writes its log and data files as '
                             'usual); pass the .log file to reuse a finished '
                             'run.\n' % setup_file)
        model = ReactionModel(setup_file=setup_file)
        model.run()
        explainer = ModelExplainer(model)
        if point is not None and len(point) != len(model.descriptor_names):
            parser.error('--point needs %d values (%s)'
                         % (len(model.descriptor_names),
                            ', '.join(model.descriptor_names)))
        if 'summary' in parts:
            sections.append(str(explainer.summarize()))
        if 'equations' in parts:
            sections.append('Rate equations\n\n' + '\n\n'.join(
                str(eq) for eq in explainer.rate_equations()))
        if 'corrections' in parts:
            sections.append(str(explainer.explain_corrections(point)))
        if 'rates' in parts:
            sections.append(str(explainer.explain_rates(point, **what_if)))
        if 'tof' in parts:
            sections.append(str(explainer.explain_tof(
                point, gases=options.gas or None, **what_if)))
        if 'path' in parts:
            sections.append(str(explainer.energy_path(
                point, mechanism, interactions=interactions, **what_if)))
        if options.plot:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
            explainer.plot_corrections(point, ax=axes[0],
                                       interactions=interactions, **what_if)
            explainer.plot_energy_path(point, mechanism, ax=axes[1],
                                       interactions=interactions, **what_if)
            fig.tight_layout()
            fig.savefig(options.plot, dpi=150)
            plt.close(fig)
            sys.stderr.write('Saved %s\n' % options.plot)
        if options.graph:
            graph = explainer.rate_graph(
                point, step=options.step or None, gas=options.gas or None,
                sites=options.sites, **what_if)
            try:
                graph.render(options.graph, all_edges=options.all_edges)
            except (RuntimeError, ValueError) as e:
                parser.error(str(e))
            sys.stderr.write('Saved %s (%d nodes, %d edges)\n'
                             % (options.graph, len(graph.nodes),
                                len(graph.edges)))
            if len(graph.nodes) > GRAPH_NODES_READABLE and \
                    not (options.step or options.gas):
                sys.stderr.write(
                    'A graph of %d nodes is hard to read; --gas=NAME or '
                    '--step=N draws only one TOF or rate and its inputs.\n'
                    % len(graph.nodes))
        if options.mechanism_graph:
            try:
                graph = explainer.mechanism_graph(
                    point, mechanism=mechanism, sites=options.sites,
                    hide=options.hide, **what_if)
                graph.render(options.mechanism_graph)
            except (RuntimeError, ValueError) as e:
                parser.error(str(e))
            sys.stderr.write('Saved %s (%d steps, %d species)\n'
                             % (options.mechanism_graph, len(graph.steps),
                                len(graph.species)))
        if options.plot_network:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            try:
                ax = explainer.plot_mechanism_graph(
                    point, mechanism=mechanism, sites=options.sites,
                    hide=options.hide, **what_if)
            except ValueError as e:
                parser.error(str(e))
            ax.figure.savefig(options.plot_network, dpi=150,
                              bbox_inches='tight')
            plt.close(ax.figure)
            sys.stderr.write('Saved %s\n' % options.plot_network)
    rule = '\n\n' + '=' * 72 + '\n\n'
    return rule.join(sections)





def sh(banner):
    """Wrapper around interactive ipython shell
    that factors out ipython version depencies.

    """

    from distutils.version import LooseVersion
    import IPython
    if hasattr(IPython, 'release'):
        try:
            from IPython.terminal.embed import InteractiveShellEmbed
            InteractiveShellEmbed(banner1=banner)()

        except ImportError:
            try:
                from IPython.frontend.terminal.embed \
                    import InteractiveShellEmbed
                InteractiveShellEmbed(banner1=banner)()

            except ImportError:
                from IPython.Shell import IPShellEmbed
                IPShellEmbed(banner=banner)()
    else:
        from IPython.Shell import IPShellEmbed
        IPShellEmbed(banner=banner)()


if __name__ == "__main__":
    main()
