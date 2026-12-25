import os
import shutil

usage = {}

usage['import'] = """catmap import <mkm-file>
    Open a *.mkm project file and work with it interactively.
"""

usage['graphviz'] = """catmap graphviz <mkm-file>
    Create graphical representation of reaction mechanism in *.mkm file
"""

usage['run'] = """catmap run <mkm-file> [--backend python|c]
    Solve the model in a *.mkm file and save the results, like
    ReactionModel(setup_file=<mkm-file>).run(). Run it in the folder of
    the model if the file refers to others, such as the energies.
"""


def get_options(args=None, get_parser=False):
    import optparse
    import os
    from glob import glob
    import catmap

    parser = optparse.OptionParser(
        'Usage: %prog [help] ('
        + '|'.join(sorted(usage.keys()))
        + ') [options]',
        version=catmap.__version__)
    parser.add_option(
        '--backend', choices=['python', 'c'],
        help='for run: solver backend, instead of the solver_backend of the '
             'mkm file (c is faster and needs a C compiler and MPFR)')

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

    if args[0] == 'run':
        if len(args) != 2:
            parser.error('one mkm filename expected.')
        if not os.path.isfile(args[1]):
            parser.error('file "%s" not found.' % args[1])
        return run(args[1], options.backend)

    if options.backend:
        parser.error('--backend is only for run.')

    if args[0] == 'import':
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


def run(mkm_file, backend=None):
    """Solve the model in mkm_file. Returns the exit code: 1 if no point
    was solved."""
    import time
    from catmap import ReactionModel

    start = time.time()
    model = ReactionModel(setup_file=mkm_file)
    if backend:
        model.solver_backend = backend
    if model.solver_backend == 'c' and not model.use_numbers_solver:
        print('Note: the C backend is not used because use_numbers_solver '
              'is off.')
    model.run()
    solved = len(model.coverage_map or [])
    log_file = getattr(model, 'log_file',
                       os.path.splitext(mkm_file)[0] + '.log')
    print('Saved %d points in %.1f s. Log: %s, data: %s' % (
        solved, time.time() - start, log_file, model.data_file))
    return 0 if solved else 1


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
