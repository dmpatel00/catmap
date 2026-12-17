Explaining a Model from the Command Line
========================================

``catmap explain`` prints the reports of
:doc:`explaining_free_energies` and :doc:`explaining_rates` for one
descriptor point, without writing a script:

.. code:: bash

    catmap explain CO_oxidation.log --point=1.0,1.75

Give it the ``.log`` file of a finished run (with its data file, e.g.
``data.pkl``, in the same directory) to reuse the saved results. A setup
(``.mkm``) file is run first, which solves the whole model and writes its
``.log`` and data files as usual.

Without further options it prints five sections, separated by lines of
``=``:

1. a summary of the corrections, settings, transition-state energies and
   prefactors of the whole model (``--summary``),
2. the rate equations of every step (``--equations``),
3. the free energy of every species, correction by correction
   (``--corrections``),
4. every step of the rate calculation (``--rates``),
5. the turnover frequency of each gas, step by step (``--tof``).

``--path`` adds the electronic and free energies along a mechanism, and
``--plot=FILE`` saves a figure with the correction and energy-path plots
of :doc:`explaining_free_energies`.

Select sections with these options, e.g.

.. code:: bash

    catmap explain CO_oxidation.log --point=1.0,1.75 --tof --gas=CO2_g
    catmap explain CO_oxidation.log --summary --equations
    catmap explain CO_oxidation.log --point=1.0,1.75 --path --plot=explain.png

``--graph=FILE`` saves the graph of the equations from the inputs to the
rates and TOFs (:doc:`rate_graph`), and ``--mechanism-graph=FILE`` the
reaction network (:doc:`mechanism_graph`).

``--point`` is required except for ``--summary``, ``--equations``,
``--graph``, ``--mechanism-graph`` and ``--plot-network``. Use
``--point=-1.0,1.75`` (with ``=``) for negative values.

Options
-------

``--point=X,Y``
    The descriptor point, one value per descriptor.

``--summary``, ``--equations``, ``--corrections``, ``--rates``, ``--tof``, ``--path``
    The sections to print (default: all but ``--path``).

``--mechanism=M``
    With ``--path`` or ``--plot``: a name from ``rxn_mechanisms`` or
    1-based steps, e.g. ``--mechanism=1,1,2,3,3`` (default: the model's
    first mechanism, or all steps). With ``--mechanism-graph``, only these
    steps (default: all).

``--plot=FILE``
    Save the correction and energy-path plots at ``--point`` to FILE.

``--no-interactions``
    With ``--path`` or ``--plot``: leave out adsorbate-adsorbate
    interactions, which are included at the steady-state coverages by
    default for models that have them.

``--gas=NAME``
    With ``--tof`` or ``--graph``, only this gas. Repeat for several gases.

``--graph=FILE``
    Save the graph of :doc:`rate_graph`, with the values at ``--point`` if
    given. The format follows the extension: ``.dot``, ``.mmd`` (Mermaid),
    or ``.svg``, ``.png``, ``.pdf``, which need the Graphviz ``dot``
    program.

``--step=N``
    With ``--graph``, only the rate of step N (0-based, as in ``--rates``)
    and what it is computed from. Repeat for several steps.

``--all-edges``
    With ``--graph``, also draw the edges from the temperature into every
    rate constant (by default the temperature node says "used by every kf,
    kr" instead).

``--sites``
    With ``--graph``, include empty sites of zero energy, which are left
    out by default. With ``--mechanism-graph``, include the free sites.

``--mechanism-graph=FILE``
    Save the reaction network of :doc:`mechanism_graph`: species and steps
    as nodes, with the coverages, net rates and barriers at ``--point`` if
    given (arrows in the net direction, line widths by net rate). Formats
    as for ``--graph``.

``--plot-network=FILE``
    Plot the reaction network of :doc:`mechanism_graph` with matplotlib
    (adsorbates colored by coverage, steps and arrows by net rate) and save
    it in any format matplotlib writes. No Graphviz needed. The values are
    at ``--point`` if given.

``--hide=NAME``
    With ``--mechanism-graph`` or ``--plot-network``, leave out a species
    that takes part in most steps, e.g. ``--hide=pe_g``; each step lists
    the ones it consumes or releases. Repeat for several species.

``--shift=SPECIES=EV``
    Shift the free energy of an adsorbate or transition state, e.g.
    ``--shift=O-CO_s=-0.2``. Repeat for several species. Applies to
    ``--rates``, ``--tof``, ``--path``, ``--plot``, ``--graph``,
    ``--mechanism-graph`` and ``--plot-network``.

``--resolve``
    With ``--shift``, solve the steady-state coverages for the shifted
    energies instead of keeping the unshifted ones. See the what-if section
    of :doc:`explaining_rates` for the difference.

``--verbose``
    Show the solver output, which is hidden by default.

The command runs the same code as ``catmap.analyze.ModelExplainer``; use
the Python interface to work with the results as tables.

:doc:`explain_example` walks through the output for a model with
grand-canonical potential dependence and adsorbate-adsorbate interactions.
