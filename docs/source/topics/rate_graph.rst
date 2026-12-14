Graph of the Rate Equations
===========================

``ModelExplainer.rate_graph`` draws the equations a model uses to get from
its inputs to every rate and turnover frequency (TOF) as a graph. Each node
is one quantity of the calculation, and an edge means "is used to compute".
The numbers are the same as in :doc:`explaining_free_energies` and
:doc:`explaining_rates`, so the graph is a map of those reports.

.. figure:: ../_static/rate_graph_H2.png
   :width: 100%

   The TOF of H2 in the grand-canonical HER model of :doc:`explain_example`
   at -1.5 V, where it is largest, and everything it is computed from.

Stages
------

The nodes are arranged in stages, from left to right:

==================  ========================================================
stage               nodes
==================  ========================================================
inputs              the descriptors, and the temperature when it is not a
                    descriptor
electronic energy   ``E(X)`` from the scaler: a formation energy of the
                    input file, a descriptor, or a linear combination of the
                    descriptors (``GeneralizedLinearScaler``; the edges give
                    the coefficients)
free energy         ``G(X) = E(X) +`` the thermodynamic corrections; the
                    edge from ``E(X)`` lists the correction stages, and the
                    descriptors and other free energies a stage reads have
                    edges of their own, without a label (e.g. the hydrogen
                    electrode computes G(OH_g) from G(H2O_g) and G(H2_g)).
                    A transition state without vibrational frequencies
                    gets the average of the thermal corrections of its
                    initial and final state adsorbates; those edges are
                    dotted, labelled ``avg. <mode>``, and carry only the
                    correction, so ``upstream`` does not follow them.
                    Empty sites of zero energy are left out unless
                    ``sites=True``.
interactions        ``G'(X)``, the free energy with adsorbate-adsorbate
                    interactions at the steady-state coverages (only for
                    models with interactions)
state energy        ``G_IS``, ``G_TS`` and ``G_FS`` of every step, read from
                    the compiled ``rate_constants`` function; ``x 2`` marks
                    a species that appears twice. A step without a
                    transition state has ``G_TS = max(G_IS, G_FS)``.
barrier             ``G_af = max(G_IS, G_TS, G_FS) - G_IS`` and
                    ``G_ar = max(G_IS, G_TS, G_FS) - G_FS``
rate constant       ``kf`` and ``kr``: prefactor times ``exp(-G/kBT)``.
                    Every rate constant depends on the temperature; to keep
                    drawings readable these edges are drawn only with
                    ``all_edges=True``, and the temperature node says
                    "used by every kf, kr" instead
rate                the net rate of each step, from the compiled
                    ``elementary_rates`` function
TOF                 each gas's TOF, the signed sum of the rates of the steps
                    it takes part in (as in ``explain_tof``)
==================  ========================================================

The steady-state coverages depend on every rate, and every rate depends on
the coverages. They are one node, ``coverages (steady state)``, and its
edges are dashed (``feedback``). When the graph is limited to one rate or
TOF, the search for its inputs stops at the coverages; otherwise it would
always reach the whole model.

From Python
-----------

.. code:: python

    from catmap.analyze import ModelExplainer
    explainer = ModelExplainer(model)

    graph = explainer.rate_graph([-1.5, 300.0])            # whole model
    graph = explainer.rate_graph([-1.5, 300.0], gas='H2_g')
    graph = explainer.rate_graph([-1.5, 300.0], step=1)    # 0-based
    print(graph)

``step`` and ``gas`` take one value or a list; together they give the
union. A graph of the whole model is readable up to about 60 nodes; for
larger models, draw one TOF or rate at a time.

Choose a point where the model is active: at a poisoned or inactive point
the rates are tiny and the graph says little. For one TOF, the solved
point where that gas is produced fastest is a good choice:

.. code:: python

    i = model.gas_names.index('H2_g')
    point = max(model.production_rate_map, key=lambda e: float(e[1][i]))[0]
    graph = explainer.rate_graph(point, gas='H2_g')

For the HER model this is -1.5 V, the end of its voltage range.
``print(graph)`` lists the nodes stage by stage, each with its inputs and
the operation on the edge:

.. code:: text

    Interactions
      G'(H_s) = -0.015 eV
          <- G(H_s) [interactions +0.775], coverages (steady state) [coverages]

    State energy
      G_IS[1] = -0.029 eV
          <- G'(H_s) [x 2]

``energy_shifts``, ``coverages``, ``rxn_parameters`` and ``resolve`` work
as for ``explain_rates``. A shift is part of the free-energy node, so
``rate_graph(point, gas='H2_g', energy_shifts={'H_s': 0.1})`` shows what
changes downstream of G(H_s).

Without a point, ``rate_graph()`` gives the structure only, without
values. The structure is read at the model's first solved point; the edges
of a correction stage are kept even where the stage changes nothing (e.g.
a potential-dependent correction at its reference potential).

``RateGraph`` has these methods:

``to_dot()``
    Graphviz DOT text, one rank per stage.

``to_mermaid()``
    A Mermaid flowchart, which GitHub renders in Markdown files and
    comments (in a ``mermaid`` code block).

``render(filename)``
    Saves the graph. The format follows the extension: ``.dot`` or ``.gv``
    for DOT text, ``.mmd`` for Mermaid, and ``.svg``, ``.png``, ``.pdf``
    or any other Graphviz format for a drawing, which needs the Graphviz
    ``dot`` program (`graphviz.org <https://graphviz.org/download/>`_).

``to_networkx()``
    A ``networkx.DiGraph`` (needs networkx) with the node and edge fields
    as attributes.

``upstream(node)``, ``focus(node)``, ``inputs(node)``, ``node(ref)``
    The ids of a node and everything it is computed from, the subgraph of
    those, the edges into a node, and a node by id (``'G:H_s'``) or label
    (``'G(H_s)'``).

``to_dot``, ``to_mermaid`` and ``render`` take ``values=False`` to leave
out the numbers and ``all_edges=True`` to draw the temperature edges of
the rate constants. Numbers are given to 3 significant figures (energies
to 1 meV). Every node has ``value``, ``unit``, ``equation`` (e.g.
``kB*T/h * exp(-G_af/(kB*T))``) and ``source`` (where it comes from).

From the command line
---------------------

.. code:: bash

    catmap explain alkaline_HER_gc.log --point=-1.5,300.0 --graph=h2.svg --gas=H2_g
    catmap explain alkaline_HER_gc.log --graph=model.mmd      # structure only

``--step=N`` (0-based, repeatable) and ``--gas=NAME`` limit the graph;
``--shift`` and ``--resolve`` apply to its values. For a graph of more
than 60 nodes without ``--gas`` or ``--step``, the command suggests them.
``--all-edges`` draws the temperature edges of the rate constants and
``--sites`` includes empty sites of zero energy, as ``all_edges=True`` and
``sites=True`` do. See :doc:`explain_command`.
