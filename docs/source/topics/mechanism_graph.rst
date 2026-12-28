Graph of the Reaction Network
=============================

``ModelExplainer.mechanism_graph`` draws the reaction network of a model:
the gases and adsorbates are nodes, every elementary step is a node of its
own, and the edges go from the reactants of a step to the step and from the
step to its products (``x 2`` for two of a species). Where
:doc:`rate_graph` shows how one rate is calculated, this graph shows how
the steps connect and, at a descriptor point, which way the material flows.

.. figure:: ../_static/mechanism_graph_CO.png
   :width: 100%

   CO oxidation on steps (``_s``) and terraces (``_t``) from
   ``tutorials/3-refining_microkinetic_model``, at the point where it makes
   CO2 fastest. The terraces make 24.5 of the 24.6 CO2 per second; CO and
   O move from the steps to the terraces through steps 7 and 8.

At a point the graph carries the steady state:

* adsorbates: their coverage ``theta``;
* gases: their pressure, and how fast the whole model produces or consumes
  them;
* steps: the net rate ``r`` and the forward and reverse barriers ``G_af``
  and ``G_ar`` (as in :doc:`explaining_rates`), the transition state
  (``via``), and ``near equilibrium`` when the reverse rate is at least
  99% of the forward rate.

Arrows follow the net direction of each step, so a step that runs from its
products to its reactants at this point is drawn that way round. The line
width follows the net rate on a log scale, over 8 decades below the
fastest step of the model. Steps more than 8 decades slower are
``negligible``, and are drawn grey and dashed. Gases that only go in or
only come out are drawn at the top and bottom.

Free sites are left out unless ``sites=True``. A species on both sides of
a step (a spectator) has no edge to it.

From Python
-----------

.. code:: python

    from catmap.analyze import ModelExplainer
    explainer = ModelExplainer(model)

    graph = explainer.mechanism_graph([2.0, 1.75])    # at a point
    graph = explainer.mechanism_graph()               # structure only
    print(graph)
    graph.render('network.svg')

Without a point the graph is the structure only. It needs only the
reactions, so the model does not have to be solved.

As for the rate graph, choose a point where the model is active, for
example where a product is made fastest:

.. code:: python

    i = model.gas_names.index('CO2_g')
    point = max(model.production_rate_map, key=lambda e: float(e[1][i]))[0]

One mechanism
~~~~~~~~~~~~~

``mechanism`` limits the graph to the steps of one entry of
``rxn_mechanisms``, or to a list of steps in the same form (1-based, a
negative number for a step run in reverse), as for
``ModelExplainer.energy_path``. A step used more than once is marked
``(x 2)``. Line widths and negligible steps are still measured against the
fastest step of the whole model, and the gas production is that of the
whole model. ``print(explainer.mechanism_graph([2.0, 1.75],
mechanism='terraces'))`` gives:

.. code-block:: text

    Mechanism 'terraces' at O_s = 2.0, CO_s = 1.75: 4 steps, 6 species
      * arrows follow the net rate of each step; line width follows |r| over 8 decades below the fastest step
      * gas production is that of the whole model
      * steps of mechanism 'terraces' (1-based in rxn_mechanisms): 4 x 2, 5, 6, 7 x 2
      * free sites (t) are not shown

    Steps
      3: *_t + CO_g -> CO_t  (x 2)
          r = 24.5 1/s, G_af = 0.253 eV, G_ar = 0.000 eV, near equilibrium
      4: *_t + O2_g -> O2_t
          r = 12.3 1/s, G_af = 0.338 eV, G_ar = 0.000 eV, near equilibrium
      5: *_t + O2_t <-> O-O_t + *_t -> O_t + O_t
          r = 12.3 1/s, G_af = 0.793 eV, G_ar = 1.578 eV
      6: CO_t + O_t <-> O-CO_t + *_t -> CO2_g + *_t + *_t  (x 2)
          r = 24.5 1/s, G_af = 0.458 eV, G_ar = 2.930 eV

Step numbers in the graph are 0-based, as in ``explain_rates`` and the
rate graph; the numbers in ``rxn_mechanisms`` are 1-based.

Species in most steps
~~~~~~~~~~~~~~~~~~~~~

In electrochemical models the proton-electron pair (or the electron and
water) takes part in most steps, and its edges cross the whole drawing.
``hide`` leaves such species out; each step then lists the ones it
consumes or releases.

.. figure:: ../_static/mechanism_graph_ORR.png
   :width: 100%

   ``mechanism_graph([0.6, 300.0], hide='pe_g')`` for the ORR model of
   ``tutorials/electrochemistry/ORR_thermo``. O2 is consumed at 18.6 1/s
   and H2O produced at 37.1 1/s. Nearly all of it goes through OOH_a and
   the O-OH bond breaking of step 3 (18.5 1/s); O-O breaking on the ``b``
   sites carries much less (0.0704 1/s through step 9, 0.00217 1/s through
   step 6), and H2O2 leaves at only 8.54e-07 1/s.

``energy_shifts``, ``coverages``, ``rxn_parameters`` and ``resolve`` work
as for ``explain_rates``.

``MechanismGraph`` has ``to_dot()``, ``to_mermaid()``, ``to_networkx()``
and ``render(filename)`` as for the rate graph (``render`` picks the format
from the extension; ``.svg``, ``.png`` and ``.pdf`` need the Graphviz
``dot`` program), and ``steps``, ``species`` and ``node(ref)``, where
``ref`` is a step number, a species name or a node id. Every step node has
``reaction``, ``value`` (the net rate), ``data`` (``G_af``, ``G_ar``,
``rate_forward``, ``rate_reverse``) and ``mechanisms`` (the entries of
``rxn_mechanisms`` that use it).

Plotting with matplotlib
------------------------

``plot_mechanism_graph`` draws the same network as a matplotlib figure, in
catmap's plot style and without Graphviz, for papers and talks:

.. code:: python

    ax = explainer.plot_mechanism_graph([2.0, 1.75], annotate='rate')
    ax.figure.savefig('network.pdf')

.. figure:: ../_static/mechanism_plot_CO.png
   :width: 85%

   ``plot_mechanism_graph([2.0, 1.75], annotate='rate')`` for the CO
   oxidation model of the first figure.

* Gases are boxes, with the consumed gases at the top and the products at
  the bottom.
* Adsorbates are filled by their coverage (log scale, blue), and steps are
  numbered circles.
* Each step and its arrows are colored by its net rate (log scale, light
  to dark red) and widened by it as in the Graphviz drawing. Arrows follow
  the net direction, and negligible steps are grey and dashed.
* Two colorbars under the drawing give the rate and coverage scales.
  Without a point, the plot shows the structure only, in grey.

The options are those of ``mechanism_graph`` (``mechanism``, ``sites``,
``hide`` and the what-if options) and:

``ax``
    Axes to draw on (default: a new figure sized to the network).

``direction``
    ``'TB'`` (top to bottom, default) or ``'LR'`` (left to right).

``annotate``
    ``'rate'``, ``'barrier'`` (``G_af / G_ar``) or ``'both'``, written next
    to each step. Hidden species are always listed there (``+ H+ + e-``
    for one a step consumes).

``layout_from``
    Where to take the positions from, to compare points (see below).

The layout follows the net directions of the steps, so the nodes move when
a step reverses between two points. ``layout_from`` fixes the positions, and
only the colors, widths and arrow directions change from plot to plot:

.. code:: python

    for point in ([2.0, 1.75], [1.0, 1.75]):
        ax = explainer.plot_mechanism_graph(point, layout_from='structure')

``'structure'`` uses the steps as they are written in the model. The
descriptors of another point use the layout of that point, and a
``MechanismGraph`` can be passed as well: with the graph of the whole
network, each mechanism is drawn in its place in the network. The colorbars
still cover the values of each plot, so compare colors using their ticks.

``MechanismGraph.plot(ax=None, **options)`` draws a graph you already
have; it also takes ``rate_cmap``, ``coverage_cmap``, ``colorbars``,
``title`` and ``fontsize``.

The layout is computed by catmap itself, in layers from the consumed gases
to the products. Long edges are routed through the layers between their
ends, and the order within each layer is chosen to reduce crossings. For
networks with species that take part in most steps (``pe_g``,
``ele_g``), ``hide`` makes the plot much easier to read.

From the command line
---------------------

.. code:: bash

    catmap explain CO_oxidation.log --point=2.0,1.75 --mechanism-graph=network.svg
    catmap explain CO_oxidation.log --mechanism-graph=network.mmd --mechanism=terraces
    catmap explain ORR.log --point=0.6,300 --mechanism-graph=orr.svg --hide=pe_g
    catmap explain ORR.log --point=0.6,300 --plot-network=orr.pdf --hide=pe_g

``--plot-network=FILE`` saves the matplotlib plot (any format matplotlib
writes: .png, .pdf, .svg, ...). ``--mechanism`` takes a name or 1-based
steps (``1,1,2,3,3``),
``--hide=NAME`` is repeatable, and ``--sites`` includes the free sites.
``--shift`` and ``--resolve`` apply to the values. See
:doc:`explain_command`.

The older ``catmap graphviz <mkm-file>`` command (and
``MechanismAnalysis.create_graph``) draws the species only, with an edge
between every species of one state and every species of the next.
