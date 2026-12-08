Explaining How Rates Are Calculated
===================================

``catmap.analyze.ModelExplainer`` shows how a finished model turns free
energies into rates. It gives:

- the rate equations of every elementary step, written with species names,
  and
- every intermediate value of the calculation at a descriptor point: the
  initial, transition and final state free energies, the barriers, the
  prefactor, the rate constants, and the forward, reverse and net rates.

The equations are read from the functions CatMAP compiles for your
mechanism (see :doc:`standalone_script`), and the numbers are computed by
those same functions. They are what the solver used, not a separate
re-implementation, and ``ModelExplainer`` warns if its rate constants ever
differ from the solver's.

Rate equations
--------------

.. code:: python

    from catmap import ReactionModel
    from catmap.analyze import ModelExplainer

    model = ReactionModel(setup_file='CO_oxidation.mkm')
    model.run()

    explainer = ModelExplainer(model)
    for equations in explainer.rate_equations():
        print(equations)

For the CO oxidation model of
:doc:`Tutorial 2 <../tutorials/creating_a_microkinetic_model>`, the
CO oxidation step reads:

.. code:: text

    Step 2: CO_s + O_s <-> O-CO_s + s -> CO2_g + s + s
      G_IS = G(CO_s) + G(O_s)
      G_TS = G(O-CO_s) + G(s)
      G_FS = G(CO2_g) + G(s) + G(s)
      G_af = max(G_IS, G_TS, G_FS) - G_IS
      G_ar = max(G_IS, G_TS, G_FS) - G_FS
      kf = kB*T/h * exp(-G_af/(kB*T))
      kr = kB*T/h * exp(-G_ar/(kB*T))
      r  = kf*theta(CO_s)*theta(O_s) - kr*p(CO2_g)*theta(*_s)*theta(*_s)

``G(X)`` is the free energy of species or site X, after adsorbate
interactions when the model has them. ``theta(X)`` is the coverage of X,
with ``theta(*_s)`` the coverage of empty ``s`` sites. ``p(X)`` is the
pressure of gas X in bar. Steps without a transition state have
``G_TS = max(G_IS, G_FS)``.

Each item is a ``StepEquations`` object with the attributes ``reaction``,
``G_IS``, ``G_TS``, ``G_FS``, ``rate``, ``prefactor`` and ``has_TS``.

The rate calculation at a point
-------------------------------

.. code:: python

    analysis = explainer.explain_rates([1.0, 1.75])
    print(analysis)

The report starts with the free energies that enter the rate expressions,
with the coverage of each adsorbate and site and the pressure of each gas:

.. code:: text

    Rates at O_s = 1, CO_s = 1.75   (T = 500 K, kB*T = 0.0431 eV)

    Free energies entering the rate expressions (eV):
      CO_s             adsorbate             1.750   theta = 1.492e-05
      O_s              adsorbate             1.000   theta = 1
      O-CO_s           transition state      3.686
      O-O_s            transition state      4.622
      CO2_g            gas                   1.745   p = 0 bar
      CO_g             gas                   1.923   p = 1 bar
      O2_g             gas                   4.528   p = 0.3333 bar
      s                site                  0.000   theta = 2.684e-07

and then evaluates each step:

.. code:: text

    Step 0: s + CO_g <-> CO_s
      G_IS = G(s) + G(CO_g)           =    1.923 eV
      G_TS = max(G_IS, G_FS)          =    1.923 eV
      G_FS = G(CO_s)                  =    1.750 eV
      dG = -0.173 eV   G_af = 0.000 eV   G_ar = 0.173 eV
      prefactor = kB*T/h = 1.042e+13 1/s
      kf = 1.042e+13 1/s   kr = 1.874e+11 1/s
      r  = kf*p(CO_g)*theta(*_s) - kr*theta(CO_s)
         = 2.797e+6 - 2.797e+6 = 0.05701 1/s
      r_reverse/r_forward = 1.0
      ! no transition state: G_TS = max(G_IS, G_FS), so the step has no barrier beyond dG

``r_reverse/r_forward`` close to 1 means the step is quasi-equilibrated;
close to 0 means it is irreversible.

Lines starting with ``!`` flag behavior that is easy to miss:

- a step without a transition state, whose only barrier is its reaction
  free energy;
- a transition state that lies below its initial or final state. CatMAP
  does not raise an error in this case: the barrier is taken from
  ``max(G_IS, G_FS)``, which makes the step barrierless in one direction.
  This often points to a problem with the transition state energy or its
  scaling relation.

Models with adsorbate interactions also show, for each surface species,
how much the interactions shift its free energy at the steady-state
coverages.

The point is solved if it is not already in the model's maps, in the same
way as ``model.mapper.get_point_output``.

Working with the results
------------------------

``explain_rates`` returns a ``RateAnalysis``. ``analysis.steps`` holds one
``StepRate`` per elementary step with the attributes ``G_IS``, ``G_TS``,
``G_FS``, ``dG``, ``G_af``, ``G_ar`` (eV), ``prefactor``, ``kf``, ``kr``,
``rate_forward``, ``rate_reverse``, ``rate`` (1/s per site),
``reversibility`` and ``flags``. ``analysis.species`` lists the free
energies, coverages and pressures shown in the first table.

For tables:

.. code:: python

    import pandas as pd
    steps = pd.DataFrame(analysis.as_rows())
    species = pd.DataFrame(analysis.species_rows())

What-if calculations
--------------------

``explain_rates`` accepts ``coverages`` and ``rxn_parameters`` to evaluate
the rate expressions for values you supply instead of the model's:

.. code:: python

    point, coverages = model.coverage_map[0]
    params = list(model.scaler.get_rxn_parameters(point))
    names = model.index_map()['surface_species']
    params[names.index('O-CO_s')] -= 0.2      # lower the CO oxidation TS
    analysis = explainer.explain_rates(point, coverages=coverages,
                                       rxn_parameters=params)

``rxn_parameters`` are the free energies of the surface species in the
order of ``model.index_map()['surface_species']`` (followed by the
flattened interaction matrix for interacting models). ``coverages`` follow
``model.index_map()['theta']``. Coverages are **not** re-solved for
modified energies: this shows the rates at fixed coverages, not a new
steady state.

Limitations
-----------

``ModelExplainer`` supports the mean-field steady-state solver
(``SteadyStateSolver``, with or without the numbers solver). It explains
how rates follow from free energies; it does not yet break the free
energies down into the electronic energy and the individual thermodynamic
corrections.
