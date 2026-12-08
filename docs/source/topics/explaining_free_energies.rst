Explaining Where the Free Energies Come From
============================================

The free energy CatMAP uses for each gas, adsorbate and transition state
is the electronic (formation) energy from the scaler plus a series of
thermodynamic corrections: thermal corrections for gases and adsorbates,
electrochemical shifts, hydrogen electrode references and so on, applied
one after another by ``ThermoCorrections``.
``ModelExplainer.explain_corrections`` lists what each of those stages
contributed at a descriptor point, so you can see exactly which
corrections were applied and how large they are.

.. code:: python

    from catmap.analyze import ModelExplainer

    explainer = ModelExplainer(model)       # after model.run()
    analysis = explainer.explain_corrections([1.0, 1.75])
    print(analysis)

The rate expressions that use these free energies are explained in
:doc:`explaining_rates`.

The whole model at a glance
---------------------------

``ModelExplainer.summarize()`` needs no descriptor point. It lists the
corrections in the order they are applied, with the model settings each
one reads, plus species without vibrational frequencies, how each
transition-state energy is obtained, and the prefactor of every step.
For the HER tutorial:

.. code:: python

    print(explainer.summarize())

.. code:: text

    Model summary: HER.mkm
      descriptors      H_s [-1.0, 1.0], OH_s [-2.0, 3.0]   (resolution [6, 6])
      energies         GeneralizedLinearScaler
      solver           SteadyStateSolver (numbers solver)
      temperature      300.0 K
      interactions     ideal

    Thermodynamic corrections, in the order applied:
      gas              ideal_gas                    ideal gas (ASE IdealGasThermo) at 1 bar: ZPE + thermal enthalpy - T*S
          temperature                300.0
      adsorbate        harmonic_adsorbate           harmonic oscillator (ASE HarmonicThermo): ZPE + thermal energy - T*S
          temperature                300.0
      electrochemical  hbond_electrochemical        Update simple_electrochemical with hbonding corrections as if they were on Pt(111)
          voltage                    -0.1
          extrapolated_potential     0
          voltage_diff_drop          0
          beta                       0.5
          temperature                300.0
          potential_reference_scale  SHE
      pressure         static_pressure              sets gas pressures from the input (no energy change)
          gas_pressures              H2O_g = 0.03, H2_g = 0.01, pe_g = 1.0

    Species without vibrational frequencies:
      H-H_s            thermal correction is the average of its initial and final states
      ...

    Transition-state energies:
      H-H_s            scaling: initial_state
      ...

    Rate constants: k = prefactor * exp(-G_a/(kB*T))
      kB*T/h                                   steps 0, 1, 2, 3, 4
      beta (electrochemical symmetry factor): default 0.5

The settings under each mode are the model attributes its code reads
(found from the source of the ``ThermoCorrections`` method, including the
methods it builds on, such as ``simple_electrochemical`` under
``hbond_electrochemical``). Attributes that are not set are left out.
Stages CatMAP adds by itself, such as the hydrogen electrode references,
are marked ``(automatic)``.

The report
----------

The report starts with the corrections the model applies, in the order
they are applied. For the CO oxidation model of
:doc:`Tutorial 2 <../tutorials/creating_a_microkinetic_model>`:

.. code:: text

    Free energies at O_s = 1.0, CO_s = 1.75   (T = 500.0 K)

    Corrections applied, in order:
      gas              shomate_gas                  Shomate equation: ZPE + dH(T) - T*S(T)
      adsorbate        frozen_adsorbate             no thermal correction
      pressure         static_pressure              sets gas pressures from the input (no energy change)
      (E: electronic/formation energy from the GeneralizedLinearScaler)

Each line is a correction category, the mode (the ``ThermoCorrections``
method set by ``gas_thermo_mode``, ``adsorbate_thermo_mode``,
``electrochemical_thermo_mode`` or ``pressure_mode``) and a short
description. Steps CatMAP performs on its own also appear here, for
example the computational hydrogen electrode references or the energies
of generated electrochemical transition states. Only stages that changed
some energy are listed, plus the pressure mode.

Then, for each species, the terms that make up its free energy:

.. code:: text

    CO_g (gas)
      E                                                2.740
      gas: shomate_gas                                -0.817
          ZPE                                         +0.135
          thermal enthalpy                            +0.151
          -T*S                                        -1.103
      G = E + corrections                              1.923

``G`` is the free energy the model uses; it is always ``E`` plus the
listed terms. Thermal corrections are split into the zero-point energy,
the thermal enthalpy (or thermal energy, for adsorbates) and -T*S when the
mode records those parts.

Electrochemical models show their potential-dependent terms in the same
way. From the HER tutorial:

.. code:: text

    Free energies at H_s = 0.0, OH_s = 0.5   (T = 300.0 K, U = -0.1, scale = SHE, beta = 0.5)

    pe-H_s (transition state)
      E                                                0.843
      adsorbate: harmonic_adsorbate                   +0.079
          ZPE                                         +0.080
          thermal enthalpy                            +0.003
          -T*S                                        -0.004
      electrochemical: hbond_electrochemical          +0.050
      G = E + corrections                              0.972
      ! no vibrational frequencies: the thermal correction is the average of its initial and final states

Some stages set a correction outright instead of adding to it. The
hydrogen electrode references, double-layer species and generated
electrochemical transition states work this way. Such a term is marked
``(replaces earlier terms)``, and the earlier terms of that species are
shown as ``(superseded)`` and not counted.

Flags
-----

Lines starting with ``!`` point out what is easy to miss:

- a transition state without vibrational frequencies, whose thermal
  correction is the average of its initial and final states;
- frequencies raised to the ``max_entropy_per_mode`` cutoff;
- a generated electrochemical transition state, with its step, barrier and
  beta;
- a part of the correction that was changed outside the stages
  ``ThermoCorrections`` records (shown as an ``other: unattributed`` term
  so the sum still matches ``G``). This should not happen with the built-in
  modes; it points to a custom mode or code that edits the corrections
  directly.

The report also notes that ideal-gas free energies are at the 1 bar
standard state (pressures enter the rate expressions instead) and that
adsorbate-adsorbate interactions are added later, in the rate expressions.

Plots
-----

``plot_corrections`` shows every correction term at a point as a bar,
colored by category: positive terms to the right of zero, negative terms
to the left, and a diamond at the total, G - E.

.. code:: python

    ax = explainer.plot_corrections([0.0, 0.5])
    ax.figure.savefig('corrections.png')

.. figure:: ../_static/explain_corrections_HER.png
   :width: 600px

   Corrections in the HER tutorial at H_s = 0.0, OH_s = 0.5, the middle
   of its descriptor range. The
   electrochemical term of OH_s (-0.5 eV) outweighs its thermal
   correction.

``energy_path`` and ``plot_energy_path`` follow a sequence of steps and
show the electronic energy E and the free energy G of each state and
transition state, relative to the start, so you can see how the
corrections change reaction energies and barriers along a mechanism.

.. code:: python

    print(explainer.energy_path([0.0, 0.5]))
    ax = explainer.plot_energy_path([0.0, 0.5])

.. figure:: ../_static/explain_path_HER.png
   :width: 600px

   E (dashed) and G (solid) along all steps of the HER tutorial at
   H_s = 0.0, OH_s = 0.5. The gap between the lines is the total
   correction at each level; by the end G is 0.76 eV below E. When a transition state lies below its
   initial or final state, the model raises it to the higher of the two,
   and the plot marks it with a cross (at H_s = 1.0, OH_s = 3.0, for
   example, H-H_s is raised this way).

The steps come from ``mechanism``: the name of an entry of
``rxn_mechanisms``, or a list in the same form (1-based, negative for a
step run in reverse, e.g. ``[1, 1, 2, 3, 3]``). By default it is the
model's first mechanism, or all steps in order. G is what the model uses,
including the transition-state cap ``max(G_IS, G_TS, G_FS)``; E has no
corrections. Gas pressures are not included. In the text report, step
numbers are 0-based as in the other reports and an ``r`` marks a reverse
step.

For models with adsorbate-adsorbate interactions, both plots include
them by default, at the steady-state coverages of the point:
``plot_corrections`` adds an ``interactions`` bar to each adsorbate and
transition state (and gives the coverage next to the name), and on the
energy path G is the free energy of the rate expressions, so every
barrier on the path is the G_af of ``explain_rates``. The path without
interactions is given as ``G0`` and drawn as a dotted line. Pass
``interactions=False`` to leave them out. Both functions also take the
what-if options of ``explain_rates`` (``energy_shifts``, ``coverages``,
``resolve``). :doc:`explain_example` shows this for a model with
grand-canonical potentials and interactions.

Working with the results
------------------------

``explain_corrections`` returns a ``CorrectionAnalysis``.
``analysis.species`` holds a ``SpeciesCorrections`` per species, with
``E``, ``G``, ``correction``, ``flags`` and ``terms``. Each term
(``CorrectionTerm``) has ``category``, ``mode``, ``value`` (eV),
``replaced``, ``superseded`` and ``parts``. ``analysis.get('CO_g')``
returns one species. ``summarize()`` returns a ``ModelSummary`` (with
``stages``, each a ``CorrectionStage`` with ``category``, ``mode``,
``parameters`` and ``automatic``), and ``energy_path`` an ``EnergyPath``
whose ``as_rows()`` gives one row per level.

For tables:

.. code:: python

    import pandas as pd
    # one row per species: E, the total of each correction category, G
    wide = pd.DataFrame(analysis.species_rows())
    # one row per species and term (and ZPE/enthalpy/-T*S part)
    long = pd.DataFrame(analysis.as_rows())

How it works
------------

While ``ThermoCorrections.get_thermodynamic_corrections`` runs, it records
which corrections each stage changed and by how much
(``model._correction_components``), and the ZPE, enthalpy and entropy the
thermal modes stored. Recording does not change any correction.
``explain_corrections`` reads this record, so it reports what the model
computed rather than recomputing it. The thermal modes store their
enthalpy with or without the ZPE depending on the mode, so the split
into parts is only shown when it adds up to the mode's total.

The electronic energies come from the scaler. With the
``GeneralizedLinearScaler`` they follow from the descriptors through the
scaling relations, and transition state energies from their scaling
relations; this breakdown does not yet show those relations.
