Fitting to Experimental Data
================================

:py:mod:`catmap.fitting` adjusts the energies of a model to measured rates,
currents and coverages. The energies of the model (normally from DFT) are the
starting point, and each may move by about its expected error. The fit
minimizes

.. code::

    sum(((model - measured)/error)**2) + sum((shift/expected error)**2)

The steady states come from ``Float64Solver`` and their derivatives from
automatic differentiation. The model itself may use any solver.

A first fit
-----------

This uses the model of :doc:`thermodynamic_descriptors`, CO oxidation on
Pt(111). The measurements are in a table, ``rates.csv``:

.. code::

    temperature, p:CO_g, p:O2_g, rate:CO2_g, error
    480,         0.05,   0.10,   12.1,       0.05
    520,         0.05,   0.10,   190,        0.05
    520,         0.20,   0.10,   38,         0.05

(The numbers are only an illustration.) The fit is then:

.. code-block:: python

    from catmap import ReactionModel
    from catmap.fitting import Fit

    model = ReactionModel(setup_file='CO_oxidation.mkm')
    fit = Fit(model, 'rates.csv', parameters=0.1, site_density_factor=2)
    result = fit.run()
    print(result.summary())

``parameters=0.1`` fits the energies of all adsorbates and transition states,
with an expected error of 0.1 eV each. The model does not have to be run
first, and the fit does not change it. To use the fitted energies:

.. code-block:: python

    result.apply(model)
    model.run()

The summary also ends with a line such as
``energy_shifts = {'CO_s': 0.027, 'O-O_s': -0.073}`` that does the same in a
setup file. As after any change of the energies, remove the old data file
(``data_file``) before running that setup file.

The data
--------

Each row is one steady state. Besides a csv file, the data can be a pandas
DataFrame, a dictionary of columns or a list of dictionaries. Lines that start
with ``#`` and columns whose name starts with ``#`` are ignored.

Conditions
  ``temperature`` (K), ``voltage`` (V), ``pH``, the pressure of a gas as
  ``p:CO_g``, or any descriptor of the model. A condition that is left out
  keeps the value of the model.

Measurements
  - ``rate:CO2_g``: molecules made per site and second, negative if the gas is
    consumed. A step that makes two of them counts twice. The output variable
    ``production_rate`` counts it once, so the two can differ.
  - ``current``: mA per cm\ :sup:`2`, negative for a reduction. Every electron
    of a step counts.
  - ``coverage:CO_s``: coverage of an adsorbate, or of the free sites with the
    name of the site (``coverage:s``).

  A row can have several of them, and empty cells are skipped.

Errors
  The standard deviation of the measurement in the column ``error``, or in
  ``error:rate:CO2_g`` and so on if there are several measurements. For rates
  and currents it is in decades: 0.05 is about 12 %. For coverages it is
  absolute.

Rates must be kinetic. Correct them for transport limits, ohmic losses and
conversion first.

What is fitted
--------------

``parameters`` can also be a dictionary with the expected error of each
quantity:

.. code-block:: python

    parameters = {'CO_s': 0.1, 'O-CO_s': 0.1, 'CO_s&CO_s': 0.2}

- The name of an adsorbate or transition state stands for its energy. A shift
  of an adsorbate changes the barriers of its steps, unless the transition
  state moves too.
- Two names joined by ``&`` stand for their interaction parameter;
  ``CO_s&CO_s`` is the self-interaction of CO. These need an
  ``adsorbate_interaction_model``.

Data at several temperatures often needs entropies too, above all if the model
uses ``frozen_adsorbate``, whose free energies do not change with temperature:

.. code-block:: python

    fit = Fit(model, 'rates.csv', parameters=0.1, entropies=0.001,
              site_density_factor=2)

``entropies=0.001`` fits the entropy of every transition state, with an
expected error of 0.001 eV/K (a factor of about 10\ :sup:`5` in the prefactor).
A dictionary such as ``{'O-CO_s': 0.001, 'CO_s': 0.0005}`` chooses the
species. An entropy is called ``S(O-CO_s)`` in the results and is relative to
the one the model already has. It changes a free energy by
``-(T - reference temperature)*S``, so it does nothing at the reference
temperature, where the free energies of the model already include their
entropy. The fitted energies are free energies at that temperature, and an
entropy only says how they change away from it. The reference temperature is
the ``temperature`` of the model, or the mean of the data if temperature is a
descriptor. ``Fit(..., reference_temperature=300)`` sets another one.

In a setup file, ``entropy_shifts`` (eV/K) holds the entropies and
``entropy_shift_temperature`` the reference temperature.

Gas energies are not fitted, so the overall reaction keeps its
thermodynamics. Transition states that catmap generates from a barrier and a
transfer coefficient (such as ``^0.5eV_a``) follow their initial and final
state.

``site_density_factor`` says how well the number of active sites is known: 2
means within a factor of about 2, and 1 means exactly. It has no default,
because a wrong number of sites looks just like wrong barriers. Currents also
need ``site_density``, the active sites per cm\ :sup:`2`.

In a model whose descriptors are binding energies, name the surface that was
measured, for example ``surface='Pt'``. The energies then come from the
scaling relations, and the shifts are added to them. A shift of an adsorbate
does not move transition states that scale with it. ``result.apply`` shifts
the energies of all surfaces.

Reading the result
------------------

The summary starts with every parameter before and after the fit (this is only
an illustration):

.. code::

    Parameter             start            fitted   change  change/error
    H_a          -0.076 ±  0.100   -0.111 ±  0.062   -0.035          -0.4

The error of the start is the expected error that you gave, and the error of
the fitted value is what remains after the data. If the two errors are about
the same, the data says little about that parameter. ``result.start`` and
``result.prior``, and ``result.values`` and ``result.uncertainties``, have
these numbers.

``result.shifts`` and ``result.uncertainties`` are dictionaries, and
``result.correlations`` and ``result.covariance`` are matrices in the order of
``result.names``. ``result.table`` compares every measurement with the fitted
model. The uncertainties assume that the model responds linearly within them.

``result.warnings``, also printed in the summary, points out:

- quantities, or joint changes of several, that the data does not determine.
  Their fitted values are mostly the ones you started from.
- pairs that can not be separated, often a barrier and the site density
- shifts of more than twice the expected error, and deviations that change
  systematically with a condition. The mechanism or the active site may be
  wrong then, even if the fit looks good.
- starting points that led to a worse fit

By default the fit starts from the energies of the model and from seven random
points around them, and keeps the best result. ``fit.run(starts=20)`` tries
more. If a few measurements may be far off, use ``Fit(..., robust=True)``.

To see what the model gives without fitting, use ``fit.predict()``. It returns
the values, and a list with the reason for each one that could not be
calculated.

Limits
------

- A self-interaction of exactly 0 can not be fitted with the default
  ``cross_interaction_mode`` (``geometric_mean``), because the derivative is
  infinite there.
- Once a step is barrierless, its rate no longer depends on the transition
  state, so the data can not pull that energy back.
- A model rate with the opposite sign to the measured one can not be compared
  with it. If this happens at every starting point, the fit stops and lists
  the rows.
- ``ConcentrationScaler`` and ``pressure_mode = 'approach_to_equilibrium'`` are
  not supported.
