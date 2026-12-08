Inspecting the Compiled Model (Standalone Script)
=================================================

CatMAP does not evaluate rate constants and rates with general-purpose
code. When a model is run, the solver writes Python functions specific to
your mechanism (the rate expressions, steady-state equations and Jacobian)
from templates in ``catmap/data/templates.py`` and compiles them. Reading
these functions is the most direct way to see how the rates in your model
are calculated: which energies enter each barrier, which prefactor is used,
and which coverages and pressures multiply each rate constant.

Saving the compiled functions
-----------------------------

Set ``create_standalone`` in the setup file or the job script:

.. code:: python

    model = ReactionModel(setup_file='CO_oxidation.mkm')
    model.create_standalone = True
    model.standalone_script = 'CO_oxidation_kinetics.py'  # optional
    model.run()

After the run, the functions are written to ``standalone_script``, or to
``stand_alone.py`` if it is not set. Give each model its own
``standalone_script`` when several models run in the same directory,
otherwise each run overwrites the previous ``stand_alone.py``.

The file can also be written at any point after the model has been
compiled (after ``model.run()``, or after the first solver call):

.. code:: python

    model.make_standalone('CO_oxidation_kinetics.py')

An explicit file name passed to ``make_standalone`` takes precedence over
the ``standalone_script`` attribute. The method returns the name of the
file it wrote.

For a readable version of these equations, with species names and the
values at a descriptor point, see :doc:`explaining_rates`.

Reading the index legend
------------------------

The generated code refers to species by position, for example
``Gf[2]``, ``theta[0]`` or ``p[1]``. The file therefore starts with a
commented legend mapping every index to a name. For the CO oxidation model
of :doc:`Tutorial 2 <../tutorials/creating_a_microkinetic_model>`:

.. code:: text

    # Surface species: rxn_parameters[i], Gf[i] and dGs[i] in rate_constants (energies after adsorbate interactions)
    #   Gf[0]     CO_s
    #   Gf[1]     O_s
    #   Gf[2]     O-CO_s
    #   Gf[3]     O-O_s
    #
    # Coverages: theta[i] in elementary_rates and the steady-state/jacobian functions
    #   theta[0]  CO_s
    #   theta[1]  O_s
    #   theta[2]  s
    #   (theta beyond the adsorbates is the coverage of the empty site, used by the numbers solver)
    #   Inside rate_constants, theta[i] follows the surface species list (transition states set to 0).
    #
    # Gases: gas_energies[i] and p[i] (pressure, bar)
    #   p[0]      CO2_g
    #   p[1]      CO_g
    #   p[2]      O2_g
    #
    # Sites: site_energies[i] and s[i] (empty-site coverage)
    #   s[0]      g
    #   s[1]      s
    #
    # Elementary steps: index i of r, kf, kr, G_IS, G_TS, G_FS, G_af, G_ar and prefactor_list
    #   r[0]      s+CO_g <-> CO_s
    #               prefactor = kB*T/h
    #   r[1]      s+s+O2_g <-> O-O_s+s -> O_s+O_s
    #               prefactor = kB*T/h
    #   r[2]      CO_s+O_s <-> O-CO_s+s -> CO2_g+s+s
    #               prefactor = kB*T/h

For models with adsorbate-adsorbate interactions, the legend also states
where the flattened interaction matrix sits in ``rxn_parameters``.

The same name lists are available from Python as ``model.index_map()``,
a dict with the keys ``surface_species``, ``theta``, ``gas``, ``site``,
``rxn`` and ``prefactor``.

What the functions contain
--------------------------

``rate_constants``
    Computes the forward and reverse rate constants of every elementary
    step. It first calls ``interaction_function`` to obtain the
    coverage-dependent free energies ``Gf`` (equal to the input energies
    for the ideal model), then assembles the initial, transition and final
    state energies of each step. With the legend above, the lines

    .. code:: python

        G_IS[2] = Gf[0] + Gf[1]
        G_FS[2] = gas_energies[0] + site_energies[1] + site_energies[1]
        G_TS[2] = Gf[2] + site_energies[1]

    read as G(CO*) + G(O*), G(CO2) + 2 G(*) and G(O-CO*) + G(*). The barriers
    are ``G_af = max(G_IS, G_FS, G_TS) - G_IS`` and
    ``G_ar = max(G_IS, G_FS, G_TS) - G_FS``, and
    ``kf = prefactor * exp(-G_af/(kB*T))``. Because of the ``max``, a
    transition state that lies below its initial or final state does not
    raise an error: the step is treated as barrierless in the downhill
    direction. Steps without a transition state use
    ``G_TS = max(G_IS, G_FS)``.

``elementary_rates``
    The rate law of each step, for example

    .. code:: python

        r[2] = kf[2]*theta[0]*theta[1] - kr[2]*p[0]*theta[2]*theta[2]

    i.e. r = kf θ(CO*) θ(O*) − kr p(CO2) θ(*)².

``ideal_mean_field_steady_state``, ``interacting_mean_field_steady_state``
    The time derivative of each coverage (``dtheta_dt``) as a sum of the
    elementary rates weighted by stoichiometry. The solver searches for the
    coverages where these are zero.

``ideal_mean_field_jacobian``, ``interacting_mean_field_jacobian``
    The analytical derivatives of ``dtheta_dt`` with respect to the
    coverages, used by the Newton root finder.

``interaction_function``, ``constrain_coverage_function``
    The adsorbate interaction model selected by
    ``adsorbate_interaction_model``, and the function that keeps coverages
    within their bounds.

The free energies that enter these functions already include all
thermodynamic corrections (zero-point energy, enthalpy, entropy,
electrochemical and pressure terms). The standalone script shows how rates
follow from the free energies, not how the free energies were built; for
the latter, add ``free_energy``, ``electronic_energy``,
``zero_point_energy``, ``enthalpy`` and ``entropy`` to
``output_variables`` (see :doc:`output_variables`).

Evaluating the functions yourself
---------------------------------

The functions take numerical helpers (``mpf``, ``matrix``, ``mpexp``,
``mpsqrt``) as arguments, so the file has no imports and can be loaded
with ``exec``. To recompute the rate constants at a point of a finished
model:

.. code:: python

    namespace = {}
    exec(open('CO_oxidation_kinetics.py').read(), namespace)
    rate_constants = namespace['rate_constants']

    point, coverages = model.coverage_map[0]
    params = model.scaler.get_rxn_parameters(point)
    kf, kr, _, _ = rate_constants(
        params, coverages, model._gas_energies, model._site_energies,
        model.temperature, getattr(model, 'interaction_response_function', None),
        model._mpfloat, model._matrix, model._math.exp, model._math.sqrt,
        include_derivatives=False)

``model.scaler.get_rxn_parameters`` also sets ``model._gas_energies`` and
``model._site_energies`` for that point. The results agree with
``model.solver.get_rate_constants(params, coverages)``. Copying the
function out of the file and adding ``print`` statements is an easy way to
see the intermediate ``G_IS``, ``G_TS``, ``G_FS`` and ``G_af`` values for a
particular step.

The script reflects the model at the time it was written. The functions
are normally compiled once per run; with ``force_recompilation = True``
(set automatically for field-dependent electrochemical models) they are
rebuilt at each point, and the script holds the last version. With
``optimize_analytical_expressions = True``, the steady-state and Jacobian
functions contain the optimized expressions.
