Example: Grand-Canonical Potentials and Interactions
====================================================

This example follows ``catmap explain`` through a model where the free
energies depend on the potential through grand-canonical DFT parameters
and adsorbate-adsorbate interactions change them again at the solved
coverages. It shows how to read each part of the output; the commands and
options are described in :doc:`explain_command`, and the reports in
:doc:`explaining_free_energies` and :doc:`explaining_rates`.

The model
---------

Alkaline hydrogen evolution on one site type, with a Volmer step that
consumes water and an electron, and a Tafel step:

.. code:: text

    H2O_g + ele_g + *_s -> H2O-ele_s -> H_s + OH_g     (step 0, Volmer)
    H_s + H_s -> H2_g + 2*_s                           (step 1, Tafel)

The setup file and input file are in ``tutorials/explaining_models``. The
energies and parameters are made up for illustration. The parts that
matter here:

.. literalinclude:: ../../../tutorials/explaining_models/alkaline_HER_gc.mkm
   :language: python
   :start-at: # grand-canonical DFT
   :end-at: 'cutoff': 0.25

``grand_canonical`` adds ``p(U_SHE - U0) - p(0)`` to every species with
``gc_params``, where ``p = numpy.poly1d(gc_params)`` and
``U0 = gc_reference_potential``. For H_s that is a parabola with
capacitance C = 0.6 and dipole term dq = -0.15; for the transition state a
straight line with slope 0.4, which takes the place of the transfer
coefficient ``beta``. With ``first_order`` interactions and the
``smooth_piecewise_linear`` response, H atoms repel each other with a
strength of 2.0 eV per unit coverage above a coverage of 0.25.

The descriptors are the potential (-1.5 to -0.5 V vs SHE) and the
temperature (300.0 K), at pH 13.0. The examples below are at the middle of
the potential range, -1.0 V, below the equilibrium potential of about
-0.77 V vs SHE at pH 13, so the model evolves hydrogen.

.. code:: bash

    cd tutorials/explaining_models
    catmap explain alkaline_HER_gc.mkm --summary      # runs the model once
    catmap explain alkaline_HER_gc.log --point=-1.0,300.0

The first command solves the model and writes ``alkaline_HER_gc.log``;
the others read that log and do not solve the model again.

What the model does
-------------------

``--summary`` describes the model as a whole:

.. code:: text

    Model summary: alkaline_HER_gc.mkm
      descriptors      voltage [-1.5, -0.5], temperature [300.0, 300.0]   (resolution [11, 1])
      energies         ThermodynamicScaler
      solver           SteadyStateSolver (numbers solver)
      temperature      descriptor
      interactions     first_order (interaction_strength = 1.0)

    Thermodynamic corrections, in the order applied:
      gas              frozen_gas                   no thermal correction
      adsorbate        frozen_adsorbate             no thermal correction
      electrochemical  grand_canonical              grand-canonical DFT: p(U_SHE - U_ref) - p(0) from gc_params
          voltage                    descriptor (varies over the map)
          extrapolated_potential     0.0
          voltage_diff_drop          0.0
          beta                       0.5
          temperature                descriptor (varies over the map)
          potential_reference_scale  SHE
          pH                         13.0
      pressure         static_pressure              sets gas pressures from the input (no energy change)
          gas_pressures              H2O_g = 1.0, H2_g = 1.0, OH_g = 1.0, ele_g = 1.0
      electrochemical  hydrogen_electrode           computational hydrogen electrode: ...  (automatic)

The settings listed under ``grand_canonical`` include those of
``simple_electrochemical``, which it builds on. ``voltage`` and
``temperature`` are descriptors, so they have no single value. The
hydrogen electrode references are applied by CatMAP itself and are marked
``(automatic)``.

The grand-canonical terms
-------------------------

``--corrections`` breaks every free energy down at the point. The
potential-dependent species:

.. code:: text

    Free energies at voltage = -1.0, temperature = 300.0   (T = 300.0 K, U = -1.0, pH = 13.0, scale = SHE, beta = 0.5)

    ele_g (gas)
      E                                                0.000
      gas: frozen_gas                                 +0.000
      electrochemical: grand_canonical                +1.000
      G = E + corrections                              1.000

    H_s (adsorbate)
      E                                               -0.340
      adsorbate: frozen_adsorbate                     +0.000
      electrochemical: grand_canonical                -0.150
      G = E + corrections                             -0.490

    H2O-ele_s (transition state)
      E                                                0.300
      adsorbate: frozen_adsorbate                     +0.000
      electrochemical: grand_canonical                +0.800
      G = E + corrections                              1.100

With U - U0 = -1.0 - (-0.5) = -0.5 V:

- the electron is shifted by -eU = +1.000 eV;
- H_s gets -0.3*(-0.5)**2 + 0.15*(-0.5) = -0.150 eV from its parabola;
- the transition state gets the shift of the electron it contains,
  +1.000 eV, plus 0.4*(-0.5) = -0.200 eV from its gc_params. The report
  shows the two together as one ``grand_canonical`` term of +0.800 eV.

OH_g (not shown) is set by the hydrogen electrode reference at pH 13.0,
0.774 eV, which replaces its earlier terms.

The interactions
----------------

The free energies above do not include interactions: they depend on the
coverages, which are only known once the steady state is solved.
``--rates`` shows the free energies that enter the rate expressions at the
solved coverages:

.. code:: text

    Rates at voltage = -1.0, temperature = 300.0   (T = 300.0 K, kB*T = 0.0259 eV)
    Steady state: max |dtheta/dt| = 1.028e-63 1/s, largest forward/reverse rate 1.533e+12 1/s

    Free energies entering the rate expressions (eV):
      H_s              adsorbate             0.000  (+0.490 from interactions)   theta = 0.4952
      H2O-ele_s        transition state      1.345  (+0.245 from interactions)
      OH_g             gas                   0.774   p = 1.0 bar
      ele_g            gas                   1.000   p = 1.0 bar
      s                site                  0.000   theta = 0.5048

At a coverage of 0.4952, H atoms feel 2.0*(0.4952 - 0.25) = +0.490 eV of
repulsion, which brings G(H_s) from -0.490 to 0.000 eV. The transition
state has no interaction parameters of its own. With the default
``transition_state_cross_interaction_mode = 'intermediate_state'`` it
takes the average of its initial state (an empty site, no interaction)
and final state (H_s), so it feels half as much, +0.245 eV.

Each step then uses these free energies:

.. code:: text

    Step 0: H2O_g + ele_g + s <-> H2O-ele_s -> H_s + OH_g
      G_IS = G(H2O_g) + G(ele_g) + G(s) =    1.000 eV
      G_TS = G(H2O-ele_s)               =    1.345 eV
      G_FS = G(H_s) + G(OH_g)           =    0.774 eV
      dG = -0.226 eV   G_af = 0.345 eV   G_ar = 0.571 eV
      prefactor = kB*T/h = 6.251e+12 1/s
      kf = 9.91e+06 1/s   kr = 1604.0 1/s
      r  = kf*p(H2O_g)*p(ele_g)*theta(*_s) - kr*p(OH_g)*theta(H_s)
         = 5.002e+06 - 794.1 = 5.001e+06 1/s
      r_reverse/r_forward = 0.0001588

    Step 1: H_s + H_s <-> H2_g + s + s
      G_IS = G(H_s) + G(H_s)          =    0.001 eV
      G_TS = max(G_IS, G_FS)          =    0.001 eV
      G_FS = G(H2_g) + G(s) + G(s)    =    0.000 eV
      dG = -0.001 eV   G_af = 0.000 eV   G_ar = 0.001 eV
      kf = 6.251e+12 1/s   kr = 6.018e+12 1/s
         = 1.533e+12 - 1.533e+12 = 2.501e+06 1/s
      r_reverse/r_forward = 1.0
      ! no transition state: G_TS = max(G_IS, G_FS), so the step has no barrier beyond dG

The Volmer step runs in one direction only (r_reverse/r_forward =
0.0001588) over a barrier of 0.345 eV, of which interactions contribute
0.245 eV. The Tafel step is at equilibrium: its forward and reverse rates,
1.533e+12 1/s, cancel to the net 2.501e+06 1/s. The interactions hold H_s
at the coverage where 2 H_s and H2_g have the same free energy.

Turnover frequency
------------------

.. code:: text

    H2_g: TOF(H2_g) = + r[1] = 2.501e+06 1/s
      step 1   H_s + H_s <-> H2_g + s + s                       + r =    2.501e+06   (100%)

The Tafel step produces the H2, at half the rate of the Volmer step, which
supplies two H atoms per molecule.

What if H bound more weakly?
----------------------------

.. code:: bash

    catmap explain alkaline_HER_gc.log --point=-1.0,300.0 --tof --gas=H2_g \
        --shift=H_s=0.1 --resolve

.. code:: text

    What-if:
      * H_s shifted by +0.100 eV
      * coverages re-solved for the modified energies

    H2_g: TOF(H2_g) = + r[1] = 1.72e+07 1/s

Weakening H binding by 0.1 eV makes the TOF 6.9 times larger. Running the
same options with ``--rates`` shows why: the coverage of H drops from
0.4952 to 0.4477, so its repulsion falls by 0.095 eV and G(H_s) only rises
from 0.000 to 0.005 eV. The transition state feels half of the smaller
repulsion, so the Volmer barrier falls from 0.345 to 0.298 eV, and more
sites are free. Without ``--resolve`` the coverages would stay at their
old values and the result would not be a steady state.

Along the mechanism
-------------------

``--path`` follows two Volmer steps and one Tafel step (the steps are
1-based here, as in ``rxn_mechanisms``), and ``--plot`` draws the
corrections and this path:

.. code:: bash

    catmap explain alkaline_HER_gc.log --point=-1.0,300.0 --path \
        --mechanism=1,1,2 --plot=explain.png

.. code:: text

      step  state                                      E        G0         G    G - G0
            H2O_g + ele_g + s                      0.000     0.000     0.000    +0.000
      0     [TS] H2O-ele_s                         0.300     0.100     0.345    +0.245
      0     H_s + OH_g                            -0.340    -0.716    -0.226    +0.490
      0     [TS] H2O-ele_s                        -0.040    -0.616     0.120    +0.736
      0     H_s + OH_g                            -0.680    -1.432    -0.451    +0.981
      1     H2_g + s + s                           0.000    -0.452    -0.452    +0.000
      * E: electronic (formation) energies; G: free energies in the rate expressions, with adsorbate interactions at the steady-state coverages (theta(H_s) = 0.4952); G0: the same without interactions. Gases at 1 bar.

.. figure:: ../_static/explain_gc_interactions.png
   :width: 100%

   Left: the correction to each free energy at -1.0 V: the electrochemical
   stages, and for H_s and the transition state the interactions at the
   solved coverage (theta = 0.50). Right: free energy with interactions
   (G, solid), without them (G0, dotted) and electronic energy (E,
   dashed) along the mechanism.

For a model with interactions, G on the path includes them at the
steady-state coverage, as the rate expressions do, so every barrier on
the path is the G_af of the rates report: the Volmer barrier is
0.345 eV. G0 is the same path without interactions, and G - G0 is what
the interactions add: +0.490 eV for each H atom on the surface and half
as much for the transition state. In the mean-field model both H atoms
feel the repulsion of the same coverage, so after the second Volmer step
the interactions add 2 x 0.490 = 0.981 eV. The Tafel step releases them
again: H2 ends at -0.452 eV with or without interactions, because no
adsorbate is left.

Without interactions (G0), every Volmer step is 0.376 eV more downhill
than in E, and the H2 formed ends 0.452 eV below its electronic energy:
the two electrons consumed at -1.0 V contribute -2 x 1.000 eV and the two
hydroxide ions formed at pH 13.0 contribute +2 x 0.774 eV.

``--no-interactions`` leaves the interactions out of the path and the
plot. ``--shift`` and ``--resolve`` work here as for the rates: with
``--shift=H_s=0.1 --resolve`` the path shows the lower Volmer barrier of
0.298 eV at the new coverage.

As a graph
----------

``--graph`` draws the equations behind one TOF. A graph says most where
the model is active, so this one is at -1.5 V, the point of the map with
the largest H2 production (1.66e+07 1/s, 6.7 times the TOF at -1.0 V):

.. code:: bash

    catmap explain alkaline_HER_gc.log --point=-1.5,300.0 --graph=h2.svg --gas=H2_g

The figure on :doc:`rate_graph` is this graph. The TOF of H2 comes only
from the Tafel step, whose free energies come from G(H_s): the
grand-canonical correction lowers it by 0.450 eV (-0.150 eV at -1.0 V),
and the interactions at the higher coverage (theta = 0.638) add
+0.775 eV. Two H atoms are then 0.029 eV below H2, so
the Tafel step is slightly uphill (G_af = 0.029 eV), where at -1.0 V it
was thermoneutral. Within the Tafel step the voltage enters only through
G(H_s); it also acts through the coverages, which the Volmer step sets
(the dashed edges).
