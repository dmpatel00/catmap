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

Without further options it prints four sections, separated by lines of
``=``:

1. the rate equations of every step (``--equations``),
2. the free energy of every species, correction by correction
   (``--corrections``),
3. every step of the rate calculation (``--rates``),
4. the turnover frequency of each gas, step by step (``--tof``).

Select sections with these options, e.g.

.. code:: bash

    catmap explain CO_oxidation.log --point=1.0,1.75 --tof --gas=CO2_g
    catmap explain CO_oxidation.log --equations

``--point`` is required except for ``--equations`` on its own. Use
``--point=-1,1.75`` (with ``=``) for negative values.

Options
-------

``--point=X,Y``
    The descriptor point, one value per descriptor.

``--equations``, ``--corrections``, ``--rates``, ``--tof``
    The sections to print (default: all).

``--gas=NAME``
    With ``--tof``, only this gas. Repeat for several gases.

``--shift=SPECIES=EV``
    Shift the free energy of an adsorbate or transition state, e.g.
    ``--shift=O-CO_s=-0.2``. Repeat for several species. Applies to
    ``--rates`` and ``--tof``.

``--resolve``
    With ``--shift``, solve the steady-state coverages for the shifted
    energies instead of keeping the unshifted ones. See the what-if section
    of :doc:`explaining_rates` for the difference.

``--verbose``
    Show the solver output, which is hidden by default.

The command runs the same code as ``catmap.analyze.ModelExplainer``; use
the Python interface to work with the results as tables.
