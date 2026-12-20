# CatMAP tests

Run the test suite from the repository root:

    python -m pytest tests catmap

## Tutorial regression tests

`test_tutorial_regression.py` runs tutorial models and compares their
results with stored references in `regression_references/`. The
compared outputs are coverages, rates, production rates, free energies,
selectivities, directional rates and interaction matrices, plus their
labels and the descriptor points where a solution was found. A change
that alters model results makes these tests fail and lists what changed.

The models and their settings are defined in `tutorial_models.py`:

| Model                         | Tutorial                           | Fast test   | Slow test |
| ----------------------------- | ---------------------------------- | ----------- | --------- |
| `CO_oxidation`                | 2-creating_microkinetic_model      | resolution 6 | ~30 s    |
| `CO_oxidation_refined`        | 3-refining_microkinetic_model      | resolution 5 | ~8 min   |
| `CO_oxidation_TP_descriptors` | thermodynamic_descriptors          | resolution 6 | ~30 s    |
| `CO_oxidation_interactions`   | including_adsorbate_interactions   | resolution 5 | ~2 min   |
| `EtOH_second_order`           | second_order_interactions          | resolution 3 | ~2.5 min |
| `HER`                         | electrochemistry/HER               | resolution 6 | ~25 s    |
| `ORR_thermo`                  | electrochemistry/ORR_thermo        | tutorial settings | none |
| `ORR_scaling`                 | electrochemistry/ORR_scaling       | resolution [9, 1] | ~40 s |
| `electrons`                   | electrochemistry/electrons         | tutorial settings | none |
| `alkaline_HER_Pt`             | regression_models/alkaline_HER/Pt  | resolution [11, 3] | none |
| `alkaline_HER_pH13_<metal>`   | regression_models/alkaline_HER/<metal> | 21 voltages | ~7-13 s each |

The `alkaline_HER` models are not tutorials: they are the alkaline HER
models of Patel et al., Electrochim. Acta (2025),
doi:10.1016/j.electacta.2025.147476, taken from `results/<metal>` of
https://github.com/CatTheoryDTU/Alkaline_HER_descriptors with only the
file paths changed. The eight metals (Ag, Au, Cu, Ir, Ni, Pd, Pt, Rh)
share the mechanism and differ in energies and transfer coefficients.
`alkaline_HER_Pt` runs Pt on a coarse voltage x pH map (fast only).
`alkaline_HER_pH13_<metal>` runs each metal at pH 13 over the paper's
voltage range, with the paper's 201 voltages in the slow test (about
70 s for all eight). These models also compare degrees of rate control;
at points where every production rate is below `RATE_CONTROL_MIN_RATE`
(1e-8) these are finite-difference noise and are stored as NaN.

The fast tests (about a minute in total) run by default and in CI. The
slow tests run the tutorial settings unchanged; they are skipped unless
you pass `--run-slow`:

    python -m pytest tests/test_tutorial_regression.py --run-slow

CI runs the slow tests weekly and on manual dispatch of the `tests`
workflow.

Values are compared with a relative tolerance of 1e-6 and a
per-variable absolute tolerance (for example 1e-30 for rates and 1e-20
for coverages, below which values are at the level of the solver
tolerance). See `COMPARED` and `RTOL` in `tutorial_models.py`.

### Updating the references

If a change is meant to alter results (a bug fix, a new default), check
that the differences reported by the tests are the expected ones, then
regenerate the references:

    python -m pytest tests/test_tutorial_regression.py --run-slow --update-references

and commit the changed files in `regression_references/` with an
explanation of why the results changed. Each file has one descriptor
point per line, so `git diff` shows which points moved.

To add a model, add an entry to `MODELS` in `tutorial_models.py` and
create its references with the command above. Models that are not
tutorials go in `regression_models/<name>/` with `root=EXTRA_MODELS` in
their entry; `slow=False` makes an entry fast-only.
