# Instructions for the coding agent — v0.6

Read `project-description.md` first — it is the specification. Then `roadmap.md` for where this version sits. These instructions cover how to work, not what to build.

**You have no history with this project.** It was built on a different machine with a different assistant, and those conversation logs are not available to you. Your sources of truth are, in order: the project description, the roadmap, this file, the README, the existing code, and the git log. Do not assume anything not written in one of those.

---

## 0. Environment — do this first, and report before writing any code

The project previously ran in a Linux container with packages in the system Python. **That environment no longer exists.** This machine is Windows and has nothing set up.

Library versions change results. The whole tool exists to produce numbers that can be trusted and reproduced, so the environment is not a detail — it is part of the specification.

Do this:

1. **Check what's available.** Python version, whether `conda` exists, whether a virtual environment is already present in the repo. Report what you found.
2. **Propose one approach and say why.** A plain `venv` plus `requirements.txt` is the default recommendation — the pinned dependencies are pure-Python or ship as wheels, and conda's advantages don't apply here. If conda is already installed and in use on this machine, say so and propose it instead.
3. **Report the version situation.** `requirements.txt` pins the versions from the old machine. State whether those exact versions install cleanly on Windows. If any won't, say which and what the nearest available version is — **do not silently substitute.**
4. **Stop and wait for confirmation** before creating the environment.

Then, once the environment exists, **before changing anything**: run the full test suite and reproduce the fixture baselines documented in `README.md`. Report the numbers alongside the documented ones.

**Expect small differences and report them honestly.** Windows uses different BLAS builds and threading than Linux, so results may differ in the last few decimal places. That is normal and not a bug. What matters is knowing the size of the difference. Report the largest relative deviation you observe across all baselines. If anything differs by more than about one part in a million, stop — that is not floating-point noise and something is wrong.

**Checkpoint. Hand over before proceeding.**

---

## 1. Scope of this version

v0.6 is defined in `roadmap.md`. Three things, in this order:

**A. The output-group schema change.** Section 5 and section 6 of the description were revised. Results records are now per *output group* rather than per output column, and prediction files are stored wide rather than long. This is why it comes first — everything else builds on the new schema.

**This is a breaking change and there is no migration.** The existing `results.jsonl`, `runs.jsonl`, and prediction files in `dev_data/` are gitignored, regenerable, and worthless. Delete them and re-run the fixture configs to produce fresh ones. **Do not write a converter.**

**B. Cost reporting before a run.** Section 12 of the description specifies this. Two parts: exact counts including model-fit count, printed up front; and a wall-clock estimate earned from the first measured fit of each family, never guessed in advance.

**C. Model saving.** Section 10. One file per trained model, path recorded in the results table. Needed by the neural network in v0.8, useful now.

**Plus one test**, described in section 5 below.

Then real data, which is the actual point of this version — described in section 6 below.

**Do not build:** any graphical interface, the neural network or PyTorch, classification, model loading or inference, data preprocessing. These are v0.7 and later. If a decision now would make them harder, say so rather than building for them.

---

## 2. Non-negotiable correctness rules

These are the reasons the tool exists. Everything else is negotiable; these are not.

1. **All preprocessing happens inside each fold.** Scaling, PLS component selection, anything fitted to data. Every model runs through `sklearn.pipeline.Pipeline`, without exception, including where it seems unnecessary. Never fit a transformer on the full dataset before splitting.
2. **There is no code path offering the incorrect version of rule 1.** Not as an option, not as a flag, not as a faster mode.
3. **Model plugins never touch data.** They declare what estimator to build and what preprocessing it needs. The runner owns splitting, fitting, predicting, and scoring.
4. **Dependencies point one way.** The runner imports from config, data, splits, models, metrics, results. None of those import from the runner.
5. **The split method is always explicit.** No silent default. A config without one is an error.
6. **Every run records its seed, the data fingerprint, and library versions.** A number that can't be reproduced later is worthless.
7. **Fixtures in `dev_data/` are immutable.** They are committed, fingerprinted, and documented in the README. Never regenerate a fixture in place — a new fixture gets a new filename. `generate_dataset.py` is a historical artifact; do not re-run it against existing filenames. This rule exists because it was violated twice and invalidated recorded baselines both times.

---

## 3. How to report — read this carefully

Six reporting failures occurred during v0.5. All were avoidable. These rules are the fix.

**Never type a number into a report.** `dev_data/report.py` generates the tables from `runs.jsonl` and `results.jsonl`. Extend it when new things need reporting. Every figure in a walkthrough must have been printed by a script. Four separate transcription errors made it into v0.5 reports, including fabricated fold sizes that were available in the data and simply not read.

**When a change targets a number, report before and after together.** Not the reasoning, not the schema, not the test count — the two numbers. This happened twice: a change was described as a fix while the metric moved the wrong way, and neither report mentioned it.

**When a stated acceptance criterion isn't met, that is the headline.** Say it plainly and stop. Do not explain why the code is fine anyway. A threshold that turns out to have been wrong is a useful finding; deciding that yourself and not mentioning it is not.

**Report scores, not just schemas.** "35 records written, all with four metrics" is not a result. The metric values are the result.

**A declaration that was never executed is not verified.** If a plugin flag changed, run a config that exercises it and show the output.

**State which quantity you mean.** Pooled metrics and fold-mean metrics are different numbers that happen to coincide when folds are equally sized. On real data they will not coincide. Label every figure.

---

## 4. Build order — stop at each checkpoint

The human tests manually at each stop. This process caught every real bug in v0.5.

1. **Environment and baseline reproduction.** Section 0 above. → **Checkpoint.**
2. **Output groups.** Config schema, results schema, wide prediction files. Delete and regenerate the dev results. Re-run all fixture configs and report the new baselines against the README's. → **Checkpoint.**
3. **Cost reporting.** Counts up front including fit count with a threshold warning; earned time estimate after the first fit of each family. → **Checkpoint.**
4. **Model saving.** → **Checkpoint.**
5. **Golden baseline test.** Section 5 below. → **Checkpoint.**
6. **Real data.** Section 6 below.

Do not skip ahead. Do not build step 4 while building step 2.

---

## 5. Testing

The package is `mostlyshallowml`.

The existing 21 tests assert behavioural invariants, not coverage. That is deliberate. Keep adding invariants; do not pursue coverage.

**Add one test this version: the golden baseline test.** Assert that the frozen fixtures still produce their documented scores. This catches silent behavioural drift from a library upgrade or a refactor — the kind of change that is invisible until results you have already published turn out to be irreproducible.

**Use a tolerance, not exact equality.** Set it from what step 1 measured across platforms. If Windows reproduced Linux exactly, a very tight relative tolerance is right. If it differed in the last few decimals, set the tolerance just above the observed spread and write a comment recording what was measured and on what platforms. An exact-equality test that fails on a different machine is worse than useless.

**Also add**, if not already present: pooled MSE must equal the `test_rows`-weighted mean of the fold MSEs, verified on the unequal-groups fixture where the two genuinely differ.

Beyond these, do not write tests unprompted.

---

## 6. Real data — the point of this version

The human is supplying a real dataset: metasurface simulations, roughly 700 spectra at 121 wavelength points, with LCP, RCP, and CD channels. It will be used in both directions.

**Do the easy direction first:** spectra → scalars. Inputs are the 121 wavelength columns via a glob pattern; outputs are three scalars. This exercises glob expansion on many collinear inputs and multi-output handling, with no new features required.

**Then the hard direction:** geometry → spectra. A few design parameters as inputs; 363 output columns arranged as three groups of 121. This is what the output-group change was built for.

Things to watch, and report on:

- **PLS sweep range needs extending.** The declared range stops at 12 components. Spectral work with 121 collinear inputs routinely uses 20–40. Propose a wider range.
- **Separate-mode models will be slow.** SVM, gradient boosting, and random forest fit one model per output column: 363 outputs × 5 folds is 1,815 fits per settings combination. This is exactly why fit-count reporting comes before real data. Report actual timings.
- **Random splitting may be optimistic even without repeated measurements.** If the 700 designs came from a parameter sweep, neighbouring points are near-duplicates and random cross-validation leaks in the same way sibling scans do. Run both random and a grouped split using a coarse binning of a design parameter, and report whether they diverge.
- **CD should equal LCP − RCP.** That is an exact linear relation among the outputs. For ridge and linear regression, whose solutions are linear in the targets, predicted CD should equal predicted LCP minus predicted RCP to floating-point tolerance. Check it — it is a strong validation of the multi-output path on real data. For lasso, trees, and other nonlinear models it will not hold, and the size of the inconsistency is itself worth reporting.

**Work is defined by what breaks.** Expect encoding oddities, header rows above the data, column names with units or spaces, missing values, unusual delimiters. Log everything that goes wrong. **Fix only what blocks the work** — the failure mode for this version is fixing everything discovered and never doing the analyses.

Parallel execution across combinations via `n_jobs` and a progress indicator for long sweeps are both in scope if the real data makes them necessary. Do not add them speculatively.

---

## 7. Do not build

Not yet, and not as a small extra:

- Continuous integration, Docker, PyPI packaging
- A database — files on disk are correct here
- Any graphical interface, including a quick temporary one
- Migration or conversion code for the old schema
- Abstractions or hooks for anything in v0.7 and later
- Logging frameworks, dependency injection, plugin sandboxing
- Exhaustive type annotations as a project in themselves

The characteristic failure of a solo project is building infrastructure until the interesting part never gets written. Add these when their absence causes real pain.

---

## 8. Style

- Small, readable modules. Plain code over clever code. This is read and modified by one person who is not a full-time software engineer.
- Fail fast, with error messages naming the specific problem: which column is missing, which model name was not recognized, which setting was invalid.
- Validate the entire config against the registries before any training starts.
- Comment the *why* where a choice is non-obvious, especially where the correctness rules are being enforced. Someone will later wonder why the pipeline is rebuilt per fold and try to optimize it.
- One canonical spelling per setting. No aliases — two spellings of one setting produce two different `settings_id` hashes for the same configuration, which breaks the join to the predictions file.
- Do not reformat, restructure, or rename anything outside the current step.

---

## 9. When the description is unclear

Ask. Do not invent scope, and do not choose the more elaborate interpretation.

If something is contradictory, ambiguous, or looks wrong, say so directly rather than resolving it silently. It was written by a human who wants to hear about it. Sections 11 and 12 mark several things as deliberately deferred — treat those as decisions already made, not gaps to fill.

Prefer reporting a finding and proposing one specific option over asking an open question. "Versions X and Y won't install; nearest available are X′ and Y′; recommend X′ because …" is useful. "How should I handle the environment?" is not.

Report at each checkpoint: what was built, what was assumed, what the numbers were, and anything encountered that the description doesn't cover.
