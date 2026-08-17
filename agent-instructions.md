# Instructions for the coding agent

Read `project-description.md` first. It is the specification. These instructions cover how to work, not what to build.

---

## Scope of this task

Build the **runner only** — sections 5, 6, 6a, and 12 of the description. Version 0.5: classical models on the processor.

Do **not** build: any graphical interface, the neural network, PyTorch integration, classification, saved-model loading, inference, or data preprocessing. These are later versions and are listed as out of scope in section 3. If a design decision now would make them harder later, mention it rather than building for them.

Environment: Python, conda, scikit-learn and pandas. MIT license. Pin exact library versions in an environment file.

---

## Build order — stop at each checkpoint

Build the thinnest complete path first, then widen. The human will test manually at each checkpoint before you continue.

1. **One path, end to end.** One model (ridge regression), one split method (random), one metric (MSE), one output column, writing real rows to the results table. No sweeps. Working start to finish.
2. **Checkpoint.** Stop. Hand over for manual testing.
3. **The splits.** Add grouped and predefined, including the combination described in section 4 — hold out specified groups entirely, then cross-validate within the remainder.
4. **Checkpoint.** Stop. Include the leakage test described below.
5. **The registries.** Convert the single model into the plugin format from section 12, add the remaining families, add the metric registry.
6. **Checkpoint.** Stop.
7. **Sweeps and multiple outputs.** Settings combinations, the joint-versus-separate output logic in section 6a.
8. **Checkpoint.** Stop.
9. **Projects and export.** Project folders, appending to an existing table, deleting runs, export-a-single-run-as-script.

Do not skip ahead. Do not build steps 3 through 9 while building step 1.

---

## Non-negotiable correctness rules

These are the reasons the tool exists. Everything else is negotiable; these are not.

1. **All preprocessing happens inside each fold.** Scaling, PLS component selection, anything fitted to data. Use `sklearn.pipeline.Pipeline` for every model without exception, including models where it seems unnecessary. Never fit a transformer on the full dataset before splitting.
2. **There is no code path that offers the incorrect version of rule 1.** Not as an option, not as a flag, not as a faster mode.
3. **Model plugins never touch data.** They declare what estimator to build. The runner owns splitting, fitting, predicting, and scoring. See section 12.
4. **Dependencies point one way.** The runner imports from config, data, splits, models, metrics, results. None of those import from the runner or from each other, except where the description requires it.
5. **The split method is always explicit.** No silent default. A config without a split method is an error.
6. **Every run records its seed, the data fingerprint, and the scikit-learn version.** A number that can't be reproduced later is worthless.

---

## Testing

The package is `mostlyshallowml`. Not `shallow_ml`, not `mostlyShallowML`.

At **step 1**, write one behavioural test — not a structural one. Asserting that a `Pipeline` object exists, or that it was constructed inside the fold loop, would pass on leaky code. Assert the observable consequence instead:

> Fit on a fold, then check that the scaler's learned mean equals the mean of that fold's training rows and **not** the mean of the full dataset.

At **checkpoint 4**, write the second one:

> Given a synthetic dataset with a known group column, run grouped splitting and assert that no group value appears in both the training and test portions of any fold.

These two are the assertions the tool's credibility rests on. A broken metric produces obviously wrong numbers that a human notices. Leakage produces *plausible* wrong numbers, which is the kind that gets published.

Beyond these two, do not write tests unprompted. Do not pursue coverage targets. Verification at this stage is the human running the tool on real data at each checkpoint.

Also generate a small synthetic dataset that mimics grouped measurement data — several correlated rows per specimen — so the difference between random and grouped splitting is visible in the numbers. This is a development aid; keep it out of the package proper.

---

## Do not build

Not yet, and not as a small extra:

- Continuous integration, Docker, PyPI packaging
- A database (files on disk are correct here)
- Any graphical interface, including a quick temporary one
- Abstractions or hooks for features listed as 2.0 in the description
- Logging frameworks, dependency injection, plugin sandboxing
- Exhaustive type annotations as a project in themselves

The characteristic failure of a solo project is building infrastructure until the interesting part never gets written. Add these when their absence causes real pain.

---

## Style

- Small, readable modules. Plain code over clever code. This will be read and modified by one person who is not a full-time software engineer.
- Fail fast, with error messages naming the specific problem: which column is missing, which model name was not recognized, which setting was invalid.
- Validate the entire config against the registries before any training starts.
- Comment the *why* where a choice is non-obvious, especially anywhere the correctness rules above are being enforced. Someone will later wonder why the pipeline is built per-fold and try to "optimize" it.
- Do not reformat, restructure, or rename things outside the current step.

---

## When the description is unclear

Ask. Do not invent scope, and do not choose the more elaborate interpretation.

If something in the description is contradictory, ambiguous, or looks wrong, say so directly rather than silently resolving it. It was written by a human who wants to hear about it. Sections 11 and 12 mark several things as deliberately deferred — treat those as decisions already made, not gaps to fill.

Report at each checkpoint: what was built, what was assumed, and anything encountered that the description doesn't cover.
