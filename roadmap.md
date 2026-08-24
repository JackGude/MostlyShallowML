# Roadmap — mostlyshallowml v0.5 → v1.0

## Where things stand

**v0.5 is shipped, tagged, and pushed.** Config-driven runner, seven classical model families as plugins, three splitting strategies with leakage protection built into the design, sweeps, multi-output handling, pooled metrics, project folders, script export. Twenty-one behavioural tests. Verified end to end against seven frozen synthetic fixtures.

What it hasn't done yet is meet a real dataset.

---

## Rules for every version below

Each one is **shippable, tagged, and usable on its own**. No version exists purely to prepare for the next one — if a release wouldn't be worth using by itself, it's not a version, it's a step inside one.

Each keeps the checkpoint discipline from v0.5: thin end-to-end slice first, stop for manual testing, then widen. That process caught every real bug so far.

Each ends with the fixture baselines re-verified. If a number moves, that's the headline of the report.

---

## v0.6 — Real data

**The point:** find out what breaks when the tool meets actual spectra.

Not a feature release. This is the version where Jack stops testing the tool and starts *using* it — running the analyses he'd otherwise write ten scripts for, on his own data, from the command line.

**Work is defined by what goes wrong.** Things likely to surface: encoding and delimiter oddities in exported instrument files, Excel sheets with header rows above the data, column names with spaces or units in them, specimens with a single scan, duplicate rows, targets that need a log transform, files large enough that a sweep takes real time.

Known items already identified: parallel execution across combinations via `n_jobs`, and a progress indicator for long sweeps.

**Also in this version, because it's a prerequisite for the MLP:**

- **Saving trained models.** One file per model, path recorded in the results table. Section 10 already specifies the shape.
- **Golden baseline test.** Assert the fixture baselines are exactly reproduced — ridge on `synthetic_spectra.csv` random split equals `0.050667`, and so on for the frozen set. This is the single highest-value test to add: it catches silent behavioral drift from a library upgrade or a refactor, which is otherwise invisible until numbers you've published turn out to be irreproducible.

**Done when:** three real analyses have been run start to finish, the annoyances are recorded, and the baselines still hold.

**Risk:** the temptation to fix everything discovered. Log it all, fix only what blocks the work.

---

## v0.7 — Results viewer

**The point:** make the results table legible, and settle the questions section 11 deferred.

**Read-only.** It shows results; it does not create runs. That restriction is what makes this version small and safe — no config authoring, no validation, no launching, no state to corrupt.

Contents:

- Load a project folder, read `runs.jsonl` and `results.jsonl`
- Sortable, filterable table with selectable metric columns
- Grouping and collapsing so a 36-combination sweep reads as one row that expands
- Pooled metrics presented separately from fold means, never mixed
- Score-versus-setting plots for sweeps — the shape of a PLS component scan
- Predicted-versus-actual and residual plots, per model and per output
- Per-sample view: which specimens does this model get wrong

**Why now and not later:** these are the questions section 11 explicitly left open, and they can only be answered against a real, messy results table — which v0.6 produces. Building this before the config-authoring interface also means the hard parts of the interface get designed while the easy parts are still cheap to change.

**Decision required at the start:** the GUI framework. Streamlit gets a viewer working in a day and will hit a wall somewhere around the tenth interactive control. That may be fine — the viewer reads files and has no state worth preserving, so it's disposable by design. But choose deliberately, and write down why.

**Done when:** Jack reaches for the viewer instead of opening the JSONL files.

---

## v0.8 — The neural network

**The point:** the second engine, and the first genuinely new capability since v0.5.

- PyTorch backend behind the same plugin interface, so the MLP is just another entry that happens not to be scikit-learn
- Manual layer sizes
- Residual connections between equally sized layers, as a checkbox
- Training controls: learning rate, batch size, epochs, early stopping
- GPU where available, CPU fallback that works
- Per-epoch loss recorded, not just the final score
- Checkpointing and resume — this is why model saving lands in v0.6
- Sweeps over architecture as well as hyperparameters

**The structural difference:** every classical model fits in one call. The MLP has an inner loop with intermediate state worth keeping. The results table reserved space for this at v0.5; this is where that space gets used.

**Watch for:** target scaling. Neural networks need scaled targets far more than SVR does, and section 12 already flags that any output transform must be inverted before scoring or the metrics come out in the wrong units. The SVM investigation is the precedent — expect to do that analysis again, properly, with an A/B.

**Also watch:** PyTorch is a heavy dependency. Consider making it an optional install so someone who only wants ridge and PLS isn't downloading a deep learning framework.

**Done when:** the MLP runs on the frozen fixtures, appears in the results table alongside the classical models with comparable numbers, and survives being interrupted and resumed.

---

## v0.9 — Classification

**The point:** the other half of the problem space, and comparatively cheap.

- Classifier twins of the existing families — the scikit-learn API is identical, so the model plugins barely change
- PLS-DA, which is genuinely a different animal from PLS regression
- Classification metrics as registry entries: accuracy, F1, precision, recall, ROC AUC
- Stratified splitting, and stratified-grouped where both apply
- Confusion matrix in place of predicted-versus-actual in the viewer
- Validation rejecting metrics and models that don't match the declared task

**Why last among the capability versions:** the `task` field has existed since v0.5 and everything already routes through it, so this slots in rather than reshaping anything. Doing it after the viewer means the classification-specific displays get built once.

**Done when:** a classification config runs end to end and displays correctly in the viewer.

---

## v1.0 — The interface

**The point:** the thing the project was for.

The viewer becomes a full application that creates runs:

- **Data screen:** load a file, select inputs and outputs with pattern matching, choose and configure the split strategy
- **Models screen:** checkbox list of families, expand any one to edit settings, sweep ranges pre-filled from the plugin declarations
- **Results screen:** the v0.7 viewer, now live during a run
- **MLP panel:** its own screen, per section 8 — layer entry, training controls, live loss curve
- Progressive disclosure throughout: sensible defaults visible, everything else behind "advanced"
- Config files written and read, so the interface and the command line stay interchangeable
- Export-to-script from any results row

**Then the release work:** installable package, documentation with a worked example, screenshots, and a README that makes the tool's purpose legible to someone who's never seen it.

**Done when:** someone who isn't Jack can load a dataset and get honest baselines without reading the source.

---

## Ongoing, not versioned

**More model families.** Elastic net, k-nearest neighbours, extra trees, histogram gradient boosting. One file each, no architectural impact. Add them whenever they're wanted — they don't need a version.

**More behavioural tests.** The twenty-one existing tests are good because they assert *invariants*, not because of coverage. Keep adding invariants, not lines. Candidates:

- Predefined split: no training row appears in the test partition
- Combination split: held-out groups appear in no fold's training data
- `settings_id` values stay stable across releases, checked against a stored golden file
- Every metric's aggregation rule is respected — R² is never fold-averaged anywhere

Resist coverage as a target. A test that can't fail on a plausible bug is maintenance cost with no return.

---

## Decisions embedded above, worth arguing about

**The GUI is split into two versions, not one.** A read-only viewer at v0.7 and a full interface at v1.0. This makes the biggest piece of work into two smaller ones, gets something useful in hand much sooner, and means the display questions get answered against real data before the harder authoring interface is designed around them.

**Real-data use is a version, not a task.** v0.6 exists because everything so far has been verified against synthetic data that Jack generated — which has no wrong answer to notice. A column mix-up, a units error, a misread sheet all produce plausible numbers on synthetic fixtures.

**The MLP comes before classification** even though classification is cheaper, because the MLP is the structurally harder change and the viewer should be designed against the complete shape of the results table before the interface is built on top of it.

**v1.0 means the interface**, not just the model list. The description's section 3 defines v1.0 by models; this roadmap treats the interface as the thing that makes the version meaningful. If that's wrong, the alternative is calling the feature-complete runner v1.0 and the interface v2.0.
