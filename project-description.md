# Project Description — [working title]

A desktop tool for trying a lot of basic machine learning models on one dataset, quickly, without writing a separate script for each one.

---

## 1. The problem

Applied ML work in engineering usually starts the same way: you have a fixed dataset and you want to know what's easy to get out of it. Does a straight line fit? Does a support vector machine do better? What about a random forest, or a small neural network?

Answering that today means writing and maintaining a handful of near-identical scripts, one per method, plus another script to sweep settings, plus something to collect the results. The scripts get copied from project to project and slowly drift apart. The actual research question — which method suits this data — gets buried in plumbing.

This tool replaces that pile of scripts with one place to load a dataset, tick the models you want, run them all under identical conditions, and read the results side by side.

## 2. Who it's for

Researchers and engineers who understand their data and understand ML concepts, but don't want to write infrastructure. Specifically the electrical-engineering / measurement-science case: spectra, sensor traces, device characterization — data where samples are grouped and repeated, and where a careless setup produces flattering numbers.

**A deliberate non-goal: keeping people here.** The tool should be good at getting you to a defensible baseline fast, and then help you leave. Every run can be exported as a standalone Python script. When you've found the method worth pursuing, you take the script and go deep in code. This tool is the wide, shallow first pass — not a place to live.

## 3. What's in and what's out

The work splits into two releases. **Version 0.5** is everything that runs on the processor using standard libraries — no neural network. **Version 1.0** adds the neural network and classification.

Shipping the classical models first is deliberate: it gets one complete path working end to end rather than every feature half-finished. The neural network has needs the others don't — training progress, checkpoints, resuming after interruption — so space is reserved for those in the settings format and the results table from the start, left empty until 1.0.

**Version 0.5:**

- Loading a table of data from a file — CSV and Excel both
- Selecting which columns are inputs and which are outputs, several of each, easy to change and re-run
- Choosing how the data gets split for testing — the central feature, described in section 4
- These model families:
  - Linear regression (plain, ridge, lasso)
  - Partial least squares
  - Support vector machine
  - Random forest and gradient boosting
- Sweeping settings for any of the above — try several values, keep them all
- A results table you can sort, filter, and export
- Standard plots: predicted vs. actual, residuals, comparison across models
- Export any run as a plain Python script

**Version 1.0 adds:**

- The neural network (multilayer perceptron), with manual layer sizes and a checkbox for residual connections between equally sized layers
- Saving and reloading trained models — high priority, because neural network training takes real time and gets interrupted
- Classification alongside regression, with the scores and plots that go with it

**Neither version includes:**

- Convolutions or anything image-shaped
- Transformers, or anything published in the last two years
- Automatic model selection that hides its reasoning
- Data preprocessing — smoothing, baselines, derivatives. Users handle that before loading
- Cloud, accounts, sharing, collaboration
- Deployment of trained models
- Datasets too large to fit in memory

**Later:** convolutions, finer plotting controls, preprocessing.

**Adding model families must stay cheap.** A new model is one declaration: its name, the library object it wraps, its adjustable settings and their defaults, and which tasks it supports. Nothing else in the tool should need touching. This is the main thing to protect while building — if adding a model ever requires edits in four places, the design has gone wrong. Section 12 describes how.

The rule for adding anything: it goes in once the technique is settled and boring. This tool tracks consensus, not the frontier.

## 4. How the data gets split

This is the part worth getting right, and the part that off-the-shelf "try every model" tools get wrong for measurement data.

To judge a model, you hold back some of the data, train on the rest, and see how the model does on what it hasn't seen. Repeating that a few times with different held-back portions — cross-validation — tells you not just how good the model is but how much that number wobbles depending on which samples got held back.

**The trap:** if the same physical sample, device, or measurement session contributes several rows, and you split rows at random, near-copies of the held-back rows end up in the training data. The model looks far better than it is. With spectra this happens constantly, because one specimen produces many correlated readings.

**Terminology used throughout, and in the tool itself:** the portions the data gets cut into are **folds**. Five-fold cross-validation means five portions, five rounds of training, five scores. "Fold" is the word used everywhere — in the settings file, the results table, and the interface. Nothing is called a round.

So the tool never picks a splitting method silently. You choose one:

| Method | What it does | When to use it |
|---|---|---|
| Random | Shuffles rows and cuts them into portions | Rows are genuinely independent |
| Grouped | Keeps all rows sharing a value in a chosen column together | Repeated measurements per specimen, device, wafer, batch |
| Predefined | You mark the split yourself | You've already reserved a test set by hand |

**Predefined** covers the case where you pull entire spectra out as step zero. Two ways to supply it: add a column to the data marking each row as train or test, or upload a second file as the test set.

The grouped and predefined options can be combined with random splitting on what remains — for example, hold out three specimens entirely, then cross-validate randomly within the rest.

**A related trap the tool handles automatically:** steps like scaling features or choosing how many PLS components to keep must be recalculated inside each round of cross-validation, using only that round's training portion. Doing it once on the full dataset beforehand leaks information about the test data into training. The tool always does this correctly and never offers the incorrect option.

## 5. The results table

Everything the tool produces is a view of one growing table. One row per model, per settings combination, per round of cross-validation.

Getting these columns right matters more than anything else in the project, because every screen and every plot reads from here.

There are **two files**, not one. Facts about a whole run go in one; facts that vary per fold go in the other. The reason is in the next subsection.

**`runs.jsonl` — one record per run, written when the run ends:**

| Field | What it holds |
|---|---|
| Run ID | Identifies the run |
| Started, finished | Timestamps |
| Config | The full settings file contents, as used |
| Dataset | Filename, number of rows and columns, and a fingerprint of the file contents |
| Split | Method, fold count, group column, held-out groups — every parameter, not just the name |
| Seed | The random number used, so the run can be repeated exactly |
| Library versions | scikit-learn and the tool's own version |
| Folds attempted, folds completed | Counts |

**`results.jsonl` — one record per model, per settings combination, per fold, per output group:**

| Field | What it holds |
|---|---|
| Run ID | Links back to `runs.jsonl` |
| Model family | Linear, PLS, SVM, forest, neural network |
| Settings | The specific resolved settings used |
| Settings ID | Short identifier for this exact combination — see below |
| Fold | Which fold, or "held-out test set" |
| Training rows / test rows | How many samples on each side |
| Output | The output group this record's scores refer to |
| Output columns | How many columns the group contains |
| Output mode | Joint or separate — see section 6a |
| Scores | Every metric, as a set of name-and-value pairs |
| Time taken | Seconds to fit |
| Status | Finished, or failed with the error message |
| Saved model file | Where the trained model was stored, if it was |
| Predictions file | Where the per-sample predictions were saved |

Both files are JSON Lines: one self-contained record per line, appended as work completes. Chosen over a single spreadsheet-style file for three reasons — appending is one line and survives a crash, nested values like scores and settings don't need to be quoted inside another format, and new metric names can appear without changing the shape of tables that already exist.

**Nobody reads this file directly.** The results table is a machine artifact — the interface is what makes it legible. That settles a trade-off that would otherwise be awkward: when in doubt, record it. Extra columns cost almost nothing and an un-recorded value is gone forever, so the table errs toward completeness rather than tidiness.

**On the scores.** Every metric gets computed on every run, not just the one you asked for. Once the predictions exist, calculating MSE, RMSE, MAE, and R² costs microseconds, so there's no reason to make anyone choose in advance and regret it three weeks later. What the user picks is which to *show* and which to sort by, changeable at any time without rerunning anything. MSE is the default sort.

Metrics are a list you can extend, exactly like the model families: each entry is a name, a formula, which task it applies to, and whether higher or lower is better. Adding one is a single entry.

That expandability is why scores aren't fixed columns. If MSE, RMSE, MAE and R² were four named columns, adding a fifth metric would mean changing the shape of every results table that already exists. Instead each row carries its scores as a set of name-and-value pairs, and the interface turns whatever names it finds into columns on screen.

**Rows are per output group.** An output group is a named set of columns that share units and get summarized together. Two shapes:

- **Separate quantities** — concentration and density. Different units, different scales. Each is its own group of one column, and each gets its own row. Combining scores across them would be meaningless.
- **A vector quantity** — 121 wavelength points of one spectrum, or three polarization channels of 121 points each. Same physical quantity, same units, same scale. One group per spectrum, one row per group. Error metrics (MSE, RMSE, MAE) are evaluated over all flattened cells in the group, preserving $\text{RMSE} = \sqrt{\text{MSE}}$. $R^2$ is evaluated with variance weighting ($1 - \sum_j \text{SSE}_j / \sum_j \text{SStot}_j$) so each column is measured against its own mean (preventing between-column offset inflation) while near-flat baseline channels contribute negligible weight.

The distinction matters because it's the difference between a readable table and an unusable one. A model predicting 363 spectral columns produces 363 records per fold under a per-column rule — over twelve thousand records from a seven-model run — where the useful summary is three numbers. Grouping collapses that to one record per spectrum while losing nothing, because per-column detail stays available in the predictions file.

**Per-column detail is a plot, not a table row.** Error against wavelength is a curve, computed from the stored predictions when the interface asks for it. That's the right home for it: a summary table answers "which model is better," a curve answers "where in the spectrum does it fail." Both are needed; only one belongs in the results table.

**Why two files: completion is recorded by absence.** Whether a run finished isn't known until it finishes, so it can't be a field on rows written along the way — that would mean going back to rewrite them, which throws away the crash-safety that motivated this format. Instead the run record is written at the end. **A run ID appearing in `results.jsonl` with no matching record in `runs.jsonl` is an incomplete run.** A process that gets killed leaves exactly that state on its own, with no cleanup step and nothing to repair.

This matters because an average across three finished folds is not comparable to an average across five, and the comparison view must never quietly place them side by side. Partial runs are kept, and identifying them requires no bookkeeping.

**Settings ID** is a short hash identifying one exact point in a sweep, and it is the join key between the results table and the prediction files. Two requirements. It hashes **the model name together with the resolved settings**, because otherwise ridge with default settings and random forest with default settings hash identically. And it is computed **where a settings combination is materialized**, not when the config is parsed — one config expands to many combinations. The hash is canonical: keys sorted, serialization consistent, so reordering a config produces the same ID.

**Status** matters because a sweep of forty settings combinations will have some fail, and the tool must record which and why rather than dying partway.

**Dataset fingerprint** is what makes reusing a seed trustworthy. The same seed splits the same data identically — but if rows were added or reordered between runs, the same seed produces different folds. Recording a fingerprint of the file means the tool can tell you when two runs aren't actually comparable, instead of leaving you to notice.

**Predictions** are kept because for spectral work the useful question is often "which specific samples does this model get wrong," which a summary score can't answer. One file per run, not per fold — a forty-combination sweep across five folds would otherwise leave two hundred files.

**Stored wide, not long.** One row per sample per settings combination; identifying fields written once on that row; one column per output column, twice over — predicted and actual. A long format that repeated the run ID, model, settings ID, fold, sample identifier and group value alongside every individual predicted value would write roughly eight times the bytes on a 363-column problem: about 140 MB for a single run, over a gigabyte for a modest sweep. Wide format puts the same numbers in roughly 18 MB.

Row fields: run ID, model, settings ID, fold, sample identifier, group value. Then the value columns.

The sample identifier must be **stable and meaningful** — the original row index in the source file, plus the group column value where one exists. A position within a fold cannot answer "which specimens fail," which is the entire reason for keeping this.

## 6. The settings file

Every run is described by a plain text file. The interface writes it for you; you can also edit it by hand or keep it next to a paper for reproducibility. Rough shape:

```
task: regression

data:
  file: spectra_batch3.xlsx
  inputs: ["wavelength_*"]
  outputs: [concentration]
```

Or, for a vector-valued output — three polarization channels of 121 wavelength points each:

```
data:
  file: metasurface_sweep.csv
  inputs: [pitch, height, gap, duty_cycle]
  outputs:
    - group: LCP
      columns: "lcp_*"
    - group: RCP
      columns: "rcp_*"
    - group: CD
      columns: "cd_*"
```

A plain list of column names means one group per column, which is the right reading for separate quantities. The grouped form is for a set of columns that are one quantity measured repeatedly.

```
split:
  method: grouped
  group_column: specimen_id
  folds: 5

models:
  - pls:
      components: [2, 4, 6, 8, 10, 12]
  - svm:
      kernel: [linear, rbf]
      C: [0.1, 1, 10]
  - random_forest:
      trees: 500
  - mlp:
      layers: [[64, 32], [128, 64, 32]]
      learning_rate: [0.001, 0.01]

run:
  label: batch3 first pass
  seed: 42
```

**Columns are named explicitly.** Whatever isn't listed as an input or an output is ignored. Nothing gets swept into a model because someone forgot to exclude it — a sample ID column silently used as a predictor is a quiet, embarrassing way to get a great score. The interface offers range selection and pattern matching so that naming three hundred wavelength columns isn't painful, and both selections can be changed and re-run in a couple of clicks.

Anything listed as several values gets tried in every combination. Anything left out uses a sensible default.

There's no output folder in the file. Results go to the project's results table, described in section 10, and the label is just there to help you find the run later.

## 6a. Several outputs at once

When more than one output column is selected, the tool fits **one model predicting all of them together** wherever the method supports it, and falls back to **one model per output** where it doesn't.

That split is fixed by the underlying methods, not a preference:

| Together | One per output |
|---|---|
| Partial least squares | Support vector machine |
| Linear, ridge, lasso | Gradient boosting |
| Random forest | |
| Neural network | |

PLS is the important one — predicting several outputs jointly is native to the method and often the right choice for spectra, since it lets shared structure in the inputs inform all the outputs at once.

The fallback is honest but it isn't equivalent, so the tool says so: the results table records which mode each row used, and the interface marks the fell-back models plainly when several outputs are selected. Not an error, just a fact the user needs in view — three separate models can't capture relationships between the outputs, and if that matters for the problem, the comparison against PLS is not apples to apples.

## 7. Speed and hardware

Linear regression, PLS, SVM, and random forest run on the processor. They finish in seconds on tabular data and gain nothing from a graphics card. The only model that uses the GPU is the neural network.

That means two engines under one hood — the standard scikit-learn library for the classical models, PyTorch for the neural network — presented identically. Both write to the same results table. The user shouldn't have to think about which is which.

Version 0.5 ships only the first engine. The second is a reserved slot: the model list, the settings format, and the results table are all built to accept it, and the neural network is simply the first entry that happens to be backed by PyTorch rather than scikit-learn. Nothing about that should be visible from the outside.

## 8. The neural network panel

The neural network gets its own screen rather than a row in a checklist, because it's the one model where the structure itself is the thing being tuned.

It needs: direct entry of layer sizes, choice of which input columns feed in, the usual training controls (learning rate, batch size, number of passes), a live view of training progress, and the ability to sweep any of it. Residual connections are a later addition; convolutions are a version 2 question.

## 9. Build order

**First, the runner.** Reads a settings file, trains everything in it, writes rows to the results table. No interface at all — run from the command line. Adding a new model family means adding one entry to a list.

**Second, the settings file format.** Locked down early, since everything else depends on its shape. Saved alongside every set of results.

**Third, the interface.** Ordinary forms with checkboxes and dropdowns — not a canvas or a node graph. Sensible defaults visible, everything else behind an "advanced" expander. Three screens: load and split the data, choose and configure models, read the results.

The order matters. Building the runner first and using it by hand on real datasets produces two things the interface needs and can't be guessed: knowledge of which parts are actually tedious, and a large messy results table to design the display against.

## 10. Projects

Work is organized into **projects**. A project is a folder containing:

- One or more datasets
- One results table, shared across all of them
- The settings files for every run
- Saved models and prediction files

**The project folder is wherever the settings file lives.** The runner writes `runs.jsonl`, `results.jsonl`, and a predictions folder next to the config it was given, and reports that location when it starts. No output path in the config, and never the current working directory — otherwise results tables end up scattered across the filesystem depending on where the command happened to be typed.

Runs accumulate. Pressing Run appends to the results table rather than replacing it, so a project's table is the full history of everything tried — including the same models against different datasets, which is how you see whether a method holds up across batches.

Because the table grows, it has to be prunable. Users can delete individual runs or whole groups: failed runs, sweeps that were misconfigured, early experiments that are just noise now. Deleting removes the rows and their prediction files together, and asks for confirmation, since there's no undo.

The dataset column in the results table is what makes this work. Every row records which file it came from, so a mixed table stays readable and filterable.

**Saved models** live in a `models/` folder inside the project, one file per trained model. Model saving is **opt-in and defaults to off** (`run.save_models: false`): cross-validation fold models are intermediate artifacts, and serializing separate-mode models across hundreds of spectral channels (e.g. 363 output columns $\times$ 5 folds for Random Forests) can consume tens of gigabytes of disk space on a single sweep. When enabled, each row in the results table records the relative file path to its saved model (`saved_model_file`), and the runner prints an earned storage projection after the first fold is serialized, alerting if projected usage exceeds 1 GB.

**Interrupted runs** keep whatever finished. If a sweep is stopped after three of five folds, those three rows stay in the table, marked as an incomplete run so nothing averages them against a full five. Because the seed and the split settings are recorded, resuming later reproduces the same fold boundaries exactly — provided the data file hasn't changed, which the fingerprint check confirms.

## 11. Deferred

**Export to script** produces one script for one training run — the specific model, its settings, the split, the seed. Not the whole sweep. Reproducing a sweep is a bigger and less useful thing.

**Everything about presenting results is its own sub-project**, deliberately not designed yet. A sweep of six PLS component counts across five folds and three outputs is ninety rows for one model family; a project's table will run to thousands. Making that legible needs expanding and collapsing, grouping, and plots of score against setting — and the right answers depend on what the data actually looks like.

Two specific views are known to be needed and are deferred to that sub-project. **Error against wavelength**, computed from the stored predictions rather than the results table, since per-column detail deliberately isn't summarized there. And **per-output hyperparameter comparison**: when a model fits each output separately it still shares one settings dictionary across them, so the best setting for one output may detune another — the table can show that, but the display has to make it visible rather than burying it.

**Aggregation across columns, like aggregation across folds, is not uniform across metrics.** Error metrics (MSE, RMSE, MAE) flatten across all (sample, column) prediction cells, preserving $\text{RMSE} = \sqrt{\text{MSE}}$. Normalized metrics like $R^2$ require variance-weighted aggregation ($1 - \sum_j \text{SSE}_j / \sum_j \text{SStot}_j$): measuring each column against its own mean prevents false score inflation from channel offsets, while weighting by column variance prevents near-flat baseline channels from dominating the score.

Which is the argument for the build order in section 9. Get the runner working, point it at real datasets, and generate a large messy results table first. Design the interface against that, not against a guess about it.

## 12. How the runner is put together

Not one script, and not twenty. Seven pieces, each with one job:

| Piece | Job |
|---|---|
| config | Read the settings file, validate it, reject it clearly if it's wrong |
| data | Load CSV or Excel, apply the input and output column selections, compute the file fingerprint |
| splits | The three splitting methods |
| models/ | A folder, one file per model family, discovered automatically |
| metrics/ | A folder, one file per metric, discovered automatically |
| runner | The orchestration loop: assemble the pipeline from declared preprocessing, fit, predict, score |
| results | Append records to `results.jsonl` and `runs.jsonl`, write prediction files |

**The dependency direction is one-way.** The runner uses everything; nothing uses the runner. If a model file ever needs to import from the runner, something has gone wrong and should be fixed rather than worked around.

**Validation happens before anything runs.** The config is checked against the registries first — model names exist, settings are recognized, the group column is present in the data, output columns aren't also listed as inputs. A typo should fail in one second, not forty minutes into a sweep.

### Telling the user what a run will cost

Before the first fit, the runner prints what the run entails. This has two parts, and they differ in reliability.

**Exact, and free to compute:** the number of settings combinations, folds, output groups, records to be written, and — most importantly — **model fits**. Fit count is the number that surprises people. A model that fits one output at a time, applied to a 363-column spectral output across five folds, performs 1,815 fits per settings combination rather than five. That figure should be stated plainly, and flagged when it crosses a threshold, because it's the difference between a run finishing during a coffee break and running overnight.

**Approximate, and earned rather than predicted:** wall-clock time. The runner does not guess up front. Instead, once the first fit of each model family completes, it revises and prints an estimate from the measured time. Nothing is wasted, the estimate improves as the run proceeds, and no fictitious number is ever displayed.

Two refinements worth having. The results table already records the time taken for every fit ever performed, so a project with history can offer an estimate before the first fit by looking at comparable past records — same model, similar row and column counts. And a dry-run mode can perform one fit per model family, report the projection, and write nothing.

Estimates are always labelled as estimates. Fit time doesn't scale linearly for every method — support vector machines grow faster than linearly with sample count — and parallel execution means total fit time isn't wall time. An honest rough figure is useful; a precise-looking wrong one is worse than none.

### Plugins: models

Users can add their own model families by dropping a file into the models folder. A model file declares:

- A name
- Which tasks it supports — regression, classification, or both
- Whether it can predict several outputs jointly, or needs one model per output
- Its adjustable settings, each with a default and a sensible sweep range
- **Which preprocessing steps it needs, as an ordered list that may be empty**
- How to build the model object, given a set of settings

**And nothing else.** A model plugin never touches the data, never splits it, never fits, never scores. It answers one question: *what model object should I use, configured this way?*

**Preprocessing is declared, not assumed.** Whether scaling is needed is a property of the method: essential for ridge and support vector machines, pointless for forests, and already built into PLS. So each plugin states what it wants and the runner assembles the pipeline in that order, fitting it inside each fold. A single yes-or-no flag for scaling would cover today's five models and then become a row of flags — the list costs the same to write now and never needs revisiting. Spectral data with outliers may want a robust scaler rather than a standard one; that's a new entry in a list, not a new flag.

One consequence to handle when it arises: if a model's declared preprocessing ever transforms the *output* values rather than the inputs, predictions must be converted back to original units before scoring, or the metrics come out in transformed units and aren't comparable across models. Not a concern for the plain scalers, but it becomes one for PLS and the neural network.

This restriction is the point rather than a limitation. The tool's whole value is that every model is judged under identical conditions — same folds, same seed, same scaling-inside-the-fold discipline, same metrics. The runner owns all of that, which is the only way it can be promised. The moment a plugin could run its own training loop, that promise breaks: someone writes a plugin that scales the full dataset before splitting, gets a flattering number, and it lands in the results table next to the honest ones with nothing to distinguish it.

**The built-in models are written as plugins too**, loaded by the same mechanism, with no privileged internal path. Two benefits: the plugin interface can't quietly rot, because breaking it breaks everything; and the five built-ins become the documentation, since anyone writing their own starts by copying whichever file is closest.

### Plugins: metrics

Same mechanism, smaller surface. A metric file declares a name, a function taking true and predicted values, which task it applies to, and whether higher or lower is better. That's all — the smallest plugin in the system.

What this deliberately does *not* cover is processing between prediction and scoring: converting predictions back to original units, excluding certain samples before scoring. Those need access to things a metric function isn't given, and building for them now would complicate the interface for an uncommon case. Deferred to 2.0. In the meantime the per-sample prediction files mean that analysis can be done outside the tool by anyone who needs it.

### A security note

Loading Python files from a folder means executing whatever code they contain. That's the correct trade-off for a local research tool — the same trust you extend to any package you install — but it must be written down, because it means this tool should never be run as a service that accepts files from strangers.
