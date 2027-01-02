# Architecture

## Control plane

`agent_k.api` exposes owner-authenticated browser routes and token-authenticated worker routes. Its
lifespan constructs the PostgreSQL store, S3 signer, HTTP client, and optional Kaggle discovery
gateway. Importing the module performs no network, database, filesystem, or model-provider access.

`agent_k.stores` owns durable state and fencing. A claim creates a lease identifier. Heartbeats,
event appends, snapshots, artifact operations, completion, and failure all require that live lease.
Expired attempts cannot mutate a replacement attempt.

## Mission execution

`agent_k.worker` claims one job and launches a fresh mission subprocess. `agent_k.mission` runs the
Pydantic Graph defined in `agent_k.lycurgus`:

1. Discovery authenticates to Kaggle and resolves a competition. Hard constraints are applied to
   the paged competition listing before any model call; the discovery agent chooses only when more
   than one observed competition remains. The agent is shown which competitions the account has
   joined and asked to prefer one, and the ranking used when no model can choose puts them first:
   the data of any other cannot be downloaded until its rules are accepted on Kaggle by hand.
2. Research downloads the actual competition files, discovers their structure, and creates trusted
   validation and acceptance splits. A competition with more than a hundred files is downloaded as
   the one archive Kaggle builds of them. A large file that Kaggle serves compressed, such as a zip
   archive in answer to a request for `train.csv`, is saved as that archive. Zip and tar archives
   are expanded, and each is removed once it is expanded. Tables are read from comma- or
   tab-separated text, gzip-compressed or not, and from Parquet. A `.csv` file separated by
   semicolons, tabs, or vertical bars is read by the separator that divides its header and first
   row alike, and a semicolon file's decimal commas are read as numbers. Spaces around a column
   name are removed. A competition whose sample submission is missing, or cannot be matched to the prediction
   rows and columns, is rejected here, before any candidate trains. When neither table holds an
   identifier and the sample submission counts the prediction rows from zero or one, rows are
   identified by their position in each file. When only the prediction table and the sample hold an
   identifier, training rows are identified by position. A prediction column the training table
   lacks is not a feature, and neither is an unnamed column that only counts the rows of each file.
   A sample submission that spells an identifier differently from the tables, such as `ID` for `id`,
   is filled under its own spelling. Classes the training file writes as `0.0` and `1.0` are
   submitted as `0` and `1` when the sample submission holds whole numbers. A class the training
   file spells `None`, as a table writes "no damage", is read as that class and not as a missing
   target; `NA` and an empty field are still missing. An image competition need not list its image
   files in a column: when each image is named after its row's identifier, as `0a1b` names
   `train/0a1b.png`, the images are found by that name. When the competition ships no prediction
   table, the rows to predict are those its sample submission lists, and a table of their
   identifiers is written beside it as `prediction_rows.csv`. When the competition ships its
   training targets in a table of their own, such as `train_labels.csv` beside `train_features.csv`,
   each training row is given the targets of the row it matches there, and the joined table is
   written beside the features as `training_rows.csv`. When a tabular competition identifies each
   row by a date or time, candidates also read that moment as a feature, so its month, weekday, and
   hour can be learned from. The trusted splits are drawn at random, except when every prediction
   row comes after every training row in a date or time feature. The competition then scores a
   forecast, so the acceptance holdout is the latest training rows, the validation holdout is the
   rows before them, and each candidate is fitted on the rows earlier than its holdout. Rows sharing
   a moment stay on one side of a cut. The search and the research agent are told that candidates
   are scored on later rows. Otherwise, when a feature groups the training rows and no prediction
   row shares a group with any of them, as when a competition asks for patients, sites, or products
   it gives no training rows of, each holdout is whole groups drawn at random and each candidate is
   fitted on the other groups. Such a feature holds text or whole numbers, at least ten distinct
   values among the training rows, and two rows for each on average; of several, the one with the
   fewest groups is used. The search and the research agent are told that candidates are scored on
   groups they were not fitted on. The training rows are profiled, and the profile's guidance names
   the controls of the engine that will run: LightGBM's for a tabular task, the text engines' for a
   text task, and ResNet18's for a vision task. The research agent can read the pages the host wrote
   for the competition, such as its evaluation and data description, as bounded plain text. A
   research tool whose service is unavailable twice in one run is withdrawn for the rest of it, so
   the agent reports with what it has instead of spending its tool calls on a service that is down.
   The agent is advisory: when its provider or tools fail, the mission continues with guidance
   derived from the training profile and records why.
3. Prototype evaluates a generic baseline, preferring LightGBM for tabular problems. A
   fold-averaged, early-stopped LightGBM is measured on the same validation rows when the baseline's
   duration shows it fits the budget, and evolution starts from whichever scores better. That
   challenger also takes the settings matched to the metric: a logarithmic target for RMSLE and MAPE
   when training targets are non-negative, and a tuned decision where one applies. Kumo may run as a
   challenger when enabled. A text mission's baseline is a TF-IDF linear model over words. A TF-IDF
   model that also reads character n-grams, with a tuned decision cutoff where the metric allows
   one, is measured on the same validation rows when the baseline's duration shows it fits the
   budget. On a worker with a GPU and a mounted pretrained model directory, a fine-tuned transformer
   is measured as well. A vision mission's baseline is a ResNet18 trained at a constant rate. A
   ResNet18 trained for as many epochs on a warmup and cosine schedule, with label smoothing for a
   class target, is measured on the same validation rows when the baseline's duration shows it fits
   the budget. Evolution starts from whichever of them scores best.
4. Evolution executes native OpenEvolve search, publishes per-iteration checkpoints, and never
   accesses hidden acceptance labels from candidate code. Its prompt states the measured objective
   and baseline, the hyperparameters the configured engine accepts, and research recommendations
   labeled as unverified. A mutation that changes only comments or formatting reuses the score
   of the candidate it matches instead of running again.
5. Submission independently evaluates the selected program, prepares an immutable artifact, and
   submits only when service and mission authorization both allow it. A selected program that
   fails on the full training table or the competition's prediction rows is reported, and the
   artifact is prepared from the plain baseline with that baseline's own scores. Acceptance
   evaluates each distinct program and contract once: a search that verified no improvement
   selects the candidate it started from, whose seeded score is reused instead of measured again.
   The file is uploaded before the receipt is marked uncertain, and a creation request Kaggle
   answers with a refusal returns the mission to its prepared artifact; only a request with no
   definite answer needs reconciliation before a resume.

The worker reports the `mission-complete` event before committing a terminal job. The store rejects
a completion whose terminal event, sequence, mission identifier, or artifacts do not match.

Discovery and research resolve `AGENT_K_MODEL` followed by `AGENT_K_FALLBACK_MODELS` into one
ordered chain. A later model is used only after a provider API failure, and every run is bounded by
a request limit, a tool-call limit, and a per-request timeout. Runs are iterated node by node, and
each tool node's event stream reports a call when the model requests it and a result when that
tool finishes, with the tool's own duration. When the discovery agent fails, the mission selects
among the candidates that already satisfy its hard constraints by time remaining, then prize pool,
and reports the fallback as a task error.

## LightGBM candidates

LightGBM candidates accept six training-only controls beside the estimator hyperparameters.
`folds` averages one model per fold of the training rows. `early_stopping_rounds` stops boosting on
held-out training rows; with a single fold the model is refit on every training row at the stopped
iteration. `seeds` repeats the whole fit under that many random seeds, each with its own folds, and
averages the results. `class_weight="balanced"` weights classification rows inversely to class
frequency, for built-in and custom objectives alike. `target_transform="log1p"` fits regression
targets greater than -1 in log space and inverts the averaged predictions.
`decision_threshold="tuned"` applies to binary candidates scored on accuracy, balanced accuracy,
F1, or Matthews correlation with at least two folds: each training row is scored by the fold
models that did not fit it, and the 0.5 cutoff is replaced only when another cutoff scores clearly
better on those rows. For a candidate scored on quadratic weighted kappa with integer ratings it
instead tunes one cutoff between each pair of neighboring ratings on the probability-weighted mean
rating, and keeps the most probable rating unless the cutoffs score clearly better on the same
out-of-fold rows. None of these controls reads validation or acceptance rows, and all default
to the single fixed-length, unweighted fit on the raw target, cut at 0.5, used by the baseline.

A custom objective starts boosting from a constant measured on the rows it is fitted on: the
class-prior log-odds for classification and a location estimate for regression. LightGBM starts
custom objectives at zero otherwise, which spends the first trees relearning the base rate.

Two estimator hyperparameters fit a linear model in each leaf: `linear_tree` and its
regularization `linear_lambda`. They are an option for the search to test, not a default. On
scikit-learn's diabetes, breast cancer, and wine tables, a regularized linear leaf changed the
cross-validated candidate's held-out score by a few percent in either direction, and an
unregularized one was clearly worse on small tables.

Every LightGBM candidate reports how it trained: the round at which each early-stopped model
scored best, that model's held-out score, and the twenty features that carried the most split gain,
as shares. These diagnostics are written by candidate code and never affect fitness.

Feature columns are encoded before training. Date and timestamp columns, including text that
consistently parses as dates, become numeric calendar parts: elapsed days, year, month, day,
weekday, and hour, omitting any part that never varies. The month may be written as a number or as
an English name, as in `Jun 12 2015`, `June 12th, 2015`, and `12-Jun-2015`, or with its year
alone, as in `June 2015`. The year has four digits, except after a day and a month name, as in
`12-Jun-15`. A time may end in `AM` or `PM`, and a date may be written without separators when its
time follows, as in `20150612T143000`. At least 95% of a column's values must be dates, and any
other value is a missing moment. Where most values are whole dates, a year alone or with its month,
as in `2015` and `2015-06`, is the first moment of that year or month. Text that consistently
holds numbers becomes those numbers: with commas between its thousands, as in `25,649`, with a
currency symbol or a percent sign, or in a column where a word such as `Unknown` stands for a value
that is not known, which becomes a missing number. A time of day or a duration counted in sixties,
as in `14:30`, `2:05:09 PM`, and `1:18.133`, becomes its number of seconds. A number followed by
its unit, as in `91 min`, `60 kg`, and `3rd`, becomes the number when the column's values carry
that one unit, and a value in another unit is missing. At least 95% of a column's values must be
numbers. Other text columns stay LightGBM categories.

The seed program also carries an `engineer_features(train, predict, targets)` function that
evolution may rewrite. It receives copies of the training features, prediction features, and
training targets, and returns replacement feature frames with identical columns and unchanged row
order; anything else fails the candidate. It starts as the identity, so the baseline is unchanged.
The function runs inside the sandbox, where prediction rows carry no labels, and the result is
scored on the host, so a transform that overfits training rows lowers the trusted score. Kumo
candidates read the supplied columns directly and ignore the function.

Research profiles the training rows, including the class balance or skewness of tabular targets,
and derives recommendations that name only these controls. The recommendations are measured on
training data alone and lead the evolution prompt ahead of model-authored research. Evolution
ranks minimized metrics relative to the measured baseline, so a relative improvement moves search
fitness by the same amount at any metric scale. A maximized metric below zero, such as the R2 of a
candidate worse than a constant prediction, still ranks above a lower one.

A competition is entered only when its metric is one the host can score: accuracy, balanced
accuracy, F1, Matthews correlation, quadratic weighted kappa, AUC, and log loss for classification,
and RMSE, MSE, MAE, RMSLE, MAPE, SMAPE, and R2 for regression. Any other metric is skipped during
discovery and rejected for an explicit competition, never approximated by a supported one.
Several yes/no targets in one competition, such as one column for each kind of fault or each kind
of abuse, are scored together on AUC or log loss: the metric is computed for each target's
probability column and the scores are averaged. LightGBM and the TF-IDF model fit one model for each
target under the same settings, and the trusted splits keep each row's combination of targets in
proportion. Each target must hold the same two classes. Such targets are rejected for a label
metric, for more than two classes, and for an image mission. The fine-tuned transformer reads one
target, so on such a mission it is reported as failed and the TF-IDF model is kept.
Quadratic weighted kappa requires integer ratings and counts every rating between the smallest and
largest observed as a level. SMAPE is reported in percent, and a zero label paired with a zero
prediction counts as no error.

The native search has a time budget inside the evolution phase. The end of the phase, up to a
quarter of `AGENT_K_PHASE_TIMEOUT_SECONDS`, is reserved for an evaluation already running, for
revalidation, and for the final checkpoint. A search that reaches its budget is asked to shut down
and is scored on the candidates it measured, and the mission reports the early stop as task
progress. The phase timeout remains the hard limit. Up to three distinct candidates that beat the
baseline during search are revalidated best first, so one that fails to reproduce yields to the
next.

The OpenEvolve population is sized to the iteration budget: one island per twenty iterations, up
to five, each migrating about three times. Its defaults of five islands and a fifty-generation
migration interval would split a mission budget into searches that never share an improvement.
Each mutation request carries an explicit timeout, retry count, and output-token budget.

The mutation prompt states the resources one candidate container receives, the hyperparameters the
starting spec already sets, and the training evidence the baseline reported. For a LightGBM
candidate it also lists the feature columns that feature engineering receives, each with its pandas
dtype, distinct count, and share of missing values on training rows, cut short for a wide table. No
row's values are included. Each scored candidate
returns its running time against the evaluation limit and its diagnostics to the mutations made
from it, bounded to a fixed size and labeled as unverified. The directory an evaluation ran in is
removed once its predictions are scored or the run fails.

Custom regression objectives start boosting from a constant computed on the training target: the
mean for squared losses, the median for pseudo-Huber and smooth L1, and the configured quantile for
the smooth quantile loss. LightGBM applies no such starting point to custom objectives by itself,
so the custom squared-error objective now reproduces the built-in one.

The `tweedie` objective fits the logarithm of the mean of a regression target that is never
negative, and its predictions are positive. Its `tweedie_power` is 1 for the Poisson loss, which
suits counts, and nearer 2 for amounts that are often zero and sometimes large. It starts from the
logarithm of the training mean, and early stopping reads its error in the units of the target.
Unlike a logarithmic target transform it predicts the mean, so it is an option for RMSE or MAE on a
right-skewed target, and the two cannot be combined. It is an option for the search to test, not a
default. With five early-stopped folds on trusted validation rows, it lowered RMSE on real diamond
prices from 559.8 to 537.2 and MAE from 285.1 to 273.5, and raised RMSE on real taxi tips, over a
third of which are zero, from 1.432 to 1.466 and MAE from 0.670 to 0.687.

## Kumo Tabular integration

`agent_k.tabular` integrates NVIDIA Kumo Tabular through
[`structured-data-models` 0.3.0](https://github.com/NVIDIA/structured-data-models/releases/tag/v0.3.0),
using the `nvidia/Kumo-Tabular` v1.0.1 checkpoints. This is a tabular prediction model, separate from
the language models that perform research and generate candidate programs. See the
[model documentation](https://docs.nvidia.com/sdgm/structured-data-models/models/kumo-tabular)
and [published checkpoint license](https://huggingface.co/nvidia/Kumo-Tabular/blob/main/LICENSE).

The implementation accepts single-target classification or regression with at most 500 features.
It verifies the offline checkpoint manifest and every file hash before inference. Production
missions require explicitly assigned CUDA devices; CPU execution is available for the small-model
validation gate. Missing assets or an unsuccessful challenger preserve the measured LightGBM
baseline.

Weights remain fixed. Evolution may vary context selection, context size, estimator count,
preprocessing code, and the blend with LightGBM. Validation selects a candidate; a separate hidden
acceptance split compares it with the reference baseline and same-engine seed before submission.
Local small-model CPU inference and blending have been exercised with real breast-cancer data;
that evidence does not establish CUDA throughput or competition-specific gains.

## Resume and controls

Pause and cancellation are cooperative. The mission checks control at durable boundaries, saves a
snapshot, uploads its runtime assets, and acknowledges the control. A paused job retains its event
sequence and resumes from the latest snapshot. Cancellation is terminal. A stale worker cannot
continue after the lease is fenced.

Snapshot JSON contains internal snake_case mission state. It is a private worker-replay contract,
not a browser DTO. Browser state is reconstructed from stable camelCase events.

## Trust boundaries

- The frontend signs only the authenticated user identifier; it cannot claim arbitrary owners.
- The API owns database and storage credentials.
- Workers receive provider and Kaggle credentials, but candidate sandboxes receive only an explicit
  allowlist and staged inputs.
- Acceptance labels, gateway secrets, worker tokens, and cloud credentials never enter candidate
  environments or event payloads.
- Chat text is parsed at the API boundary but is not copied into durable mission state; only the
  validated criteria and explicit competition identifiers are enqueued.
