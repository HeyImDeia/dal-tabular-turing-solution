# Reproduction guide

How the final submission `NX23.csv` is made from the competition data. The [README](README.md) explains the solution itself.

**Contents:** [Machine](#machine) · [Setup](#setup-once) · [Full build](#full-build) · [What every step does](#what-every-step-does) · [Stored constants](#stored-constants) · [What we take from the competition data](#what-we-take-from-the-competition-data) · [How the settings were chosen](#how-the-settings-were-chosen) · [What repeats exactly](#what-repeats-exactly) · [Versions and seeds](#versions-and-seeds)

**Names.** `NX18` to `NX23` are six files, each built on top of the one before. `z150`, `z232` and so on are simulated batches. `T01` to `T38` are the tables, generators 1 to 9 are `G1` to `G9`. Some comments in the code name check scripts that are not part of this repository; no build step uses them.

## Machine

- The submitted file was made on Windows 11 with Git Bash: 16 threads, 32 GB of memory, one NVIDIA RTX 5080 (16 GB, driver 621.47).
- Up to 76 GB of committed memory are used, so the page file has to be large. On Windows, let the system manage its size.
- Disk: about 170 GB for NX18, about 100 GB more for NX20 and NX21, and 5 to 8 GB for each of the 14 batches of NX22. Plan about 400 GB.
- The code also runs on Linux (tested on Ubuntu 24.04, see [What repeats exactly](#what-repeats-exactly)).

## Setup (once)

Needs [uv](https://docs.astral.sh/uv/) and curl. In the folder of the repository:

```
bash scratch/donorlink/setup_env.sh main gen llm tabicl  # three Python 3.11 environments with exact package versions, TabICL 2.2.1 and its two checkpoints (checked by SHA-256)
.venv/Scripts/python -m src.data                         # downloads the competition files (needs a Kaggle login), checks the SHA-256 of the archive, unpacks it into data/raw
bash scratch/donorlink/setup_env.sh check                # imports, graphics card, competition data
```

If `data/raw/dal-tabular-turing.zip` is already there, the second command uses it and downloads nothing. On Linux, `setup_env.sh` adds the link `Scripts -> bin` to every environment, because the scripts call `.venv/Scripts/python`.

## Full build

```
bash scratch/donorlink/whole.sh NX23      # -> submissions/NX23.csv ; progress in scratch/donorlink/logs/final.log
```

It makes all six files one after another: about 40 hours up to NX18, then 2 for NX19, 18 for NX20, 12 for NX21, 17 for NX22 and 5 for NX23. `whole.sh NX18` (or any other name) stops at that file.

- **Use a fresh folder and a terminal of its own.** `whole.sh` skips every file that exists already.
- **After an interruption** the same command goes on where it stopped. Never let two copies work in the same folder.
- **Stopping:** Ctrl-C ends the script and its programs in the background. On Windows, a program that is just starting at that moment can survive, so look with `ps -ef | grep scratch/`. A build started with `nohup ... &` does not get the Ctrl-C; on Linux, stop its whole group: `kill -- -$(ps -o pgid= -p <number of whole.sh> | tr -d " ")`.
- **Single steps:** start them through the drivers named below, not through the scripts under them, because the drivers pass on settings. For example, `more.sh` sets `G8SLOW=999`, so that the later batches imitate generator 8 with the same settings as the first 18.

## What every step does

### Data generation

The competition trained its generators on a hidden quarter of each table's real rows. A simulated batch repeats this four times: the visible real rows are split, the generators learn from one part, and all reference statistics come from the rest. So a simulated row never meets its own source row. A batch has 2,700 rows per generator and split (900 in the three batches of the first stage). `sgen3.sh` (first stage) and `sgen4.sh` (second stage) make the rows of one batch and write them to `scratch/donorlink/sim`:

| Part | Generators | Program | Environment |
|---|---|---|---|
| `half` | G1 noise on the ranks of a real row, G2 two blocks of columns from two real rows, G4 chain of single decision trees, G5 SMOTE-NC | `half8.py` | `.venv` |
| `gan` | G3 TVAE, G8 CTGAN | `ganz.py`, `ganset.py`, `gan8m.py` | `.venv` |
| `ddpm` | G6 TabDDPM | `ddpmz2.py` | `.venv` |
| `arf` | G7 adversarial random forest | `arfz.py` | `.venv-gen` |
| `argn` | G9 TabularARGN | `argnz.py` | `.venv-llm` |

`sev2.sh` then computes the evidence for every row: likelihoods per column (TabICL v2 with the rows of one source as context, forests, small TVAE, TabularARGN and diffusion models) and distances to the nearest real rows.

### NX18: the full pipeline

`run_final.sh NX18` makes this file from the competition data alone. No older model and no saved prediction enters.

| Step | What it does | Time |
|---|---|---|
| constants | unpacks the [stored constants](#stored-constants) | seconds |
| stage 1 (`fq.sh`, batches in `final_stage1.txt`) | three simulated batches without any test row. They give a first estimate of the rows per generator and of the probability that a test row is real (`s1fin2.sh`) | 2.6 h |
| stage 2 (`fq2.sh`, batches in `final_stage2.txt`) | 18 simulated batches (z232 to z249) with their evidence. Test rows that stage 1 judges to be real serve as further reference rows, without any label. `parents.py` finds the source rows of every simulated copy | about 1 day |
| simcheck (`simcheck.py`) | is every batch complete: all tables, splits, generators, inputs | 1 min |
| k2 (`k2.sh`) | rows per generator, estimated again from stage 2, then with the exact number of real test rows of most tables ([below](#what-we-take-from-the-competition-data)) | 2 to 3 h |
| links (`links.sh`, `lk5run.sh`, `arith.sh`) | comparison with the tables that hold the same records, exact arithmetic of the raw numbers (both [below](#what-we-take-from-the-competition-data)) | 2 to 3 h |
| check (`checkin.sh`) | every input must look the same for real rows of the training and for real rows no model has seen. Otherwise the build stops | 1 min |
| training (`mklists.py`, `xgf.py`, `mlpm.py`) | one recipe for all 38 tables. Attribution: XGBoost trees with 500 rounds and dense networks with two seeds. Detector: trees with 300 rounds and dense networks. Every model is saved with its settings in `scratch/donorlink/mdl` | 6 to 8 h |
| k3 (`k3.sh`) | last estimate of the rows per generator, with all inputs of the final models | 1 h |
| last step (`qt.py`, `fuse10.sh` with `avgg.py`, `final1.py`, `export4.py`) | means of the models, adjustment to the actual generator copies, evidence from shared values, final columns, format check | 1 h |

A row that was a source of simulated rows is scored only by models that never saw it or a copy of it.

### NX19: linked tables as context

`improve.sh NX19 NX18`. The tables T36, T23 and T06 share records.

- Their likelihoods per column are computed again with real rows of the two linked tables as further context: visible real rows and test rows that stage 2 judges to be real with at least .9, translated with one-to-one maps of the categories. This gives 97 more inputs per row, which pass the same check as above. All models of the three tables are trained again.
- A test row that never was a source of simulated rows is now scored by the models of all folds, without new training (`refold.py`).
- The rows per generator now follow from the exact number of synthetic rows of the table (`capm.py`, `capc.py`).

### NX20: ten more batches

`more.sh sim` makes the batches z250 to z259 (`final_stage3.txt`) with the same programs and settings, `more2.sh follow` their inputs. `more5.sh NX20` waits for both. Then it treats category columns with more than ten values as classes instead of numbers in five tables (`more3.sh`) and trains all models of all tables again (`more4.sh`): on 22 batches for T36 T23 T06 T27 T14, 14 for T17 T25 T31 T03 T32, 8 for T38 T15 T30 T13 T28 T16 T26 T08 T33 T19 and 6 for the other 18 tables.

### NX21: longer training and Kumo Tabular

`scratch/kumo/get.sh` downloads Kumo Tabular. `more6.sh` runs the steps below with the settings in `nx21_settings.sh`.

| Step | What it does | Time |
|---|---|---|
| inputs, second | further inputs for two tables, only from the competition's own rows. T06: a model of the shared records (whole numbers behind rounded averages) and whether a twin in T36 or T23 is consistent with it. T17: likelihoods per column learned from the real rows of T09, whose columns match those of T17. Trees and networks of both tables are trained once more with these inputs and averaged with those of NX20 | 3 h |
| twins, nets | six more batches for T36, whose hidden samples are real rows of T23, translated into the columns of T36. The attribution networks of T36 are trained again with them | 1.6 h |
| long, longv | attribution networks with about four times as many training steps for the 17 tables with at least eight batches (without T36, T23, T06) | 2 h |
| longx | 500 further rounds for the attribution trees of 35 tables, 1,000 for T15 T20 T32 T03 T33 T16 | 4 h |
| longd, longe | further rounds for the detector trees: up to 800 for T30 T38 T17 T32 T13 T14 T08, 2,500 for T15, 500 for T23 | 4 h |
| det | detectors of T36, trained again without simulated rows that equal a row of the table outside of their own hidden sample | 0.5 h |
| kumo (`kldet.py`) | T36, T23, T06, T14 and T30 have few real rows. The pretrained model gets known rows of the table as context and predicts real or synthetic; nothing is trained. Its weight in the detector is .9, next to 1 for the trees and 1 for the networks | 1.3 h |
| last | the columns of generators 1, 2, 4 and 5 come from the networks with the short training, because these generators copy or mix values of real rows and long training learns such rows by heart. The other five columns come from the long ones. The labelled synthetic rows help to fit the adjustment to the actual generator copies | 5 min |

Several steps run side by side.

### NX22: 14 more batches for 15 tables

`more7.sh` with the steps `sim`, `join`, `train`, `last` and the settings in `nx22_settings.sh`.

- The batches z260 to z273 (`final_stage4.txt`) are made only for these 15 tables: then T17 T31 T03 T25 T32 have 28 batches and T13 T16 T26 T08 T28 T15 T30 T33 T38 T19 have 22.
- Their long attribution networks are trained once more on all these batches: 16,000 steps, without dropout (T25 keeps it). In the columns of generators 1, 2, 4 and 5 they get a quarter of the weight.
- The detector trees of T25 and T03 get 800 instead of 300 rounds.

### NX23: longer training of the trees

`more8.sh` with the steps `train`, `last` and the settings in `nx23_settings.sh`.

- The attribution trees of the same 15 tables get 500 further rounds on all batches of NX22, with the learning rate .1 instead of .05: 1,000 -> 1,500, and 1,500 -> 2,000 for T03 T32 T15 T16 T33.
- The detector trees of T30 T38 T13 T17 T32 T25 T03 T08 get 2,500 instead of 800 rounds.
- In T17 T25 T03 T32 T38 T30 T13 T15 the detector trees count twice against the detector networks.

## Stored constants

Five small files belong to the code. All of them were found from the competition's own rows, none was tuned on the leaderboard.

- **`cutA.npz`, `cutB.npz`** in `scratch/donorlink`: which columns of a table generator 2 draws together. It copies two blocks of columns from two different rows; the larger block holds 60 % of the columns. This command finds the blocks again in 15 seconds, from random starts and without looking at the stored files:

  ```
  PYTHONPATH=. .venv/Scripts/python scratch/links/cutfind.py final_submission/NX23.csv all
  ```

  It gives the same blocks in 29 of the 30 tables with test rows of generator 2 and equally good ones in T22, where two columns depend on no other column and can change places. In the other eight tables our estimate is that the test set holds no rows of generator 2, so their blocks have no influence on the score (the script calls seven of them "too few rows" and T28 "other cut", because eight test rows of T28 are given to generator 2, most likely wrongly). The search takes its rows from a submission file. With a file of December 15, made before anything about the blocks was known, it gives the stored blocks in 24 of the 30 tables (and equally good ones in T22), so the result does not depend on the final models. The two files differ in T01 and T26 (no measurable difference) and in T35 (`cutB` fits better; half of the simulated batches use `cutA`, which costs nothing, because the expected AUC for generator 2 is 1.000 there).
- **`const.npz`** in `scratch/donorlink`: a first estimate of these blocks, and names, choice and order of input columns, fixed once so that every batch has the same inputs. They are the most useful evidence columns of a tree model on simulated rows and visible real rows (`colsel.py`, no labelled rows, no test rows) and a ranking of the table columns by what they tell about the others (`icfeat.py`, visible real rows only). `mkconst.py` packs and unpacks the file.
- **`scratch/g6_bounds.npz`**: limits of the number columns of 26 tables for generator 6. It cuts its values at the smallest and largest value of its hidden training sample, so its rows sit on the same limits again and again. `scratch/links/bounds6.py` finds them without random numbers; `bounds6.py -` compares them with the stored file (identical, 429 limits).
- **`scratch/links/lines.json`**: the linear relation between the number columns that linked tables share, computed from the competition tables with `lat2.py` and `al5.py`.

## What we take from the competition data

Only the competition files are used. No table was matched with a public data set, and we did not search for the source data. Nothing is labelled by hand; `row_id` and the order of the rows are never used.

**Test rows without labels.** They serve as further reference rows (when the first stage judges them to be real), for the estimate of the rows per generator and for the adjustment to the actual generator copies. The host allowed the use of test rows without labels and of all 38 tables, train and test, together ([forum](https://www.kaggle.com/competitions/dal-tabular-turing/discussion/770661)).

**Exact arithmetic of the raw numbers.** Every number column lies on a decimal grid (`grid3.py` finds the step), so each value is a whole number of steps and the arithmetic of the original table can be checked: fractions with the same hidden denominator in several columns, equal or proportional columns, products of two columns, standard deviations of whole numbers. The rules are found on the visible real rows only and turned into inputs for every row (`scratch/links/arith.sh` lists the scripts). A real row obeys them, most generators break them. No outside data and no names or meanings of columns are used. A statement in the code such as "column f07 is a quartile of n numbers" was found from the numbers of the visible rows alone.

**Rows shared between tables.** T36, T23 and T06 hold partly the same records, and so do T03, T13 and T16, with other columns, names, scales and rounding. `lk.py` and `lk2.py` compare every row with the visible real rows and the unlabelled test rows of its linked tables. An exact twin speaks for a real row; a noisy copy, or a match in one block of columns, speaks for a generator that copies rows.

**Shared values inside a table.** Generators 1, 2 and 4 copy single values from the hidden sample they were trained on. Two test rows that share a rare exact value were therefore probably copied from the same hidden record; real test rows are not part of the hidden sample. `grpbp2.py` turns this into a likelihood ratio per row (belief propagation over the groups of equal values), and `final1.py` adds it with the weight .9 to the attribution and 1.2 to the detector. For generator 6, values on the limits of the hidden sample count with the weight .5.

**Exact numbers of real rows.** The number columns were standardised with the mean and the spread of all N real rows of a table: visible real rows, real test rows and the hidden sample. The values lie on a grid, so N times the grid position of zero must be a whole number. This gives N for 26 tables (`latn.py`, `latn2.py`, `exact.py`). The hidden sample is a quarter of N, so 3N/4 minus the visible real rows is the number of real test rows. It says nothing about a single row. For the other tables the synthetic share of the test rows is limited to .15 to .30, the range seen in the 26 tables.

## How the settings were chosen

The settings of the files NX18 to NX23 were chosen on simulated batches that the judged models had not seen (some of them with source rows from linked tables), on the labelled synthetic rows of the competition, and on real rows without labels: how well a detector separates the unlabelled test rows from real rows no model has seen. The weights of the shared values were chosen the same way. The public score was not used for these choices.

## What repeats exactly

- **Last step:** on December 29, 2026 we repeated it from a fresh copy of this code and the saved predictions of our models (3.3 GB, not in this repository). On the machine of the build the result is identical with the submitted file, bit by bit. On Linux (Ubuntu 24.04) the largest difference of any value is 1e-12 and all ranks are the same; there we installed only the packages this step needs, in the versions of `venv.txt`.
- **Simulated rows:** three batches made again on the same machine were identical.
- **Single models:** trained again on the same machine, they gave identical predictions (checked with a network and the attribution trees of T26 and the detector trees of T30).
- **A full rerun is not identical bit by bit.** Small differences in the last digits of the first stage change the lists of further reference rows by a few rows, and one changed row redraws the simulated rows of its table. We expect a rank correlation above .99 with the submitted file. In a test with two tables, models trained on a batch made again reached the same AUC as models trained on the original batch, within .001.
- **On another machine** (Linux, another graphics card) the simulated rows of generators 1, 2, 4, 5 and 7 were identical, and 84 to 100 % of the rows of generator 9. The networks behind generators 3, 6 and 8 gave other rows.

How far the one-command build was tested:

- The files were built with the single drivers, NX21 to NX23 while some of their settings were still being chosen. `whole.sh` was written afterwards.
- `whole.sh NX22` ran from an empty folder to all five files on Linux, with short trainings and few batches (2.5 hours). This shows that every step runs, not the score.
- For NX21, NX22 and NX23 a dry run of the published drivers listed all training jobs. We compared them with the settings stored next to the models of the submitted file: 114 of 115 pairs of model set and table are the same. The last one is a detector of T30 in NX23. It was trained earlier the same day with the same command, batches and seeds; trained again from the published code, it gives identical predictions.
- The whole chain up to NX23 did not run a second time at full length.
- NX18 and NX19 were uploaded with an earlier version of `grpbp2.py`, which counted one match too few when a test row shares a rare value with a held-out real row. The repaired version is in this repository and made NX20 to NX23. The difference is not measurable (labelled rows +.00001 +- .00002), and no later file uses the columns it changes.

## Versions and seeds

- **Packages:** the exact versions are in `scratch/donorlink/env`: `venv.txt` (main: PyTorch 2.10.0, LightGBM 4.7.0), `venv-gen.txt` (arfpy 0.1.1), `venv-llm.txt` (mostlyai-engine 2.8.2).
- **TabICL v2:** package 2.2.1 and the public checkpoints of February 12, 2026, BSD-3-Clause. SHA-256 `bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0` (`tabicl-classifier-v2-20260212.ckpt`) and `0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a` (`tabicl-regressor-v2-20260212.ckpt`).
- **Kumo Tabular:** weights released on September 28, 2026 (we use the files of October 14, 2026), OpenMDW-1.1; package `structured-data-models` 0.3.0 of November 20, 2026, Apache-2.0. Checksums in `scratch/kumo/SHA256.txt`.
- Both models were released before December 14, 2026. No other pretrained model is used.
- **Seeds:** all seeds are fixed in the scripts and derived from the number of the table, the split and the batch.
