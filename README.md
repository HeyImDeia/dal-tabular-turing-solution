# DAL Tabular Turing: code of the 6th place submission

This is the complete code of team **deiamad** for the Kaggle competition [DAL Tabular Turing](https://www.kaggle.com/competitions/dal-tabular-turing): data generation, training and inference.

The task: 38 anonymised tables mix real rows with rows made by nine unknown generators. Each of the 71,118 test rows gets one score for "synthetic" and one score for each generator, `G1` to `G9`.

| | |
|---|---|
| Submitted file | `NX23.csv`, uploaded December 28, 2026, 17:29 (Riyadh) |
| Private score | **0.98535**, 6th of 294 teams (leaderboard of December 29, 2026) |
| Public score | 0.98686 |
| SHA-256 | `65888e269e325b1b8dcfefaeaee0711a181f27ab014bed6445f4e7d9c70302cf` |

One command makes this file from the competition data:

```
bash scratch/donorlink/whole.sh NX23
```

[REPRODUCE.md](REPRODUCE.md) explains every step of the build, the stored constants and what repeats exactly. A copy of the submitted file lies in [`final_submission`](final_submission) for comparison; no step of the build reads it.

## How it works

The training data holds 94,993 real rows, but labelled synthetic rows for only 40 pairs of table and generator, 50 rows each. So we make our own labelled rows.

**1. Imitate the nine generators.** The competition does not name them. We identified them from the labelled synthetic rows and the unlabelled test rows, and rebuilt each one:

| | Generator | Script in `scratch/donorlink` |
|---|---|---|
| G1 | noise on the ranks of a real row | `half8.py` |
| G2 | two blocks of columns from two real rows | `half8.py` |
| G3 | TVAE | `ganz.py` |
| G4 | chain of single decision trees | `half8.py` |
| G5 | SMOTE-NC | `half8.py` |
| G6 | TabDDPM | `ddpmz2.py` |
| G7 | adversarial random forest | `arfz.py` |
| G8 | CTGAN | `ganz.py`, `ganset.py` |
| G9 | TabularARGN | `argnz.py` |

**2. Repeat the setup of the competition.** The competition trained its generators on a hidden quarter of each table's real rows. Every simulated batch repeats this: the known real rows are split, one part trains the generators, the other part is the reference. So a simulated row never meets its own source row in the reference data. A table gets 6 to 28 batches with 2,700 rows per generator and split. In the second stage, test rows that the first stage judges to be real join the real rows, without any label.

**3. Collect evidence for every row.**

- How likely is each value, given the rest of the row, if the row is real, and if it comes from generator X? The answers come from the pretrained model TabICL v2 (with rows of one source as context), from forests, and from small TVAE, TabularARGN and diffusion models.
- How close are the nearest real rows?
- Does the row obey the arithmetic of the raw numbers (number grids, fractions, products of columns)?
- Is the same record in another competition table? T36, T23 and T06 share records, and so do T03, T13 and T16.

**4. Train two kinds of models for every table.** The *detector* separates real from synthetic rows. The *attribution* tells the nine generators apart. Both average XGBoost trees and dense neural networks. In five tables with few real rows, the pretrained model Kumo Tabular joins the detector.

**5. Combine.** The last step averages the models and adjusts them to the actual generator copies, using unlabelled test rows and the labelled synthetic rows. It adds evidence from rare values that several test rows share, and estimates how many rows each generator has in every table.

The settings of the six files below (NX18 to NX23) were chosen on simulated batches that the judged models had not seen, on the labelled synthetic rows and on unlabelled rows, not on the leaderboard.

## Where to find the code

| Part | Start scripts in `scratch/donorlink` | Main programs |
|---|---|---|
| Data generation | `sgen3.sh` (first stage), `sgen4.sh` (second stage) | the simulators in the table above |
| Inputs of the models | `sev2.sh`, `../links/links.sh`, `../links/arith.sh` | `icda.py`, `icga.py`, `icgz.py`, `pcda.py`, `tvdens.py`, `argn_dens.py`, `dd6.py`, `evbuild.py` |
| Training | `train_final.sh`, `improve.sh`, `more4.sh`, `more6.sh` | `mklists.py` (job lists), `xgf.py` (trees), `mlpm.py` (networks), `../ideas/kl/kldet.py` (Kumo Tabular) |
| Inference | `fuse10.sh` (NX18), `final2.sh` (NX19 to NX23) | `avgg.py`, `final1.py`, `export4.py` |

`whole.sh` calls all of them in the right order. It builds six files, each on top of the one before:

| File | New in this file | Driver | Time | Public | Private |
|---|---|---|---|---|---|
| NX18 | the full pipeline: 18 simulated batches, all models | `run_final.sh` | 40 h | 0.98631 | 0.98491 |
| NX19 | T36, T23 and T06 use each other's rows as context | `improve.sh` | 2 h | 0.98627 | 0.98503 |
| NX20 | ten more batches, all models trained again | `more.sh` to `more5.sh` | 18 h | 0.98654 | 0.98511 |
| NX21 | longer training, Kumo Tabular in the detector of five tables | `more6.sh` | 12 h | 0.98665 | 0.98524 |
| NX22 | 14 more batches for 15 tables | `more7.sh` | 17 h | 0.98669 | 0.98528 |
| **NX23** | longer training of the trees | `more8.sh` | 5 h | 0.98686 | **0.98535** |

The other folders: `scratch/links` holds the comparison of linked tables and the exact arithmetic, `scratch/kumo` the download of Kumo Tabular, `src` and `scripts` shared helpers. The names come from our working folder. We kept them, so this is the code that really ran. It is research code with short names and long lines; REPRODUCE.md explains the steps.

## Reproduce the submission

Works on Windows with Git Bash and on Linux. Needs [uv](https://docs.astral.sh/uv/) and curl.

### Setup (once)

```
git clone https://github.com/HeyImDeia/dal-tabular-turing-solution.git
cd dal-tabular-turing-solution
bash scratch/donorlink/setup_env.sh main gen llm tabicl   # Python 3.11 environments with exact versions, TabICL v2
.venv/Scripts/python -m src.data                          # competition files: download, check, unpack (needs a Kaggle login)
bash scratch/donorlink/setup_env.sh check
```

Without a Kaggle login on the machine, put the archive `dal-tabular-turing.zip` from the competition page into `data/raw` first; `python -m src.data` then only checks and unpacks it.

### Full build from the raw data (about 94 hours)

Use a fresh clone, because `whole.sh` skips every file that exists already:

```
bash scratch/donorlink/whole.sh NX23      # -> submissions/NX23.csv ; progress in scratch/donorlink/logs/final.log
.venv/Scripts/python scratch/links/samefile.py submissions/NX23.csv final_submission/NX23.csv   # compare with the submitted file
```

After an interruption the same command goes on where it stopped. The time is for one NVIDIA RTX 5080 (16 GB, driver for CUDA 13), 16 threads and 32 GB of memory with a large page file. Plan about 400 GB of free disk space.

## How close is a second run?

- **Last step:** repeated on December 29, 2026 from a fresh copy of this code and the saved predictions of our models (3.3 GB, not in this repository). On the machine of the build the result is identical with the submitted file, bit by bit. On Linux (Ubuntu 24.04) the largest difference of any value is 1e-12 and all ranks are the same.
- **Single models:** models trained again on the same machine gave identical predictions.
- **Full pipeline:** we built it twice. NX17 was put together step by step with nearly the same recipe. For NX18, one command simulated and trained everything again from the raw data in an empty folder. Private scores: 0.98490 and 0.98491.
- **Not done:** the whole chain up to NX23 did not run a second time at full length. Instead, a dry run showed that the published scripts plan the same trainings as those behind the submitted file. On Linux, the chain up to NX22 ran through with short trainings.
- A full rerun is not identical bit by bit. On another graphics card the neural generators draw other rows.

## Competition rules

- **Data:** only the competition files. No table was matched with a public data set.
- **Test rows** are used without labels. The host allowed this, and also the use of all 38 tables together ([forum](https://www.kaggle.com/competitions/dal-tabular-turing/discussion/770661)). Nothing is labelled by hand; `row_id` and the order of the rows are not used.
- **Synthetic data** comes only from the scripts above and the competition files. All seeds are fixed.
- **Pretrained models:** two, both open and released before December 14, 2026.
  - [TabICL v2](https://huggingface.co/jingang/TabICL): checkpoints of February 12, 2026, BSD-3-Clause.
  - [Kumo Tabular](https://huggingface.co/nvidia/Kumo-Tabular): weights released on September 28, 2026, OpenMDW-1.1; package `structured-data-models` 0.3.0 of November 20, 2026, Apache-2.0.

## Licence

[MIT](LICENSE). The pretrained models and all packages are downloaded during the setup and keep their own licences. The competition data is not part of this repository.
